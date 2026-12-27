"""Remote web access layer for LM Chat (used by gufo-search-bridge.py behind Tailscale Serve).

Provides:
  - Passcode + signed HttpOnly cookie authentication for remote/Tailscale requests
    (local PC localhost / file:// requests remain seamless).
  - Single-origin streaming reverse proxy (/proxy/gufo, /proxy/lm, /proxy/lm-slots, /proxy/hb, /proxy/brain)
    so MacBook, iPad, and iPhone Safari talk to one HTTPS origin with zero mixed-content errors.
  - Apple PWA assets (/, /lm-chat.html, /manifest.webmanifest, /apple-touch-icon.png).
  - Server-side cross-device chat sync (GET/POST /chats -> D:\\LocalAI\\chats-sync.json) with timestamp merge.
"""
from http.cookies import SimpleCookie
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
import lm_paths

ROOT = Path(r"D:\LocalAI")
AUTH_FILE = ROOT / "web-auth.json"
PASSCODE_FILE = ROOT / "remote-passcode.txt"
CHATS_FILE = lm_paths.JSON_DIR / "chats-sync.json"
LM_CHAT = ROOT / "lm-chat.html"
ICON_PNG = ROOT / "lm-icon-180.png"

COOKIE_NAME = "lm_session"
SESSION_TTL = 30 * 24 * 3600      # 30 days (stored as HttpOnly Secure cookie)
MAX_CHATS_BYTES = 100_000_000     # 100 MB safety cap

PROXY_TARGETS = {
    "gufo": ("127.0.0.1", 8080),
    "lm": ("127.0.0.1", 13305),
    "lm-slots": ("127.0.0.1", 8001),
    "hb": ("127.0.0.1", 8083),
    "brain": ("127.0.0.1", 8084),
}
PROXY_PATH_OK = re.compile(r"^/(?:v1|api/v1|props|health|ready|slots|metrics)(?:/.*|\?.*)?$")

_AUTH_LOCK = threading.Lock()
_CHATS_LOCK = threading.Lock()
_FAILS: dict[str, list[float]] = {}      # client key -> timestamps of failed login attempts


def _gen_passcode() -> str:
    """12-character easy-to-type passcode (no ambiguous 0/O/1/I/L): ~60 bits of entropy."""
    alpha = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
    return "-".join("".join(secrets.choice(alpha) for _ in range(4)) for _ in range(3))


def _hash_passcode(passcode: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", passcode.strip().upper().encode("utf-8"), bytes.fromhex(salt_hex), 200_000)
    return dk.hex()


def ensure_auth() -> dict:
    """Load or initialize web-auth.json (hash + session signing secret) and remote-passcode.txt."""
    with _AUTH_LOCK:
        if AUTH_FILE.exists():
            try:
                data = json.loads(AUTH_FILE.read_text(encoding="utf-8"))
                if all(k in data for k in ("salt", "hash", "secret")):
                    return data
            except Exception:
                pass
        code = _gen_passcode()
        salt = secrets.token_hex(16)
        data = {"salt": salt, "hash": _hash_passcode(code, salt), "secret": secrets.token_hex(32), "created": int(time.time())}
        AUTH_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        PASSCODE_FILE.write_text(code + "\n", encoding="ascii")
        return data


def set_passcode(new_code: str) -> dict:
    """Rotate the remote passcode and invalidate existing sessions."""
    code = new_code.strip()
    if len(code) < 6:
        raise ValueError("Passcode must be at least 6 characters.")
    if len(code) > 128:
        raise ValueError("Passcode must be 128 characters or fewer.")
    with _AUTH_LOCK:
        salt = secrets.token_hex(16)
        data = {"salt": salt, "hash": _hash_passcode(code, salt), "secret": secrets.token_hex(32), "created": int(time.time())}
        AUTH_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        PASSCODE_FILE.write_text(code + "\n", encoding="utf-8")
        return data


def is_remote_req(headers) -> bool:
    """True when the request came through Tailscale Serve / a reverse proxy or a non-localhost Host."""
    if headers.get("Tailscale-User-Login") or headers.get("X-Forwarded-For") or headers.get("X-Forwarded-Host"):
        return True
    host = (headers.get("Host") or "").split(":")[0].lower()
    return bool(host) and host not in ("127.0.0.1", "localhost")


def origin_ok(headers) -> bool:
    """Allow local file:// (only when not remote), localhost, or exact same-origin Tailscale/HTTPS host."""
    origin = headers.get("Origin")
    if origin is None:
        return True
    if origin == "null":
        return not is_remote_req(headers)
    ohost = (urlparse(origin).hostname or "").lower()
    if ohost in ("127.0.0.1", "localhost"):
        return True
    req_host = (headers.get("X-Forwarded-Host") or headers.get("Host") or "").split(":")[0].lower()
    return bool(req_host) and ohost == req_host


def _sign_token(exp: int, secret_hex: str) -> str:
    payload = f"v1.{exp}.{secrets.token_hex(12)}"
    sig = hmac.new(bytes.fromhex(secret_hex), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_token(token: str, secret_hex: str) -> bool:
    try:
        parts = token.split(".")
        if len(parts) != 4 or parts[0] != "v1":
            return False
        exp = int(parts[1])
        if exp < int(time.time()):
            return False
        payload = ".".join(parts[:3])
        expected = hmac.new(bytes.fromhex(secret_hex), payload.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(parts[3], expected)
    except Exception:
        return False


def is_authenticated(headers) -> bool:
    """Local requests are always trusted; remote requests need a valid signed session cookie."""
    if not is_remote_req(headers):
        return True
    raw = headers.get("Cookie") or ""
    if not raw:
        return False
    c = SimpleCookie()
    try:
        c.load(raw)
    except Exception:
        return False
    morsel = c.get(COOKIE_NAME)
    if not morsel:
        return False
    auth = ensure_auth()
    return _verify_token(morsel.value, auth["secret"])


def verify_login(passcode: str, client_key: str) -> tuple[bool, str]:
    """Rate-limited passcode check. Returns (ok, session_token_or_error)."""
    now = time.time()
    with _AUTH_LOCK:
        fails = [t for t in _FAILS.get(client_key, []) if now - t < 60]
        if len(fails) >= 5:
            _FAILS[client_key] = fails
            return False, "Too many failed attempts. Wait 60 seconds and try again."
    auth = ensure_auth()
    got = _hash_passcode(passcode, auth["salt"])
    # Also accept exact case-sensitive match in case user set a custom mixed-case passcode
    got_exact = hashlib.pbkdf2_hmac("sha256", passcode.strip().encode("utf-8"), bytes.fromhex(auth["salt"]), 200_000).hex()
    if hmac.compare_digest(got, auth["hash"]) or hmac.compare_digest(got_exact, auth["hash"]):
        with _AUTH_LOCK:
            _FAILS.pop(client_key, None)
        return True, _sign_token(int(now) + SESSION_TTL, auth["secret"])
    with _AUTH_LOCK:
        _FAILS.setdefault(client_key, []).append(now)
    return False, "Incorrect passcode."


# ---- Cross-device chat sync (D:\LocalAI\chats-sync.json) ----
def _read_chats_store() -> dict:
    if not CHATS_FILE.exists():
        return {"chats": [], "deleted": {}, "rev": 0}
    try:
        d = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("chats"), list):
            d.setdefault("deleted", {})
            d.setdefault("rev", 0)
            return d
    except Exception:
        pass
    return {"chats": [], "deleted": {}, "rev": 0}


def get_synced_chats() -> dict:
    with _CHATS_LOCK:
        return _read_chats_store()


def merge_and_save_chats(incoming_chats: list, incoming_deleted: dict | None = None) -> dict:
    """Merge chats by id + updatedAt + deleted tombstones so PC, MacBook, iPad, and iPhone never clobber each other."""
    incoming_deleted = incoming_deleted if isinstance(incoming_deleted, dict) else {}
    with _CHATS_LOCK:
        cur = _read_chats_store()
        deleted: dict[str, int] = dict(cur.get("deleted") or {})
        for cid, ts in incoming_deleted.items():
            try:
                t = int(ts)
                if t > int(deleted.get(str(cid), 0)):
                    deleted[str(cid)] = t
            except Exception:
                continue
        by_id: dict[str, dict] = {}
        for c in cur.get("chats") or []:
            if isinstance(c, dict) and c.get("id"):
                by_id[str(c["id"])] = c
        for c in incoming_chats or []:
            if not isinstance(c, dict) or not c.get("id"):
                continue
            cid = str(c["id"])
            c_ts = int(c.get("updatedAt") or 0)
            if cid in deleted and deleted[cid] >= c_ts:
                continue
            prev = by_id.get(cid)
            if prev is None:
                by_id[cid] = c
            else:
                p_ts = int(prev.get("updatedAt") or 0)
                if c_ts > p_ts or (c_ts == p_ts and len(c.get("msgs") or []) >= len(prev.get("msgs") or [])):
                    by_id[cid] = c
        # Drop any chat whose tombstone is newer than its updatedAt
        merged = []
        for cid, c in by_id.items():
            c_ts = int(c.get("updatedAt") or 0)
            if cid in deleted and deleted[cid] >= c_ts:
                continue
            merged.append(c)
        merged.sort(key=lambda x: int(x.get("updatedAt") or 0), reverse=True)
        # Prune tombstones older than 90 days
        cutoff = int((time.time() - 90 * 86400) * 1000)
        deleted = {k: v for k, v in deleted.items() if int(v) >= cutoff}
        out = {"chats": merged, "deleted": deleted, "rev": int(cur.get("rev") or 0) + 1}
        raw = json.dumps(out, ensure_ascii=False).encode("utf-8")
        if len(raw) > MAX_CHATS_BYTES:
            raise ValueError("Synced chat store exceeds 100 MB limit.")
        tmp = CHATS_FILE.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, CHATS_FILE)
        return out


# ---- Login page & PWA manifest ----
LOGIN_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="LM Chat">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<title>LM Chat — Sign in</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: radial-gradient(800px 500px at 85% -10%, rgba(255,43,214,.12), transparent 60%),
                radial-gradient(800px 500px at -10% 110%, rgba(25,230,255,.10), transparent 60%), #06070c;
    color: #d9e6f2; font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    display: grid; place-items: center; padding: 20px;
  }
  form {
    width: min(360px, 100%); background: rgba(13,16,26,.92); border: 1px solid rgba(25,230,255,.22);
    border-radius: 18px; padding: 28px 24px; box-shadow: 0 12px 40px rgba(0,0,0,.6);
  }
  .logo {
    width: 48px; height: 48px; border-radius: 50%; margin: 0 auto 14px; display: flex; align-items: center; justify-content: center;
    color: #19e6ff; border: 1px solid #19e6ff;
    box-shadow: 0 0 16px rgba(25,230,255,.35), inset 0 0 8px rgba(25,230,255,.2);
  }
  .logo svg.lm-mark { width: 88%; height: 88%; display: block; }
  .logo svg.lm-mark .l3 { fill: #d88cff; filter: drop-shadow(0 0 3px rgba(192,132,252,.85)); }
  h1 { margin: 0 0 6px; text-align: center; font-size: 19px; letter-spacing: .08em; text-transform: uppercase; }
  p { margin: 0 0 20px; text-align: center; color: #8a99b5; font-size: 13.5px; }
  input {
    width: 100%; padding: 12px 14px; font-size: 16px; border-radius: 10px;
    background: #0a0d16; color: #e8f1fa; border: 1px solid rgba(25,230,255,.25); outline: none;
    text-align: center; letter-spacing: .12em;
  }
  input:focus { border-color: #19e6ff; box-shadow: 0 0 0 2px rgba(25,230,255,.18); }
  button {
    width: 100%; margin-top: 14px; padding: 12px; font-size: 16px; font-weight: 600; border: 0;
    border-radius: 10px; cursor: pointer; color: #040812;
    background: linear-gradient(90deg, #19e6ff, #7a6bff 60%, #ff2bd6);
  }
  button:disabled { opacity: .55; }
  #err { color: #ff5c8a; font-size: 13.5px; text-align: center; min-height: 20px; margin-top: 12px; }
</style>
</head>
<body>
<form id="f">
  <div class="logo" aria-label="L³M — Local Large Language Model"><svg class="lm-mark" viewBox="0 0 100 100" aria-hidden="true"><path fill="currentColor" d="M18 26h10v39h18v9H18zM53 26h9l5.5 23L73 26h9v48h-8.5V43l-4.5 18h-3l-4.5-18v31H53z"/><text class="l3" x="40.5" y="46" text-anchor="middle" dominant-baseline="central" font-size="25" font-weight="800" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif">3</text></svg></div>
  <h1>LM Chat</h1>
  <p>Private Strix Halo AI · Tailscale</p>
  <input id="code" type="password" autocomplete="current-password" placeholder="Passcode" required autofocus>
  <button id="btn" type="submit">Unlock</button>
  <div id="err"></div>
</form>
<script>
const f = document.getElementById('f'), code = document.getElementById('code'), err = document.getElementById('err'), btn = document.getElementById('btn');
f.onsubmit = async e => {
  e.preventDefault(); err.textContent = ''; btn.disabled = true;
  try {
    const r = await fetch('/auth/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ passcode: code.value }) });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok) { location.replace('/'); return; }
    err.textContent = j.error || 'Sign-in failed.'; code.select();
  } catch { err.textContent = 'Could not reach LM-Runner.'; }
  btn.disabled = false;
};
</script>
</body>
</html>
"""

MANIFEST_JSON = json.dumps({
    "name": "LM Chat",
    "short_name": "LM Chat",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#06070c",
    "theme_color": "#06070c",
    "icons": [
        {"src": "/apple-touch-icon.png", "sizes": "180x180", "type": "image/png"},
    ],
}, indent=2)


# ---- HTTP Handlers ----
def _send_bytes(h, code: int, body: bytes, ctype: str, extra_headers: dict | None = None):
    h.send_response(code)
    h.send_header("Content-Type", ctype)
    h.send_header("Content-Length", str(len(body)))
    h.send_header("X-Content-Type-Options", "nosniff")
    h.send_header("Referrer-Policy", "no-referrer")
    for k, v in (extra_headers or {}).items():
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(body)


def handle_auth_post(h) -> bool:
    """Handle /auth/login, /auth/logout, and /auth/passcode. Returns True if handled."""
    if h.path == "/auth/logout":
        secure = "; Secure" if (is_remote_req(h.headers) or h.headers.get("X-Forwarded-Proto") == "https") else ""
        cookie = f"{COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax{secure}"
        h.send_response(200)
        h.send_header("Set-Cookie", cookie)
        h.send_header("Content-Type", "application/json")
        body = b'{"ok": true}'
        h.send_header("Content-Length", str(len(body)))
        h.end_headers(); h.wfile.write(body)
        return True
    if h.path == "/auth/passcode":
        if not is_authenticated(h.headers):
            h._send(401, {"error": "sign in required"}); return True
        try:
            n = int(h.headers.get("Content-Length") or 0)
            req = json.loads(h.rfile.read(n) if 0 < n < 4096 else b"{}")
        except Exception:
            h._send(400, {"error": "bad request"}); return True
        remote = is_remote_req(h.headers)
        if remote:
            cur = str(req.get("current_passcode") or "")
            client_key = h.headers.get("Tailscale-User-Login") or h.headers.get("X-Forwarded-For") or h.client_address[0]
            ok, res = verify_login(cur, client_key)
            if not ok:
                h._send(403, {"error": "Current passcode is incorrect." if res == "Incorrect passcode." else res}); return True
        gen = bool(req.get("generate"))
        new_code = _gen_passcode() if gen else str(req.get("new_passcode") or "")
        try:
            data = set_passcode(new_code)
        except ValueError as e:
            h._send(400, {"error": str(e)}); return True
        tok = _sign_token(int(time.time()) + SESSION_TTL, data["secret"])
        secure = "; Secure" if (remote or h.headers.get("X-Forwarded-Proto") == "https") else ""
        cookie = f"{COOKIE_NAME}={tok}; Path=/; Max-Age={SESSION_TTL}; HttpOnly; SameSite=Lax{secure}"
        out = {"ok": True, "created": data["created"]}
        if gen:
            out["generated"] = new_code
        body = json.dumps(out).encode("utf-8")
        h.send_response(200)
        h.send_header("Set-Cookie", cookie)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers(); h.wfile.write(body)
        return True
    if h.path != "/auth/login":
        return False
    try:
        n = int(h.headers.get("Content-Length") or 0)
        req = json.loads(h.rfile.read(n) if 0 < n < 4096 else b"{}")
        code = str(req.get("passcode") or "")
    except Exception:
        h._send(400, {"error": "bad request"}); return True
    client_key = h.headers.get("Tailscale-User-Login") or h.headers.get("X-Forwarded-For") or h.client_address[0]
    ok, res = verify_login(code, client_key)
    if not ok:
        h._send(401, {"error": res}); return True
    secure = "; Secure" if (is_remote_req(h.headers) or h.headers.get("X-Forwarded-Proto") == "https") else ""
    cookie = f"{COOKIE_NAME}={res}; Path=/; Max-Age={SESSION_TTL}; HttpOnly; SameSite=Lax{secure}"
    body = b'{"ok": true}'
    h.send_response(200)
    h.send_header("Set-Cookie", cookie)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers(); h.wfile.write(body)
    return True


def handle_web_get(h) -> bool:
    """Serve login page, LM Chat HTML, PWA manifest/icon, /auth/me, and /chats. Returns True if handled."""
    path = h.path.split("?", 1)[0]
    if path == "/manifest.webmanifest":
        _send_bytes(h, 200, MANIFEST_JSON.encode("utf-8"), "application/manifest+json; charset=utf-8", {"Cache-Control": "max-age=3600"})
        return True
    if path in ("/apple-touch-icon.png", "/favicon.ico"):
        if ICON_PNG.exists():
            _send_bytes(h, 200, ICON_PNG.read_bytes(), "image/png", {"Cache-Control": "max-age=86400"})
        else:
            h._send(404, {"error": "icon missing"})
        return True
    if path == "/auth/me":
        auth = ensure_auth()
        h._send(200, {
            "remote": is_remote_req(h.headers),
            "authenticated": is_authenticated(h.headers),
            "user": h.headers.get("Tailscale-User-Login") or "",
            "has_passcode": AUTH_FILE.exists(),
            "created": int(auth.get("created") or 0),
        })
        return True
    if path in ("/", "/lm-chat.html"):
        if not is_authenticated(h.headers):
            _send_bytes(h, 200, LOGIN_HTML.encode("utf-8"), "text/html; charset=utf-8", {"Cache-Control": "no-store"})
            return True
        if not LM_CHAT.exists():
            h._send(404, {"error": "lm-chat.html not found"}); return True
        _send_bytes(h, 200, LM_CHAT.read_bytes(), "text/html; charset=utf-8", {"Cache-Control": "no-store, no-cache, must-revalidate"})
        return True
    if path == "/chats":
        if not is_authenticated(h.headers):
            h._send(401, {"error": "sign in required"}); return True
        h._send(200, get_synced_chats())
        return True
    return False


def handle_chats_post(h) -> bool:
    if h.path != "/chats":
        return False
    if not is_authenticated(h.headers):
        h._send(401, {"error": "sign in required"}); return True
    try:
        n = int(h.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_CHATS_BYTES:
            return h._send(413, {"error": "payload too large"}) or True
        req = json.loads(h.rfile.read(n))
        out = merge_and_save_chats(req.get("chats") or [], req.get("deleted") or {})
        h._send(200, out)
    except ValueError as e:
        h._send(400, {"error": str(e)})
    except Exception as e:
        h._send(400, {"error": f"bad request: {type(e).__name__}"})
    return True


def handle_proxy(h, method: str) -> bool:
    """Stream-proxy /proxy/<service>/<rest> to local runner ports. Returns True if path starts with /proxy/."""
    if not h.path.startswith("/proxy/"):
        return False
    if not is_authenticated(h.headers):
        h._send(401, {"error": "sign in required"}); return True
    parts = h.path[len("/proxy/"):].split("/", 1)
    svc = parts[0]
    rest = "/" + (parts[1] if len(parts) > 1 else "")
    target = PROXY_TARGETS.get(svc)
    if not target or not PROXY_PATH_OK.match(rest):
        h._send(404, {"error": "proxy target or path not allowed"}); return True

    body = b""
    if method == "POST":
        n = int(h.headers.get("Content-Length") or 0)
        if n > 134_217_728:      # 128 MB max (matches Gufo max-request-bytes)
            h._send(413, {"error": "request too large"}); return True
        if n > 0:
            body = h.rfile.read(n)

    fwd_headers = {"Host": f"{target[0]}:{target[1]}"}
    for k in ("Content-Type", "Accept", "Authorization"):
        if h.headers.get(k):
            fwd_headers[k] = h.headers.get(k)
    if method == "POST":
        fwd_headers["Content-Length"] = str(len(body))

    conn = http.client.HTTPConnection(target[0], target[1], timeout=900)
    try:
        conn.request(method, rest, body=body if method == "POST" else None, headers=fwd_headers)
        resp = conn.getresponse()
        ctype = resp.getheader("Content-Type") or "application/octet-stream"
        clen = resp.getheader("Content-Length")
        is_stream = "text/event-stream" in ctype.lower() or clen is None

        h.send_response(resp.status)
        origin = h.headers.get("Origin")
        if origin and origin_ok(h.headers):
            h.send_header("Access-Control-Allow-Origin", origin)
            h.send_header("Vary", "Origin")
        h.send_header("Content-Type", ctype)
        if is_stream:
            h.send_header("Cache-Control", "no-cache")
            h.send_header("X-Accel-Buffering", "no")
            h.send_header("Connection", "close")
            h.close_connection = True
        else:
            h.send_header("Content-Length", clen)
        h.end_headers()

        if is_stream:
            # Read raw chunks immediately so SSE tokens reach iPhone/iPad/MacBook with zero buffering delay.
            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                if not chunk:
                    break
                try:
                    h.wfile.write(chunk)
                    h.wfile.flush()
                except OSError:
                    break
        else:
            remaining = int(clen)
            while remaining > 0:
                chunk = resp.read(min(65536, remaining))
                if not chunk:
                    break
                h.wfile.write(chunk)
                remaining -= len(chunk)
            h.wfile.flush()
    except OSError as e:
        try:
            h._send(502, {"error": f"Upstream {svc} not reachable: {type(e).__name__}"})
        except OSError:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return True
