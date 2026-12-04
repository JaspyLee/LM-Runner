"""Unified OpenAI (/v1/*) + Anthropic (/v1/messages) local agent proxy for LM-Runner.

Point Claude Code, OpenCode, Cline, Aider, Cursor, or any SDK at http://127.0.0.1:8089:
  - OpenAI:    http://127.0.0.1:8089/v1   (chat/completions + models)
  - Anthropic: http://127.0.0.1:8089      (/v1/messages -> live local translation + SSE streaming)

Features:
  - Routes automatically to whichever runner is live (Gufo, halo-box, Coding-Pair Brain, Lemonade, or plugin runners)
  - Role aliases: "auto", "planner", "coder", "fast", plus Claude model-name passthrough for Claude Code
  - Optional on-demand runner switching (profiles.json -> proxy.auto_swap or X-LM-Auto-Swap: 1)
  - Prefix KV cache protection (deterministic tool ordering + sticky session slot pinning)
  - Local tool-call repair middleware (rescues <tool_call> text leaks, repairs broken JSON args, canonicalizes names)
  - Ring buffer of recent proxy traces (GET /traces) with prompt-cache hit rates and repair counts.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
import time
import urllib.request
import uuid
from collections import deque
from pathlib import Path

import remote_web
import runner_registry

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "gufo-control.txt"
HB_RUNNING = ROOT / "halobox-running.txt"
HB_BRAIN_RUNNING = ROOT / "halobox-running-8084.txt"

_TRACE_LOCK = threading.Lock()
_TRACES: deque[dict] = deque(maxlen=60)

_RAW_TOOL_RE = re.compile(
    r"(?:<tool_call>|<\|tool_call_start\|>)\s*(\{[\s\S]*?\})\s*(?:</tool_call>|<\|tool_call_end\|>)",
    re.S,
)


def list_traces(limit: int = 30) -> list[dict]:
    with _TRACE_LOCK:
        items = list(_TRACES)
    items.reverse()
    return items[: max(1, min(limit, 60))]


def get_trace(tid: str) -> dict | None:
    with _TRACE_LOCK:
        for t in _TRACES:
            if t.get("id") == tid:
                return t
    return None


def _record_trace(entry: dict) -> None:
    with _TRACE_LOCK:
        _TRACES.append(entry)


def _fetch_json(url: str, timeout: float = 1.5) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            if 200 <= r.status < 300:
                return json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def _discover_live_runners() -> list[dict]:
    """Probe enabled runners and inspect which model each live runner currently serves."""
    live = []
    for r in runner_registry.load_runners(probe=False):
        if not r.get("enabled", True):
            continue
        rid = r["id"]
        host = r.get("host", "127.0.0.1")
        port = int(r.get("port") or 0)
        api_prefix = str(r.get("api_prefix") or "/v1").rstrip("/")
        if not port:
            continue

        if rid == "gufo":
            if runner_registry._probe_url(f"http://{host}:{port}/ready", 0.9):
                mj = _fetch_json(f"http://{host}:{port}/v1/models", 1.2) or {}
                mid = (mj.get("data") or [{}])[0].get("id") or "qwen4-35b"
                live.append({"runner": "gufo", "host": host, "port": port, "api_prefix": "/v1", "model": mid, "capabilities": r.get("capabilities") or []})
        elif rid == "halobox":
            if runner_registry._probe_url(f"http://{host}:{port}/health", 0.9):
                mid = HB_RUNNING.read_text(encoding="ascii").strip().split("|")[0] if HB_RUNNING.exists() else ""
                if not mid:
                    mj = _fetch_json(f"http://{host}:{port}/v1/models", 1.2) or {}
                    mid = (mj.get("data") or [{}])[0].get("id") or "halobox"
                live.append({"runner": "halobox", "host": host, "port": port, "api_prefix": "/v1", "model": mid, "capabilities": r.get("capabilities") or []})
            bport = int(r.get("secondary_port") or 0)
            if bport and runner_registry._probe_url(f"http://{host}:{bport}/health", 0.9):
                bmid = HB_BRAIN_RUNNING.read_text(encoding="ascii").strip().split("|")[0] if HB_BRAIN_RUNNING.exists() else "planner"
                live.append({"runner": "brain", "host": host, "port": bport, "api_prefix": "/v1", "model": bmid, "capabilities": r.get("capabilities") or []})
        elif rid == "lemonade":
            hj = _fetch_json(f"http://{host}:{port}/api/v1/health", 0.9)
            if hj and hj.get("model_loaded"):
                mid = re.sub(r"^(user|extra|builtin)\.", "", str(hj["model_loaded"]))
                live.append({"runner": "lemonade", "host": host, "port": port, "api_prefix": "/api/v1", "model": mid, "capabilities": r.get("capabilities") or []})
        else:
            # Generic plugin runner (vLLM, llama.cpp, Ollama, oMLX, etc.)
            hpath = r.get("health_path", "/health")
            if runner_registry._probe_url(f"http://{host}:{port}{hpath}", 0.9):
                mj = _fetch_json(f"http://{host}:{port}{api_prefix}/models", 1.2) or {}
                mids = [x.get("id") for x in (mj.get("data") or []) if isinstance(x, dict) and x.get("id")]
                live.append({"runner": rid, "host": host, "port": port, "api_prefix": api_prefix, "model": mids[0] if mids else rid, "models": mids, "capabilities": r.get("capabilities") or []})
    return live


def aggregated_models() -> dict:
    """Return OpenAI /v1/models list across live runners plus role aliases."""
    live = _discover_live_runners()
    now = int(time.time())
    seen = set()
    data = []

    def add(mid: str, owner: str, extra: dict | None = None):
        if not mid or mid in seen:
            return
        seen.add(mid)
        item = {"id": mid, "object": "model", "created": now, "owned_by": owner}
        if extra:
            item.update(extra)
        data.append(item)

    for lr in live:
        add(lr["model"], lr["runner"], {"lm_runner": lr["runner"], "active": True})
        for m in lr.get("models") or []:
            add(m, lr["runner"], {"lm_runner": lr["runner"], "active": True})

    # Always expose smart routing aliases
    for alias in ("auto", "planner", "coder", "fast"):
        add(alias, "lm-runner-router", {"alias": True})
    return {"object": "list", "data": data}


def _resolve_target(requested_model: str, allow_swap: bool = False) -> tuple[dict | None, str]:
    """Resolve requested model/alias to a live runner target, optionally swapping on demand."""
    req = (requested_model or "auto").strip()
    low = req.lower()
    profiles = runner_registry.load_profiles()
    roles = (profiles.get("proxy") or {}).get("roles") or {}
    live = _discover_live_runners()

    # Role alias resolution
    if low in ("planner", "coder", "fast"):
        # If coding pair is active, route planner -> brain (8084) and coder -> halobox (8083) immediately!
        if low == "planner":
            br = next((x for x in live if x["runner"] == "brain"), None)
            if br:
                return br, "role:planner->brain"
        if low == "coder":
            hb = next((x for x in live if x["runner"] == "halobox" and "coder" in x["model"].lower()), None)
            if hb:
                return hb, "role:coder->halobox"
        mapped = roles.get(low)
        if mapped:
            req = mapped
            low = req.lower()

    # Explicit "auto" or Claude/GPT client default names -> route straight to active live runner
    if low in ("", "auto", "default") or low.startswith(("claude-", "gpt-", "o1", "o3", "o4")):
        if live:
            return live[0], f"active:{live[0]['runner']}"
        return None, "No local runner is currently online. Start LM-Runner or load a model."

    # Exact or prefix match against live runners
    for lr in live:
        candidates = {lr["model"].lower(), f"{lr['runner']}:{lr['model']}".lower()}
        candidates.update(m.lower() for m in (lr.get("models") or []))
        if low in candidates or (low == "gufo:qwen4" and lr["runner"] == "gufo" and "qwen4" in lr["model"].lower()):
            return lr, f"direct:{lr['runner']}"
        if low == "gufo:flashnext" and lr["runner"] == "gufo" and "flash" in lr["model"].lower():
            return lr, f"direct:{lr['runner']}"
        if low.startswith("hb:") and lr["runner"] == "halobox" and low[3:].removesuffix(".gguf") == lr["model"].lower():
            return lr, "direct:halobox"
        if low.startswith("lm:") and lr["runner"] == "lemonade" and low[3:] == lr["model"].lower():
            return lr, "direct:lemonade"
        if low in lr["model"].lower() or lr["model"].lower() in low:
            return lr, f"fuzzy:{lr['runner']}"

    # On-demand runner swap (when enabled in profiles.json or X-LM-Auto-Swap: 1)
    if allow_swap:
        if low in ("gufo:qwen4", "qwen4", "qwen4-35b"):
            CONTROL.write_text("start|qwen4", encoding="ascii")
            t0 = time.time()
            while time.time() - t0 < 95:
                time.sleep(2.0)
                live2 = _discover_live_runners()
                hit = next((x for x in live2 if x["runner"] == "gufo" and "qwen4" in x["model"].lower()), None)
                if hit:
                    return hit, "auto-swapped:gufo:qwen4"
        elif low.startswith("hb:"):
            fname = req[3:]
            CONTROL.write_text(f"halobox|{fname}|mtp", encoding="ascii")
            t0 = time.time()
            while time.time() - t0 < 95:
                time.sleep(2.0)
                live2 = _discover_live_runners()
                hit = next((x for x in live2 if x["runner"] == "halobox"), None)
                if hit:
                    return hit, f"auto-swapped:halobox:{fname}"

    # Fallback: if a runner IS live, use it instead of failing external clients with arbitrary model names
    if live:
        return live[0], f"fallback:{live[0]['runner']}"
    return None, f"Requested model '{req}' is not loaded and no local runner is answering."


# ---------- Local Tool-Call Repair Middleware ----------

def _repair_json_str(raw: str) -> tuple[str, bool]:
    """Repair common malformed JSON from local models (trailing commas, stray fences, unclosed brace)."""
    s = (raw or "").strip()
    if not s:
        return "{}", False
    try:
        json.loads(s)
        return s, False
    except Exception:
        pass
    repaired = s
    repaired = re.sub(r"^```(?:json)?\s*|\s*```$", "", repaired, flags=re.I)
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    # Try balancing missing closing braces
    opens = repaired.count("{") - repaired.count("}")
    if 0 < opens <= 3:
        repaired = repaired + ("}" * opens)
    try:
        obj = json.loads(repaired)
        return json.dumps(obj, ensure_ascii=False), True
    except Exception:
        return raw, False


def _canon_tool_name(name: str, declared: list[str]) -> tuple[str, bool]:
    if not name or not declared or name in declared:
        return name, False
    cleaned = re.sub(r"^(?:functions?[.:]|tools?[.:])", "", name.strip(), flags=re.I)
    if cleaned in declared:
        return cleaned, True
    low_map = {d.lower(): d for d in declared}
    if cleaned.lower() in low_map:
        return low_map[cleaned.lower()], True
    # Normalize hyphens/underscores
    norm_map = {re.sub(r"[-_]", "", d.lower()): d for d in declared}
    key = re.sub(r"[-_]", "", cleaned.lower())
    if key in norm_map:
        return norm_map[key], True
    return name, False


def repair_openai_response(resp_obj: dict, declared_tools: list[str]) -> int:
    """Repair leaked <tool_call> blocks, malformed JSON arguments, and hallucinated tool names in-place."""
    repairs = 0
    for ch in resp_obj.get("choices") or []:
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        tcs = msg.get("tool_calls") or []
        # 1. Rescue <tool_call>{...}</tool_call> leaked into content when model missed structured framing
        content = msg.get("content") or ""
        if not tcs and isinstance(content, str) and ("<tool_call>" in content or "<|tool_call_start|>" in content):
            rescued = []
            for m in _RAW_TOOL_RE.finditer(content):
                fixed, _ = _repair_json_str(m.group(1))
                try:
                    obj = json.loads(fixed)
                except Exception:
                    continue
                tname = obj.get("name") or (obj.get("function") or {}).get("name")
                targs = obj.get("arguments") if "arguments" in obj else (obj.get("function") or {}).get("arguments", {})
                if tname:
                    tname, _ = _canon_tool_name(str(tname), declared_tools)
                    arg_str = targs if isinstance(targs, str) else json.dumps(targs, ensure_ascii=False)
                    arg_str, _ = _repair_json_str(arg_str)
                    rescued.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": tname, "arguments": arg_str},
                    })
                    repairs += 1
            if rescued:
                msg["tool_calls"] = rescued
                msg["content"] = _RAW_TOOL_RE.sub("", content).strip() or None
                ch["finish_reason"] = "tool_calls"
                tcs = rescued

        # 2. Repair existing structured tool_calls
        for tc in tcs:
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            new_name, changed_name = _canon_tool_name(str(fn.get("name") or ""), declared_tools)
            if changed_name:
                fn["name"] = new_name
                repairs += 1
            if isinstance(fn.get("arguments"), str):
                new_args, changed_args = _repair_json_str(fn["arguments"])
                if changed_args:
                    fn["arguments"] = new_args
                    repairs += 1
    return repairs


def _prepare_openai_body(req_body: dict, target: dict, headers) -> tuple[dict, list[str], dict]:
    """Normalize tools order for prefix cache stability, apply slot pinning, and enforce safe defaults."""
    profiles = runner_registry.load_profiles()
    pcfg = profiles.get("proxy") or {}
    body = dict(req_body)
    body["model"] = target["model"]

    # Deterministic tool ordering protects left-to-right KV prefix caching!
    declared = []
    if isinstance(body.get("tools"), list) and body["tools"]:
        body["tools"] = sorted(
            body["tools"],
            key=lambda t: str(((t or {}).get("function") or {}).get("name") or (t or {}).get("name") or ""),
        )
        declared = [
            str(((t or {}).get("function") or {}).get("name") or (t or {}).get("name") or "")
            for t in body["tools"]
        ]

    # Request usage telemetry on streaming calls so traces capture KV cache hit rates
    if body.get("stream"):
        so = dict(body.get("stream_options") or {})
        so["include_usage"] = True
        body["stream_options"] = so

    # Sticky KV slot pinning for llama.cpp / halo-box runners (non-Gufo)
    pinned_slot = None
    if pcfg.get("pin_slots", True) and target["runner"] in ("halobox", "brain", "llamacpp"):
        sess = headers.get("X-Session-Id") or ""
        if not sess:
            msgs = body.get("messages") or []
            seed = ""
            for m in msgs[:2]:
                seed += str(m.get("role", "")) + ":" + str(m.get("content", ""))[:160] + "|"
            sess = seed
        if sess:
            pinned_slot = int(hashlib.sha256(sess.encode("utf-8", errors="ignore")).hexdigest()[:4], 16) % 2
            body.setdefault("cache_prompt", True)

    meta = {"declared_tools": declared, "pinned_slot": pinned_slot, "repair_enabled": bool(pcfg.get("repair_tool_calls", True))}
    return body, declared, meta


# ---------- Anthropic /v1/messages <-> OpenAI Translation ----------

def _anthropic_to_openai(req: dict) -> dict:
    """Translate an Anthropic Messages API request to an OpenAI chat/completions payload."""
    messages = []
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "\n\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text").strip()
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})

    for m in req.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue
        if role == "assistant":
            text_parts = []
            tool_calls = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": blk.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    })
            amsg: dict = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        else:
            # User turn may contain text, images, and tool_result blocks
            text_parts = []
            img_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    rc = blk.get("content", "")
                    if isinstance(rc, list):
                        rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                    messages.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", ""),
                        "content": str(rc),
                    })
                elif btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "image" and isinstance(blk.get("source"), dict):
                    src = blk["source"]
                    if src.get("type") == "base64":
                        img_parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"},
                        })
            if img_parts:
                parts = list(img_parts)
                if text_parts:
                    parts.append({"type": "text", "text": "\n".join(text_parts)})
                messages.append({"role": "user", "content": parts})
            elif text_parts:
                messages.append({"role": "user", "content": "\n".join(text_parts)})

    out: dict = {
        "model": req.get("model") or "auto",
        "messages": messages,
        "max_tokens": int(req.get("max_tokens") or 8192),
        "stream": bool(req.get("stream")),
    }
    if req.get("temperature") is not None:
        out["temperature"] = req["temperature"]
    if req.get("top_p") is not None:
        out["top_p"] = req["top_p"]
    if req.get("stop_sequences"):
        out["stop"] = req["stop_sequences"]
    if isinstance(req.get("thinking"), dict):
        enable = req["thinking"].get("type") == "enabled"
        out["chat_template_kwargs"] = {"enable_thinking": enable}
    if isinstance(req.get("tools"), list) and req["tools"]:
        out["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
            for t in req["tools"]
            if isinstance(t, dict) and t.get("name")
        ]
    return out


def _openai_to_anthropic(oa: dict, requested_model: str) -> dict:
    """Convert a non-streaming OpenAI chat completion to an Anthropic Message object."""
    ch = (oa.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = []
    if msg.get("reasoning_content"):
        content.append({"type": "thinking", "thinking": msg["reasoning_content"]})
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            inp = json.loads(fn.get("arguments") or "{}")
        except Exception:
            inp = {}
        content.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
            "name": fn.get("name", ""),
            "input": inp if isinstance(inp, dict) else {"value": inp},
        })
    if not content:
        content.append({"type": "text", "text": ""})
    fr = ch.get("finish_reason")
    stop_reason = "tool_use" if (fr == "tool_calls" or msg.get("tool_calls")) else ("max_tokens" if fr == "length" else "end_turn")
    usage = oa.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or usage.get("prompt_cache_hit_tokens") or 0
    return {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model or oa.get("model") or "local",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_read_input_tokens": int(cached),
        },
    }


def _sse_event(event: str, payload: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------- HTTP Request Entry Points (called from gufo-search-bridge.py) ----------

def handle_get(h) -> bool:
    path = h.path.split("?", 1)[0]
    if path == "/v1/models":
        if not remote_web.is_authenticated(h.headers):
            h._send(401, {"error": "sign in required"})
            return True
        h._send(200, aggregated_models())
        return True
    if path == "/traces":
        if not remote_web.is_authenticated(h.headers):
            h._send(401, {"error": "sign in required"})
            return True
        h._send(200, {"traces": list_traces(40)})
        return True
    if path.startswith("/traces/"):
        if not remote_web.is_authenticated(h.headers):
            h._send(401, {"error": "sign in required"})
            return True
        t = get_trace(path[len("/traces/"):].strip("/"))
        h._send(200 if t else 404, t or {"error": "trace not found"})
        return True
    return False


def handle_post(h) -> bool:
    path = h.path.split("?", 1)[0]
    if path not in ("/v1/chat/completions", "/v1/messages"):
        return False
    if not remote_web.is_authenticated(h.headers):
        h._send(401, {"error": "sign in required"})
        return True
    try:
        n = int(h.headers.get("Content-Length") or 0)
        if n <= 0 or n > 134_217_728:
            h._send(413 if n > 0 else 400, {"error": "invalid request body size"})
            return True
        raw_req = json.loads(h.rfile.read(n))
    except Exception:
        h._send(400, {"error": "invalid JSON body"})
        return True

    dialect = "anthropic" if path == "/v1/messages" else "openai"
    requested_model = str(raw_req.get("model") or "auto")
    profiles = runner_registry.load_profiles()
    allow_swap = bool((profiles.get("proxy") or {}).get("auto_swap")) or h.headers.get("X-LM-Auto-Swap") == "1"

    target, route_reason = _resolve_target(requested_model, allow_swap=allow_swap)
    if not target:
        h._send(503, {"error": {"message": route_reason, "type": "service_unavailable"}})
        return True

    oa_req = _anthropic_to_openai(raw_req) if dialect == "anthropic" else raw_req
    fwd_body, declared_tools, meta = _prepare_openai_body(oa_req, target, h.headers)
    is_stream = bool(fwd_body.get("stream"))
    t0 = time.time()
    tid = uuid.uuid4().hex[:10]

    payload_bytes = json.dumps(fwd_body, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(target["host"], target["port"], timeout=900)
    try:
        conn.request(
            "POST",
            target["api_prefix"] + "/chat/completions",
            body=payload_bytes,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream" if is_stream else "application/json", "Content-Length": str(len(payload_bytes))},
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_raw = resp.read()
            h.send_response(resp.status)
            h.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
            h.send_header("Content-Length", str(len(err_raw)))
            h.end_headers()
            h.wfile.write(err_raw)
            _record_trace({
                "id": tid, "at": int(t0), "dialect": dialect, "requested_model": requested_model,
                "runner": target["runner"], "served_model": target["model"], "route": route_reason,
                "status": resp.status, "elapsed_s": round(time.time() - t0, 2), "error": err_raw.decode("utf-8", errors="replace")[:240],
            })
            return True

        if not is_stream:
            raw_out = resp.read()
            oa_out = json.loads(raw_out.decode("utf-8", errors="replace"))
            repairs = repair_openai_response(oa_out, declared_tools) if meta["repair_enabled"] else 0
            out_obj = _openai_to_anthropic(oa_out, requested_model) if dialect == "anthropic" else oa_out
            out_bytes = json.dumps(out_obj, ensure_ascii=False).encode("utf-8")
            h.send_response(200)
            h.send_header("Content-Type", "application/json; charset=utf-8")
            h.send_header("Content-Length", str(len(out_bytes)))
            h.send_header("X-LM-Runner", target["runner"])
            h.send_header("X-LM-Model", target["model"])
            h.send_header("X-LM-Trace-Id", tid)
            h.end_headers()
            h.wfile.write(out_bytes)

            usage = oa_out.get("usage") or {}
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or usage.get("prompt_cache_hit_tokens") or 0)
            elapsed = max(0.01, time.time() - t0)
            _record_trace({
                "id": tid, "at": int(t0), "dialect": dialect, "stream": False,
                "requested_model": requested_model, "runner": target["runner"], "served_model": target["model"],
                "route": route_reason, "status": 200, "elapsed_s": round(elapsed, 2),
                "prompt_tokens": ptok, "cached_tokens": cached,
                "cache_hit_pct": round(100.0 * cached / ptok, 1) if ptok else 0.0,
                "completion_tokens": ctok, "tok_s": round(ctok / elapsed, 1) if ctok else 0.0,
                "repairs": repairs, "tools_count": len(declared_tools),
                "finish_reason": ((oa_out.get("choices") or [{}])[0]).get("finish_reason") or "",
            })
            return True

        # Streaming response!
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream; charset=utf-8")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("X-Accel-Buffering", "no")
        h.send_header("X-LM-Runner", target["runner"])
        h.send_header("X-LM-Model", target["model"])
        h.send_header("X-LM-Trace-Id", tid)
        h.send_header("Connection", "close")
        h.close_connection = True
        h.end_headers()

        ptok = ctok = cached = repairs = 0
        finish_reason = ""
        buf = b""

        if dialect == "openai":
            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                if not chunk:
                    break
                try:
                    h.wfile.write(chunk)
                    h.wfile.flush()
                except OSError:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    s = line.decode("utf-8", errors="replace").strip()
                    if s.startswith("data:") and s[5:].strip() != "[DONE]":
                        try:
                            j = json.loads(s[5:].strip())
                            u = j.get("usage")
                            if isinstance(u, dict):
                                ptok = int(u.get("prompt_tokens") or ptok)
                                ctok = int(u.get("completion_tokens") or ctok)
                                cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or u.get("prompt_cache_hit_tokens") or cached)
                            ch0 = (j.get("choices") or [{}])[0]
                            if ch0.get("finish_reason"):
                                finish_reason = ch0["finish_reason"]
                        except Exception:
                            pass
        else:
            # Translate OpenAI SSE stream -> Anthropic SSE stream live for Claude Code!
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"
            h.wfile.write(_sse_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant",
                    "model": requested_model or target["model"], "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            }))
            h.wfile.flush()
            block_idx = -1
            cur_kind = None  # "thinking" | "text" | "tool"
            tool_map: dict[int, int] = {}

            def close_block():
                nonlocal cur_kind
                if cur_kind is not None:
                    h.wfile.write(_sse_event("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
                    cur_kind = None

            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    s = line.decode("utf-8", errors="replace").strip()
                    if not s.startswith("data:"):
                        continue
                    data = s[5:].strip()
                    if data == "[DONE]":
                        continue
                    try:
                        j = json.loads(data)
                    except Exception:
                        continue
                    u = j.get("usage")
                    if isinstance(u, dict):
                        ptok = int(u.get("prompt_tokens") or ptok)
                        ctok = int(u.get("completion_tokens") or ctok)
                        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or u.get("prompt_cache_hit_tokens") or cached)
                    ch0 = (j.get("choices") or [{}])[0]
                    if ch0.get("finish_reason"):
                        finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}

                    if delta.get("reasoning_content"):
                        if cur_kind != "thinking":
                            close_block()
                            block_idx += 1
                            cur_kind = "thinking"
                            h.wfile.write(_sse_event("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}}))
                        h.wfile.write(_sse_event("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": delta["reasoning_content"]}}))

                    if delta.get("content"):
                        if cur_kind != "text":
                            close_block()
                            block_idx += 1
                            cur_kind = "text"
                            h.wfile.write(_sse_event("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}))
                        h.wfile.write(_sse_event("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": delta["content"]}}))

                    for tc in delta.get("tool_calls") or []:
                        tc_i = int(tc.get("index") or 0)
                        fn = tc.get("function") or {}
                        if tc_i not in tool_map:
                            close_block()
                            block_idx += 1
                            cur_kind = "tool"
                            tool_map[tc_i] = block_idx
                            tname = str(fn.get("name") or "")
                            if meta["repair_enabled"] and tname:
                                tname, changed = _canon_tool_name(tname, declared_tools)
                                if changed:
                                    repairs += 1
                            h.wfile.write(_sse_event("content_block_start", {
                                "type": "content_block_start", "index": block_idx,
                                "content_block": {"type": "tool_use", "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}", "name": tname, "input": {}},
                            }))
                        if fn.get("arguments"):
                            h.wfile.write(_sse_event("content_block_delta", {
                                "type": "content_block_delta", "index": tool_map[tc_i],
                                "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]},
                            }))
                    try:
                        h.wfile.flush()
                    except OSError:
                        break
            try:
                close_block()
                stop_reason = "tool_use" if (finish_reason == "tool_calls" or tool_map) else ("max_tokens" if finish_reason == "length" else "end_turn")
                h.wfile.write(_sse_event("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": ctok, "input_tokens": ptok, "cache_read_input_tokens": cached},
                }))
                h.wfile.write(_sse_event("message_stop", {"type": "message_stop"}))
                h.wfile.flush()
            except OSError:
                pass

        elapsed = max(0.01, time.time() - t0)
        _record_trace({
            "id": tid, "at": int(t0), "dialect": dialect, "stream": True,
            "requested_model": requested_model, "runner": target["runner"], "served_model": target["model"],
            "route": route_reason, "status": 200, "elapsed_s": round(elapsed, 2),
            "prompt_tokens": ptok, "cached_tokens": cached,
            "cache_hit_pct": round(100.0 * cached / ptok, 1) if ptok else 0.0,
            "completion_tokens": ctok, "tok_s": round(ctok / elapsed, 1) if ctok else 0.0,
            "repairs": repairs, "tools_count": len(declared_tools), "finish_reason": finish_reason,
        })
    except OSError as e:
        try:
            h._send(502, {"error": {"message": f"Upstream runner {target['runner']} unreachable: {type(e).__name__}", "type": "bad_gateway"}})
        except OSError:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return True
