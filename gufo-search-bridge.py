"""Local bridge that lets the LM Chat page (lm-chat.html) use the Brave search tools.

A web page cannot call Brave itself (the API key would have to sit in the page), so the page asks
this small server on 127.0.0.1:8089, which runs the same two tools as brave-search-mcp.py:
    POST /tool   {"name": "brave_web_search" | "fetch_page", "arguments": {...}}  ->  {"result": "..."}
    GET  /health ->  {"ok": true, "key": true|false}
    POST /extract {"name": "report.docx", "data": "<base64>"}  ->  {"text": "..."}   (docx, pptx, xlsx, pdf)
    Agent mode adds list_files, read_file, write_file and download_file to /tool, all confined to
    D:\\LocalAI\\agent-workspace (GET /agent tells the page where; POST /agent/open opens it in Explorer).
The API key stays in brave-api-key.txt and is never sent to the page.
Only this PC can reach it, and only the chat page (a local file, or a localhost page) is accepted.
Started and stopped by the LM-Runner tray (qwen-tray.ps1).
"""
import asyncio
import base64
import concurrent.futures
import ctypes
import importlib.util
import io
import json
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PORT = 8089
CONTROL = Path(r"D:\LocalAI\gufo-control.txt")   # read by the LM-Runner tray (qwen-tray.ps1)
VRAM_FILE = Path(r"D:\LocalAI\vram-mode.txt")    # dynamic VRAM allocation: 96 (AI) or 64 (gaming)
HB_MODELS = Path(r"D:\LocalAI\halobox\models")
MASCOT = Path(r"D:\LocalAI\mascot")
HB_RUNNING = Path(r"D:\LocalAI\halobox-running.txt")   # written by start-halobox.ps1: "<alias>|<mode>"
GUFO_EST_VRAM_GB = 92.0   # Flash-Next UD-Q4_K_XL + MTP + vision + KV (needs 96 GB VGM allocation)
GUFO_MODELS_DIR = Path(r"D:\LocalAI\gufo-models")
GUFO_RUNNING = Path(r"D:\LocalAI\running-model.txt")
TRAY_SCRIPT = Path(r"D:\LocalAI\qwen-tray.ps1")


def _probe_http_ok(port: int, path: str, timeout: float = 0.35) -> bool:
    """Fast loopback health probe; avoids Windows 2s+ SYN retry stalls on closed ports."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            pass
    except OSError:
        return False
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def _is_tray_running() -> bool:
    """Instant check (<0.1ms) for qwen-tray.ps1's Local\\GufoTrayIcon mutex."""
    try:
        h = ctypes.windll.kernel32.OpenMutexW(0x00100000, False, "Local\\GufoTrayIcon")
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def _ensure_tray_running() -> bool:
    """If qwen-tray.ps1 exited while the bridge stayed alive, respawn it so control requests run."""
    if _is_tray_running():
        return True
    if not TRAY_SCRIPT.is_file():
        return False
    try:
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", str(TRAY_SCRIPT)],
            cwd=str(TRAY_SCRIPT.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
        return True
    except Exception:
        return False


def gufo_model_info() -> dict:
    """Available Gufo models, their OpenAI served IDs, display labels, and estimated VRAM (GB)."""
    info = {}
    if (GUFO_MODELS_DIR / "qwen36-35b-heretic" / "Qwen3.6-35B-A3B-heretic.Q4_K_XL.gguf").is_file():
        info["qwen36heretic"] = {
            "label": "Qwen3.6 35B Heretic",
            "served": "qwen36-35b-heretic",
            "size_gb": 23.4,
            "est_vram_gb": 28.0,
            "npu": (Path(r"D:\LocalAI\gufo\npu-tools\runtime_k")).is_dir(),
        }
    if (GUFO_MODELS_DIR / "qwen4-35b" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").is_file():
        info["qwen4"] = {
            "label": "Qwen4 35B",
            "served": "qwen4-35b",
            "size_gb": 35.6,
            "est_vram_gb": 44.0,
            "npu": (Path(r"D:\LocalAI\gufo\npu-tools\runtime_mk")).is_dir(),
        }
    if (GUFO_MODELS_DIR / "qwen4-35b-q6" / "unsloth" / "UD-Q6_K_XL" / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf").is_file():
        info["qwen4q6"] = {
            "label": "Qwen4 35B Uncensored Q6",
            "served": "qwen4-35b-q6",
            "size_gb": 48.6,
            "est_vram_gb": 44.0,
            "npu": False,
        }
    if (GUFO_MODELS_DIR / "nemochonk-95b-heretic" / "UD-Q4_K_XL" / "NemoChonk-Nano-95B-A7B-Heretic-Uncensored-UD-Q4_K_XL-00001-of-00002.gguf").is_file():
        info["nemochonk"] = {
            "label": "NemoChonk 95B Heretic",
            "served": "nemochonk-95b-heretic",
            "size_gb": 56.1,
            "est_vram_gb": 64.0,
            "npu": False,
        }
    if (GUFO_MODELS_DIR / "qwen4-35b-heretic" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf").is_file():
        info["qwen4heretic"] = {
            "label": "Qwen4 35B Heretic",
            "served": "qwen4-35b-heretic",
            "size_gb": 35.6,
            "est_vram_gb": 44.0,
            "npu": (Path(r"D:\LocalAI\gufo\npu\qwen3pre")).is_dir(),
        }
    if (GUFO_MODELS_DIR / "flash-next-q4").is_dir():
        info["flashnext"] = {
            "label": "Flash-Next",
            "served": "flash-next",
            "size_gb": 83.0,
            "est_vram_gb": GUFO_EST_VRAM_GB,
            "npu": False,
        }
    if (GUFO_MODELS_DIR / "flash-next-uncensored-ud" / "Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL-00003-of-00003.gguf").is_file():
        info["orca"] = {
            "label": "Flash-Next Uncensored",
            "served": "flash-next",
            "size_gb": 83.0,
            "est_vram_gb": GUFO_EST_VRAM_GB,
            "npu": (Path(r"D:\LocalAI\gufo\npu-tools\runtime_mk")).is_dir(),
        }
    return info


def vram_mode() -> int:
    """Active dynamic VRAM profile: 96 (AI) or 64 (gaming), shared with qwen-tray.ps1.
    Defaults to matching the detected GPU VRAM allocation if vram-mode.txt has not been set yet."""
    try:
        if VRAM_FILE.exists():
            v = VRAM_FILE.read_text(encoding="ascii").strip()
            if v in ("64", "96"):
                return int(v)
    except Exception:
        pass
    det = detect_gpu_vram_gb()
    return 64 if (det is not None and det <= 72) else 96


def detect_gpu_vram_gb() -> int | None:
    """Best-effort read of the primary GPU's dedicated VRAM allocation from Windows registry (qwMemorySize)."""
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        best = 0
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            for i in range(32):
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(k, sub) as sk:
                        val, _ = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")
                        if isinstance(val, bytes):
                            val = int.from_bytes(val, "little")
                        if isinstance(val, int) and val > best:
                            best = val
                except OSError:
                    continue
        return round(best / 2**30) if best > 0 else None
    except Exception:
        return None


def vram_status() -> dict:
    mode = vram_mode()
    return {"mode": mode, "usable_gb": 60 if mode == 64 else 96, "detected_gb": detect_gpu_vram_gb()}


def fits_vram(est_gb: float) -> bool:
    mode = vram_mode()
    return True if mode >= 96 else (est_gb <= 60.0)


def halobox_models() -> list:
    """GGUF model files halo-box can run (vision projectors and split parts after the first left out)."""
    if not HB_MODELS.exists():
        return []
    return sorted(p.name for p in HB_MODELS.glob("*.gguf")
                  if "mmproj" not in p.name.lower() and not re.search(r"-0000[2-9]-of-", p.name))


def halobox_model_info() -> dict:
    """Disk size (summing split shards) and estimated VRAM (weights + KV + runtime overhead) for each halo-box model."""
    info = {}
    for name in halobox_models():
        p = HB_MODELS / name
        prof = runner_registry.profile_gguf(p, mtp_dir=HB_MODELS.parent / "mtp")
        info[name] = {
            "size_gb": prof["size_gb"],
            "est_vram_gb": prof["est_vram_gb"],
            "ssm": prof["ssm"],
            "moe": prof["moe"],
            "mtp": prof["mtp"],
            "best_mode": prof["best_mode"],
            "quant": prof["quant"],
            "quant_tier": prof["quant_tier"],
            "tool_calling": prof["tool_calling"],
            "quant_note": prof["quant_note"],
            "recommended_ctx": prof["recommended_ctx"],
        }
    return info
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
spec = importlib.util.spec_from_file_location("brave_tools", Path(__file__).with_name("brave-search-mcp.py"))
brave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brave)
TOOLS = {"brave_web_search": brave.brave_web_search, "fetch_page": brave.fetch_page}
ALLOWED_ARGS = {"brave_web_search": {"query", "count"}, "fetch_page": {"url", "max_chars"}}

# Headless Chromium web browser tools (browser_tools.py): real browser search + JS-rendered page browsing
spec_bt = importlib.util.spec_from_file_location("browser_tools", Path(__file__).with_name("browser_tools.py"))
browser_tools = importlib.util.module_from_spec(spec_bt)
sys.modules["browser_tools"] = browser_tools
spec_bt.loader.exec_module(browser_tools)
TOOLS.update(browser_tools.TOOLS)
ALLOWED_ARGS.update(browser_tools.ALLOWED)

# Run-once CivitAI & sidecar metadata Director guide tool (civitai.com <-> civitai.red aware)
spec_mg = importlib.util.spec_from_file_location("model_guide_tools", Path(__file__).with_name("model_guide_tools.py"))
model_guide_tools = importlib.util.module_from_spec(spec_mg)
sys.modules["model_guide_tools"] = model_guide_tools
spec_mg.loader.exec_module(model_guide_tools)
TOOLS.update(model_guide_tools.TOOLS)
ALLOWED_ARGS.update(model_guide_tools.ALLOWED)

# CivitAI ComfyUI workflow search, download, node audit & Wiring Family importer
spec_cw = importlib.util.spec_from_file_location("civitai_workflows", Path(__file__).with_name("civitai_workflows.py"))
civitai_workflows = importlib.util.module_from_spec(spec_cw)
sys.modules["civitai_workflows"] = civitai_workflows
spec_cw.loader.exec_module(civitai_workflows)
TOOLS.update(civitai_workflows.TOOLS)
ALLOWED_ARGS.update(civitai_workflows.ALLOWED)

# ---- Agent mode: file tools that work only inside one folder ----
# The model can list, read and write files and download from the web, all inside WORKSPACE (never outside it: paths
# are resolved and checked). Nothing is ever run or opened. Downloads go to WORKSPACE\downloads, http(s) only, not
# to this PC or the local network, at most 500 MB, never overwriting; LM Chat asks you before each one.
import lm_paths
WORKSPACE = Path(r"D:\LocalAI\agent-workspace")
IMAGES_DIR = lm_paths.IMAGES_DIR
MAX_WRITE, MAX_READ, MAX_DOWNLOAD = 2_000_000, 120_000, 500 * 2**20


def _ws_path(rel: str) -> Path:
    rel = str(rel or "").replace("\\", "/").strip()
    ws = str(WORKSPACE).replace("\\", "/").rstrip("/")
    img_root = str(IMAGES_DIR).replace("\\", "/").rstrip("/")
    if rel.lower().startswith(img_root.lower()):
        sub = rel[len(img_root):].lstrip("/")
        rel = ("flux/" + sub) if sub else "flux"
    elif rel.lower().startswith(ws.lower()):      # the workspace's own full path (models often give it): make it relative
        rel = rel[len(ws):] or "."
    rel = re.sub(r"^/?(agent-)?workspace(/|$)", "", rel, flags=re.I).lstrip("/")      # "/workspace/x" -> "x"
    if rel in ("", "."):
        return WORKSPACE.resolve()
    if rel.lower() == "flux" or rel.lower().startswith("flux/"):
        sub = rel[5:].lstrip("/") if len(rel) > 4 else ""
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        ir = IMAGES_DIR.resolve()
        target = (ir / sub).resolve() if sub else ir
        if target != ir and ir not in target.parents:
            raise ValueError("That path is outside the Images folder.")
        return target
    if re.match(r"^[a-zA-Z]:", rel):
        raise ValueError("Give a path inside the workspace, like src/app.py.")
    target = (WORKSPACE / rel).resolve()
    if target != WORKSPACE.resolve() and WORKSPACE.resolve() not in target.parents:
        raise ValueError("That path is outside the workspace.")
    return target


def _ws_rel(path: Path) -> str:
    """Return a stable workspace-relative POSIX path (mapping Documents\\LM-Runner\\Images back to 'flux/...')."""
    rp = Path(path).resolve()
    ir = IMAGES_DIR.resolve()
    if rp == ir:
        return "flux"
    if ir in rp.parents:
        return "flux/" + rp.relative_to(ir).as_posix()
    return rp.relative_to(WORKSPACE.resolve()).as_posix()


def _size(n: int) -> str:
    return f"{n} bytes" if n < 1024 else f"{n / 1024:.1f} KB" if n < 2**20 else f"{n / 2**20:.1f} MB"


async def list_files(path: str = ".") -> str:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    base = WORKSPACE.resolve() if path in (None, "", ".", "/") else _ws_path(path)
    if not base.exists():
        return f"No such folder: {path}"
    rows = []
    for p in sorted(base.rglob("*")):
        if len(rows) >= 300:
            rows.append("... (more files not shown)"); break
        rel = p.relative_to(WORKSPACE.resolve()).as_posix()
        rows.append(rel + "/" if p.is_dir() else f"{rel}  ({_size(p.stat().st_size)})")
    return "Workspace is empty." if not rows else "\n".join(rows)


async def read_file(path: str) -> str:
    p = _ws_path(path)
    if not p.is_file():
        return f"No such file: {path}"
    raw = p.read_bytes()
    text = raw[:MAX_READ].decode("utf-8", errors="replace")
    nl = b"\n"
    lines = raw.count(nl) + (1 if raw and not raw.endswith(nl) else 0)
    head = f"{p.relative_to(WORKSPACE.resolve()).as_posix()}: {lines} lines, {_size(len(raw))}\n---\n"
    return head + text + ("\n... (truncated)" if len(raw) > MAX_READ else "")


async def write_file(path: str, content: str, append: bool = False) -> str:
    p = _ws_path(path)
    refusal = agent_code.write_guard(p, str(content), bool(append))
    if refusal:
        return refusal
    data = str(content).encode("utf-8")
    if len(data) > MAX_WRITE:
        return f"Refused: content is {_size(len(data))}; the limit is {_size(MAX_WRITE)} per write."
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        workspace_git.snapshot_before_edit(p)
    with open(p, "ab" if append else "wb") as f:
        f.write(data)
    return f"{'Appended to' if append else 'Wrote'} {p.relative_to(WORKSPACE.resolve()).as_posix()} ({_size(len(data))})."


def _public_url(url: str) -> bool:
    import ipaddress, socket
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(u.hostname, None)}
    except Exception:
        return False
    return all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs)


async def download_file(url: str, filename: str = "") -> str:
    import httpx
    if not _public_url(url):
        return "Refused: only public http(s) addresses can be downloaded."
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", (filename or urlparse(url).path.rsplit("/", 1)[-1] or "download")).strip(" .") or "download"
    folder = WORKSPACE / "downloads"; folder.mkdir(parents=True, exist_ok=True)
    target, i = folder / name, 1
    while target.exists():      # never overwrite
        stem, dot, ext = name.rpartition(".")
        target = folder / (f"{stem} ({i}).{ext}" if dot else f"{name} ({i})"); i += 1
    total = 0
    try:
        # Follow redirects manually so every hop is validated as a public host BEFORE connecting (prevents SSRF).
        async with httpx.AsyncClient(timeout=60, follow_redirects=False, headers={"User-Agent": "LM-Chat-agent/1.0"}) as client:
            cur_url = url
            for hop in range(6):
                async with client.stream("GET", cur_url) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        if hop == 5:
                            raise ValueError("too many redirects")
                        cur_url = str(r.url.join(r.headers["location"]))
                        if not _public_url(cur_url):
                            raise ValueError("redirected to a local or non-public address")
                        continue
                    r.raise_for_status()
                    with open(target, "wb") as f:
                        async for chunk in r.aiter_bytes(1 << 20):
                            total += len(chunk)
                            if total > MAX_DOWNLOAD:
                                raise ValueError("larger than 500 MB")
                            f.write(chunk)
                    break
    except Exception as e:
        target.unlink(missing_ok=True)
        return f"Download failed: {e}."
    return f"Downloaded {target.relative_to(WORKSPACE.resolve()).as_posix()} ({_size(total)}). It was saved only; nothing was opened or run."


TOOLS.update({"list_files": list_files, "read_file": read_file, "write_file": write_file, "download_file": download_file})
ALLOWED_ARGS.update({"list_files": {"path"}, "read_file": {"path"}, "write_file": {"path", "content", "append"}, "download_file": {"url", "filename"}})

# Code tools (agent_code.py): guarded edits, code checks, and test_page, which opens a workspace page in a hidden
# Edge with its own empty profile. That is the one place Agent mode runs anything: pages the agent wrote, sandboxed
# in that browser, never programs on the PC.
spec2 = importlib.util.spec_from_file_location("agent_code", Path(__file__).with_name("agent_code.py"))
agent_code = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(agent_code)
agent_code.resolve, agent_code.WORKSPACE = _ws_path, WORKSPACE
browser_tools.WORKSPACE = WORKSPACE
TOOLS.update(agent_code.TOOLS)
ALLOWED_ARGS.update(agent_code.ALLOWED)

# 3D-asset tools (creative_tools.py): ComfyUI multi-view + mesh, guarded Blender scripts, image viewing for vision models.
sys.path.insert(0, str(Path(__file__).parent))      # -I leaves this folder off the import path
import remote_web
import runner_registry
import agent_proxy
import workspace_git
import safety_policy
import project_context
import lm_coder
remote_web.ensure_auth()
runner_registry.sync_proxy_targets(remote_web.PROXY_TARGETS)
workspace_git.resolve, workspace_git.WORKSPACE = _ws_path, WORKSPACE
agent_code.before_edit = workspace_git.snapshot_before_edit

# Autonomous Coder job manager (POST /coder/start, GET /coder/status, POST /coder/stop)
_CODER_LOCK = threading.Lock()
_CODER_JOBS: dict[str, dict] = {}


def _start_coder_job(project_dir: Path, task: str, backlog_lines: list[str], verify_cmd: str, model: str,
                     policy: str = "safe", mode: str = "solo", angel_url: str = "", angel_model: str = "",
                     devil_url: str = "", devil_model: str = "", devil_temp: float = 0.65, worktree: bool = False) -> dict:
    import threading as _th, uuid as _uuid, time as _time
    jid = _uuid.uuid4().hex[:10]
    job = {
        "id": jid,
        "dir": str(project_dir),
        "task": task or f"Backlog ({len(backlog_lines)} items)",
        "verify": verify_cmd,
        "model": model or "auto",
        "policy": policy,
        "mode": mode,
        "worktree": bool(worktree),
        "worktree_branch": "",
        "status": "running",
        "events": [],
        "stats": {},
        "ok": None,
        "error": "",
        "stop": False,
        "started_at": _time.time(),
        "finished_at": 0.0,
    }
    with _CODER_LOCK:
        _CODER_JOBS[jid] = job

    def _emit(ev: dict):
        with _CODER_LOCK:
            job["events"].append(ev)
            if len(job["events"]) > 200:
                job["events"] = job["events"][-200:]

    def _run():
        try:
            target_dir = project_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            if worktree:
                target_dir, br = lm_coder.create_git_worktree(project_dir, (task or "backlog")[:24])
                job["worktree_branch"] = br
                job["dir"] = str(target_dir)
                _emit({"type": "phase", "phase": "worktree", "text": f"Created isolated git worktree branch '{br}' at {target_dir}"})
            coder = lm_coder.LMCoder(
                target_dir,
                base_url=f"http://127.0.0.1:{PORT}/v1",
                model=model or "auto",
                verify_cmd=verify_cmd,
                policy=policy,
                mode=mode,
                angel_url=angel_url,
                angel_model=angel_model,
                devil_url=devil_url,
                devil_model=devil_model,
                devil_temp=devil_temp,
                emit=_emit,
                stop_check=lambda: bool(job["stop"]),
            )
            if backlog_lines:
                bl = target_dir / ".lm-coder" / "backlog.md"
                bl.parent.mkdir(parents=True, exist_ok=True)
                md_lines = ["# Autonomous Backlog"] + [
                    l if re.match(r"^\s*-\s*\[[ x!]\]", l) else f"- [ ] {l.strip()}"
                    for l in backlog_lines if l.strip()
                ]
                bl.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
                res = coder.run_backlog(bl)
            else:
                res = coder.run_task(task)
            job["ok"] = bool(res.get("ok"))
            job["stats"] = res.get("stats") or {}
            job["status"] = "done" if job["ok"] else "failed"
        except KeyboardInterrupt:
            job["status"] = "stopped"
            job["ok"] = False
        except Exception as e:
            job["status"] = "error"
            job["ok"] = False
            job["error"] = f"{type(e).__name__}: {str(e)[:240]}"
        finally:
            job["finished_at"] = _time.time()

    _th.Thread(target=_run, daemon=True, name=f"lm-coder-{jid}").start()
    return {k: v for k, v in job.items() if k != "stop"}


async def _tool_remember_fact(key: str, value: str, category: str = "note") -> str:
    entry = project_context.remember(WORKSPACE, key, value, category)
    return f"Remembered [{entry['category']}] {entry['key']}: {entry['value']}"


async def _tool_spawn_subagent(goal: str, focus_path: str = ".", role: str = "research") -> str:
    coder = lm_coder.LMCoder(WORKSPACE, base_url=f"http://127.0.0.1:{PORT}/v1", mode="solo")
    return coder.run_subagent(goal, focus_path or ".", role or "research")


def _resolve_proj_dir(raw_dir: str, headers) -> Path:
    d = str(raw_dir or ".").strip()
    if remote_web.is_remote_req(headers):
        return _ws_path(d)
    p = Path(d)
    return p.resolve() if p.is_absolute() else _ws_path(d)


def _doctor_report(proj: Path) -> dict:
    """Comprehensive system diagnostics across all runners, NPU, VRAM, Angel/Devil pairing, and workspace."""
    ad = lm_coder.discover_angel_devil_endpoints(f"http://127.0.0.1:{PORT}/v1")
    npu_xclbins = list((Path(r"D:\LocalAI\gufo\npu-tools\runtime_mk")).glob("*.xclbin")) if Path(r"D:\LocalAI\gufo\npu-tools\runtime_mk").is_dir() else []
    npu_dev = ""
    try:
        import subprocess as _sp
        r = _sp.run(
            ["powershell.exe", "-NoProfile", "-Command", "(Get-PnpDevice -PresentOnly | Where-Object { $_.FriendlyName -match '\\b(NPU|IPU)\\b|Compute Accelerator' } | Select-Object -First 1).FriendlyName"],
            capture_output=True, text=True, timeout=6, creationflags=0x08000000,
        )
        npu_dev = (r.stdout or "").strip()
    except Exception:
        pass
    ctx = project_context.load_project_context(proj)
    cps = project_context.CheckpointStore(proj).list()
    hooks = project_context.load_hooks(proj)
    return {
        "ok": True,
        "bridge_port": PORT,
        "vram": vram_status(),
        "gpu_dedicated_gb": gpu_dedicated_gb(),
        "npu": {
            "device": npu_dev or "Not detected",
            "xclbins": len(npu_xclbins),
            "gufo_npu_ready": bool(npu_dev and npu_xclbins),
        },
        "live_runners": ad["live"],
        "angel_devil": {
            "dual_models": ad["dual_models"],
            "angel": ad["angel"],
            "devil": ad["devil"],
        },
        "workspace": {
            "path": str(proj),
            "instructions": ctx["labels"],
            "memory_count": ctx["memory_count"],
            "hooks": {k: len(v) for k, v in hooks.items()},
            "checkpoints": len(cps),
            "detected_test_cmd": project_context.detect_test_command(proj),
        },
    }


async def _tool_visual_orchestrate(
    request: str,
    session_id: str = "",
    canvas_path: str = "",
    locked_refs: str = "",
    width: int = 1024,
    height: int = 1024,
    template: str = "",
    hard_lock: bool = True,
    geometry_lock: str = "none",
) -> str:
    import asyncio, creative_tools, flux_orchestrator
    creative_tools._ensure_comfy()
    refs_list = [r.strip() for r in str(locked_refs or "").split(",") if r.strip()] if locked_refs else None
    res = await asyncio.to_thread(
        flux_orchestrator.orchestrate_turn,
        user_request=str(request),
        session_id=str(session_id or ""),
        canvas_rel=str(canvas_path or ""),
        locked_ref_rels=refs_list,
        width=int(width or 1024),
        height=int(height or 1024),
        force_template=str(template or ""),
        hard_lock=bool(hard_lock),
        geometry_lock=str(geometry_lock or "none"),
    )
    t = res["turn"]
    meta = {
        "session_id": res["session_id"],
        "turn": t["turn"],
        "parent_turn": t.get("parent_turn"),
        "rel": t["image_rel"],
        "maskRel": t.get("mask_rel"),
        "overlayRel": t.get("overlay_rel"),
        "template": t["template"],
        "prompt": t["global_prompt"],
        "width": t["width"],
        "height": t["height"],
        "steps": t["steps"],
        "seed": t["seed"],
        "secs": t["secs"],
        "denoise": t["denoise"],
        "hardLock": t["hard_lock"],
        "drift": t.get("untouched_drift"),
        "verified": t.get("verified"),
        "attempts": len(t.get("attempts") or []),
    }
    drift_str = f", untouched_drift={t['untouched_drift']:.3f}" if t.get("untouched_drift") is not None else ""
    return (
        f"Studio session `{res['session_id']}` Turn {t['turn']} ({t['template']}, "
        f"{t['width']}x{t['height']}, denoise={t['denoise']}, HARD_LOCK={t['hard_lock']}{drift_str}, "
        f"verified={t['verified']}, {len(t.get('attempts') or [])} attempt(s), {t['secs']}s).\n"
        f"Image: {t['image_rel']}\nPost-render caption: {t.get('post_caption') or ''}\n"
        f"[STUDIO_TURN:{json.dumps(meta)}]"
    )


async def _tool_visual_inspect(image_path: str, target_phrase: str = "") -> str:
    import asyncio, creative_tools, flux_orchestrator
    creative_tools._ensure_comfy()
    src = _ws_path(str(image_path))
    if not src.is_file():
        return f"Image not found: {image_path}"
    out_m = _ws_path(f"studio/_inspect_mask_{int(time.time()*1000)}.png") if target_phrase else None
    res = await asyncio.to_thread(flux_orchestrator.inspect_and_ground, src, str(target_phrase or ""), out_m)
    return json.dumps(res, indent=2)


async def _tool_visual_revert(session_id: str, turn: int) -> str:
    import flux_orchestrator
    sess = flux_orchestrator.revert_session(str(session_id), int(turn))
    return f"Reverted studio session `{sess['session_id']}` active canvas to Turn {sess['active_turn']}. Next edit will branch from Turn {sess['active_turn']}."


TOOLS.update({
    "repo_map": workspace_git.repo_map,
    "git_status": workspace_git.git_status,
    "git_diff": workspace_git.git_diff,
    "revert_file": workspace_git.revert_file,
    "run_command": workspace_git.run_command,
    "remember_fact": _tool_remember_fact,
    "spawn_subagent": _tool_spawn_subagent,
    "visual_orchestrate": _tool_visual_orchestrate,
    "visual_inspect": _tool_visual_inspect,
    "visual_revert": _tool_visual_revert,
})
ALLOWED_ARGS.update({
    "repo_map": {"path", "max_files"},
    "git_status": {"path"},
    "git_diff": {"path"},
    "revert_file": {"path"},
    "run_command": {"command", "cwd"},
    "remember_fact": {"key", "value", "category"},
    "spawn_subagent": {"goal", "focus_path", "role"},
    "visual_orchestrate": {"request", "session_id", "canvas_path", "locked_refs", "width", "height", "template", "hard_lock", "geometry_lock"},
    "visual_inspect": {"image_path", "target_phrase"},
    "visual_revert": {"session_id", "turn"},
})
try:
    import creative_tools
    creative_tools.resolve = _ws_path
    TOOLS.update(creative_tools.TOOLS)
    ALLOWED_ARGS.update(creative_tools.ALLOWED)
except Exception as e:      # the bridge still serves search and code tools without them
    sys.stderr.write(f"creative tools unavailable: {type(e).__name__}: {e}\n")


import collections

_LIVE_LOG_LOCK = threading.Lock()
_LIVE_LOG_BUF = collections.deque(maxlen=250)
_LIVE_LOG_SEQ = 0
_CODE_TOOL_NAMES = {
    "run_command", "edit_file", "write_file", "read_file", "read_lines", "list_files",
    "list_functions", "replace_function", "add_function", "check_code", "test_page",
    "git_status", "git_diff", "revert_file", "repo_map", "remember_fact", "spawn_subagent",
}


def _live_emit(kind: str, title: str, detail: str = "", level: str = "info", ms: float | None = None, meta: dict | None = None):
    global _LIVE_LOG_SEQ
    try:
        with _LIVE_LOG_LOCK:
            _LIVE_LOG_SEQ += 1
            rec = {
                "seq": _LIVE_LOG_SEQ,
                "ts": time.time(),
                "kind": str(kind or "info"),
                "level": str(level or "info"),
                "title": str(title or "")[:180],
                "detail": str(detail or "")[:1600],
                "ms": round(float(ms), 1) if ms is not None else None,
            }
            if isinstance(meta, dict) and meta:
                rec["meta"] = meta
            _LIVE_LOG_BUF.append(rec)
    except Exception:
        pass


def _tail_log_file(path: Path, max_lines: int = 32, max_bytes: int = 16384) -> list[str]:
    try:
        if not path.is_file():
            return []
        sz = path.stat().st_size
        with path.open("rb") as f:
            if sz > max_bytes:
                f.seek(sz - max_bytes)
            chunk = f.read(max_bytes).decode("utf-8", errors="replace")
        lines = [ln.rstrip("\r") for ln in chunk.splitlines() if ln.strip()]
        return lines[-max_lines:]
    except Exception:
        return []


def _categorize_chats_payload(req):
    import re, urllib.request
    items = req.get("chats") if isinstance(req, dict) else None
    if not isinstance(items, list) or not items:
        return {"ok": True, "categories": {}, "used_llm": False, "model": ""}
    items = items[:24]
    existing_raw = req.get("existing_categories") if isinstance(req, dict) else None
    existing_cats = []
    if isinstance(existing_raw, list):
        for ec in existing_raw:
            s = re.sub(r"\s+", " ", str(ec or "").strip())
            if s and s.lower() not in ("all", "uncategorized", "none") and s not in existing_cats:
                existing_cats.append(s[:28])
    existing_lower = {c.lower(): c for c in existing_cats}

    def _clean_cat(raw):
        s = str(raw or "").strip()
        s = re.sub(r"[\"'`\[\]{}()]+", "", s)
        s = re.sub(r"[^\w\s&/+.-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip(" .-/")
        words = s.split()[:3]
        s = " ".join(words)[:28].strip()
        if not s or s.lower() in ("all", "none", "other", "misc", "uncategorized", "unknown", "n/a", "na"):
            return "General"
        if s.lower() in existing_lower:
            return existing_lower[s.lower()]
        fixed = []
        for w in s.split():
            if w in ("&", "/", "+", "-") or (len(w) <= 3 and w.isupper()):
                fixed.append(w)
            else:
                fixed.append(w[:1].upper() + w[1:])
        return " ".join(fixed) or "General"

    def _heuristic_cat(it):
        txt = f"{it.get('title') or ''} {it.get('snippet') or ''}".lower()
        has_img = bool(it.get("has_images"))
        has_code = bool(it.get("has_code"))
        if has_img or any(k in txt for k in ("comfyui", "lora", "illustrious", "krea", "flux", "adetailer", "/imagine", "render", "masterpiece", "best quality")):
            if any(k in txt for k in ("character", "anime", "portrait", "cosplay", "hero", "waifu", "snake", "marvel", "girl", "boy", "outfit")):
                return _clean_cat("Character Art")
            return _clean_cat("Image Studio")
        if has_code or any(k in txt for k in ("python", "javascript", "html", "css", "rust", "cargo", "git ", "bug", "function ", "script", "api ", "endpoint", "refactor", "debug")):
            return _clean_cat("Coding & Dev")
        if any(k in txt for k in ("5070", "8060", "z13", "vram", "gpu", "rocm", "vulkan", "tailscale", "windows", "driver", "lm-runner", "gguf", "quant")):
            return _clean_cat("System & Hardware")
        if any(k in txt for k in ("story", "chapter", "novel", "poem", "roleplay", "dialogue", "fiction", "screenplay", "fanfic")):
            return _clean_cat("Writing & Story")
        if any(k in txt for k in ("metal gear", "rpg", "boss", "quest", "build", "marvel", "game", "movie", "music", "album")):
            return _clean_cat("Gaming & Media")
        if any(k in txt for k in ("explain", "research", "compare", "analyze", "science", "history", "math", "physics")):
            return _clean_cat("Research & Ideas")
        return _clean_cat("General")

    compact_rows = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cid = str(it.get("id") or "").strip()
        if not cid:
            continue
        compact_rows.append({
            "id": cid,
            "title": str(it.get("title") or "")[:90],
            "snippet": str(it.get("snippet") or "")[:280],
            "has_images": bool(it.get("has_images")),
            "has_code": bool(it.get("has_code")),
        })
    if not compact_rows:
        return {"ok": True, "categories": {}, "used_llm": False, "model": ""}

    result_map = {}
    used_llm = False
    model_id = ""
    sys_msg = (
        "You categorize chat conversations into concise 1-3 word Title-Case concept categories "
        "(for example: \"Character Art\", \"Image Studio\", \"Coding & Dev\", \"System & Hardware\", "
        "\"Writing & Story\", \"Gaming & Media\", \"Research & Ideas\", \"General\", or another crisp 1-3 word concept when clearly warranted). "
        + (f"Prefer reusing a fitting category from existing_categories={json.dumps(existing_cats)} when it matches cleanly. " if existing_cats else "")
        + "Return ONLY compact valid JSON mapping each chat id to its category string, with no markdown or explanation."
    )
    usr_msg = json.dumps({"chats": compact_rows}, ensure_ascii=False)
    for base_url in ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=2.0) as mr:
                model_id = (json.load(mr).get("data") or [{}])[0].get("id") or "local"
            body = json.dumps({
                "model": model_id,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                "temperature": 0.2,
                "max_tokens": 450,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            r = urllib.request.Request(base_url + "/chat/completions", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=14.0) as cr:
                msg = json.load(cr)["choices"][0]["message"]
                txt = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            i0 = txt.find("{")
            if i0 >= 0:
                parsed, _ = json.JSONDecoder().raw_decode(txt, i0)
                if isinstance(parsed, dict):
                    for row in compact_rows:
                        cid = row["id"]
                        if cid in parsed and str(parsed[cid] or "").strip():
                            result_map[cid] = _clean_cat(parsed[cid])
                    if result_map:
                        used_llm = True
                        break
        except Exception:
            continue

    for row in compact_rows:
        cid = row["id"]
        if cid not in result_map:
            result_map[cid] = _heuristic_cat(row)

    _live_emit(
        "chat",
        f"Categorized {len(result_map)} chat(s)",
        f"via={model_id if used_llm else 'heuristic'} · cats={sorted(set(result_map.values()))}",
    )
    return {"ok": True, "categories": result_map, "used_llm": used_llm, "model": model_id}


class Handler(BaseHTTPRequestHandler):
    server_version = "gufo-search-bridge"

    def log_message(self, fmt, *args):      # one short line per request, never the query text or the key
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _send(self, code: int, obj=None):
        body = b"" if obj is None else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        origin = self.headers.get("Origin")
        if origin and remote_web.origin_ok(self.headers):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, X-Session-Id, X-LM-Auto-Swap")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _guard(self) -> bool:
        if remote_web.origin_ok(self.headers):
            return True
        self._send(403, {"error": "origin not allowed"})
        return False

    def do_OPTIONS(self):
        if self._guard():
            self._send(204)

    def _static(self):
        """LM Chat's mascot (D:\\LocalAI\\mascot): the Live2D engine and model files. A page opened from disk
        cannot load them itself, so the bridge serves them, read-only, from that one folder."""
        from urllib.parse import unquote
        rel = unquote(self.path.split("?", 1)[0][len("/mascot/"):])
        target = (MASCOT / rel).resolve()
        if MASCOT.resolve() not in target.parents or not target.is_file():
            return self._send(404, {"error": "not found"})
        body = target.read_bytes()
        types = {".js": "text/javascript", ".json": "application/json", ".png": "image/png", ".moc3": "application/octet-stream",
                 ".psd": "application/octet-stream", ".html": "text/html; charset=utf-8", ".txt": "text/plain"}
        self.send_response(200)
        origin = self.headers.get("Origin")
        if origin and remote_web.origin_ok(self.headers):
            self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
        ext = target.suffix.lower()
        self.send_header("Content-Type", types.get(ext, "application/octet-stream"))
        if ext == ".psd":
            self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
        is_gen = rel.replace("\\", "/").startswith("generated/")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate" if (is_gen or ext in (".html", ".json")) else "max-age=86400")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if not self._guard():
            return
        if remote_web.handle_web_get(self):
            return
        if remote_web.handle_proxy(self, "GET"):
            return
        if agent_proxy.handle_get(self):
            return
        if self.path == "/health" and not remote_web.is_remote_req(self.headers):
            return self._send(200, {"ok": True, "key": bool(brave._api_key()), "pdf": importlib.util.find_spec("pypdf") is not None})
        if not remote_web.is_authenticated(self.headers):
            return self._send(401, {"error": "sign in required"})
        from urllib.parse import parse_qs
        parsed_req = urlparse(self.path)
        if parsed_req.path == "/runners":
            return self._send(200, {
                "runners": runner_registry.load_runners(probe=True),
                "templates": runner_registry.load_runner_templates(),
                "hardware": runner_registry.hardware_profile(vram_mode(), detect_gpu_vram_gb()),
            })
        if parsed_req.path == "/profiles":
            return self._send(200, runner_registry.load_profiles())
        if parsed_req.path == "/hub/search":
            qs = parse_qs(parsed_req.query)
            q = (qs.get("q") or [""])[0]
            try:
                return self._send(200, {"results": runner_registry.hf_search(q)})
            except Exception as e:
                return self._send(502, {"error": f"Hugging Face search failed: {type(e).__name__}: {e}"})
        if parsed_req.path == "/hub/repo":
            qs = parse_qs(parsed_req.query)
            rid = (qs.get("id") or [""])[0]
            try:
                return self._send(200, runner_registry.hf_repo_variants(rid, vram_mode=vram_mode()))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(502, {"error": f"Could not inspect repo: {type(e).__name__}: {e}"})
        if parsed_req.path == "/hub/jobs":
            return self._send(200, {"jobs": runner_registry.list_jobs()})
        if parsed_req.path == "/hub/tokens":
            return self._send(200, runner_registry.token_status())
        if parsed_req.path == "/hub/comfy-assets":
            return self._send(200, {"assets": runner_registry.list_comfy_assets()})
        if parsed_req.path == "/hub/civitai/search":
            qs = parse_qs(parsed_req.query)
            q = (qs.get("q") or [""])[0]
            mtype = (qs.get("type") or ["ALL"])[0]
            base = (qs.get("base") or [""])[0]
            try:
                return self._send(200, {"results": runner_registry.civitai_search(q, model_type=mtype, base_model=base)})
            except Exception as e:
                return self._send(502, {"error": f"Civitai search failed: {type(e).__name__}: {e}"})
        if parsed_req.path == "/hub/civitai/model":
            qs = parse_qs(parsed_req.query)
            mid = (qs.get("id") or [""])[0]
            try:
                return self._send(200, runner_registry.civitai_model_versions(mid))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(502, {"error": f"Could not inspect Civitai model: {type(e).__name__}: {e}"})
        if parsed_req.path == "/hub/hf-image/search":
            qs = parse_qs(parsed_req.query)
            q = (qs.get("q") or [""])[0]
            try:
                return self._send(200, {"results": runner_registry.hf_image_search(q)})
            except Exception as e:
                return self._send(502, {"error": f"Hugging Face image search failed: {type(e).__name__}: {e}"})
        if parsed_req.path == "/hub/hf-image/repo":
            qs = parse_qs(parsed_req.query)
            rid = (qs.get("id") or [""])[0]
            try:
                return self._send(200, runner_registry.hf_image_files(rid))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(502, {"error": f"Could not inspect HF image repo: {type(e).__name__}: {e}"})
        if parsed_req.path == "/coder/status":
            with _CODER_LOCK:
                jobs = [
                    {k: v for k, v in j.items() if k != "stop"}
                    for j in sorted(_CODER_JOBS.values(), key=lambda x: x["started_at"], reverse=True)[:10]
                ]
            ws_dirs = []
            if WORKSPACE.is_dir():
                ws_dirs = sorted(p.name for p in WORKSPACE.iterdir() if p.is_dir() and not p.name.startswith("."))[:30]
            recent = list(dict.fromkeys([j["dir"] for j in jobs] + ([str(WORKSPACE)] if WORKSPACE.is_dir() else [])))
            ad_pair = lm_coder.discover_angel_devil_endpoints(f"http://127.0.0.1:{PORT}/v1")
            return self._send(200, {"jobs": jobs, "workspace": str(WORKSPACE), "workspace_dirs": ws_dirs, "recent_dirs": recent, "angel_devil": ad_pair})
        if parsed_req.path == "/coder/classify":
            qs = parse_qs(parsed_req.query)
            cmd = (qs.get("cmd") or [""])[0]
            return self._send(200, safety_policy.classify_command(cmd))
        if parsed_req.path == "/coder/peek":
            qs = parse_qs(parsed_req.query)
            raw_dir = (qs.get("dir") or ["."])[0].strip()
            try:
                if remote_web.is_remote_req(self.headers):
                    proj = _ws_path(raw_dir)
                else:
                    p = Path(raw_dir)
                    proj = p.resolve() if p.is_absolute() else _ws_path(raw_dir)
            except Exception as e:
                return self._send(400, {"error": str(e)})
            exists = proj.is_dir()
            pending = []
            bl = proj / ".lm-coder" / "backlog.md"
            if bl.is_file():
                for ln in bl.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = re.match(r"^\s*-\s*\[\s\]\s+(.+)$", ln)
                    if m:
                        pending.append(m.group(1).strip())
            suggested = ""
            if exists:
                if (proj / "package.json").is_file():
                    suggested = "npm test"
                elif (proj / "Cargo.toml").is_file():
                    suggested = "cargo test"
                elif (proj / "go.mod").is_file():
                    suggested = "go test ./..."
                elif any(proj.glob("tests/test_*.py")) or any(proj.glob("test_*.py")):
                    suggested = "python -m unittest discover -v"
            return self._send(200, {"path": str(proj), "exists": exists, "pending_backlog": pending, "suggested_verify": suggested})
        if parsed_req.path == "/workspace/files":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                q = (qs.get("q") or [""])[0]
                return self._send(200, {"dir": str(proj), "items": project_context.list_workspace_files(proj, q, limit=35)})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/workspace/file":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                raw_p = (qs.get("path") or [""])[0].strip().lstrip("@")
                if not raw_p or raw_p in (".", "./", "\\"):
                    return self._send(400, {"error": "Provide a file path"})
                target = (proj / raw_p).resolve()
                if target != proj and proj not in target.parents:
                    return self._send(403, {"error": "Path escapes workspace"})
                if not target.is_file():
                    return self._send(404, {"error": f"File not found: {raw_p}"})
                if target.stat().st_size > 2_500_000:
                    return self._send(413, {"error": "File too large (>2.5 MB)"})
                content = target.read_text(encoding="utf-8", errors="replace")
                rel = target.relative_to(proj).as_posix()
                return self._send(200, {"ok": True, "dir": str(proj), "path": str(target), "rel": rel, "content": content, "size": target.stat().st_size, "lines": len(content.splitlines())})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/workspace/images":
            qs = parse_qs(parsed_req.query)
            try:
                import os
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                q_str = (qs.get("q") or [""])[0].strip().lower()
                folder_flt = (qs.get("folder") or [""])[0].strip().strip("/")
                sort_mode = (qs.get("sort") or ["newest"])[0].strip().lower()
                limit = max(1, min(400, int((qs.get("limit") or ["200"])[0] or 200)))
                img_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".avif"}
                ws_root = WORKSPACE.resolve()
                all_imgs = []
                folders_set = set()
                if proj.is_dir():
                    for dp, dns, fns in os.walk(proj):
                        dns[:] = sorted(d for d in dns if d not in project_context.SKIP_DIRS and not d.startswith("."))
                        for fn in fns:
                            ext = Path(fn).suffix.lower()
                            if ext not in img_exts:
                                continue
                            p = Path(dp) / fn
                            try:
                                st = p.stat()
                            except OSError:
                                continue
                            rel = p.relative_to(proj).as_posix()
                            folder = rel.rsplit("/", 1)[0] if "/" in rel else "."
                            folders_set.add(folder)
                            if folder_flt and folder != folder_flt:
                                continue
                            if q_str and q_str not in rel.lower():
                                continue
                            all_imgs.append((st.st_mtime, rel, p, st.st_size, folder))
                if proj == ws_root and IMAGES_DIR.is_dir():
                    ir = IMAGES_DIR.resolve()
                    for dp, dns, fns in os.walk(ir):
                        dns[:] = sorted(d for d in dns if not d.startswith("."))
                        for fn in fns:
                            ext = Path(fn).suffix.lower()
                            if ext not in img_exts:
                                continue
                            p = Path(dp) / fn
                            try:
                                st = p.stat()
                            except OSError:
                                continue
                            sub_rel = p.relative_to(ir).as_posix()
                            rel = "flux/" + sub_rel
                            folder = rel.rsplit("/", 1)[0]
                            folders_set.add(folder)
                            if folder_flt and folder != folder_flt:
                                continue
                            if q_str and q_str not in rel.lower():
                                continue
                            all_imgs.append((st.st_mtime, rel, p, st.st_size, folder))
                if sort_mode == "name":
                    all_imgs.sort(key=lambda x: x[1].lower())
                else:
                    all_imgs.sort(key=lambda x: (-x[0], x[1].lower()))
                total = len(all_imgs)
                page = all_imgs[:limit]
                try:
                    from PIL import Image as _PILImage
                except Exception:
                    _PILImage = None
                try:
                    import wiring_families as _wf_mod
                    img_fam_map = _wf_mod.get_image_family_map()
                    fam_list_resp = _wf_mod.list_families().get("items") or []
                except Exception:
                    img_fam_map = {}
                    fam_list_resp = []
                items = []
                for mtime, rel, p, sz, folder in page:
                    w = h = None
                    if _PILImage is not None and p.suffix.lower() not in (".svg", ".avif"):
                        try:
                            with _PILImage.open(p) as im:
                                w, h = im.size
                        except Exception:
                            pass
                    ws_rel = None
                    try:
                        ws_rel = _ws_rel(p)
                    except Exception:
                        pass
                    wf_hit = img_fam_map.get(str(ws_rel or rel).replace("\\", "/").lstrip("/").lower()) or img_fam_map.get(str(rel).replace("\\", "/").lstrip("/").lower()) or {}
                    items.append({
                        "rel": rel,
                        "name": p.name,
                        "folder": folder,
                        "size": sz,
                        "mtime": int(mtime),
                        "width": w,
                        "height": h,
                        "ws_rel": ws_rel,
                        "wiring_family_id": wf_hit.get("id") or "",
                        "wiring_family": wf_hit.get("family") or "",
                        "wiring_subfamily": wf_hit.get("subfamily") or "",
                        "wiring_tags": wf_hit.get("tags") or [],
                    })
                return self._send(200, {
                    "ok": True,
                    "dir": str(proj),
                    "total": total,
                    "folders": sorted(folders_set, key=lambda f: ("" if f == "." else f.lower())),
                    "wiring_families": [
                        {"id": x["id"], "family": x.get("family") or "", "subfamily": x.get("subfamily") or "", "tags": x.get("tags") or [], "image_count": x.get("image_count") or 0}
                        for x in fam_list_resp
                    ],
                    "items": items,
                })
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if parsed_req.path == "/workspace/image":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                raw_p = (qs.get("path") or [""])[0].strip().lstrip("@")
                if not raw_p or raw_p in (".", "./", "\\"):
                    return self._send(400, {"error": "Provide an image path"})
                if proj == WORKSPACE.resolve() and (raw_p.lower() == "flux" or raw_p.lower().startswith("flux/")):
                    target = _ws_path(raw_p)
                else:
                    target = (proj / raw_p).resolve()
                    if target != proj and proj not in target.parents:
                        return self._send(403, {"error": "Path escapes workspace"})
                types = {
                    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
                    ".svg": "image/svg+xml", ".avif": "image/avif",
                }
                ext = target.suffix.lower()
                if not target.is_file() or ext not in types or target.stat().st_size > 40_000_000:
                    return self._send(404, {"error": "No such image"})
                thumb_px = int((qs.get("thumb") or ["0"])[0] or 0)
                ctype = types[ext]
                data = None
                if thumb_px > 0 and ext not in (".svg", ".gif", ".avif"):
                    thumb_px = max(64, min(1024, thumb_px))
                    try:
                        import io
                        from PIL import Image as _PILImage
                        with _PILImage.open(target) as im:
                            im.thumbnail((thumb_px, thumb_px), _PILImage.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            if im.mode in ("RGBA", "LA", "PA"):
                                im.save(buf, format="WEBP", quality=82, method=4)
                                ctype = "image/webp"
                            else:
                                im.convert("RGB").save(buf, format="WEBP", quality=82, method=4)
                                ctype = "image/webp"
                            data = buf.getvalue()
                    except Exception:
                        data = None
                if data is None:
                    data = target.read_bytes()
                self.send_response(200)
                origin = self.headers.get("Origin")
                if origin and remote_web.origin_ok(self.headers):
                    self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "private, max-age=120" if thumb_px > 0 else "private, max-age=30")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)
                return
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/workspace/context":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                ctx = project_context.load_project_context(proj)
                cps = project_context.CheckpointStore(proj).list()
                hooks = project_context.load_hooks(proj)
                return self._send(200, {
                    "dir": str(proj),
                    **ctx,
                    "hooks": {k: len(v) for k, v in hooks.items()},
                    "checkpoints": cps[:10],
                    "detected_test_cmd": project_context.detect_test_command(proj),
                })
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/workspace/memory":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                return self._send(200, {"dir": str(proj), "items": project_context.list_memories(proj)})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/workspace/checkpoints":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                store = project_context.CheckpointStore(proj)
                cid = (qs.get("diff") or [""])[0].strip()
                if cid:
                    return self._send(200, {"id": cid, "diff": store.diff(cid)})
                return self._send(200, {"dir": str(proj), "checkpoints": store.list()})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if parsed_req.path == "/doctor":
            qs = parse_qs(parsed_req.query)
            try:
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                return self._send(200, _doctor_report(proj))
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/mascot/custom-outfits":
            try:
                import comfy_tools
                return self._send(200, {"outfits": comfy_tools.live2d_custom_outfits()})
            except Exception as e:
                return self._send(500, {"outfits": [], "error": str(e)})
        if self.path == "/mascot/custom-chars":
            try:
                import live2d_autorig
                return self._send(200, {"chars": live2d_autorig.list_custom_chars()})
            except Exception as e:
                return self._send(500, {"chars": [], "error": str(e)})
        if self.path == "/mascot/animations":
            try:
                cfile = MASCOT / "custom-animations.json"
                saved = json.loads(cfile.read_text(encoding="utf-8")) if cfile.is_file() else []
                return self._send(200, {
                    "presets": ["hero_landing", "power_up", "victory", "salute", "dramatic_reveal",
                                "float_magic", "spin_flourish", "bow", "battle_ready", "shy_fidget"],
                    "custom": saved if isinstance(saved, list) else [],
                })
            except Exception as e:
                return self._send(500, {"presets": [], "custom": [], "error": str(e)})
        if self.path.startswith("/mascot/"):
            return self._static()
        if self.path.startswith("/ws-download?path="):
            from urllib.parse import unquote
            try:
                p = _ws_path(unquote(self.path.split("=", 1)[1]))
            except ValueError:
                return self._send(403, {"error": "outside the workspace"})
            types = {".psd": "application/octet-stream", ".png": "image/png", ".json": "application/json", ".zip": "application/zip"}
            if not p.is_file() or p.suffix.lower() not in types or p.stat().st_size > 260_000_000:
                return self._send(404, {"error": "no such file"})
            data = p.read_bytes()
            self.send_response(200)
            origin = self.headers.get("Origin")
            if origin and remote_web.origin_ok(self.headers):
                self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
            self.send_header("Content-Type", types[p.suffix.lower()])
            if p.suffix.lower() in (".psd", ".zip"):
                self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
            return
        if self.path.startswith("/ws-image?path="):
            # an image from the agent workspace (only there, only pictures), so LM Chat can show it to a vision model
            from urllib.parse import unquote
            try:
                p = _ws_path(unquote(self.path.split("=", 1)[1]))
            except ValueError:
                return self._send(403, {"error": "outside the workspace"})
            types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
            if not p.is_file() or p.suffix.lower() not in types or p.stat().st_size > 20_000_000:
                return self._send(404, {"error": "no such image"})
            data = p.read_bytes()
            self.send_response(200)
            origin = self.headers.get("Origin")
            if origin and remote_web.origin_ok(self.headers):
                self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
            self.send_header("Content-Type", types[p.suffix.lower()]); self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
            return
        if self.path == "/vram":
            return self._send(200, vram_status())
        if self.path == "/flux/status":
            try:
                import comfy_tools
                st = comfy_tools.flux_models()
                try:
                    import model_classifier
                    model_classifier.maybe_trigger_auto_scan(target="local")
                except Exception:
                    pass
                return self._send(200, st)
            except Exception as e:
                return self._send(500, {"ready": False, "error": str(e)})
        if parsed_req.path == "/flux/remote":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                force = str((qs.get("force") or ["0"])[0]).lower() in ("1", "true", "yes")
                rem_st = comfy_tools.remote_comfy_status(force=force)
                return self._send(200, rem_st)
            except Exception as e:
                return self._send(500, {"ok": False, "online": False, "error": str(e)})
        if parsed_req.path == "/flux/classify-status":
            try:
                import model_classifier
                qs = parse_qs(parsed_req.query)
                tgt = (qs.get("target") or ["local"])[0].strip().lower() or "local"
                return self._send(200, model_classifier.get_status(target=tgt))
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/civitai-updates":
            try:
                import model_classifier
                return self._send(200, model_classifier.get_cached_update_audit())
            except Exception as e:
                return self._send(500, {"ok": False, "items": [], "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/danbooru-tags/status":
            try:
                import danbooru_tags
                return self._send(200, danbooru_tags.get_status())
            except Exception as e:
                return self._send(500, {"ok": False, "ready": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/wiring-families":
            try:
                import wiring_families
                qs = parse_qs(parsed_req.query)
                return self._send(200, wiring_families.list_families(
                    q=(qs.get("q") or [""])[0],
                    tag=(qs.get("tag") or [""])[0],
                    family=(qs.get("family") or [""])[0],
                ))
            except Exception as e:
                return self._send(500, {"ok": False, "items": [], "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/wiring-families/export":
            try:
                import wiring_families
                qs = parse_qs(parsed_req.query)
                fam_id = (qs.get("id") or [""])[0].strip()
                if not fam_id:
                    return self._send(400, {"ok": False, "error": "Provide id"})
                blob, fname = wiring_families.get_raw_workflow_bytes(fam_id)
                if blob is None or not fname:
                    return self._send(404, {"ok": False, "error": f"Wiring family '{fam_id}' not found"})
                safe_fname = re.sub(r'[^a-zA-Z0-9._\-]', '_', Path(fname).name) or "workflow.json"
                self.send_response(200)
                origin = self.headers.get("Origin")
                if origin and remote_web.origin_ok(self.headers):
                    self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{safe_fname}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers(); self.wfile.write(blob)
                return
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/civitai-workflows":
            try:
                import civitai_workflows
                qs = parse_qs(parsed_req.query)
                try:
                    lim = max(1, min(30, int((qs.get("limit") or ["12"])[0])))
                except (TypeError, ValueError):
                    lim = 12
                res = civitai_workflows.search_civitai_workflows(
                    query=(qs.get("q") or [""])[0],
                    base_model=(qs.get("base") or [""])[0],
                    tag=(qs.get("tag") or [""])[0],
                    sort=(qs.get("sort") or ["Most Downloaded"])[0],
                    limit=lim,
                )
                return self._send(200 if res.get("ok") else 502, res)
            except Exception as e:
                return self._send(500, {"ok": False, "items": [], "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/capabilities":
            try:
                import comfy_tools, comfy_pipelines
                qs = parse_qs(parsed_req.query)
                force = str((qs.get("force") or ["0"])[0]).lower() in ("1", "true", "yes")
                rcfg = comfy_tools.remote_comfy_get_config()
                rurl = comfy_tools._norm_comfy_url(rcfg.get("url") or "")
                remote_caps = comfy_pipelines.get_capabilities(rurl, force=force) if rurl else {"ok": False, "error": "Remote disabled"}
                local_caps = comfy_pipelines.get_capabilities("http://127.0.0.1:8188", force=force, timeout=1.5)
                return self._send(200, {"ok": True, "remote": remote_caps, "local": local_caps})
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/danbooru-tags":
            try:
                import danbooru_tags
                qs = parse_qs(parsed_req.query)
                q = (qs.get("q") or [""])[0]
                try:
                    limit = max(1, min(30, int((qs.get("limit") or ["14"])[0])))
                except (TypeError, ValueError):
                    limit = 14
                return self._send(200, danbooru_tags.search_tags(q, limit=limit))
            except Exception as e:
                return self._send(500, {"ok": False, "ready": False, "items": [], "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/remote-models-meta":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                force = str((qs.get("force") or ["0"])[0]).lower() in ("1", "true", "yes")
                return self._send(200, comfy_tools.remote_sm_models_index(force=force))
            except Exception as e:
                return self._send(500, {"ok": False, "categories": {}, "error": str(e)})
        if parsed_req.path == "/flux/remote-model-info":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                cat = (qs.get("cat") or [""])[0].strip().lower()
                mid = (qs.get("id") or [""])[0].strip()
                if not cat or not mid:
                    return self._send(400, {"ok": False, "error": "Provide cat and id"})
                return self._send(200, comfy_tools.remote_sm_model_info(cat, mid))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if parsed_req.path == "/flux/model-guides":
            try:
                import model_guide_tools
                return self._send(200, model_guide_tools.list_guides())
            except Exception as e:
                return self._send(500, {"ok": False, "items": [], "error": str(e)})
        if parsed_req.path == "/flux/model-guide":
            try:
                import model_guide_tools
                qs = parse_qs(parsed_req.query)
                cat = (qs.get("cat") or [""])[0].strip().lower()
                mid = (qs.get("id") or [""])[0].strip()
                refresh = str((qs.get("refresh") or ["0"])[0]).lower() in ("1", "true", "yes")
                cached_only = str((qs.get("cached_only") or ["0"])[0]).lower() in ("1", "true", "yes")
                if not cat or not mid:
                    return self._send(400, {"ok": False, "error": "Provide cat and id"})
                if cached_only:
                    g = model_guide_tools.get_cached_guide(cat, mid)
                    return self._send(200, {"ok": True, "exists": bool(g), "guide": g})
                res = model_guide_tools.ensure_model_guide(cat, mid, force=refresh)
                return self._send(200 if res.get("ok") else 500, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if parsed_req.path == "/flux/sm-proxy":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                rel_p = (qs.get("path") or [""])[0].strip()
                data, ctype = comfy_tools.proxy_remote_sm_asset(rel_p)
                self.send_response(200)
                origin = self.headers.get("Origin")
                if origin and remote_web.origin_ok(self.headers):
                    self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)
                return
            except ValueError as ve:
                return self._send(403, {"error": str(ve)})
            except Exception as e:
                return self._send(404, {"error": str(e)})
        if parsed_req.path == "/flux/progress":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                jid = (qs.get("job_id") or [""])[0].strip() or None
                return self._send(200, comfy_tools.flux_job_status(jid))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if parsed_req.path == "/flux/active":
            try:
                import comfy_tools
                return self._send(200, comfy_tools.flux_active_jobs())
            except Exception as e:
                return self._send(500, {"ok": False, "active": [], "recent": [], "error": str(e)})
        if parsed_req.path == "/live/verbose":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                try:
                    since = int((qs.get("since") or ["0"])[0] or 0)
                except (TypeError, ValueError):
                    since = 0
                want_tails = str((qs.get("tails") or ["0"])[0]).lower() in ("1", "true", "yes")
                with _LIVE_LOG_LOCK:
                    cur_seq = _LIVE_LOG_SEQ
                    if since > 0:
                        evts = [x for x in _LIVE_LOG_BUF if x["seq"] > since]
                    else:
                        evts = list(_LIVE_LOG_BUF)[-120:]
                with _CODER_LOCK:
                    cjobs = [
                        {
                            "id": j.get("id"), "status": j.get("status"), "task": str(j.get("task") or "")[:120],
                            "dir": j.get("dir"), "mode": j.get("mode"), "stats": j.get("stats") or {},
                            "events": (j.get("events") or [])[-4:], "error": j.get("error"),
                        }
                        for j in sorted(_CODER_JOBS.values(), key=lambda x: x.get("started_at", 0), reverse=True)[:5]
                    ]
                rem_st = None
                try:
                    rem_st = comfy_tools.remote_comfy_status(force=False)
                except Exception:
                    pass
                tails = None
                if want_tails:
                    tails = {
                        "comfyui": _tail_log_file(lm_paths.LOGS_DIR / "comfyui.log", 32),
                        "gufo": _tail_log_file(Path(r"D:\LocalAI\logs\server.err.log"), 32),
                    }
                return self._send(200, {
                    "ok": True,
                    "seq": cur_seq,
                    "events": evts,
                    "vram": vram_status(),
                    "comfy": {
                        "local_up": bool(getattr(comfy_tools, "_comfy_up", lambda **kw: False)(timeout=0.35)),
                        "remote": rem_st,
                        "jobs": comfy_tools.flux_active_jobs(recent_secs=120),
                    },
                    "coder": {"jobs": cjobs},
                    "tails": tails,
                })
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/history":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                lim = int((qs.get("limit") or ["20"])[0] or 20)
                rel = (qs.get("rel") or [""])[0].strip() or None
                return self._send(200, {"ok": True, "items": comfy_tools.flux_history_list(limit=lim, rel=rel)})
            except Exception as e:
                return self._send(500, {"ok": False, "items": [], "error": str(e)})
        if parsed_req.path == "/flux/image-meta":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                proj = _resolve_proj_dir((qs.get("dir") or ["."])[0], self.headers)
                raw_p = (qs.get("path") or qs.get("rel") or [""])[0].strip().lstrip("@")
                if not raw_p or raw_p in (".", "./", "\\"):
                    return self._send(400, {"ok": False, "error": "Provide an image path"})
                if proj == WORKSPACE.resolve() and (raw_p.lower() == "flux" or raw_p.lower().startswith("flux/")):
                    target = _ws_path(raw_p)
                else:
                    target = (proj / raw_p).resolve()
                    if target != proj and proj not in target.parents:
                        return self._send(403, {"ok": False, "error": "Path escapes workspace"})
                if not target.is_file():
                    return self._send(404, {"ok": False, "error": f"Image not found: {raw_p}"})
                meta = comfy_tools.read_image_metadata(target)
                rel = raw_p.replace("\\", "/")
                hist = comfy_tools.flux_history_list(limit=1, rel=rel)
                if hist:
                    meta["history"] = hist[0]
                meta["rel"] = rel
                return self._send(200 if meta.get("ok") else 500, meta)
            except ValueError:
                return self._send(403, {"ok": False, "error": "Path escapes workspace"})
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if parsed_req.path == "/flux/queue":
            try:
                import comfy_tools
                st = comfy_tools.flux_queue_status()
                st["dedicated_gb"] = gpu_dedicated_gb()
                return self._send(200, st)
            except Exception as e:
                return self._send(500, {"ok": False, "comfy_up": False, "error": str(e)})
        if parsed_req.path == "/flux/preview":
            try:
                import comfy_tools
                qs = parse_qs(parsed_req.query)
                jid = (qs.get("job_id") or [""])[0].strip() or None
                raw, mime = comfy_tools.flux_job_preview(jid)
                if not raw:
                    self.send_response(204)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime or "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if self.path == "/live2d/status":
            try:
                import comfy_tools
                return self._send(200, comfy_tools.live2d_status())
            except Exception as e:
                return self._send(500, {"ready": False, "error": str(e)})
        if parsed_req.path == "/studio/status":
            try:
                import flux_orchestrator
                return self._send(200, flux_orchestrator.status())
            except Exception as e:
                return self._send(500, {"ready": False, "error": str(e)})
        if parsed_req.path == "/studio/session":
            qs = parse_qs(parsed_req.query)
            try:
                import flux_orchestrator
                sid = (qs.get("id") or ["default"])[0].strip()
                return self._send(200, {"ok": True, "session": flux_orchestrator.load_session(sid)})
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if self.path == "/browser/status":
            try:
                return self._send(200, browser_tools.browser_status())
            except Exception as e:
                return self._send(500, {"available": False, "error": str(e)})
        if self.path == "/gpu":
            # GPU memory in use, so LM Chat can switch engines as soon as the old model has really let go.
            return self._send(200, {"dedicated_gb": gpu_dedicated_gb()})
        if self.path == "/gufo":
            served = None
            ready = _probe_http_ok(8080, "/ready", timeout=0.35)
            if ready:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=1.5) as mr:
                        mj = json.loads(mr.read())
                        if mj.get("data"):
                            served = mj["data"][0].get("id")
                except Exception:
                    pass
            ginfo = gufo_model_info()
            running = GUFO_RUNNING.read_text(encoding="ascii").strip() if GUFO_RUNNING.exists() else ""
            if running not in ginfo:
                running = next((k for k, v in ginfo.items() if v.get("served") == served), "") or next(iter(ginfo), "flashnext")
            return self._send(200, {
                "ready": ready,
                "model": running,
                "served_model": served,
                "models": list(ginfo.keys()),
                "model_info": ginfo,
                "tray_running": _is_tray_running(),
                "pending": CONTROL.read_text(encoding="ascii").strip() if CONTROL.exists() else None,
            })
        if self.path == "/halobox":
            # halo-box's model files and whether its server (port 8083) is up, for LM Chat's engine list.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_ready = ex.submit(_probe_http_ok, 8083, "/health", 0.3)
                f_brain = ex.submit(_probe_http_ok, 8084, "/health", 0.3)
                ready = f_ready.result()
                brain = f_brain.result()
            running = HB_RUNNING.read_text(encoding="ascii").strip() if HB_RUNNING.exists() else ""
            b2 = Path(r"D:\LocalAI\halobox-running-8084.txt")
            models = halobox_models()
            minfo = halobox_model_info()
            hands = next((m for m in models if "coder" in m.lower()), None)
            planner = next((m for m in models if "chadrock" in m.lower()), None)
            pair_est = round(minfo[hands]["est_vram_gb"] + minfo[planner]["est_vram_gb"], 1) if hands and planner else 55.0
            return self._send(200, {"models": models, "model_info": minfo, "gufo_est_vram_gb": GUFO_EST_VRAM_GB, "pair_est_vram_gb": pair_est,
                                    "ready": ready, "running": running, "brain_ready": brain,
                                    "brain": b2.read_text(encoding="ascii").strip() if brain and b2.exists() else ""})
        if self.path == "/agent":      # where Agent mode works, for LM Chat
            return self._send(200, {"workspace": str(WORKSPACE)})
        if self.path == "/health":
            self._send(200, {"ok": True, "key": bool(brave._api_key()), "pdf": importlib.util.find_spec("pypdf") is not None})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._guard():
            return
        if remote_web.handle_auth_post(self):
            return
        if not remote_web.is_authenticated(self.headers):
            return self._send(401, {"error": "sign in required"})
        if remote_web.handle_chats_post(self):
            return
        if remote_web.handle_proxy(self, "POST"):
            return
        if agent_proxy.handle_post(self):
            return
        if self.path == "/profiles":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                patch = json.loads(self.rfile.read(n) if 0 < n < 64000 else b"{}")
                return self._send(200, runner_registry.save_profiles(patch))
            except Exception as e:
                return self._send(400, {"error": f"bad profile update: {e}"})
        if self.path == "/hub/download":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                job = runner_registry.start_download(
                    req.get("repo") or "",
                    req.get("files") or [],
                    req.get("sidecar_files") or [],
                    target_runner=req.get("target_runner") or "halobox",
                    link_all=bool(req.get("link_all", True)),
                )
                return self._send(200, {"ok": True, "job": job})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/hub/cancel":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 2000 else b"{}")
                ok = runner_registry.cancel_job(str(req.get("id") or ""))
                return self._send(200 if ok else 404, {"ok": ok})
            except Exception:
                return self._send(400, {"error": "bad request"})
        if self.path == "/hub/tokens":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                st = runner_registry.save_token(req.get("provider") or "", req.get("value") or "")
                return self._send(200, {"ok": True, **st})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/hub/civitai/download":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                job = runner_registry.start_civitai_download(
                    model_id=req.get("model_id") or "",
                    version_id=req.get("version_id") or "",
                    filename=req.get("filename") or "",
                    download_url=req.get("download_url") or "",
                    category=req.get("category") or "auto",
                    model_name=req.get("model_name") or "",
                    base_model=req.get("base_model") or "",
                    trained_words=req.get("trained_words") or [],
                    size_mb=float(req.get("size_mb") or 0.0),
                )
                return self._send(200, {"ok": True, "job": job})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/hub/hf-image/download":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 32000 else b"{}")
                job = runner_registry.start_hf_image_download(
                    repo_id=req.get("repo") or "",
                    file_specs=req.get("files") or [],
                    default_category=req.get("category") or "auto",
                )
                return self._send(200, {"ok": True, "job": job})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/runners/test":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                res = runner_registry.test_runner_endpoint(
                    req.get("host") or "127.0.0.1",
                    int(req.get("port") or 0),
                    req.get("health_path") or "/health",
                )
                return self._send(200, res)
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if self.path == "/runners/save":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                saved = runner_registry.save_runner_profile(req, proxy_targets=remote_web.PROXY_TARGETS)
                return self._send(200, {"ok": True, "runner": saved})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/runners/delete":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                ok = runner_registry.delete_runner_profile(req.get("id") or "")
                return self._send(200 if ok else 404, {"ok": ok})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/workspace/revert":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                msg = asyncio.run(workspace_git.revert_file(str(req.get("path") or "")))
                return self._send(200, {"ok": not msg.startswith("Refused"), "result": msg})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/workspace/delete":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 200_000:
                    return self._send(400, {"ok": False, "error": "Invalid delete payload"})
                req = json.loads(self.rfile.read(n))
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                ws_root = WORKSPACE.resolve()
                raw_paths = req.get("paths")
                if not isinstance(raw_paths, list):
                    p1 = str(req.get("path") or "").strip()
                    raw_paths = [p1] if p1 else []
                deleted, errors = [], []
                for rp in raw_paths[:100]:
                    raw_p = str(rp or "").strip().lstrip("@")
                    if not raw_p or raw_p in (".", "./", "\\", "/"):
                        errors.append(f"Invalid path: {raw_p}")
                        continue
                    try:
                        if proj == ws_root and (raw_p.lower() == "flux" or raw_p.lower().startswith("flux/")):
                            target = _ws_path(raw_p)
                        else:
                            target = (proj / raw_p).resolve()
                            if target != proj and proj not in target.parents:
                                raise ValueError("Path escapes workspace")
                        if target in (proj, ws_root, IMAGES_DIR.resolve()) or target.is_dir():
                            errors.append(f"Refused directory: {raw_p}")
                            continue
                        if not target.is_file():
                            errors.append(f"Not found: {raw_p}")
                            continue
                        target.unlink()
                        deleted.append(raw_p)
                    except Exception as de:
                        errors.append(f"{raw_p}: {de}")
                remote_sync = None
                if deleted:
                    try:
                        import comfy_tools
                        remote_sync = comfy_tools.notify_remote_sm_delete(deleted)
                    except Exception:
                        pass
                return self._send(200 if deleted or not errors else 400, {"ok": bool(deleted), "deleted": deleted, "errors": errors, "remote_sync": remote_sync})
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if self.path == "/workspace/file":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 3_000_000:
                    return self._send(413, {"error": "File payload too large"})
                req = json.loads(self.rfile.read(n))
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                raw_p = str(req.get("path") or "").strip().lstrip("@")
                if not raw_p or raw_p in (".", "./", "\\"):
                    return self._send(400, {"error": "Provide a concrete file path"})
                target = (proj / raw_p).resolve()
                if target != proj and proj not in target.parents:
                    return self._send(403, {"error": "Path escapes workspace"})
                if target.is_dir():
                    return self._send(400, {"error": "Target is a directory, not a file"})
                rel = target.relative_to(proj).as_posix()
                prev = target.read_bytes() if target.is_file() else None
                content = str(req.get("content") if req.get("content") is not None else "")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                try:
                    project_context.CheckpointStore(proj).create(f"doc-edit: {rel}", {rel: prev}, [rel])
                except Exception:
                    pass
                _live_emit("code", f"Saved {rel}", f"{len(content.splitlines())} lines · {len(content.encode('utf-8'))} bytes")
                return self._send(200, {"ok": True, "dir": str(proj), "path": str(target), "rel": rel, "bytes": len(content.encode("utf-8")), "lines": len(content.splitlines())})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/workspace/mention":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 8000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                res = project_context.resolve_mention(proj, str(req.get("mention") or ""))
                return self._send(200 if res.get("ok") else 400, res)
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/workspace/memory":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                action = str(req.get("action") or "remember").lower()
                if action == "forget":
                    ok = project_context.forget(proj, str(req.get("key") or ""))
                    return self._send(200, {"ok": ok, "items": project_context.list_memories(proj)})
                entry = project_context.remember(proj, str(req.get("key") or ""), str(req.get("value") or ""), str(req.get("category") or "note"))
                return self._send(200, {"ok": True, "entry": entry, "items": project_context.list_memories(proj)})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/workspace/init":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                p, content, created = project_context.generate_lm_md(proj, overwrite=bool(req.get("overwrite")))
                return self._send(200, {"ok": True, "path": str(p), "created": created, "content": content})
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/workspace/test":
            if remote_web.is_remote_req(self.headers):
                return self._send(403, {"error": "Running tests is only available on the local PC."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                cmd = str(req.get("command") or "").strip() or project_context.detect_test_command(proj)
                if not cmd:
                    return self._send(200, {"ok": False, "command": "", "exit_code": 1, "output": "No test runner auto-detected. Pass a command (e.g. '/test pytest -q')."})
                import time as _t
                t0_test = _t.time()
                sb = lm_coder.ProjectSandbox(proj, policy="safe", trusted_verify_cmd=cmd)
                rc, out = sb.tool_run_command(cmd, ".", timeout=90, trusted=False)
                _live_emit("code", f"/test: {cmd} (rc={rc})", out[:1400], level=("info" if rc == 0 else "error"), ms=(_t.time() - t0_test) * 1000)
                return self._send(200, {"ok": rc == 0, "command": cmd, "exit_code": rc, "output": out[:8000]})
            except Exception as e:
                return self._send(500, {"error": str(e)})
        if self.path == "/workspace/review":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 64000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                coder = lm_coder.LMCoder(proj, base_url=f"http://127.0.0.1:{PORT}/v1", mode="angel-devil")
                rep = coder.review_workspace_diff(str(req.get("diff") or ""))
                return self._send(200, {"ok": True, "review": rep})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/workspace/plan":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 32000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                task = str(req.get("task") or "").strip()
                if not task:
                    return self._send(400, {"error": "Provide a task to plan."})
                coder = lm_coder.LMCoder(proj, base_url=f"http://127.0.0.1:{PORT}/v1", verify_cmd=str(req.get("verify") or ""), mode="angel-devil")
                milestones = coder.plan_task(task)
                return self._send(200, {
                    "ok": True,
                    "dir": str(proj),
                    "task": task,
                    "verify": coder.verify_cmd,
                    "milestones": milestones,
                    "angel_model": coder.angel_model,
                    "devil_model": coder.devil_model,
                    "dual_models": coder.dual_models,
                })
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/generate":
            try:
                import base64, time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 30_000_000:
                    return self._send(413, {"error": "FLUX request payload too large"})
                req = json.loads(self.rfile.read(n))
                prompt = str(req.get("prompt") or "").strip()
                if not prompt:
                    return self._send(400, {"error": "Provide a prompt"})
                w = int(req.get("width") or 1024)
                h = int(req.get("height") or 1024)
                steps = req.get("steps")
                steps = int(steps) if steps not in (None, "", 0) else None
                seed = req.get("seed")
                seed = int(seed) if seed not in (None, "") else None
                refs = []
                ref_dir = _ws_path("flux/_refs")
                ref_dir.mkdir(parents=True, exist_ok=True)
                stamp = int(time.time() * 1000)
                for idx, raw_ref in enumerate((req.get("images") or [])[:10]):
                    s = str(raw_ref or "").strip()
                    if s.startswith("data:image/"):
                        hdr, b64 = s.split(",", 1)
                        ext = ".png" if "png" in hdr else (".webp" if "webp" in hdr else ".jpg")
                        rp = ref_dir / f"ref_{stamp}_{idx}{ext}"
                        rp.write_bytes(base64.b64decode(b64))
                        refs.append(str(rp))
                    elif s:
                        rp = _ws_path(s)
                        if rp.is_file():
                            refs.append(str(rp))
                if req.get("image"):
                    rp = _ws_path(str(req.get("image")))
                    if rp.is_file():
                        refs.append(str(rp))
                out = _ws_path(f"flux/flux_{stamp}.png")
                best_of = int(req.get("best_of") or 1)
                expected_text = str(req.get("expected_text") or "")
                strict = bool(req.get("strict"))
                lora = str(req.get("lora") or "")
                upscale = int(req.get("upscale") or 0)
                upscale_anime = bool(req.get("upscale_anime"))
                hires = bool(req.get("hires"))
                upscaler = str(req.get("upscaler") or "").strip()
                model_family = str(req.get("model_family") or "").strip().lower() or None
                checkpoint = str(req.get("checkpoint") or "").strip()
                adetailer = str(req.get("adetailer") or "").strip()
                vae = str(req.get("vae") or "").strip()
                controlnet = str(req.get("controlnet") or "").strip()
                negative_prompt = str(req.get("negative_prompt") or "").strip()
                embeddings = str(req.get("embeddings") or "").strip()
                locked_layout = req.get("locked_layout") if isinstance(req.get("locked_layout"), dict) else None
                pipeline_overrides = req.get("pipeline_overrides") if isinstance(req.get("pipeline_overrides"), dict) else None
                wiring_family = req.get("wiring_family") if isinstance(req.get("wiring_family"), dict) else None
                upsample = req.get("upsample")
                if upsample is not None:
                    upsample = bool(upsample)
                looped_director = True if req.get("looped_director") is None else bool(req.get("looped_director"))
                vision_tag = True if req.get("vision_tag") is None else bool(req.get("vision_tag"))
                fast = req.get("fast")
                alpha = req.get("alpha")
                alpha = float(alpha) if alpha not in (None, "", 0) else None
                user_set_size = bool(req.get("user_set_size"))
                user_set_steps = bool(req.get("user_set_steps"))
                save_history = bool(req.get("save_history"))
                use_cross_chat = bool(req.get("use_cross_chat"))
                chat_id = str(req.get("chat_id") or "").strip()
                chat_title = str(req.get("chat_title") or "").strip()[:80]
                chat_context = req.get("chat_context") if isinstance(req.get("chat_context"), list) else None
                research_brief = str(req.get("research_brief") or "").strip()[:5000]
                ref_rels = [str(x).strip() for x in (req.get("ref_rels") or []) if str(x).strip()]
                for raw_ref in (req.get("images") or [])[:10]:
                    s = str(raw_ref or "").strip()
                    if s and not s.startswith("data:image/") and s not in ref_rels:
                        ref_rels.append(s)
                if req.get("image") and str(req.get("image")).strip() not in ref_rels:
                    ref_rels.append(str(req.get("image")).strip())
                job_id = str(req.get("job_id") or "").strip() or f"fx_{stamp}"
                init_var = (
                    "Auto Director" if model_family in ("auto", "auto_best")
                    else ("5070 Ti · Illustrious" if model_family in ("remote", "remote_sdxl", "illustrious", "5070ti")
                          else ("Z-Image Turbo" if model_family == "zimage"
                                else ("Krea 2 Turbo" if model_family == "krea2"
                                      else ("FLUX.2 Klein" if model_family == "flux2" else "FLUX 3 Image Klein"))))
                )
                comfy_tools.flux_job_init(job_id, variant=init_var, width=w, height=h, prompt=prompt, chat_id=chat_id)
                _live_emit("comfy", f"Render started · {init_var} {w}×{h}", f"job={job_id} family={model_family or 'auto'} ckpt={checkpoint or 'auto'} lora={lora or 'none'}\nprompt={prompt[:220]}")

                def _run_job():
                    try:
                        saved, secs, meta = comfy_tools.flux_generate(
                            prompt, out, width=w, height=h, steps=steps, seed=seed,
                            images=refs or None, best_of=best_of, expected_text=expected_text, strict=strict, lora=lora,
                            upscale=upscale, upscale_anime=upscale_anime, hires=hires, upscaler=upscaler,
                            model_family=model_family, upsample=upsample, job_id=job_id,
                            fast=fast, alpha=alpha, user_set_size=user_set_size, user_set_steps=user_set_steps,
                            chat_context=chat_context, ref_rels=ref_rels or None, use_cross_chat=use_cross_chat,
                            checkpoint=checkpoint, adetailer=adetailer, vae=vae, controlnet=controlnet,
                            negative_prompt=negative_prompt, embeddings=embeddings, locked_layout=locked_layout,
                            pipeline_overrides=pipeline_overrides, wiring_family=wiring_family,
                            research_brief=research_brief, looped_director=looped_director, vision_tag=vision_tag,
                        )
                        rel = _ws_rel(saved)
                        if meta.get("wiring_family"):
                            try:
                                import wiring_families as _wf_rec
                                _wf_rec.record_image_family(rel, meta["wiring_family"])
                            except Exception:
                                pass
                        grid_rel = None
                        if meta.get("grid_path"):
                            gp = Path(meta["grid_path"])
                            if gp.is_file():
                                grid_rel = _ws_rel(gp)
                        res_payload = {
                            "ok": True, "job_id": job_id, "chat_id": chat_id, "rel": rel, "url": f"/ws-image?path={urllib.parse.quote(rel)}",
                            "grid_rel": grid_rel,
                            "grid_url": (f"/ws-image?path={urllib.parse.quote(grid_rel)}" if grid_rel else None),
                            "prompt": prompt, **meta,
                        }
                        if save_history:
                            comfy_tools.flux_history_record({
                                "rel": rel,
                                "chat_id": chat_id,
                                "chat_title": chat_title,
                                "user_prompt": prompt,
                                "director_prompt": meta.get("upsampled_prompt") or prompt,
                                "director_note": meta.get("director_note"),
                                "vision_caption": meta.get("vision_caption"),
                                "vision_model": meta.get("vision_model"),
                                "upsample_model": meta.get("upsample_model"),
                                "variant": meta.get("variant"),
                                "width": meta.get("width"),
                                "height": meta.get("height"),
                                "steps": meta.get("steps"),
                                "alpha": meta.get("alpha"),
                                "seed": meta.get("seed"),
                                "refs": meta.get("refs", 0),
                            })
                        comfy_tools.flux_job_finish(job_id, res_payload)
                        _live_emit(
                            "comfy",
                            f"Render finished · {meta.get('variant') or init_var}",
                            f"rel={rel}\nckpt={meta.get('checkpoint') or '-'} · sampler={meta.get('sampler') or '-'}/{meta.get('scheduler') or '-'} · steps={meta.get('steps')} · seed={meta.get('seed')}\nloras={meta.get('loras') or []}",
                            ms=float(secs or 0) * 1000,
                        )
                        return res_payload, None
                    except Exception as e:
                        err_str = f"{type(e).__name__}: {e}"
                        _live_emit("comfy", f"Render failed · {job_id}", err_str, level="error")
                        try:
                            comfy_tools.flux_job_update(job_id, stage="error", done=True, error=err_str)
                        except Exception:
                            pass
                        return None, err_str

                if bool(req.get("async_job")):
                    import threading
                    threading.Thread(target=_run_job, daemon=True, name=f"flux-{job_id}").start()
                    return self._send(202, {"ok": True, "accepted": True, "job_id": job_id, "chat_id": chat_id})

                res_payload, err_str = _run_job()
                try:
                    if err_str is not None:
                        return self._send(500, {"ok": False, "error": err_str})
                    return self._send(200, res_payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
            except Exception as e:
                try:
                    if "job_id" in locals() and job_id:
                        comfy_tools.flux_job_update(job_id, stage="error", done=True, error=f"{type(e).__name__}: {e}")
                except Exception:
                    pass
                try:
                    return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
        if self.path == "/flux/wiring-families":
            try:
                import wiring_families
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200_000 else b"{}")
                action = str(req.get("action") or "save").strip().lower()
                if action == "fork":
                    res = wiring_families.fork_family(
                        source_id=str(req.get("source_id") or ""),
                        family=req.get("family"),
                        subfamily=str(req.get("subfamily") or ""),
                        tags=req.get("tags"),
                        config=req.get("config") if isinstance(req.get("config"), dict) else None,
                        description=str(req.get("description") or ""),
                        locked=bool(req.get("locked", False)),
                    )
                elif action == "toggle_lock":
                    res = wiring_families.toggle_lock(str(req.get("id") or ""), bool(req.get("locked", False)))
                elif action == "delete":
                    res = wiring_families.delete_family(str(req.get("id") or ""), force=bool(req.get("force", False)))
                elif action == "auto_file":
                    res = wiring_families.auto_file_wiring(
                        config=req.get("config") if isinstance(req.get("config"), dict) else {},
                        chat_title=str(req.get("chat_title") or ""),
                        chat_category=str(req.get("chat_category") or ""),
                        prompt_hint=str(req.get("prompt_hint") or ""),
                        parent_id=str(req.get("parent_id") or ""),
                    )
                    if res.get("ok") and res.get("item"):
                        it = res["item"]
                        tag = "deduped" if res.get("deduped") else ("auto-filed" + (f" via {res.get('model')}" if res.get("used_llm") else ""))
                        _live_emit("comfy", f"Wiring {tag} · {it.get('family')} / {it.get('subfamily')}", it.get("summary") or it.get("description") or "")
                else:
                    res = wiring_families.save_family(req, force_overwrite=bool(req.get("force_overwrite", False)))
                return self._send(int(res.get("status") or (200 if res.get("ok") else 400)), res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/civitai-workflows/import":
            try:
                import civitai_workflows
                n = int(self.headers.get("Content-Length") or 0)
                if n > 12_000_000:
                    return self._send(413, {"ok": False, "error": "Payload too large (max 12 MB)."})
                req = json.loads(self.rfile.read(n) if n > 0 else b"{}")
                res = civitai_workflows.import_civitai_workflow(
                    source=str(req.get("source") or ""),
                    raw_json=req.get("raw_json"),
                    entry_name=str(req.get("entry_name") or ""),
                    import_all=bool(req.get("import_all", False)),
                    family_name=str(req.get("family_name") or ""),
                    subfamily_name=str(req.get("subfamily_name") or ""),
                    tags=req.get("tags"),
                    locked=True if req.get("locked") is None else bool(req.get("locked")),
                    director_selectable=True if req.get("director_selectable") is None else bool(req.get("director_selectable")),
                )
                return self._send(int(res.get("status") or (200 if res.get("ok") else 400)), res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/interrupt":
            try:
                import comfy_tools
                return self._send(200, {"ok": comfy_tools.flux_interrupt()})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if self.path == "/flux/remote":
            try:
                import comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                comfy_tools.remote_comfy_set_config(
                    url=req.get("url"),
                    enabled=req.get("enabled"),
                    label=req.get("label"),
                )
                return self._send(200, comfy_tools.remote_comfy_status(force=True))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if self.path == "/flux/sm-sync":
            try:
                import comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 10000 else b"{}")
                res = comfy_tools.sync_remote_sm_images(
                    force=bool(req.get("force")),
                    mirror_deletions=(req.get("mirror_deletions", True) is not False),
                    push_local=(req.get("push_local", True) is not False),
                    max_download=int(req.get("max_download") or 80),
                    max_upload=int(req.get("max_upload") or 40),
                )
                return self._send(200 if res.get("ok") else 502, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/chats/categorize":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 500_000 else b"{}")
                return self._send(200, _categorize_chats_payload(req))
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/classify-models":
            try:
                import model_classifier
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 2_000_000 else b"{}")
                action = str(req.get("action") or "audit").strip().lower()
                tgt = str(req.get("target") or "local").strip().lower() or "local"
                if action == "set_auto":
                    return self._send(200, model_classifier.set_auto_classify(bool(req.get("auto_classify_new"))))
                if action == "apply":
                    res = model_classifier.apply_moves(req.get("moves") or [], target=tgt)
                    return self._send(200 if res.get("ok") else 502, res)
                res = model_classifier.run_classifier(
                    mode=("new" if action == "new" else str(req.get("mode") or "audit")),
                    scope=str(req.get("scope") or "both"),
                    dry_run=(req.get("dry_run", True) is not False),
                    use_llm=(req.get("use_llm", True) is not False),
                    limit=int(req.get("limit") or 0),
                    target=tgt,
                )
                return self._send(200 if res.get("ok") else 502, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/civitai-updates":
            try:
                import model_classifier
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 100_000 else b"{}")
                res = model_classifier.audit_civitai_updates(
                    scope=str(req.get("scope") or "all"),
                    force=bool(req.get("force")),
                    limit=int(req.get("limit") or 0),
                )
                return self._send(200 if res.get("ok") else 502, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/free":
            try:
                import time, comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                tgt = str(req.get("target") or "both").lower()
                if tgt in ("local", "both"):
                    comfy_tools._comfy_free()
                if tgt in ("remote", "both"):
                    rem = comfy_tools.remote_comfy_status(force=False)
                    if rem.get("online") and rem.get("url"):
                        comfy_tools._comfy_free(base_url=rem["url"])
                time.sleep(0.4)
                return self._send(200, {"ok": True, "dedicated_gb": gpu_dedicated_gb()})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if self.path == "/flux/impact-upscale":
            try:
                import time, urllib.parse, comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                rel_in = str(req.get("path") or req.get("rel") or "").strip()
                if not rel_in:
                    return self._send(400, {"ok": False, "error": "Provide workspace image path"})
                src = _ws_path(rel_in)
                if not src.is_file():
                    return self._send(404, {"ok": False, "error": f"Image not found: {rel_in}"})
                scale = float(req.get("scale") or 2.0)
                iterations = int(req.get("iterations") or 2)
                prompt = str(req.get("prompt") or "")
                checkpoint = str(req.get("checkpoint") or "").strip()
                vae = str(req.get("vae") or "").strip()
                upscaler = str(req.get("upscaler") or "").strip()
                denoise = float(req.get("denoise") or 0.34)
                target = str(req.get("target") or "auto").strip().lower()
                chat_id = str(req.get("chat_id") or "").strip()
                job_id = str(req.get("job_id") or "").strip() or f"iu_{int(time.time()*1000)}"
                lbl_mach = "Z13" if target == "local" else "5070 Ti"
                comfy_tools.flux_job_init(job_id, variant=f"{lbl_mach} · Impact {scale:g}×", prompt=prompt, chat_id=chat_id)
                stamp = int(time.time() * 1000)
                out = _ws_path(f"flux/{src.stem}_imp{int(scale)}x_{stamp % 10000}.png")
                saved, secs, meta = comfy_tools.remote_impact_upscale(
                    src, out, scale=scale, iterations=iterations, prompt=prompt,
                    checkpoint=checkpoint, vae=vae, upscaler=upscaler, denoise=denoise, job_id=job_id, target=target,
                )
                rel = _ws_rel(saved)
                res_payload = {
                    "ok": True, "job_id": job_id, "chat_id": chat_id, "rel": rel,
                    "url": f"/ws-image?path={urllib.parse.quote(rel)}",
                    "prompt": prompt, **meta,
                }
                comfy_tools.flux_job_finish(job_id, res_payload)
                return self._send(200, res_payload)
            except Exception as e:
                try:
                    if "job_id" in locals() and job_id:
                        comfy_tools.flux_job_update(job_id, stage="error", done=True, error=f"{type(e).__name__}: {e}")
                except Exception:
                    pass
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/detail":
            try:
                import time, urllib.parse, comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                rel_in = str(req.get("path") or req.get("rel") or "").strip()
                if not rel_in:
                    return self._send(400, {"ok": False, "error": "Provide workspace image path"})
                src = _ws_path(rel_in)
                if not src.is_file():
                    return self._send(404, {"ok": False, "error": f"Image not found: {rel_in}"})
                mode = str(req.get("mode") or "face+hands").strip()
                prompt = str(req.get("prompt") or "")
                negative = str(req.get("negative") or "")
                checkpoint = str(req.get("checkpoint") or "").strip()
                lora = str(req.get("lora") or "").strip()
                vae = str(req.get("vae") or "").strip()
                denoise = req.get("denoise")
                denoise = float(denoise) if denoise not in (None, "", 0) else None
                target = str(req.get("target") or "auto").strip().lower()
                chat_id = str(req.get("chat_id") or "").strip()
                job_id = str(req.get("job_id") or "").strip() or f"ad_{int(time.time()*1000)}"
                lbl_mach = "Z13" if target == "local" else "5070 Ti"
                comfy_tools.flux_job_init(job_id, variant=f"{lbl_mach} · ADetailer ({mode})", prompt=prompt, chat_id=chat_id)
                stamp = int(time.time() * 1000)
                out = _ws_path(f"flux/{src.stem}_ad_{stamp % 10000}.png")
                saved, secs, meta = comfy_tools.remote_adetailer(
                    src, out, mode=mode, prompt=prompt, negative=negative,
                    checkpoint=checkpoint, lora=lora, vae=vae, denoise=denoise, job_id=job_id, target=target,
                )
                rel = _ws_rel(saved)
                res_payload = {
                    "ok": True, "job_id": job_id, "chat_id": chat_id, "rel": rel,
                    "url": f"/ws-image?path={urllib.parse.quote(rel)}",
                    "prompt": prompt, **meta,
                }
                comfy_tools.flux_job_finish(job_id, res_payload)
                return self._send(200, res_payload)
            except Exception as e:
                try:
                    if "job_id" in locals() and job_id:
                        comfy_tools.flux_job_update(job_id, stage="error", done=True, error=f"{type(e).__name__}: {e}")
                except Exception:
                    pass
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/vision-caption":
            try:
                import comfy_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                raw_p = str(req.get("path") or req.get("rel") or "").strip().lstrip("@")
                if not raw_p or raw_p in (".", "./", "\\"):
                    return self._send(400, {"ok": False, "error": "Provide image path"})
                if proj == WORKSPACE.resolve() and (raw_p.lower() == "flux" or raw_p.lower().startswith("flux/")):
                    target = _ws_path(raw_p)
                else:
                    target = (proj / raw_p).resolve()
                    if target != proj and proj not in target.parents:
                        return self._send(403, {"ok": False, "error": "Path escapes workspace"})
                if not target.is_file():
                    return self._send(404, {"ok": False, "error": f"Image not found: {raw_p}"})
                res = comfy_tools.vision_caption_and_tag_image(
                    target,
                    original_prompt=str(req.get("prompt") or ""),
                    director_prompt=str(req.get("director_prompt") or ""),
                    negative_prompt=str(req.get("negative_prompt") or ""),
                )
                md = comfy_tools.read_image_metadata(target)
                rel = raw_p.replace("\\", "/")
                hist = comfy_tools.flux_history_list(limit=1, rel=rel)
                if hist:
                    md["history"] = hist[0]
                md["rel"] = rel
                out_payload = dict(res)
                out_payload["metadata"] = md
                out_payload["rel"] = rel
                return self._send(200 if res.get("ok") or res.get("skipped") else 500, out_payload)
            except ValueError:
                return self._send(403, {"ok": False, "error": "Path escapes workspace"})
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/flux/upscale":
            try:
                import time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                rel_in = str(req.get("path") or req.get("rel") or "").strip()
                if not rel_in:
                    return self._send(400, {"ok": False, "error": "Provide workspace image path"})
                src = _ws_path(rel_in)
                if not src.is_file():
                    return self._send(404, {"ok": False, "error": f"Image not found: {rel_in}"})
                scale = int(req.get("scale") or 2)
                anime = bool(req.get("anime"))
                hires = bool(req.get("hires"))
                upscaler = str(req.get("upscaler") or "").strip()
                prompt = str(req.get("prompt") or "")
                save_history = bool(req.get("save_history"))
                chat_id = str(req.get("chat_id") or "").strip()
                job_id = str(req.get("job_id") or "").strip() or f"up_{int(time.time()*1000)}"
                comfy_tools.flux_job_init(job_id, variant=("Hires 2×" if hires else f"ESRGAN {scale}×"), prompt=prompt, chat_id=chat_id)
                if not comfy_tools.up():
                    comfy_tools.flux_job_update(job_id, stage="starting", label="Starting ComfyUI backend…", pct=2)
                stamp = int(time.time() * 1000)
                tag = "hires2x" if hires else f"up{scale}x"
                out = _ws_path(f"flux/{src.stem}_{tag}_{stamp % 10000}.png")
                creative_tools._ensure_comfy()
                saved, secs, meta = comfy_tools.flux_upscale(src, out, scale=scale, anime=anime, hires=hires, prompt=prompt, upscaler=upscaler, job_id=job_id)
                rel = _ws_rel(saved)
                res_payload = {
                    "ok": True, "job_id": job_id, "chat_id": chat_id, "rel": rel, "url": f"/ws-image?path={urllib.parse.quote(rel)}",
                    "prompt": prompt, **meta,
                }
                if save_history:
                    comfy_tools.flux_history_record({
                        "rel": rel,
                        "chat_id": chat_id,
                        "user_prompt": prompt,
                        "director_prompt": prompt,
                        "director_note": ("Refine 2x" if hires else f"Upscale {scale}x"),
                        "variant": ("FLUX Refine 2×" if hires else f"ESRGAN {scale}×"),
                        "width": meta.get("width"),
                        "height": meta.get("height"),
                        "source_rel": rel_in,
                    })
                comfy_tools.flux_job_finish(job_id, res_payload)
                return self._send(200, res_payload)
            except Exception as e:
                try:
                    if "job_id" in locals() and job_id:
                        comfy_tools.flux_job_update(job_id, stage="error", done=True, error=f"{type(e).__name__}: {e}")
                except Exception:
                    pass
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/studio/turn":
            try:
                import base64, time, creative_tools, flux_orchestrator
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 45_000_000 else b"{}")
                user_req = str(req.get("request") or req.get("prompt") or "").strip()
                if not user_req:
                    return self._send(400, {"ok": False, "error": "Provide a request/prompt"})
                sid = str(req.get("session_id") or "").strip() or f"studio_{int(time.time())}"
                canvas_rel = str(req.get("canvas_rel") or "").strip()
                locked_refs = req.get("locked_refs")
                if isinstance(locked_refs, list):
                    locked_refs = [str(x).strip() for x in locked_refs if str(x).strip()]
                else:
                    locked_refs = None
                # Save any attached base64 images into studio/<sid>/uploads/
                raw_imgs = req.get("images") or []
                if isinstance(raw_imgs, list) and raw_imgs:
                    up_dir = _ws_path(f"studio/{sid}/uploads")
                    up_dir.mkdir(parents=True, exist_ok=True)
                    saved_rels = []
                    for i, s in enumerate(raw_imgs[:4]):
                        s = str(s or "").strip()
                        if s.startswith("data:image/"):
                            _, b64 = s.split(",", 1)
                            up_p = up_dir / f"upload_{int(time.time()*1000)}_{i}.png"
                            up_p.write_bytes(base64.b64decode(b64))
                            saved_rels.append(up_p.relative_to(_ws_path(".")).as_posix())
                        elif s:
                            saved_rels.append(s)
                    sess_now = flux_orchestrator.load_session(sid)
                    if saved_rels:
                        if not canvas_rel and not sess_now.get("turns"):
                            canvas_rel = saved_rels[0]
                            if len(saved_rels) > 1:
                                locked_refs = (locked_refs or []) + saved_rels[1:4]
                        else:
                            locked_refs = (locked_refs or [r["rel"] for r in sess_now.get("locked_refs") or []]) + saved_rels[:3]
                            locked_refs = list(dict.fromkeys(locked_refs))[:3]
                creative_tools._ensure_comfy()
                res = flux_orchestrator.orchestrate_turn(
                    user_request=user_req,
                    session_id=sid,
                    canvas_rel=canvas_rel,
                    locked_ref_rels=locked_refs,
                    width=int(req.get("width") or 1024),
                    height=int(req.get("height") or 1024),
                    force_template=str(req.get("template") or ""),
                    hard_lock=(bool(req["hard_lock"]) if "hard_lock" in req and req["hard_lock"] is not None else None),
                    geometry_lock=str(req.get("geometry_lock") or ""),
                    max_retries=int(req.get("max_retries") if req.get("max_retries") is not None else 2),
                    seed=(int(req["seed"]) if req.get("seed") not in (None, "", -1) else None),
                )
                return self._send(200, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/studio/revert":
            try:
                import flux_orchestrator
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 16000 else b"{}")
                sess = flux_orchestrator.revert_session(str(req.get("session_id") or "default"), int(req.get("turn") or 0))
                return self._send(200, {"ok": True, "session": sess})
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if self.path == "/studio/refs":
            try:
                import flux_orchestrator
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 32000 else b"{}")
                sess = flux_orchestrator.set_session_refs(str(req.get("session_id") or "default"), list(req.get("locked_refs") or []))
                return self._send(200, {"ok": True, "session": sess})
            except Exception as e:
                return self._send(400, {"ok": False, "error": str(e)})
        if self.path == "/studio/inspect":
            try:
                import time, creative_tools, flux_orchestrator
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 32000 else b"{}")
                src = _ws_path(str(req.get("path") or req.get("rel") or ""))
                if not src.is_file():
                    return self._send(404, {"ok": False, "error": "Image not found"})
                phrase = str(req.get("phrase") or "").strip()
                stamp = int(time.time() * 1000)
                out_m = _ws_path(f"studio/_insp_mask_{stamp}.png") if phrase else None
                out_o = _ws_path(f"studio/_insp_ov_{stamp}.png") if phrase else None
                creative_tools._ensure_comfy()
                res = flux_orchestrator.inspect_and_ground(src, phrase, out_m, out_o)
                if out_m and out_m.is_file():
                    res["mask_rel"] = out_m.relative_to(_ws_path(".")).as_posix()
                if out_o and out_o.is_file():
                    res["overlay_rel"] = out_o.relative_to(_ws_path(".")).as_posix()
                return self._send(200, res)
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/mascot/choreograph":
            try:
                import re, urllib.request
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 50000 else b"{}")
                char_name = str(req.get("character") or "Mascot").strip()[:40]
                tagline = str(req.get("tagline") or "").strip()[:160]
                idea = str(req.get("prompt") or "invent a signature dramatic hero pose and expressive animation matching this character").strip()[:260]
                accent = str(req.get("accent") or "#19e6ff").strip()
                sys_msg = (
                    "You are an anime 2D Live2D motion choreographer. Invent ONE unique, dramatic, expressive keyframe animation. "
                    "Return ONLY compact valid JSON (no markdown, no explanation) with keys: name (2-4 words), icon (1 emoji), duration (2.0..3.6), "
                    "fx (sparkles|aura|shockwave|speedlines|lightning|runes|hearts), fxColor (#RRGGBB), keyframes (4 to 5 compact objects from t=0 to t=1). "
                    "Use ONLY non-zero keys from: t, x, y (-120..50, negative=jump), rot (-360..360), scale (0.85..1.25), scaleX (-1..1), scaleY (0.85..1.15), "
                    "headX, headY, headZ (-30..30), armL, armR (-0.5..1.5, positive=raise outward), elbowL, elbowR (0..1.8, positive=bend forearm inward/up), wristL, wristR (-0.8..0.8), eyeOpen (0.1..1.25), smile, wink, blush, mouthOpen (0..1), brow, mouthForm (-1..1), wind (-3..3), shake (0..12). "
                    "Keep keyframes compact (omit unchanged 0 fields) and stop immediately after }."
                )
                usr_msg = f"Character: {char_name} ({tagline or 'anime mascot'}, accent {accent}). Direction: {idea}."
                anim = None
                designed_by = "fallback"
                for base_url in ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8000/api/v1"):
                    try:
                        with urllib.request.urlopen(base_url + "/models", timeout=3) as mr:
                            mid = (json.load(mr).get("data") or [{}])[0].get("id") or "local"
                        body = json.dumps({
                            "model": mid,
                            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                            "temperature": 0.92,
                            "max_tokens": 1400,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }).encode("utf-8")
                        r = urllib.request.Request(base_url + "/chat/completions", body, {"Content-Type": "application/json"})
                        with urllib.request.urlopen(r, timeout=45) as cr:
                            msg = json.load(cr)["choices"][0]["message"]
                            txt = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
                        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
                        i0 = txt.find("{")
                        if i0 >= 0:
                            d, _ = json.JSONDecoder().raw_decode(txt, i0)
                            if isinstance(d, dict) and isinstance(d.get("keyframes"), list) and len(d["keyframes"]) >= 2:
                                anim = d
                                designed_by = mid
                                break
                    except Exception:
                        continue
                if not anim:
                    anim = {
                        "name": f"{char_name} Starlight Flourish",
                        "icon": "🌟", "duration": 2.7, "fx": "sparkles", "fxColor": accent,
                        "keyframes": [
                            {"t": 0.0, "y": 0, "rot": 0, "armL": 0, "armR": 0},
                            {"t": 0.25, "y": 14, "scaleY": 0.92, "rot": -8, "armL": 0.4, "armR": -0.4},
                            {"t": 0.55, "y": -68, "scale": 1.10, "rot": 12, "headZ": 10, "armL": -1.3, "armR": 1.5, "smile": 0.95, "wind": 2.4},
                            {"t": 0.80, "y": -18, "scale": 1.05, "rot": -4, "wink": 0.9, "armR": 1.2, "blush": 0.6},
                            {"t": 1.0, "y": 0, "scale": 1.0, "rot": 0, "armL": 0, "armR": 0},
                        ],
                    }
                # Persist into custom-animations.json for replay
                cfile = MASCOT / "custom-animations.json"
                try:
                    cur = json.loads(cfile.read_text(encoding="utf-8")) if cfile.is_file() else []
                    if not isinstance(cur, list):
                        cur = []
                    anim["character"] = char_name
                    cur = [x for x in cur if x.get("name") != anim.get("name")]
                    cur.append(anim)
                    cfile.write_text(json.dumps(cur[-30:], indent=2), encoding="utf-8")
                except Exception:
                    pass
                return self._send(200, {"ok": True, "designed_by": designed_by, "animation": anim})
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/live2d/create":
            try:
                import time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                count = max(1, min(5, int(req.get("count") or 1)))
                prompt = str(req.get("prompt") or "").strip()
                auto_design = bool(req.get("auto_design")) or (not prompt) or (count > 1)
                res_px = int(req.get("resolution") or 896)
                steps = int(req.get("steps") or 20)
                lora = str(req.get("lora") or "")
                theme_hints = req.get("themes") if isinstance(req.get("themes"), list) else []
                creative_tools._ensure_comfy()
                created = []
                ws_root = _ws_path(".")
                for i in range(count):
                    stamp = int(time.time() * 1000)
                    od = _ws_path(f"live2d/rigged_{stamp}_{i}")
                    od.mkdir(parents=True, exist_ok=True)
                    sd = req.get("seed")
                    sd = (int(sd) + i * 101) if sd not in (None, "") else None
                    hint = str(theme_hints[i]) if i < len(theme_hints) else str(req.get("theme") or "")
                    r = comfy_tools.live2d_create_character(
                        prompt=(prompt if (count == 1 and prompt) else ""),
                        name=(str(req.get("name") or "") if count == 1 else ""),
                        tagline=(str(req.get("tagline") or "") if count == 1 else ""),
                        auto_design=auto_design,
                        theme_hint=hint,
                        resolution=res_px,
                        steps=steps,
                        seed=sd,
                        lora=lora,
                        out_dir=od,
                    )
                    sheet_rel = Path(r["sheet_path"]).relative_to(ws_root).as_posix()
                    base_rel = Path(r["base_path"]).relative_to(ws_root).as_posix()
                    created.append({
                        "id": r["id"],
                        "name": r["name"],
                        "tagline": r["tagline"],
                        "personality": r["personality"],
                        "accent": r["accent"],
                        "designed_by": r["designed_by"],
                        "prompt": r["prompt"],
                        "piece_count": r["piece_count"],
                        "pieces": r["pieces"],
                        "anchors": r["anchors"],
                        "seed": r["seed"],
                        "secs": r["secs"],
                        "entry": r["entry"],
                        "rig_url": "/mascot/" + r["entry"]["rig"],
                        "psd_url": "/mascot/" + r["entry"]["psd"],
                        "skeleton_url": "/mascot/" + r["entry"]["skeleton"],
                        "sheet_rel": sheet_rel,
                        "sheet_url": f"/ws-image?path={urllib.parse.quote(sheet_rel)}",
                        "base_rel": base_rel,
                        "base_url": f"/ws-image?path={urllib.parse.quote(base_rel)}",
                    })
                return self._send(200, {
                    "ok": True,
                    "count": len(created),
                    "review_url": "/mascot/review.html",
                    "characters": created,
                })
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/live2d/psd":
            try:
                import base64, time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 30_000_000:
                    return self._send(413, {"ok": False, "error": "Live2D payload too large"})
                req = json.loads(self.rfile.read(n))
                prompt = str(req.get("prompt") or "").strip()
                stamp = int(time.time() * 1000)
                od = _ws_path(f"live2d/char_{stamp}")
                od.mkdir(parents=True, exist_ok=True)
                img_path = None
                raw_img = str(req.get("image") or "").strip()
                if not raw_img and req.get("images"):
                    raw_img = str((req.get("images") or [""])[0] or "").strip()
                if raw_img.startswith("data:image/"):
                    hdr, b64 = raw_img.split(",", 1)
                    ext = ".png" if "png" in hdr else (".webp" if "webp" in hdr else ".jpg")
                    ip = od / f"input_{stamp}{ext}"
                    ip.write_bytes(base64.b64decode(b64))
                    img_path = str(ip)
                elif raw_img:
                    ip = _ws_path(raw_img)
                    if ip.is_file():
                        img_path = str(ip)
                if not prompt and not img_path:
                    return self._send(400, {"ok": False, "error": "Provide a prompt or attach an illustration"})
                res_px = int(req.get("resolution") or 1024)
                steps = int(req.get("steps") or 25)
                seed = req.get("seed")
                seed = int(seed) if seed not in (None, "") else None
                lora = str(req.get("lora") or "")
                creative_tools._ensure_comfy()
                res = comfy_tools.live2d_character_psd(
                    prompt=prompt, image=img_path, out_dir=od,
                    resolution=res_px, steps=steps, seed=seed, lora=lora,
                    cubism_naming=bool(req.get("cubism_naming", True)),
                    group_offload=bool(req.get("group_offload", False)),
                )
                ws_root = _ws_path(".")
                psd_rel = Path(res["psd_path"]).relative_to(ws_root).as_posix()
                sheet_rel = Path(res["sheet_path"]).relative_to(ws_root).as_posix()
                comp_rel = Path(res["composite_path"]).relative_to(ws_root).as_posix()
                base_rel = Path(res["base_path"]).relative_to(ws_root).as_posix()
                return self._send(200, {
                    "ok": True,
                    "prompt": prompt,
                    "psd_rel": psd_rel,
                    "psd_url": f"/ws-download?path={urllib.parse.quote(psd_rel)}",
                    "sheet_rel": sheet_rel,
                    "sheet_url": f"/ws-image?path={urllib.parse.quote(sheet_rel)}",
                    "composite_rel": comp_rel,
                    "composite_url": f"/ws-image?path={urllib.parse.quote(comp_rel)}",
                    "base_rel": base_rel,
                    "base_url": f"/ws-image?path={urllib.parse.quote(base_rel)}",
                    "layer_count": res["layer_count"],
                    "layers": res["layers"],
                    "width": res["width"],
                    "height": res["height"],
                    "seed": res["seed"],
                    "secs": res["secs"],
                })
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/live2d/expressions":
            try:
                import base64, time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 30_000_000:
                    return self._send(413, {"ok": False, "error": "Payload too large"})
                req = json.loads(self.rfile.read(n))
                stamp = int(time.time() * 1000)
                od = _ws_path(f"live2d/expr_{stamp}")
                od.mkdir(parents=True, exist_ok=True)
                raw_img = str(req.get("image") or "").strip()
                if not raw_img and req.get("images"):
                    raw_img = str((req.get("images") or [""])[0] or "").strip()
                if raw_img.startswith("data:image/"):
                    hdr, b64 = raw_img.split(",", 1)
                    ext = ".png" if "png" in hdr else ".jpg"
                    ip = od / f"base_{stamp}{ext}"
                    ip.write_bytes(base64.b64decode(b64))
                    base_path = str(ip)
                elif raw_img:
                    ip = _ws_path(raw_img)
                    if not ip.is_file():
                        return self._send(404, {"ok": False, "error": "Base image not found"})
                    base_path = str(ip)
                else:
                    return self._send(400, {"ok": False, "error": "Provide a base character image"})
                exprs = req.get("expressions")
                if isinstance(exprs, str):
                    exprs = [x.strip() for x in exprs.split(",") if x.strip()]
                seed = req.get("seed")
                seed = int(seed) if seed not in (None, "") else None
                creative_tools._ensure_comfy()
                res = comfy_tools.live2d_expressions(
                    base_path, expressions=exprs, out_dir=od, seed=seed,
                    lora=str(req.get("lora") or ""), best_of=int(req.get("best_of") or 1),
                )
                ws_root = _ws_path(".")
                sheet_rel = Path(res["sheet_path"]).relative_to(ws_root).as_posix()
                return self._send(200, {
                    "ok": True,
                    "sheet_rel": sheet_rel,
                    "sheet_url": f"/ws-image?path={urllib.parse.quote(sheet_rel)}",
                    "expressions": [
                        {"expression": e["expression"], "rel": Path(e["path"]).relative_to(ws_root).as_posix(),
                         "url": f"/ws-image?path={urllib.parse.quote(Path(e['path']).relative_to(ws_root).as_posix())}"}
                        for e in res["expressions"]
                    ],
                    "secs": res["secs"],
                })
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/live2d/outfit":
            try:
                import time, urllib.parse, comfy_tools, creative_tools
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 200000 else b"{}")
                prompt = str(req.get("prompt") or "").strip()
                name = str(req.get("name") or req.get("outfit_id") or "").strip()
                if not prompt:
                    return self._send(400, {"ok": False, "error": "Provide an outfit style prompt"})
                if not name:
                    name = f"custom-{int(time.time()) % 10000}"
                od = _ws_path("live2d/outfits")
                od.mkdir(parents=True, exist_ok=True)
                seed = req.get("seed")
                seed = int(seed) if seed not in (None, "") else None
                creative_tools._ensure_comfy()
                res = comfy_tools.live2d_mascot_outfit(
                    prompt=prompt, outfit_id=name, label=str(req.get("label") or name),
                    mascot=str(req.get("mascot") or "haru"),
                    color=str(req.get("color") or ""),
                    seed=seed, lora=str(req.get("lora") or ""),
                    edge_preserve=float(req.get("edge_preserve", 0.25)),
                    include_scarf=bool(req.get("include_scarf", True)),
                    out_dir=od,
                )
                ws_root = _ws_path(".")
                cmp_rel = Path(res["compare_path"]).relative_to(ws_root).as_posix() if res.get("compare_path") else None
                return self._send(200, {
                    "ok": True,
                    "outfit": res["outfit"],
                    "compare_rel": cmp_rel,
                    "compare_url": (f"/ws-image?path={urllib.parse.quote(cmp_rel)}" if cmp_rel else None),
                    "mascot": res["mascot"],
                    "seed": res["seed"],
                    "secs": res["secs"],
                })
            except Exception as e:
                return self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        if self.path == "/workspace/checkpoints/restore":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 4000 else b"{}")
                proj = _resolve_proj_dir(req.get("dir") or ".", self.headers)
                cid = str(req.get("id") or "").strip()
                res = project_context.CheckpointStore(proj).restore(cid)
                return self._send(200, res)
            except Exception as e:
                return self._send(400, {"error": str(e)})
        if self.path == "/coder/compact":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 400000 else b"{}")
                msgs = req.get("messages") or []
                if not isinstance(msgs, list) or len(msgs) < 4:
                    return self._send(200, {"ok": True, "summary": "", "dropped": 0, "note": "Conversation is already short."})
                keep = max(2, min(int(req.get("keep_recent") or 4), 10))
                older = msgs[:-keep]
                lines = []
                for m in older:
                    r = str(m.get("role") or "user").upper()
                    c = m.get("content")
                    txt = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                    lines.append(f"{r}: {txt[:500]}")
                raw = "\n".join(lines)[:16000]
                coder = lm_coder.LMCoder(WORKSPACE, base_url=f"http://127.0.0.1:{PORT}/v1", mode="angel-devil")
                ch = coder._chat([
                    {"role": "system", "content": "Compress these earlier chat turns into a crisp, high-signal continuation checkpoint: key decisions, files touched, active constraints, and open next steps. Under 220 words."},
                    {"role": "user", "content": raw},
                ], tools=None, think=False, temperature=0.1, max_tokens=600, role="angel")
                summary = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", (ch.get("message") or {}).get("content") or "").strip()
                return self._send(200, {"ok": True, "summary": summary, "dropped": len(older), "kept": keep, "model": coder.angel_model})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/coder/start":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 64000 else b"{}")
                raw_dir = str(req.get("dir") or ".").strip()
                if remote_web.is_remote_req(self.headers):
                    proj = _ws_path(raw_dir)
                else:
                    p = Path(raw_dir)
                    proj = p.resolve() if p.is_absolute() else _ws_path(raw_dir)
                task = str(req.get("task") or "").strip()
                backlog = [l.strip() for l in str(req.get("backlog") or "").splitlines() if l.strip()]
                if not task and not backlog:
                    return self._send(400, {"error": "Provide a task or at least one backlog item."})
                verify = str(req.get("verify") or "").strip()
                mdl = str(req.get("model") or "auto").strip()
                policy = str(req.get("policy") or "safe").strip().lower()
                if policy not in ("safe", "strict", "unrestricted"):
                    policy = "safe"
                if remote_web.is_remote_req(self.headers) and policy == "unrestricted":
                    policy = "safe"
                mode = "angel-devil" if str(req.get("mode") or "").strip().lower() == "angel-devil" else "solo"
                devil_temp = float(req.get("devil_temp") or 0.65)
                devil_temp = max(0.2, min(1.2, devil_temp))
                job = _start_coder_job(
                    proj, task, backlog, verify, mdl, policy=policy, mode=mode,
                    angel_url=str(req.get("angel_url") or "").strip(),
                    angel_model=str(req.get("angel_model") or "").strip(),
                    devil_url=str(req.get("devil_url") or "").strip(),
                    devil_model=str(req.get("devil_model") or "").strip(),
                    devil_temp=devil_temp,
                    worktree=bool(req.get("worktree")),
                )
                return self._send(200, {"ok": True, "job": job})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/coder/pick-dir":
            if remote_web.is_remote_req(self.headers):
                return self._send(403, {"error": "Native folder picker is only available on the local PC."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 2000 else b"{}")
                init_dir = str(req.get("initial") or "").strip()
                if init_dir and not Path(init_dir).is_dir():
                    init_dir = str(WORKSPACE) if WORKSPACE.is_dir() else str(Path(__file__).resolve().parent)
                if not init_dir:
                    init_dir = str(WORKSPACE) if WORKSPACE.is_dir() else "D:\\"
                import subprocess as _sp
                ps = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "[System.Windows.Forms.Application]::EnableVisualStyles(); "
                    "$f = New-Object System.Windows.Forms.Form; "
                    "$f.TopMost = $true; $f.Opacity = 0; $f.ShowInTaskbar = $false; "
                    "$f.StartPosition = 'CenterScreen'; $f.Size = New-Object System.Drawing.Size(1,1); "
                    "$f.Show(); $f.Activate(); "
                    "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    "$d.Description = 'Select project folder for LM-Coder'; "
                    "$d.ShowNewFolderButton = $true; "
                    f"$d.SelectedPath = '{init_dir.replace(chr(39), chr(39)*2)}'; "
                    "if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.SelectedPath) }; "
                    "$f.Close(); $f.Dispose()"
                )
                r = _sp.run(
                    ["powershell.exe", "-NoProfile", "-STA", "-Command", ps],
                    capture_output=True, text=True, timeout=180, creationflags=0x08000000,
                )
                chosen = (r.stdout or "").strip()
                if chosen:
                    return self._send(200, {"ok": True, "path": chosen})
                return self._send(200, {"ok": False, "cancelled": True})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/coder/stop":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 2000 else b"{}")
                jid = str(req.get("id") or "")
                with _CODER_LOCK:
                    j = _CODER_JOBS.get(jid)
                    if j:
                        j["stop"] = True
                        return self._send(200, {"ok": True})
                return self._send(404, {"error": "job not found"})
            except Exception:
                return self._send(400, {"error": "bad request"})
        if self.path == "/extract":
            return self._extract()
        if self.path == "/agent/open":      # open the agent's workspace folder in Explorer (only that folder)
            if remote_web.is_remote_req(self.headers):
                return self._send(403, {"error": "Opening Explorer is only available on the local PC."})
            import os
            WORKSPACE.mkdir(parents=True, exist_ok=True); os.startfile(str(WORKSPACE))
            return self._send(200, {"ok": True})
        if self.path == "/vram":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                mode = int(json.loads(self.rfile.read(n) if 0 < n < 1000 else b"{}").get("mode"))
            except Exception:
                mode = None
            if mode not in (64, 96):
                return self._send(400, {"error": "mode must be 64 or 96"})
            VRAM_FILE.write_text(str(mode), encoding="ascii")
            return self._send(200, vram_status())
        if self.path == "/gufo":
            # LM Chat lends the GPU to Lemonade and back: {"action": "stop" | "start", "model": "qwen4" | "flashnext" | ...}.
            # The LM-Runner tray picks the request up from gufo-control.txt within a second (and waits for the GPU on start).
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 1000 else b"{}")
            except Exception:
                req = {}
            action = req.get("action")
            gmodel = req.get("model")
            if action not in ("stop", "start"):
                return self._send(400, {"error": "action must be stop or start"})
            if action == "start":
                ginfo = gufo_model_info()
                if gmodel and gmodel not in ginfo:
                    return self._send(400, {"error": f"unknown Gufo model: {gmodel}"})
                est_gb = ginfo[gmodel]["est_vram_gb"] if gmodel else GUFO_EST_VRAM_GB
                label = ginfo[gmodel]["label"] if gmodel else "Flash-Next"
                if not fits_vram(est_gb):
                    return self._send(400, {"error": f"{label} needs ~{est_gb:.0f} GB VRAM (currently in 64 GB mode)."})
                CONTROL.write_text(f"start|{gmodel}" if gmodel else "start", encoding="ascii")
                _ensure_tray_running()
                return self._send(200, {"ok": True, "action": action, "model": gmodel})
            CONTROL.write_text(action, encoding="ascii")
            _ensure_tray_running()
            return self._send(200, {"ok": True, "action": action})
        if self.path == "/halobox":
            # LM Chat asks the tray to start a halo-box model: {"action": "start", "model": "<file>.gguf", "mode": "mtp"}
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) if 0 < n < 2000 else b"{}")
            except Exception:
                req = {}
            minfo = halobox_model_info()
            if req.get("action") == "pair":      # the coding pair: Qwen3-Coder on 8083 + Chadrock on 8084
                models = halobox_models()
                hands = next((m for m in models if "coder" in m.lower()), None)
                planner = next((m for m in models if "chadrock" in m.lower()), None)
                pair_est = (minfo[hands]["est_vram_gb"] + minfo[planner]["est_vram_gb"]) if hands and planner else 55.0
                if not fits_vram(pair_est):
                    return self._send(400, {"error": f"The coding pair needs ~{pair_est:.0f} GB VRAM and will not fit in 64 GB mode."})
                CONTROL.write_text("pair", encoding="ascii")
                _ensure_tray_running()
                return self._send(200, {"ok": True, "action": "pair"})
            model = req.get("model")
            if req.get("action") != "start" or model not in minfo:
                return self._send(400, {"error": "need action start and a model from GET /halobox"})
            mode = minfo[model].get("best_mode") or "mtp"
            if not fits_vram(minfo[model]["est_vram_gb"]):
                return self._send(400, {"error": f"{model} needs ~{minfo[model]['est_vram_gb']:.0f} GB VRAM and will not fit in 64 GB mode."})
            CONTROL.write_text(f"halobox|{model}|{mode}", encoding="ascii")
            _ensure_tray_running()
            return self._send(200, {"ok": True, "model": model, "mode": mode})
        if self.path == "/browser/close":
            try:
                return self._send(200, browser_tools.close_browser())
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if self.path == "/pair-agent":
            return self._pair_agent()
        if self.path != "/tool":
            return self._send(404, {"error": "not found"})
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._send(415, {"error": "send application/json"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 2_500_000:      # room for an agent's write_file content
                raise ValueError
            req = json.loads(self.rfile.read(n))
            name, args = req["name"], req.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            fn = TOOLS[name]
            args = {k: v for k, v in args.items() if k in ALLOWED_ARGS[name]}
        except KeyError:
            return self._send(400, {"error": "unknown tool"})
        except Exception:
            return self._send(400, {"error": "bad request"})
        if remote_web.is_remote_req(self.headers) and name in ("blender_run", "run_command"):
            return self._send(200, {"result": f"Refused: {name} can only be approved and run on the local PC."})
        if name == "run_command" and req.get("auto_safe"):
            verdict = safety_policy.classify_command(str(args.get("command") or ""))
            if verdict["tier"] != "safe":
                return self._send(200, {"result": f"Refused: command not eligible for Safe Auto-Code ({verdict['reason']})."})
        import time as _t
        t0_tool = _t.time()
        try:
            if agent_code.garbled(args):      # the server's tool-call parser cut the call up: do not apply it
                result = ("Rejected: the arguments contain tool-call markup (</parameter>, <tool_call>), so the call was garbled. "
                          "Nothing was changed; send it again with clean arguments.")
            else:
                result = asyncio.run(fn(**args))
        except TypeError:
            result = "Tool call failed: wrong or missing arguments."
        except ValueError as e:      # our own refusals (a path outside the workspace and the like)
            result = f"Refused: {e}"
        except Exception as e:      # the model gets a short message, not a stack trace
            result = f"Tool call failed: {type(e).__name__}: {str(e)[:200]}"
        out_payload = {"result": str(result)}
        if name in ("write_file", "edit_file", "replace_function", "add_function") and args.get("path"):
            try:
                ep = _ws_path(str(args["path"]))
                diff_txt = workspace_git.unified_diff_for(ep, max_lines=90)
                if diff_txt:
                    out_payload["diff"] = diff_txt
                    out_payload["path"] = ep.relative_to(WORKSPACE.resolve()).as_posix()
            except Exception:
                pass
        arg_summary = ", ".join(f"{k}={str(v)[:48]}" for k, v in list(args.items())[:3])
        res_str = str(result)
        is_err = res_str.startswith(("Tool call failed:", "Refused:", "Rejected:", "Search failed"))
        det_parts = []
        if out_payload.get("diff"):
            det_parts.append(out_payload["diff"][:900])
        det_parts.append(res_str[:900])
        _live_emit(
            "code" if name in _CODE_TOOL_NAMES else "tool",
            f"{name}({arg_summary})",
            "\n---\n".join(det_parts),
            level=("error" if is_err else "info"),
            ms=(_t.time() - t0_tool) * 1000,
        )
        self._send(200, out_payload)


def gpu_dedicated_gb():
    """Largest 'GPU Adapter Memory\\Dedicated Usage' in GB (Windows performance counter), or None if unreadable."""
    import subprocess
    try:
        out = subprocess.run(["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"],
                             capture_output=True, text=True, timeout=15, creationflags=0x08000000).stdout
        rows = [l for l in out.splitlines() if l.startswith('"') and "/" in l[:12]]
        vals = [float(v.strip('"')) for v in rows[-1].split(",")[1:] if v.strip('"').replace(".", "", 1).isdigit()]
        return round(max(vals) / 2**30, 1) if vals else None
    except Exception:
        return None


def _xml_text(data: bytes, para_tag: str, text_tag: str, tab_tag: str | None = None) -> str:
    """Text of an Office XML part: one line per paragraph (matching on the tag name without namespace)."""
    out, cur = [], []
    for event, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == text_tag and el.text:
            cur.append(el.text)
        elif tab_tag and tag == tab_tag:
            cur.append("\t")
        elif tag == para_tag:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return "\n".join(out)


def extract_text(name: str, raw: bytes) -> str:
    """Readable text from a .docx, .pptx, .xlsx or .pdf file."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext == "pdf":
        try:
            import pypdf
        except ImportError:
            raise ValueError("PDF reading is not installed yet (it needs the pypdf package).")
        reader = pypdf.PdfReader(io.BytesIO(raw))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        text = "\n\n".join(f"[page {i}]\n{t}" for i, t in enumerate(pages, 1) if t)
        if not text.strip():
            raise ValueError("No text found in this PDF (it may be scanned images).")
        return text
    if ext in ("docx", "pptx", "xlsx"):
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise ValueError("This file is not a valid Office document.")
        names = z.namelist()
        if sum(i.file_size for i in z.infolist()) > 400_000_000:
            raise ValueError("This document is too large to read.")
        if ext == "docx":
            return _xml_text(z.read("word/document.xml"), "p", "t", "tab")
        if ext == "pptx":
            slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
            return "\n\n".join(f"[slide {i}]\n{_xml_text(z.read(n), 'p', 't')}" for i, n in enumerate(slides, 1))
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = _xml_text(z.read("xl/sharedStrings.xml"), "si", "t").split("\n")
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
        parts = []
        for i, n in enumerate(sheets, 1):
            rows = []
            local = lambda el, name: [x for x in el.iter() if x.tag.rsplit("}", 1)[-1] == name]
            for row in local(ET.parse(io.BytesIO(z.read(n))).getroot(), "row"):
                cells = []
                for c in local(row, "c"):
                    v = next(iter(local(c, "v")), None)
                    val = v.text if v is not None and v.text is not None else "".join(t.text or "" for t in local(c, "t"))
                    if c.get("t") == "s" and val.isdigit() and int(val) < len(shared):
                        val = shared[int(val)]
                    cells.append(val)
                rows.append("\t".join(cells))
            parts.append(f"[sheet {i}]\n" + "\n".join(rows))
        return "\n\n".join(parts)
    raise ValueError("Unsupported file type.")


def _extract(self):
    """POST /extract {"name": "report.docx", "data": "<base64>"} -> {"text": "..."} or {"error": "..."}"""
    if "application/json" not in (self.headers.get("Content-Type") or ""):
        return self._send(415, {"error": "send application/json"})
    try:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 90_000_000:
            return self._send(413, {"error": "File too large (limit about 60 MB)."})
        req = json.loads(self.rfile.read(n))
        name, raw = str(req["name"]), base64.b64decode(req["data"])
    except Exception:
        return self._send(400, {"error": "bad request"})
    try:
        self._send(200, {"text": extract_text(name, raw)})
    except ValueError as e:
        self._send(200, {"error": str(e)})
    except Exception as e:
        self._send(200, {"error": f"Could not read this file ({type(e).__name__})."})


Handler._extract = _extract

# ---- The coding pair as a team (pair_agent.py): Chadrock plans and reviews, Qwen3-Coder writes ----
spec3 = importlib.util.spec_from_file_location("pair_agent", Path(__file__).with_name("pair_agent.py"))
pair_agent = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(pair_agent)
pair_agent.TOOLS, pair_agent.WORKSPACE, pair_agent.resolve = TOOLS, WORKSPACE, _ws_path
import threading
PAIR_LOCK = threading.Lock()


def _pair_agent(self):
    """POST {"request": "...", "history": "...", "think": true} -> server-sent events until {"type": "done"}.
    Closing the connection (Stop in LM Chat) stops the run after the current model call."""
    try:
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) if 0 < n < 400_000 else b"{}")
        request = str(req.get("request") or "").strip()
    except Exception:
        request = ""
    if not request:
        return self._send(400, {"error": "need a request"})
    if not PAIR_LOCK.acquire(blocking=False):
        return self._send(409, {"error": "The coding pair is already working on a request."})
    gone = threading.Event()
    try:
        self.send_response(200)
        origin = self.headers.get("Origin")
        if origin and remote_web.origin_ok(self.headers):
            self.send_header("Access-Control-Allow-Origin", origin); self.send_header("Vary", "Origin")
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        def emit(ev):
            if gone.is_set():
                return
            try:
                self.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode("utf-8")); self.wfile.flush()
            except OSError:
                gone.set()
        try:
            pair_agent.PairAgent(emit, stop=gone.is_set, think=req.get("think", True) is not False).run(request, str(req.get("history") or "")[:20000])
        except pair_agent.Stopped:
            pass
        except Exception as e:
            emit({"type": "done", "ok": False, "text": f"The coding pair stopped: {type(e).__name__}: {str(e)[:300]}"})
    finally:
        PAIR_LOCK.release()


Handler._pair_agent = _pair_agent

if __name__ == "__main__":
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"gufo-search-bridge: port {PORT} is already in use (is the bridge already running?)")
    sys.stderr.write(f"gufo-search-bridge listening on http://127.0.0.1:{PORT}\n")
    try:
        import danbooru_tags
        danbooru_tags.ensure_loaded_async()
    except Exception:
        pass
    srv.serve_forever()
