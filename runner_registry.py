"""Modular runner plugin registry, hardware/GGUF auto-profiler, and Hugging Face Model Hub for LM-Runner.

Provides:
  - Declarative runner plugins loaded from ./runners/*.json (+ ./runners/templates/*.json)
  - GGUF metadata & quant profiler (VRAM estimate, SSM/MoE/MTP detection, tool-calling quant advisory, safe reasoning defaults)
  - Persistent per-model & proxy overrides in ./profiles.json
  - Hugging Face GGUF search, repo variant grouping, pre-download 64/96 GB VRAM fit preview,
    background streaming downloads, and zero-copy NTFS hardlinking across runners.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNERS_DIR = ROOT / "runners"
TEMPLATES_DIR = RUNNERS_DIR / "templates"
PROFILES_FILE = ROOT / "profiles.json"
HF_TOKEN_FILE = ROOT / "hf-token.txt"
CIVITAI_KEY_FILE = ROOT / "civitai-key.txt"
COMFY_MODELS_DIR = ROOT / "ComfyUI_windows_portable" / "ComfyUI" / "models"
IMAGE_CATEGORIES = ("loras", "diffusion_models", "checkpoints", "text_encoders", "vae", "controlnet", "embeddings", "upscale_models")
CORE_RUNNER_IDS = {"gufo", "halobox", "lemonade"}

_PROFILES_LOCK = threading.Lock()
_JOBS_LOCK = threading.Lock()
_DOWNLOAD_JOBS: dict[str, dict] = {}

QUANT_RE = re.compile(
    r"(UD-Q\d+_K_(?:XL|L|M|S)|IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K_(?:XL|L|M|S|P)|[01]|K)|"
    r"MXFP4_MOE|ROCmFP4|FP4|FP8|BF16|F16|MXFP4)",
    re.I,
)


def load_profiles() -> dict:
    """Load profiles.json (user overrides for proxy auto-swap, role aliases, per-model defaults)."""
    default = {
        "proxy": {
            "auto_swap": False,
            "repair_tool_calls": True,
            "pin_slots": True,
            "default_reasoning_effort": "medium",
            "roles": {
                "planner": "gufo:qwen4",
                "coder": "hb:Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated.i1-Q4_K_M.gguf",
                "fast": "gufo:qwen4",
            },
        },
        "models": {},
    }
    with _PROFILES_LOCK:
        if PROFILES_FILE.exists():
            try:
                data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged = dict(default)
                    merged["proxy"] = {**default["proxy"], **(data.get("proxy") or {})}
                    merged["proxy"]["roles"] = {
                        **default["proxy"]["roles"],
                        **((data.get("proxy") or {}).get("roles") or {}),
                    }
                    merged["models"] = dict(data.get("models") or {})
                    return merged
            except Exception:
                pass
        return default


def save_profiles(patch: dict) -> dict:
    """Deep-merge patch into profiles.json and persist atomically."""
    cur = load_profiles()
    if isinstance(patch.get("proxy"), dict):
        roles_patch = patch["proxy"].get("roles")
        for k, v in patch["proxy"].items():
            if k != "roles":
                cur["proxy"][k] = v
        if isinstance(roles_patch, dict):
            cur["proxy"]["roles"].update(roles_patch)
    if isinstance(patch.get("models"), dict):
        for mk, mv in patch["models"].items():
            if isinstance(mv, dict):
                cur["models"][mk] = {**(cur["models"].get(mk) or {}), **mv}
    with _PROFILES_LOCK:
        tmp = PROFILES_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, PROFILES_FILE)
    return cur


def _probe_url(url: str, timeout: float = 1.2) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def load_runners(probe: bool = False) -> list[dict]:
    """Load declarative runner manifests from runners/*.json."""
    out = []
    if RUNNERS_DIR.is_dir():
        for p in sorted(RUNNERS_DIR.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(d, dict) or not d.get("id"):
                    continue
                d["_file"] = p.name
                if probe and d.get("enabled", True):
                    host = d.get("host", "127.0.0.1")
                    port = int(d.get("port", 0))
                    hpath = d.get("health_path", "/health")
                    d["online"] = bool(port) and _probe_url(f"http://{host}:{port}{hpath}")
                else:
                    d["online"] = False
                out.append(d)
            except Exception:
                continue
    return out


def load_runner_templates() -> list[dict]:
    """Load drop-in runner templates from runners/templates/*.json."""
    out = []
    if TEMPLATES_DIR.is_dir():
        for p in sorted(TEMPLATES_DIR.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("id"):
                    d["_file"] = f"templates/{p.name}"
                    out.append(d)
            except Exception:
                continue
    return out


def sync_proxy_targets(proxy_targets: dict) -> None:
    """Register any enabled runner plugin's host/port into remote_web.PROXY_TARGETS."""
    for r in load_runners(probe=False):
        if not r.get("enabled", True):
            continue
        host = str(r.get("host") or "127.0.0.1")
        if host not in ("127.0.0.1", "localhost"):
            continue
        port = int(r.get("port") or 0)
        alias = str(r.get("proxy_alias") or r.get("id") or "").strip()
        if alias and 1024 <= port <= 65535:
            proxy_targets[alias] = (host, port)
        if r.get("secondary_port") and r.get("secondary_alias"):
            proxy_targets[str(r["secondary_alias"])] = (host, int(r["secondary_port"]))
        if r.get("slots_port") and r.get("slots_alias"):
            proxy_targets[str(r["slots_alias"])] = (host, int(r["slots_port"]))


def quant_quality(name: str) -> dict:
    """Assess tool-calling & coding fidelity of a GGUF quant string."""
    m = QUANT_RE.search(name or "")
    q = m.group(1).upper() if m else ""
    if not q:
        return {"quant": "unknown", "tier": "ok", "tool_calling": "unknown", "note": ""}
    if any(q.startswith(p) for p in ("IQ1", "IQ2", "Q2_")) or q in ("IQ3_XXS", "IQ3_XS"):
        return {
            "quant": q,
            "tier": "warn",
            "tool_calling": "degraded",
            "note": f"{q} is ultra-low-bit; expect weaker tool-calling and JSON reliability compared to Q4_K_M / UD-Q4_K_XL+.",
        }
    if any(q.startswith(p) for p in ("IQ3", "Q3_")):
        return {
            "quant": q,
            "tier": "caution",
            "tool_calling": "fair",
            "note": f"{q} is compact; for heavy agentic coding prefer UD-Q4_K_XL, Q5_K_M, or Q6_K.",
        }
    if q in ("UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "Q4_K_XL", "Q4_K_P", "Q5_K_M", "Q5_K_L", "Q5_K_P", "Q6_K", "Q6_K_P", "Q8_0", "Q8_K_P", "BF16", "F16", "FP8", "ROCMFP4", "MXFP4", "MXFP4_MOE"):
        return {
            "quant": q,
            "tier": "great",
            "tool_calling": "strong",
            "note": f"{q} preserves sensitive attention/router tensors for reliable tool calling.",
        }
    return {"quant": q, "tier": "ok", "tool_calling": "good", "note": f"{q} is balanced for local chat and coding."}


def profile_gguf(path: Path, mtp_dir: Path | None = None) -> dict:
    """Inspect a GGUF file (and sibling shards) to compute optimal runtime flags and VRAM fit."""
    name = path.name
    m = re.match(r"^(.+)-\d{5}-of-\d{5}\.gguf$", name)
    is_flash = "flash-next" in name.lower()
    is_qwen4 = "qwen4" in name.lower()
    is_nemochonk = "nemochonk" in name.lower()
    if m and is_flash and name.endswith("-00001-of-00002.gguf"):
        total_bytes = path.stat().st_size if path.is_file() else 0
        shards = 2
    elif m:
        matched = sorted(path.parent.glob(f"{m.group(1)}-*-of-*.gguf"))
        total_bytes = sum(s.stat().st_size for s in matched if s.is_file())
        shards = len(matched)
    else:
        total_bytes = path.stat().st_size if path.is_file() else 0
        shards = 1

    size_gb = total_bytes / 2**30
    is_ssm = False
    has_mtp = False
    is_moe = bool(re.search(r"-A\d+B|moe|flash-next|qwen4|chadrock|ace[- ]?saber|nemochonk", name, re.I))
    try:
        with path.open("rb") as f:
            hdr = f.read(8 * 1024 * 1024)
            is_ssm = b".ssm." in hdr or is_qwen4
            has_mtp = b"nextn_predict_layers" in hdr
            if b"expert_count" in hdr:
                is_moe = True
    except OSError:
        pass

    sidecar_mtp = None
    if not has_mtp and mtp_dir and mtp_dir.is_dir():
        if is_flash and (mtp_dir / "mtp-Qwen3.8-Flash-Next-Q4_0.gguf").is_file():
            has_mtp = True
            sidecar_mtp = "mtp-Qwen3.8-Flash-Next-Q4_0.gguf"
        elif is_qwen4 and (mtp_dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf").is_file():
            has_mtp = True
            sidecar_mtp = "mtp-Qwen4-35B-A3B-Q8_0.gguf"

    kv_gb = 9.0 if is_flash else (12.0 if is_nemochonk else (6.5 if is_ssm else (min(max(2.0, size_gb * 0.45), 12.0) + 1.5)))
    est_vram = round(size_gb + kv_gb, 1)
    qinfo = quant_quality(name)
    return {
        "file": name,
        "shards": shards,
        "size_gb": round(size_gb, 1),
        "est_vram_gb": est_vram,
        "fits_64gb": est_vram <= 60.0,
        "fits_96gb": est_vram <= 94.0,
        "ssm": is_ssm,
        "moe": is_moe,
        "mtp": has_mtp,
        "mtp_sidecar": sidecar_mtp,
        "best_mode": "mtp" if has_mtp else "ngram",
        "recommended_ctx": 131072 if is_flash or not is_ssm else 262144,
        "recommended_kv": "q8_0" if is_flash else "f16",
        "recommended_reasoning_effort": "medium",
        "quant": qinfo["quant"],
        "quant_tier": qinfo["tier"],
        "tool_calling": qinfo["tool_calling"],
        "quant_note": qinfo["note"],
    }


def hardware_profile(vram_mode: int, detected_vram_gb: int | None, gpu_used_gb: float | None = None) -> dict:
    """Return current hardware & acceleration snapshot for UI and auto-profiler."""
    npu_dir = ROOT / "gufo" / "npu-tools" / "runtime_mk"
    npu_ready = npu_dir.is_dir() and any(npu_dir.glob("*.xclbin"))
    return {
        "vram_mode_gb": vram_mode,
        "usable_vram_gb": 60 if vram_mode == 64 else 96,
        "detected_vram_gb": detected_vram_gb,
        "dedicated_used_gb": gpu_used_gb,
        "npu_ready": npu_ready,
        "npu_dir": str(npu_dir.parent) if npu_ready else "",
    }


# ---------- Hugging Face Model Hub & Zero-Copy Hardlinker ----------

def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "LM-Runner/2.0", "Accept": "application/json"}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and HF_TOKEN_FILE.exists():
        try:
            for line in HF_TOKEN_FILE.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    tok = line
                    break
        except OSError:
            pass
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def hf_search(query: str, limit: int = 12) -> list[dict]:
    """Search Hugging Face for GGUF model repositories."""
    q = (query or "").strip()
    if not q:
        return []
    limit = max(1, min(int(limit), 25))
    url = f"https://huggingface.co/api/models?search={urllib.parse.quote(q)}&filter=gguf&sort=downloads&direction=-1&limit={limit}"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=15) as r:
        items = json.loads(r.read().decode("utf-8"))
    out = []
    for it in items:
        rid = it.get("id") or it.get("modelId") or ""
        if not rid:
            continue
        tags = it.get("tags") or []
        out.append({
            "id": rid,
            "author": rid.split("/", 1)[0] if "/" in rid else "",
            "downloads": int(it.get("downloads") or 0),
            "likes": int(it.get("likes") or 0),
            "last_modified": it.get("lastModified") or "",
            "unsloth": rid.lower().startswith("unsloth/"),
            "has_gguf": "gguf" in tags or "gguf" in rid.lower(),
        })
    # Float Unsloth dynamic quant repos near the top when equally relevant
    out.sort(key=lambda x: (0 if x["unsloth"] else 1, -x["downloads"]))
    return out


def hf_repo_variants(repo_id: str, vram_mode: int = 96) -> dict:
    """List GGUF quant variants (grouping multi-shard files) + MTP/mmproj sidecars with VRAM fit preview."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id or ""):
        raise ValueError("Invalid Hugging Face repository ID.")
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=20) as r:
        tree = json.loads(r.read().decode("utf-8"))

    ggufs = [f for f in tree if f.get("type") == "file" and str(f.get("path", "")).lower().endswith(".gguf")]
    mtps = []
    mmprojs = []
    groups: dict[str, dict] = {}

    for f in ggufs:
        path = str(f["path"])
        base = path.rsplit("/", 1)[-1]
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        low = base.lower()
        if "mmproj" in low:
            mmprojs.append({"path": path, "name": base, "size_gb": round(size / 2**30, 2)})
            continue
        if low.startswith("mtp-") or "/mtp/" in path.lower() or "-mtp-" in low and size < 4 * 2**30:
            mtps.append({"path": path, "name": base, "size_gb": round(size / 2**30, 2)})
            continue
        sm = re.match(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", base)
        key = (path.rsplit("/", 1)[0] + "/" if "/" in path else "") + (sm.group(1) if sm else base[:-5])
        g = groups.setdefault(key, {"id": key, "name": sm.group(1) if sm else base[:-5], "files": [], "bytes": 0})
        g["files"].append({"path": path, "name": base, "size": size})
        g["bytes"] += size

    usable = 60.0 if vram_mode == 64 else 96.0
    variants = []
    for g in groups.values():
        g["files"].sort(key=lambda x: x["name"])
        size_gb = g["bytes"] / 2**30
        is_hybrid = bool(re.search(r"qwen3\.5|qwen3\.6|qwen3\.8|qwen4|chadrock|flash-next|lfm", repo_id + g["name"], re.I))
        kv_gb = 6.5 if is_hybrid else min(max(2.0, size_gb * 0.35), 12.0) + 1.5
        est_vram = round(size_gb + kv_gb, 1)
        q = quant_quality(g["name"])
        variants.append({
            "name": g["name"],
            "shards": len(g["files"]),
            "files": g["files"],
            "size_gb": round(size_gb, 2),
            "est_vram_gb": est_vram,
            "fits_64gb": est_vram <= 60.0,
            "fits_96gb": est_vram <= 94.0,
            "fits_now": est_vram <= usable,
            "quant": q["quant"],
            "quant_tier": q["tier"],
            "tool_calling": q["tool_calling"],
            "quant_note": q["note"],
        })
    tier_rank = {"great": 0, "ok": 1, "caution": 2, "warn": 3}
    variants.sort(key=lambda v: (0 if v["fits_now"] else 1, tier_rank.get(v["quant_tier"], 2), -v["size_gb"]))
    return {"repo": repo_id, "variants": variants, "mtp_files": mtps, "mmproj_files": mmprojs}


def hardlink_into_runners(downloaded_files: list[Path], repo_slug: str, is_mtp: bool = False) -> list[str]:
    """Zero-copy NTFS hardlink downloaded GGUF files into halo-box and Lemonade extra folders."""
    linked = []
    hb_dir = ROOT / "halobox" / ("mtp" if is_mtp else "models")
    lm_dir = ROOT / "lemonade-data" / "extra" / re.sub(r"[^A-Za-z0-9._-]+", "-", repo_slug).strip("-")
    targets = [hb_dir] if is_mtp else [hb_dir, lm_dir]
    for tdir in targets:
        if not tdir.parent.exists():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        for src in downloaded_files:
            if not src.is_file():
                continue
            dst = tdir / src.name
            if dst.exists() or dst.resolve() == src.resolve():
                continue
            try:
                os.link(src, dst)
                linked.append(str(dst))
            except OSError:
                continue
    return linked


def start_download(repo_id: str, files: list[str], sidecar_files: list[str] | None = None,
                   target_runner: str = "halobox", link_all: bool = True) -> dict:
    """Launch a background resumable Hugging Face download job with optional cross-runner hardlinking."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id or ""):
        raise ValueError("Invalid Hugging Face repository ID.")
    if not files:
        raise ValueError("No files selected.")
    clean_files = [f.lstrip("/") for f in files if f and ".." not in f and f.lower().endswith(".gguf")]
    clean_sidecars = [f.lstrip("/") for f in (sidecar_files or []) if f and ".." not in f and f.lower().endswith(".gguf")]
    if not clean_files:
        raise ValueError("Only .gguf files can be downloaded.")

    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo_id.split("/", 1)[-1]).strip("-")
    if target_runner == "gufo":
        dest_dir = ROOT / "gufo-models" / slug.lower()
    elif target_runner == "lemonade":
        dest_dir = ROOT / "lemonade-data" / "extra" / slug
    else:
        dest_dir = ROOT / "halobox" / "models"
    dest_dir.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "repo": repo_id,
        "target_runner": target_runner,
        "dest": str(dest_dir),
        "files": clean_files + clean_sidecars,
        "status": "starting",
        "current_file": "",
        "bytes_done": 0,
        "bytes_total": 0,
        "linked": [],
        "error": "",
        "cancel": False,
        "started_at": time.time(),
        "finished_at": 0.0,
    }
    with _JOBS_LOCK:
        _DOWNLOAD_JOBS[job_id] = job

    def _run():
        main_paths: list[Path] = []
        mtp_paths: list[Path] = []
        try:
            job["status"] = "downloading"
            all_items = [(f, False) for f in clean_files] + [(f, True) for f in clean_sidecars]
            # Probe sizes first for clean total progress
            total = 0
            headers = _hf_headers()
            for rel, _ in all_items:
                try:
                    hreq = urllib.request.Request(
                        f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rel)}",
                        method="HEAD", headers=headers,
                    )
                    with urllib.request.urlopen(hreq, timeout=15) as hr:
                        total += int(hr.headers.get("Content-Length") or 0)
                except Exception:
                    pass
            job["bytes_total"] = total

            for rel, is_sidecar in all_items:
                if job["cancel"]:
                    job["status"] = "cancelled"
                    return
                fname = rel.rsplit("/", 1)[-1]
                is_mtp = is_sidecar and ("mtp" in rel.lower())
                out_dir = (ROOT / "halobox" / "mtp") if (is_mtp and target_runner == "halobox") else dest_dir
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / fname
                part_path = out_dir / (fname + ".part")
                job["current_file"] = fname

                if out_path.is_file() and out_path.stat().st_size > 0:
                    job["bytes_done"] += out_path.stat().st_size
                    (mtp_paths if is_mtp else main_paths).append(out_path)
                    continue

                resume_at = part_path.stat().st_size if part_path.is_file() else 0
                req_headers = dict(headers)
                if resume_at > 0:
                    req_headers["Range"] = f"bytes={resume_at}-"
                url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rel)}"
                req = urllib.request.Request(url, headers=req_headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    mode = "ab" if (resume_at > 0 and resp.status == 206) else "wb"
                    if mode == "ab":
                        job["bytes_done"] += resume_at
                    with part_path.open(mode) as fh:
                        while True:
                            if job["cancel"]:
                                job["status"] = "cancelled"
                                return
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                            job["bytes_done"] += len(chunk)
                os.replace(part_path, out_path)
                (mtp_paths if is_mtp else main_paths).append(out_path)

            if link_all:
                linked = hardlink_into_runners(main_paths, slug, is_mtp=False)
                if mtp_paths:
                    linked += hardlink_into_runners(mtp_paths, slug, is_mtp=True)
                job["linked"] = linked
            job["status"] = "done"
        except Exception as e:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {str(e)[:240]}"
        finally:
            job["finished_at"] = time.time()

    threading.Thread(target=_run, daemon=True, name=f"hub-dl-{job_id}").start()
    return {k: v for k, v in job.items() if k != "cancel"}


def list_jobs() -> list[dict]:
    with _JOBS_LOCK:
        return [
            {k: v for k, v in j.items() if k != "cancel"}
            for j in sorted(_DOWNLOAD_JOBS.values(), key=lambda x: x["started_at"], reverse=True)[:15]
        ]


def cancel_job(job_id: str) -> bool:
    with _JOBS_LOCK:
        j = _DOWNLOAD_JOBS.get(job_id)
        if not j:
            return False
        j["cancel"] = True
        return True


# ---- API Tokens (Hugging Face & Civitai) ----
def _read_secret(path: Path, env_var: str) -> str:
    val = os.environ.get(env_var, "").strip()
    if not val and path.is_file():
        try:
            val = path.read_text(encoding="utf-8").strip()
        except Exception:
            val = ""
    return val


def _civitai_headers() -> dict[str, str]:
    h = {"User-Agent": "LM-Runner/3.0"}
    key = _read_secret(CIVITAI_KEY_FILE, "CIVITAI_API_KEY")
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def token_status() -> dict:
    hf = _read_secret(HF_TOKEN_FILE, "HF_TOKEN") or _read_secret(Path.home() / ".cache" / "huggingface" / "token", "HF_TOKEN")
    civ = _read_secret(CIVITAI_KEY_FILE, "CIVITAI_API_KEY")
    return {
        "has_hf_token": bool(hf),
        "hf_hint": ("…" + hf[-4:]) if len(hf) >= 6 else "",
        "has_civitai_key": bool(civ),
        "civitai_hint": ("…" + civ[-4:]) if len(civ) >= 6 else "",
    }


def save_token(provider: str, value: str) -> dict:
    p = str(provider or "").strip().lower()
    val = str(value or "").strip()
    target = HF_TOKEN_FILE if p in ("hf", "huggingface") else (CIVITAI_KEY_FILE if p == "civitai" else None)
    if target is None:
        raise ValueError("Provider must be 'hf' or 'civitai'.")
    if not val:
        if target.exists():
            target.unlink()
    else:
        target.write_text(val + "\n", encoding="utf-8")
    return token_status()


def _safe_filename(name: str, fallback: str = "model.safetensors") -> str:
    base = Path(str(name or "").replace("\\", "/")).name
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not clean:
        clean = fallback
    if "." not in clean:
        clean += ".safetensors"
    return clean


def guess_image_category(name: str, repo_or_type: str = "") -> str:
    low = f"{repo_or_type} {name}".lower()
    if any(k in low for k in ("lora", "locon", "lycoris", "dora")):
        return "loras"
    if any(k in low for k in ("vae", "ae.safetensors", "decoder")):
        return "vae"
    if any(k in low for k in ("text_encoder", "clip", "t5xxl", "qwen_3", "mistral_3", "umt5")):
        return "text_encoders"
    if any(k in low for k in ("controlnet", "depth", "canny", "openpose", "union")):
        return "controlnet"
    if any(k in low for k in ("textualinversion", "embedding")):
        return "embeddings"
    if any(k in low for k in ("upscal", "esrgan", "4x_")):
        return "upscale_models"
    if any(k in low for k in ("flux", "klein", "diffusion_model", "unet", "dit", "wan", "sd3")):
        return "diffusion_models"
    return "checkpoints"


def list_comfy_assets() -> dict:
    out = {}
    for cat in IMAGE_CATEGORIES:
        d = COMFY_MODELS_DIR / cat
        items = []
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin"):
                    meta_p = p.with_suffix(p.suffix + ".lmrunner.json")
                    meta = {}
                    if meta_p.is_file():
                        try:
                            meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        except Exception:
                            meta = {}
                    items.append({
                        "name": p.name,
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                        "base_model": meta.get("base_model", ""),
                        "trained_words": meta.get("trained_words", []),
                        "source": meta.get("source", ""),
                    })
        out[cat] = items
    return out


# ---- Civitai Search, Inspect & Resumable Download ----
def _civitai_type_to_cat(ctype: str, fname: str = "") -> str:
    m = {
        "lora": "loras", "locon": "loras", "dora": "loras",
        "checkpoint": "checkpoints", "vae": "vae",
        "controlnet": "controlnet", "textualinversion": "embeddings",
        "upscaler": "upscale_models",
    }
    low = (ctype or "").lower()
    if low == "checkpoint" and any(k in (fname or "").lower() for k in ("flux2", "flux-2", "klein")):
        return "diffusion_models"
    return m.get(low, guess_image_category(fname, ctype))


def civitai_search(query: str = "", model_type: str = "ALL", base_model: str = "", limit: int = 12) -> list[dict]:
    q = (query or "").strip()
    # Direct Civitai URL or numeric model ID support
    id_m = re.search(r"civitai\.com/models/(\d+)", q) or (re.fullmatch(r"\d{3,10}", q) and re.match(r"(\d+)", q))
    if id_m:
        detail = civitai_model_versions(id_m.group(1))
        return [{
            "id": detail["id"],
            "name": detail["name"],
            "type": detail["type"],
            "creator": detail["creator"],
            "nsfw": detail["nsfw"],
            "downloads": detail["downloads"],
            "rating": detail["rating"],
            "preview": detail["preview"],
            "base_model": (detail["versions"][0]["base_model"] if detail["versions"] else ""),
            "versions_count": len(detail["versions"]),
            "url": detail["url"],
        }]

    params = {"limit": str(max(1, min(20, int(limit))))}
    if q:
        params["query"] = q
    else:
        params["sort"] = "Highest Rated"
    if model_type and model_type.upper() != "ALL":
        params["types"] = model_type
    if base_model and base_model.lower() != "all":
        params["baseModels"] = base_model
    url = "https://civitai.com/api/v1/models?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=_civitai_headers())
    with urllib.request.urlopen(req, timeout=18) as r:
        data = json.loads(r.read())
    out = []
    for it in data.get("items") or []:
        mvs = it.get("modelVersions") or []
        v0 = mvs[0] if mvs else {}
        imgs = v0.get("images") or []
        prev = next((im.get("url", "") for im in imgs if im.get("url") and im.get("type", "image") == "image"), "")
        stats = it.get("stats") or {}
        out.append({
            "id": int(it.get("id") or 0),
            "name": str(it.get("name") or ""),
            "type": str(it.get("type") or ""),
            "creator": str((it.get("creator") or {}).get("username") or ""),
            "nsfw": bool(it.get("nsfw")),
            "downloads": int(stats.get("downloadCount") or 0),
            "rating": round(float(stats.get("rating") or 0.0), 2),
            "preview": prev,
            "base_model": str(v0.get("baseModel") or ""),
            "versions_count": len(mvs),
            "url": f"https://civitai.com/models/{it.get('id')}",
        })
    return out


def civitai_model_versions(model_id: str | int) -> dict:
    mid = re.sub(r"\D+", "", str(model_id or ""))
    if not mid:
        raise ValueError("Invalid Civitai model ID.")
    url = f"https://civitai.com/api/v1/models/{mid}"
    req = urllib.request.Request(url, headers=_civitai_headers())
    with urllib.request.urlopen(req, timeout=18) as r:
        it = json.loads(r.read())
    ctype = str(it.get("type") or "LORA")
    versions = []
    first_prev = ""
    for mv in (it.get("modelVersions") or [])[:10]:
        imgs = mv.get("images") or []
        prev = next((im.get("url", "") for im in imgs if im.get("url") and im.get("type", "image") == "image"), "")
        if prev and not first_prev:
            first_prev = prev
        files = []
        for f in mv.get("files") or []:
            fname = str(f.get("name") or "")
            if not fname.lower().endswith((".safetensors", ".ckpt", ".gguf", ".pt", ".bin")):
                continue
            kb = float(f.get("sizeKB") or 0.0)
            files.append({
                "name": fname,
                "size_mb": round(kb / 1024.0, 1),
                "size_gb": round(kb / (1024.0 * 1024.0), 2),
                "primary": bool(f.get("primary")),
                "download_url": str(f.get("downloadUrl") or f"https://civitai.com/api/download/models/{mv.get('id')}"),
                "category": _civitai_type_to_cat(ctype, fname),
            })
        if not files:
            continue
        files.sort(key=lambda x: (0 if x["primary"] else 1, -x["size_mb"]))
        versions.append({
            "id": int(mv.get("id") or 0),
            "name": str(mv.get("name") or ""),
            "base_model": str(mv.get("baseModel") or ""),
            "trained_words": [str(w) for w in (mv.get("trainedWords") or [])[:12]],
            "preview": prev,
            "files": files,
        })
    stats = it.get("stats") or {}
    return {
        "id": int(it.get("id") or int(mid)),
        "name": str(it.get("name") or f"Civitai #{mid}"),
        "type": ctype,
        "creator": str((it.get("creator") or {}).get("username") or ""),
        "nsfw": bool(it.get("nsfw")),
        "downloads": int(stats.get("downloadCount") or 0),
        "rating": round(float(stats.get("rating") or 0.0), 2),
        "preview": first_prev,
        "url": f"https://civitai.com/models/{mid}",
        "versions": versions,
    }


def _stream_download_job(
    label: str,
    target_runner: str,
    dest_dir: Path,
    items: list[dict],
    headers: dict[str, str],
    sidecar_meta: dict | None = None,
) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "repo": label,
        "target_runner": target_runner,
        "dest": str(dest_dir),
        "files": [it["filename"] for it in items],
        "status": "starting",
        "current_file": "",
        "bytes_done": 0,
        "bytes_total": 0,
        "linked": [],
        "error": "",
        "cancel": False,
        "started_at": time.time(),
        "finished_at": 0.0,
    }
    with _JOBS_LOCK:
        _DOWNLOAD_JOBS[job_id] = job

    def _run():
        try:
            job["status"] = "downloading"
            total = 0
            for it in items:
                if it.get("expected_bytes"):
                    total += int(it["expected_bytes"])
                else:
                    try:
                        hreq = urllib.request.Request(it["url"], method="HEAD", headers=headers)
                        with urllib.request.urlopen(hreq, timeout=15) as hr:
                            total += int(hr.headers.get("Content-Length") or 0)
                    except Exception:
                        pass
            job["bytes_total"] = total

            for it in items:
                if job["cancel"]:
                    job["status"] = "cancelled"
                    return
                out_dir = Path(it.get("dest_dir") or dest_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                fname = _safe_filename(it["filename"])
                out_path = out_dir / fname
                part_path = out_dir / (fname + ".part")
                job["current_file"] = f"{out_dir.name}/{fname}"

                if out_path.is_file() and out_path.stat().st_size > 0:
                    job["bytes_done"] += out_path.stat().st_size
                    continue

                resume_at = part_path.stat().st_size if part_path.is_file() else 0
                req_headers = dict(headers)
                if resume_at > 0:
                    req_headers["Range"] = f"bytes={resume_at}-"
                req = urllib.request.Request(it["url"], headers=req_headers)
                with urllib.request.urlopen(req, timeout=90) as resp:
                    cl = int(resp.headers.get("Content-Length") or 0)
                    if job["bytes_total"] == 0 and cl > 0:
                        job["bytes_total"] = cl + (resume_at if resp.status == 206 else 0)
                    # Check if Civitai returned an HTML login page instead of binary model
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/html" in ctype:
                        raise RuntimeError("Login or API key required by host (add your Civitai API key or HF token in Model Hub).")
                    mode = "ab" if (resume_at > 0 and resp.status == 206) else "wb"
                    if mode == "ab":
                        job["bytes_done"] += resume_at
                    with part_path.open(mode) as fh:
                        while True:
                            if job["cancel"]:
                                job["status"] = "cancelled"
                                return
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                            job["bytes_done"] += len(chunk)
                os.replace(part_path, out_path)
                if sidecar_meta:
                    meta_path = out_path.with_suffix(out_path.suffix + ".lmrunner.json")
                    meta_path.write_text(json.dumps({**sidecar_meta, "filename": fname, "category": out_dir.name}, indent=2), encoding="utf-8")
            job["status"] = "done"
        except urllib.error.HTTPError as e:
            job["status"] = "error"
            hint = " (add Civitai API key or HF token in Model Hub)" if e.code in (401, 403) else ""
            job["error"] = f"HTTP {e.code}{hint}"
        except Exception as e:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {str(e)[:220]}"
        finally:
            job["finished_at"] = time.time()

    threading.Thread(target=_run, daemon=True, name=f"hub-dl-{job_id}").start()
    return {k: v for k, v in job.items() if k != "cancel"}


def start_civitai_download(
    model_id: str | int,
    version_id: str | int,
    filename: str = "",
    download_url: str = "",
    category: str = "auto",
    model_name: str = "",
    base_model: str = "",
    trained_words: list[str] | None = None,
    size_mb: float = 0.0,
) -> dict:
    vid = re.sub(r"\D+", "", str(version_id or ""))
    if not vid:
        raise ValueError("Missing Civitai version ID.")
    cat = category if category in IMAGE_CATEGORIES else guess_image_category(filename, model_name)
    dest_dir = COMFY_MODELS_DIR / cat
    url = download_url.strip() if (download_url and download_url.startswith("https://civitai.com/")) else f"https://civitai.com/api/download/models/{vid}"
    fname = _safe_filename(filename or f"civitai_{model_id}_{vid}.safetensors")
    label = f"Civitai · {model_name or ('#' + str(model_id))} ({cat})"
    meta = {
        "source": "civitai",
        "model_id": str(model_id),
        "version_id": vid,
        "name": model_name,
        "base_model": base_model,
        "trained_words": trained_words or [],
        "url": f"https://civitai.com/models/{model_id}" if model_id else "",
    }
    return _stream_download_job(
        label=label,
        target_runner="comfyui",
        dest_dir=dest_dir,
        items=[{"url": url, "filename": fname, "dest_dir": dest_dir, "expected_bytes": int(size_mb * 1024 * 1024) if size_mb else 0}],
        headers=_civitai_headers(),
        sidecar_meta=meta,
    )


# ---- Hugging Face Image Models & LoRAs Search, Inspect & Resumable Download ----
def _normalize_hf_repo(raw: str) -> str:
    s = (raw or "").strip()
    m = re.search(r"huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", s):
        return s
    return ""


def hf_image_search(query: str, limit: int = 12) -> list[dict]:
    q = (query or "").strip()
    if not q:
        return []
    direct = _normalize_hf_repo(q)
    if direct:
        return [{"id": direct, "downloads": 0, "likes": 0, "pipeline_tag": "direct", "tags": ["direct"]}]
    url = (
        f"https://huggingface.co/api/models?search={urllib.parse.quote(q)}"
        f"&sort=downloads&direction=-1&limit={min(max(limit * 2, 12), 40)}"
    )
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=15) as r:
        items = json.loads(r.read())
    img_tags = {"text-to-image", "image-to-image", "diffusers", "lora", "flux", "sdxl", "stable-diffusion", "comfyui", "controlnet"}
    out = []
    for it in items:
        rid = str(it.get("id") or "")
        if not rid:
            continue
        ptag = str(it.get("pipeline_tag") or "")
        tags = [str(t).lower() for t in (it.get("tags") or [])]
        low = (rid + " " + ptag + " " + " ".join(tags)).lower()
        if any(k in low for k in img_tags) or any(k in q.lower() for k in ("flux", "lora", "sdxl", "vae", "comfy", "klein")):
            out.append({
                "id": rid,
                "downloads": int(it.get("downloads") or 0),
                "likes": int(it.get("likes") or 0),
                "pipeline_tag": ptag or "diffusion",
                "gated": bool(it.get("gated")),
                "tags": [t for t in tags if t in ("lora", "flux", "sdxl", "diffusers", "safetensors")][:5],
            })
        if len(out) >= limit:
            break
    return out


def hf_image_files(repo_id: str) -> dict:
    rid = _normalize_hf_repo(repo_id)
    if not rid:
        raise ValueError("Invalid Hugging Face repository ID (use owner/repo or URL).")
    url = f"https://huggingface.co/api/models/{rid}?blobs=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
    gated = bool(data.get("gated"))
    tags = " ".join(str(t) for t in (data.get("tags") or []))
    files = []
    for s in data.get("siblings") or []:
        path = str(s.get("rfilename") or "")
        if not path.lower().endswith((".safetensors", ".ckpt", ".gguf", ".pt")):
            continue
        sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
        cat = guess_image_category(path, f"{rid} {tags}")
        files.append({
            "path": path,
            "name": path.rsplit("/", 1)[-1],
            "size_mb": round(sz / (1024 * 1024), 1),
            "size_gb": round(sz / (1024 ** 3), 2),
            "size_bytes": sz,
            "category": cat,
        })
    files.sort(key=lambda x: -x["size_bytes"])
    return {
        "repo": rid,
        "gated": gated,
        "files": files[:40],
        "categories": list(IMAGE_CATEGORIES),
    }


def start_hf_image_download(repo_id: str, file_specs: list[dict | str], default_category: str = "auto") -> dict:
    rid = _normalize_hf_repo(repo_id)
    if not rid:
        raise ValueError("Invalid Hugging Face repository ID.")
    if not file_specs:
        raise ValueError("No files selected.")
    items = []
    for spec in file_specs:
        if isinstance(spec, str):
            rel, cat, exp = spec.lstrip("/"), default_category, 0
        else:
            rel = str(spec.get("path") or "").lstrip("/")
            cat = str(spec.get("category") or default_category)
            exp = int(spec.get("size_bytes") or 0)
        if not rel or ".." in rel or not rel.lower().endswith((".safetensors", ".ckpt", ".gguf", ".pt")):
            continue
        resolved_cat = cat if cat in IMAGE_CATEGORIES else guess_image_category(rel, rid)
        dest_dir = COMFY_MODELS_DIR / resolved_cat
        items.append({
            "url": f"https://huggingface.co/{rid}/resolve/main/{urllib.parse.quote(rel)}",
            "filename": rel.rsplit("/", 1)[-1],
            "dest_dir": dest_dir,
            "expected_bytes": exp,
        })
    if not items:
        raise ValueError("No valid .safetensors/.ckpt/.gguf/.pt files selected.")
    first_dir = items[0]["dest_dir"]
    return _stream_download_job(
        label=f"HF Image · {rid}",
        target_runner="comfyui",
        dest_dir=first_dir,
        items=items,
        headers=_hf_headers(),
        sidecar_meta={"source": "huggingface", "repo": rid, "url": f"https://huggingface.co/{rid}"},
    )


# ---- Runner Profile Setup CRUD & Live Probe ----
def test_runner_endpoint(host: str, port: int, health_path: str = "/health") -> dict:
    h = str(host or "127.0.0.1").strip()
    p = int(port or 0)
    hp = str(health_path or "/health").strip()
    if not hp.startswith("/"):
        hp = "/" + hp
    if not (1 <= p <= 65535):
        return {"ok": False, "error": "Port must be between 1 and 65535."}
    url = f"http://{h}:{p}{hp}"
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=2.5) as r:
            ms = round((time.time() - t0) * 1000)
            return {"ok": 200 <= r.status < 300, "status": r.status, "latency_ms": ms, "url": url}
    except Exception as e:
        return {"ok": False, "url": url, "error": f"{type(e).__name__}: {str(e)[:140]}"}


def save_runner_profile(spec: dict, proxy_targets: dict | None = None) -> dict:
    raw_id = str(spec.get("id") or "").strip().lower()
    rid = re.sub(r"[^a-z0-9_-]+", "-", raw_id).strip("-_")
    if not rid or len(rid) < 2 or len(rid) > 32:
        raise ValueError("Runner ID must be 2–32 chars (letters, digits, - or _).")
    name = str(spec.get("name") or rid).strip()[:64]
    host = str(spec.get("host") or "127.0.0.1").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", host):
        raise ValueError("Invalid host.")
    port = int(spec.get("port") or 0)
    if not (1 <= port <= 65535):
        raise ValueError("Port must be between 1 and 65535.")
    health_path = str(spec.get("health_path") or "/health").strip()
    if not health_path.startswith("/"):
        health_path = "/" + health_path
    api_prefix = str(spec.get("api_prefix") or "/v1").strip()
    if api_prefix and not api_prefix.startswith("/"):
        api_prefix = "/" + api_prefix
    proxy_alias = re.sub(r"[^a-z0-9_-]+", "-", str(spec.get("proxy_alias") or rid).strip().lower()).strip("-_") or rid
    caps = spec.get("capabilities")
    if isinstance(caps, str):
        caps = [c.strip() for c in caps.split(",") if c.strip()]
    elif not isinstance(caps, list):
        caps = ["openai", "streaming"]
    manifest = {
        "id": rid,
        "name": name,
        "description": str(spec.get("description") or "").strip()[:240],
        "kind": str(spec.get("kind") or "openai").strip().lower(),
        "enabled": bool(spec.get("enabled", True)),
        "host": host,
        "port": port,
        "health_path": health_path,
        "api_prefix": api_prefix,
        "proxy_alias": proxy_alias,
        "capabilities": [str(c).strip() for c in caps if str(c).strip()][:12],
        "models_dir": str(spec.get("models_dir") or "").strip(),
        "start_command": str(spec.get("start_command") or "").strip(),
        "default_model": str(spec.get("default_model") or "").strip(),
    }
    if spec.get("start_script"):
        manifest["start_script"] = str(spec["start_script"]).strip()
    RUNNERS_DIR.mkdir(parents=True, exist_ok=True)
    target = RUNNERS_DIR / f"{rid}.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    if proxy_targets is not None:
        sync_proxy_targets(proxy_targets)
    manifest["_file"] = target.name
    manifest["online"] = bool(manifest["enabled"]) and _probe_url(f"http://{host}:{port}{health_path}")
    return manifest


def delete_runner_profile(runner_id: str) -> bool:
    rid = re.sub(r"[^a-z0-9_-]+", "", str(runner_id or "").strip().lower())
    if not rid or rid in CORE_RUNNER_IDS:
        raise ValueError("Cannot delete a built-in core runner profile.")
    target = RUNNERS_DIR / f"{rid}.json"
    if not target.is_file():
        return False
    target.unlink()
    return True
