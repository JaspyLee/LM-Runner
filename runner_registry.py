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
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNERS_DIR = ROOT / "runners"
TEMPLATES_DIR = RUNNERS_DIR / "templates"
PROFILES_FILE = ROOT / "profiles.json"
HF_TOKEN_FILE = ROOT / "hf-token.txt"

_PROFILES_LOCK = threading.Lock()
_JOBS_LOCK = threading.Lock()
_DOWNLOAD_JOBS: dict[str, dict] = {}

QUANT_RE = re.compile(
    r"(UD-Q\d+_K_(?:XL|L|M|S)|IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K_(?:XL|L|M|S)|[01]|K)|"
    r"ROCmFP4|FP4|FP8|BF16|F16|MXFP4)",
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
    if q in ("UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "Q4_K_XL", "Q5_K_M", "Q5_K_L", "Q6_K", "Q8_0", "BF16", "F16", "FP8", "ROCMFP4", "MXFP4"):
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
    is_moe = bool(re.search(r"-A\d+B|moe|flash-next|qwen4|chadrock|ace[- ]?saber", name, re.I))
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

    kv_gb = 9.0 if is_flash else (6.5 if is_ssm else (min(max(2.0, size_gb * 0.45), 12.0) + 1.5))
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
