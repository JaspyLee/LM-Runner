"""Persistent Image Wiring Families & Subfamily Configuration Store for LM-Runner.

Stores reusable ComfyUI pipeline configurations ("wiring families" and "subfamilies")
as human-readable JSON files under `<Documents>\\LM-Runner\\JSON\\wiring_families\\`,
alongside `image_family_index.json` mapping generated image relative paths to the
wiring family / subfamily & tags that produced them.

Features:
  - Lock/overwrite protection (409 on attempting to overwrite a locked family without force)
  - One-click Fork into a new subfamily (preserving prior proven wiring configs)
  - Tagging, family/subfamily grouping, and search for exploration in the Image Browser
  - `director_selectable` flag so the LLM Director can automatically pull & reuse proven families
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import lm_paths

FAMILIES_DIR: Path = lm_paths.JSON_DIR / "wiring_families"
RAW_WORKFLOWS_DIR: Path = FAMILIES_DIR / "workflows"
IMAGE_INDEX_FILE: Path = FAMILIES_DIR / "image_family_index.json"

_PROVENANCE_KEYS = (
    "source",
    "source_url",
    "civitai_model_id",
    "civitai_version_id",
    "raw_workflow_file",
    "node_audit",
    "hints",
    "config_fingerprint",
)

_LOCK = threading.Lock()
_IMG_CACHE: dict[str, Any] = {"mtime": 0.0, "data": {}}

_STARTER_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "illustrious_anime__clean_mahiro",
        "family": "Illustrious Anime",
        "subfamily": "Clean Mahiro",
        "tags": ["anime", "illustrious", "clean", "mahiro", "sharpspectrum"],
        "description": "Balanced Illustrious anime pipeline with SharpSpectrum VAE, Mahiro guidance, subtle latent tonemap, and face+hands ADetailer.",
        "director_selectable": True,
        "locked": True,
        "config": {
            "family": "remote_sdxl",
            "vae": "sharpspectrumvaexl_v1.safetensors",
            "sampler": "euler_ancestral",
            "scheduler": "normal",
            "cfgScale": 5.5,
            "clipSkip": -2,
            "guidanceMode": "mahiro",
            "latentOp": "tonemap",
            "adetailer": "face+hands",
            "freeu": False,
            "pagScale": 0.0,
            "sagScale": 0.0,
            "rescaleCfg": 0.0,
            "hypertile": False,
            "seamlessTile": "none",
            "sharpen": 0.15,
            "postPass": "none",
        },
    },
    {
        "id": "editorial_realism__apg_natural",
        "family": "Editorial Realism",
        "subfamily": "APG Natural",
        "tags": ["realism", "photo", "editorial", "apg", "natural"],
        "description": "Photorealistic / editorial setup using dpmpp_2m_sde Karras + APG to prevent oversaturation while keeping natural skin & lighting.",
        "director_selectable": True,
        "locked": True,
        "config": {
            "family": "remote_sdxl",
            "sampler": "dpmpp_2m_sde",
            "scheduler": "karras",
            "cfgScale": 4.8,
            "clipSkip": -1,
            "guidanceMode": "apg",
            "latentOp": "tonemap",
            "adetailer": "face",
            "freeu": False,
            "pagScale": 0.0,
            "sagScale": 0.0,
            "rescaleCfg": 0.0,
            "hypertile": False,
            "seamlessTile": "none",
            "sharpen": 0.1,
            "postPass": "none",
        },
    },
    {
        "id": "seamless_pattern__tileable_surface",
        "family": "Seamless Pattern",
        "subfamily": "Tileable Surface",
        "tags": ["texture", "pattern", "tileable", "seamless", "material"],
        "description": "True wrap-around X/Y seamless tiling on both UNet and VAE for game textures, wallpapers, and repeatable patterns.",
        "director_selectable": True,
        "locked": True,
        "config": {
            "family": "remote_sdxl",
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "cfgScale": 6.0,
            "clipSkip": -2,
            "guidanceMode": "standard",
            "seamlessTile": "both",
            "adetailer": "none",
            "freeu": False,
            "pagScale": 0.0,
            "sagScale": 0.0,
            "latentOp": "none",
            "sharpen": 0.2,
            "postPass": "none",
        },
    },
    {
        "id": "canvas_manipulation__seamless_outpaint",
        "family": "Canvas Manipulation",
        "subfamily": "Seamless Outpaint",
        "tags": ["outpaint", "edit", "expand", "canvas", "differential-diffusion"],
        "description": "Expands reference image borders seamlessly using ImagePadForOutpaint + DifferentialDiffusion.",
        "director_selectable": True,
        "locked": True,
        "config": {
            "family": "remote_sdxl",
            "editMode": "outpaint",
            "diffDiff": True,
            "sampler": "dpmpp_2m_sde",
            "scheduler": "karras",
            "cfgScale": 5.5,
            "clipSkip": -2,
            "guidanceMode": "apg",
            "adetailer": "none",
            "freeu": False,
            "pagScale": 0.0,
            "sagScale": 0.0,
            "latentOp": "none",
            "postPass": "none",
        },
    },
]


def _slug(s: str) -> str:
    v = re.sub(r"[^a-z0-9]+", "_", str(s or "").strip().lower()).strip("_")
    return v[:48] or "default"


def _make_id(family: str, subfamily: str) -> str:
    return f"{_slug(family)}__{_slug(subfamily)}"


def _norm_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[,;\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        items = [str(x) for x in raw]
    else:
        items = []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        t = re.sub(r"\s+", "-", it.strip().lower()).strip("#")
        if t and t not in seen:
            seen.add(t)
            out.append(t[:32])
    return out[:16]


def _norm_rel(rel: str) -> str:
    s = str(rel or "").replace("\\", "/").strip().lstrip("/")
    return s.lower()


def _family_path(fam_id: str) -> Path:
    safe = re.sub(r"[^a-z0-9_\-]", "", str(fam_id or "").lower())
    if not safe:
        safe = "custom__default"
    return FAMILIES_DIR / f"{safe}.json"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _ensure_seeded() -> None:
    FAMILIES_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in FAMILIES_DIR.glob("*.json") if p.name != IMAGE_INDEX_FILE.name]
    if existing:
        return
    now = int(time.time())
    for item in _STARTER_FAMILIES:
        rec = dict(item)
        rec.setdefault("created_at", now)
        rec.setdefault("updated_at", now)
        rec.setdefault("use_count", 0)
        rec.setdefault("parent_id", "")
        rec.setdefault("starter", True)
        _atomic_write_json(_family_path(rec["id"]), rec)


def _load_image_index_unlocked() -> dict[str, dict[str, Any]]:
    try:
        if IMAGE_INDEX_FILE.is_file():
            mt = IMAGE_INDEX_FILE.stat().st_mtime
            if mt != _IMG_CACHE["mtime"]:
                raw = json.loads(IMAGE_INDEX_FILE.read_text(encoding="utf-8"))
                _IMG_CACHE["data"] = raw if isinstance(raw, dict) else {}
                _IMG_CACHE["mtime"] = mt
            return dict(_IMG_CACHE["data"])
    except Exception:
        pass
    return {}


def get_image_family_map() -> dict[str, dict[str, Any]]:
    with _LOCK:
        _ensure_seeded()
        return _load_image_index_unlocked()


def _summarize_config(cfg: dict[str, Any]) -> str:
    if not isinstance(cfg, dict):
        return ""
    bits = []
    if cfg.get("family") and cfg["family"] != "auto":
        bits.append(str(cfg["family"]).replace("remote_", "5070:"))
    if cfg.get("checkpoint"):
        bits.append(Path(str(cfg["checkpoint"])).stem[:22])
    if cfg.get("sampler") and cfg["sampler"] != "auto":
        sch = f"/{cfg['scheduler']}" if cfg.get("scheduler") and cfg["scheduler"] != "auto" else ""
        bits.append(f"{cfg['sampler']}{sch}")
    if cfg.get("guidanceMode") and cfg["guidanceMode"] not in ("auto", "standard"):
        bits.append(str(cfg["guidanceMode"]))
    if cfg.get("latentOp") and cfg["latentOp"] != "none":
        bits.append(f"latent:{cfg['latentOp']}")
    if cfg.get("seamlessTile") and cfg["seamlessTile"] != "none":
        bits.append(f"tile:{cfg['seamlessTile']}")
    if cfg.get("editMode") and cfg["editMode"] not in ("auto", "img2img"):
        bits.append(str(cfg["editMode"]))
    if cfg.get("controlnet") and cfg["controlnet"] not in ("", "auto", "none"):
        bits.append(f"cn:{cfg['controlnet']}")
    if cfg.get("freeu"):
        bits.append("FreeU")
    if float(cfg.get("pagScale") or 0) >= 1.0:
        bits.append(f"PAG={cfg['pagScale']}")
    if cfg.get("diffDiff"):
        bits.append("DiffDiff")
    return " · ".join(bits[:6])


def _load_all_unlocked() -> list[dict[str, Any]]:
    _ensure_seeded()
    out = []
    for p in sorted(FAMILIES_DIR.glob("*.json")):
        if p.name == IMAGE_INDEX_FILE.name:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("id"):
                d["summary"] = _summarize_config(d.get("config") or {})
                out.append(d)
        except Exception:
            continue
    out.sort(key=lambda x: (str(x.get("family") or "").lower(), str(x.get("subfamily") or "").lower()))
    return out


def list_families(q: str = "", tag: str = "", family: str = "") -> dict[str, Any]:
    with _LOCK:
        all_items = _load_all_unlocked()
        img_map = _load_image_index_unlocked()

    img_counts: dict[str, int] = {}
    for meta in img_map.values():
        if isinstance(meta, dict) and meta.get("id"):
            fid = str(meta["id"])
            img_counts[fid] = img_counts.get(fid, 0) + 1

    all_tags_set: set[str] = set()
    all_fam_names: set[str] = set()
    for it in all_items:
        all_fam_names.add(str(it.get("family") or "Custom"))
        for t in (it.get("tags") or []):
            all_tags_set.add(str(t))

    ql = str(q or "").strip().lower()
    tl = str(tag or "").strip().lower()
    fl = str(family or "").strip().lower()

    items = []
    tree: dict[str, list[dict[str, Any]]] = {}
    for it in all_items:
        rec = dict(it)
        rec["image_count"] = img_counts.get(rec["id"], 0)
        if fl and str(rec.get("family") or "").lower() != fl:
            continue
        if tl and tl not in [str(x).lower() for x in (rec.get("tags") or [])]:
            continue
        if ql:
            hay = " ".join([
                str(rec.get("family") or ""),
                str(rec.get("subfamily") or ""),
                str(rec.get("description") or ""),
                " ".join(rec.get("tags") or []),
                str(rec.get("summary") or ""),
            ]).lower()
            if ql not in hay:
                continue
        items.append(rec)
        tree.setdefault(str(rec.get("family") or "Custom"), []).append({
            "id": rec["id"],
            "subfamily": rec.get("subfamily") or "Default",
            "locked": bool(rec.get("locked")),
            "director_selectable": bool(rec.get("director_selectable", True)),
            "tags": rec.get("tags") or [],
            "image_count": rec["image_count"],
        })

    return {
        "ok": True,
        "items": items,
        "tree": tree,
        "families": sorted(all_fam_names, key=str.lower),
        "tags": sorted(all_tags_set),
        "image_counts": img_counts,
        "total": len(all_items),
        "storage_dir": str(FAMILIES_DIR),
    }


def get_family(fam_id: str) -> dict[str, Any] | None:
    if not fam_id:
        return None
    with _LOCK:
        _ensure_seeded()
        p = _family_path(fam_id)
        if not p.is_file():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d["summary"] = _summarize_config(d.get("config") or {})
                return d
        except Exception:
            pass
    return None


def save_family(payload: dict[str, Any], force_overwrite: bool = False) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"ok": False, "status": 400, "error": "Invalid payload"}
    family = str(payload.get("family") or "").strip()[:48]
    subfamily = str(payload.get("subfamily") or "Default").strip()[:48]
    if not family:
        return {"ok": False, "status": 400, "error": "Family name is required."}
    fam_id = str(payload.get("id") or "").strip().lower() or _make_id(family, subfamily)
    tags = _norm_tags(payload.get("tags"))
    desc = str(payload.get("description") or "").strip()[:400]
    cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    dir_sel = True if payload.get("director_selectable") is None else bool(payload.get("director_selectable"))
    locked = bool(payload.get("locked", False))
    parent_id = str(payload.get("parent_id") or "").strip()

    with _LOCK:
        _ensure_seeded()
        p = _family_path(fam_id)
        now = int(time.time())
        created_at = now
        use_count = 0
        starter = False
        prov: dict[str, Any] = {}
        if p.is_file():
            try:
                old = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(old, dict):
                    if old.get("locked") and not force_overwrite:
                        return {
                            "ok": False,
                            "status": 409,
                            "locked": True,
                            "existing_id": old.get("id") or fam_id,
                            "error": f"'{old.get('family')} / {old.get('subfamily')}' is locked to prevent accidental overwrites. Unlock it or Fork a new subfamily.",
                        }
                    created_at = int(old.get("created_at") or now)
                    use_count = int(old.get("use_count") or 0)
                    if not parent_id:
                        parent_id = str(old.get("parent_id") or "")
                    starter = bool(old.get("starter", False))
                    for k in _PROVENANCE_KEYS:
                        if k in old and old[k] not in (None, "", {}, []):
                            prov[k] = old[k]
            except Exception:
                pass
        for k in _PROVENANCE_KEYS:
            if k in payload and payload[k] not in (None, ""):
                prov[k] = payload[k]
        rec = {
            "id": fam_id,
            "family": family,
            "subfamily": subfamily,
            "tags": tags,
            "description": desc,
            "director_selectable": dir_sel,
            "locked": locked,
            "parent_id": parent_id,
            "starter": starter,
            "use_count": use_count,
            "created_at": created_at,
            "updated_at": now,
            "config": cfg,
        }
        rec.update(prov)
        _atomic_write_json(p, rec)
        rec["summary"] = _summarize_config(cfg)
    return {"ok": True, "status": 200, "item": rec}


def fork_family(
    source_id: str,
    family: str | None = None,
    subfamily: str = "",
    tags: Any = None,
    config: dict[str, Any] | None = None,
    description: str = "",
    locked: bool = False,
) -> dict[str, Any]:
    src = get_family(source_id)
    if not src:
        return {"ok": False, "status": 404, "error": f"Source wiring family '{source_id}' not found."}
    new_fam = (family or src.get("family") or "Custom").strip()[:48]
    base_sub = (subfamily or "").strip()[:48]
    if not base_sub:
        orig_sub = str(src.get("subfamily") or "Default").strip()
        m = re.match(r"^(.*?)(?:\s+v(\d+))?$", orig_sub, re.I)
        stem = (m.group(1) if m else orig_sub).strip()
        num = int(m.group(2)) + 1 if (m and m.group(2)) else 2
        with _LOCK:
            existing_ids = {p.stem for p in FAMILIES_DIR.glob("*.json") if p.name != IMAGE_INDEX_FILE.name}
        while _make_id(new_fam, f"{stem} v{num}") in existing_ids:
            num += 1
        base_sub = f"{stem} v{num}"
    new_id = _make_id(new_fam, base_sub)
    if _family_path(new_id).is_file():
        return {"ok": False, "status": 409, "error": f"Subfamily '{new_fam} / {base_sub}' already exists. Pick a distinct name."}
    merged_cfg = dict(src.get("config") or {})
    if isinstance(config, dict) and config:
        merged_cfg.update(config)
    fork_payload: dict[str, Any] = {
        "id": new_id,
        "family": new_fam,
        "subfamily": base_sub,
        "tags": tags if tags is not None else list(src.get("tags") or []),
        "description": description or str(src.get("description") or ""),
        "director_selectable": bool(src.get("director_selectable", True)),
        "locked": bool(locked),
        "parent_id": src["id"],
        "config": merged_cfg,
    }
    for k in _PROVENANCE_KEYS:
        if k in src and src[k] not in (None, ""):
            fork_payload[k] = src[k]
    return save_family(fork_payload, force_overwrite=False)


def toggle_lock(fam_id: str, locked: bool) -> dict[str, Any]:
    with _LOCK:
        _ensure_seeded()
        p = _family_path(fam_id)
        if not p.is_file():
            return {"ok": False, "status": 404, "error": f"Wiring family '{fam_id}' not found."}
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["locked"] = bool(locked)
        rec["updated_at"] = int(time.time())
        _atomic_write_json(p, rec)
        rec["summary"] = _summarize_config(rec.get("config") or {})
    return {"ok": True, "status": 200, "item": rec}


def delete_family(fam_id: str, force: bool = False) -> dict[str, Any]:
    with _LOCK:
        _ensure_seeded()
        p = _family_path(fam_id)
        if not p.is_file():
            return {"ok": False, "status": 404, "error": f"Wiring family '{fam_id}' not found."}
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("locked") and not force:
            return {"ok": False, "status": 409, "locked": True, "error": "Unlock this wiring family before deleting it."}
        raw_name = Path(str(rec.get("raw_workflow_file") or "")).name
        p.unlink()
        if raw_name:
            still_used = False
            for other_p in FAMILIES_DIR.glob("*.json"):
                if other_p.name == IMAGE_INDEX_FILE.name:
                    continue
                try:
                    other = json.loads(other_p.read_text(encoding="utf-8"))
                    if isinstance(other, dict) and Path(str(other.get("raw_workflow_file") or "")).name == raw_name:
                        still_used = True
                        break
                except Exception:
                    continue
            if not still_used:
                raw_path = RAW_WORKFLOWS_DIR / raw_name
                if raw_path.is_file():
                    try:
                        raw_path.unlink()
                    except Exception:
                        pass
    return {"ok": True, "status": 200, "deleted": fam_id}


def save_raw_workflow(fam_id: str, wf_json: dict[str, Any]) -> str:
    """Atomically store a raw ComfyUI workflow JSON under RAW_WORKFLOWS_DIR and return its basename."""
    safe = re.sub(r"[^a-z0-9_\-]", "", str(fam_id or "").lower()) or "custom__default"
    fname = f"{safe}.json"
    with _LOCK:
        RAW_WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(RAW_WORKFLOWS_DIR / fname, wf_json)
    return fname


def get_raw_workflow_bytes(fam_id: str) -> tuple[bytes, str] | tuple[None, None]:
    """Return (json_bytes, download_filename) preferring the raw ComfyUI workflow if stored."""
    rec = get_family(fam_id)
    if not rec:
        return (None, None)
    raw_name = Path(str(rec.get("raw_workflow_file") or "")).name
    if raw_name:
        rp = RAW_WORKFLOWS_DIR / raw_name
        if rp.is_file():
            try:
                return (rp.read_bytes(), raw_name)
            except Exception:
                pass
    safe = re.sub(r"[^a-z0-9_\-]", "", str(rec.get("id") or fam_id).lower()) or "wiring_family"
    return (json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"), f"{safe}.wiring-family.json")


def record_image_family(rel_path: str, fam_info: dict[str, Any] | None) -> None:
    if not rel_path or not isinstance(fam_info, dict) or not fam_info.get("id"):
        return
    fid = str(fam_info["id"])
    entry = {
        "id": fid,
        "family": str(fam_info.get("family") or ""),
        "subfamily": str(fam_info.get("subfamily") or ""),
        "tags": _norm_tags(fam_info.get("tags")),
        "ts": int(time.time()),
    }
    key = _norm_rel(rel_path)
    with _LOCK:
        _ensure_seeded()
        idx = _load_image_index_unlocked()
        idx[key] = entry
        _atomic_write_json(IMAGE_INDEX_FILE, idx)
        _IMG_CACHE["data"] = idx
        _IMG_CACHE["mtime"] = IMAGE_INDEX_FILE.stat().st_mtime
        fp = _family_path(fid)
        if fp.is_file():
            try:
                rec = json.loads(fp.read_text(encoding="utf-8"))
                rec["use_count"] = int(rec.get("use_count") or 0) + 1
                _atomic_write_json(fp, rec)
            except Exception:
                pass


def build_director_families_context(prompt: str = "", limit: int = 8) -> str:
    """Return a concise prompt block listing director-selectable saved wiring families."""
    with _LOCK:
        all_items = _load_all_unlocked()
    selectable = [x for x in all_items if x.get("director_selectable", True)]
    if not selectable:
        return ""
    p_toks = set(re.findall(r"[a-z0-9]{3,}", str(prompt or "").lower()))

    def _score(it: dict[str, Any]) -> tuple[int, int]:
        hay = " ".join([
            str(it.get("family") or ""),
            str(it.get("subfamily") or ""),
            str(it.get("description") or ""),
            " ".join(it.get("tags") or []),
        ]).lower()
        hits = sum(1 for t in p_toks if t in hay)
        return (hits, int(it.get("use_count") or 0))

    selectable.sort(key=_score, reverse=True)
    lines = [
        "SAVED IMAGE WIRING FAMILIES (optional `wiring_family_id` JSON key — pick ONLY when one clearly fits the request; "
        "this reuses a proven ComfyUI pipeline preset and tags the output image for organized browsing):"
    ]
    for it in selectable[:limit]:
        tstr = ", ".join((it.get("tags") or [])[:5])
        src_tag = " (CivitAI)" if str(it.get("source") or "").lower() == "civitai" else ""
        lines.append(f"- `{it['id']}` = {it.get('family')} / {it.get('subfamily')}{src_tag} [{tstr}] — {it.get('summary') or it.get('description', '')[:80]}")
    return "\n".join(lines)


def config_to_pipeline_overrides(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Translate a saved wiring family config dict into `pipeline_overrides` for `flux_generate()`."""
    c = cfg if isinstance(cfg, dict) else {}
    ov: dict[str, Any] = {}
    if c.get("sampler") and c["sampler"] != "auto":
        ov["sampler"] = str(c["sampler"])
    if c.get("scheduler") and c["scheduler"] != "auto":
        ov["scheduler"] = str(c["scheduler"])
    if float(c.get("cfgScale") or 0) >= 1.0:
        ov["cfg"] = float(c["cfgScale"])
    if int(c.get("clipSkip") or 0) in (-1, -2):
        ov["clip_skip"] = int(c["clipSkip"])
    if c.get("guidanceMode") and c["guidanceMode"] != "auto":
        ov["guidance_mode"] = str(c["guidanceMode"])
    if float(c.get("pagScale") or 0) >= 1.0:
        ov["pag_scale"] = float(c["pagScale"])
    if float(c.get("sagScale") or 0) >= 0.2:
        ov["sag_scale"] = float(c["sagScale"])
    if float(c.get("rescaleCfg") or 0) >= 0.2:
        ov["rescale_cfg"] = float(c["rescaleCfg"])
    if c.get("freeu") is True:
        ov["freeu"] = True
    if c.get("hypertile") is True:
        ov["hypertile"] = True
    if c.get("latentOp") and c["latentOp"] != "none":
        ov["latent_op"] = str(c["latentOp"])
    if c.get("seamlessTile") and c["seamlessTile"] != "none":
        ov["seamless_tile"] = str(c["seamlessTile"])
    if c.get("editMode") and c["editMode"] != "auto":
        ov["edit_mode"] = str(c["editMode"])
    if c.get("controlnet") and c["controlnet"] not in ("", "auto"):
        ov["controlnet"] = str(c["controlnet"])
    if float(c.get("cnStrength") or 0) > 0:
        ov["cn_strength"] = float(c["cnStrength"])
    if c.get("cnPure") is True:
        ov["cn_pure"] = True
    if c.get("diffDiff") is True:
        ov["differential_diffusion"] = True
    if float(c.get("denoise") or 0) >= 0.1:
        ov["denoise"] = float(c["denoise"])
    if float(c.get("sharpen") or 0) >= 0.1:
        ov["sharpen"] = float(c["sharpen"])
    if str(c.get("blendPrompt") or "").strip():
        ov["blend_prompt"] = str(c["blendPrompt"]).strip()
        ov["blend_ratio"] = float(c.get("blendRatio") or 0.35)
    if float(c.get("schedSwitch") or 0) and (str(c.get("schedEarly") or "").strip() and str(c.get("schedLate") or "").strip()):
        ov["prompt_schedule"] = {
            "early_prompt": str(c["schedEarly"]).strip(),
            "late_prompt": str(c["schedLate"]).strip(),
            "switch_at": float(c.get("schedSwitch") or 0.45),
        }
    return ov


def _config_fingerprint(cfg: dict[str, Any] | None) -> str:
    """Return a canonical 16-char SHA-256 fingerprint of meaningful ComfyUI wiring fields."""
    import hashlib
    c = cfg if isinstance(cfg, dict) else {}
    ignore = {
        "seed", "lastSeed", "wiringDirty", "wiringFamilyId", "wiringFamilyName",
        "wiringSubfamilyName", "wiringTags", "wiringLocked", "lastDirectorLoras",
        "imagineMode",
    }
    defaults = {
        "family": "auto", "vae": "auto", "adetailer": "auto", "steps": 0,
        "alpha": 0, "speed": "auto", "aspect": "auto", "postPass": "none",
        "upscaler": "", "bestOf": 1, "negativePrompt": "", "lora": "",
        "loraStrength": 1.0, "loraAuto": True, "sampler": "auto",
        "scheduler": "auto", "cfgScale": 0, "clipSkip": 0,
        "guidanceMode": "auto", "pagScale": 0, "sagScale": 0, "rescaleCfg": 0,
        "freeu": False, "hypertile": False, "latentOp": "none",
        "seamlessTile": "none", "editMode": "auto", "controlnet": "",
        "cnStrength": 0.65, "cnPure": False, "diffDiff": False,
        "denoise": 0, "sharpen": 0, "blendPrompt": "", "blendRatio": 0.35,
        "schedEarly": "", "schedLate": "", "schedSwitch": 0.45,
        "selectedLoras": [], "selectedAdetailers": [], "selectedEmbeddings": [],
    }
    norm: dict[str, Any] = {}
    for k, v in c.items():
        if k in ignore:
            continue
        if v is None or v == "" or v == [] or v == {}:
            continue
        if k in defaults and v == defaults[k]:
            continue
        norm[k] = v
    raw = json.dumps(norm, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def auto_file_wiring(
    config: dict[str, Any] | None,
    chat_title: str = "",
    chat_category: str = "",
    prompt_hint: str = "",
    parent_id: str = "",
) -> dict[str, Any]:
    """Automatically name, categorize, tag, deduplicate, and save an unnamed/dirty ComfyUI wiring
    into `wiring_families` for the ComfyUI Director's future reuse."""
    import urllib.request
    c = config if isinstance(config, dict) else {}
    fp = _config_fingerprint(c)
    with _LOCK:
        all_items = _load_all_unlocked()

    for ex in all_items:
        ex_fp = str(ex.get("config_fingerprint") or "") or _config_fingerprint(ex.get("config") or {})
        if ex_fp == fp:
            return {"ok": True, "status": 200, "deduped": True, "used_llm": False, "model": "", "item": ex}

    existing_families = sorted({str(x.get("family") or "").strip() for x in all_items if x.get("family")})
    existing_ids = {str(x.get("id") or "") for x in all_items}
    summary = _summarize_config(c)

    # Extract concise non-default fields for LLM naming
    compact_cfg = {k: v for k, v in c.items() if v not in (None, "", [], {}, False, 0, "auto", "none")}
    used_llm = False
    model_id = ""
    family = ""
    subfamily = ""
    tags: list[str] = []
    description = ""

    sys_msg = (
        "You name and categorize a ComfyUI image-generation wiring setup for future reuse by an AI Director. "
        + (f"Prefer reusing a fitting family category from existing_families={json.dumps(existing_families)} when appropriate. " if existing_families else "")
        + "Return ONLY compact valid JSON (no markdown, no explanation) with keys: "
        "\"family\" (1-3 word Title-Case category), \"subfamily\" (2-4 word Title-Case preset name), "
        "\"tags\" (3-6 lowercase hyphenated tags), \"description\" (1 concise sentence explaining what this wiring does and when to pick it)."
    )
    usr_msg = json.dumps({
        "summary": summary,
        "config": compact_cfg,
        "chat_title": str(chat_title or "")[:80],
        "chat_category": str(chat_category or "")[:40],
        "prompt_hint": str(prompt_hint or "")[:240],
    }, ensure_ascii=False)

    for base_url in ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=2.0) as mr:
                model_id = (json.load(mr).get("data") or [{}])[0].get("id") or "local"
            body = json.dumps({
                "model": model_id,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                "temperature": 0.25,
                "max_tokens": 260,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            r = urllib.request.Request(base_url + "/chat/completions", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=10.0) as cr:
                msg = json.load(cr)["choices"][0]["message"]
                txt = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            i0 = txt.find("{")
            if i0 >= 0:
                parsed, _ = json.JSONDecoder().raw_decode(txt, i0)
                if isinstance(parsed, dict) and str(parsed.get("family") or "").strip():
                    family = str(parsed.get("family") or "").strip()[:48]
                    subfamily = str(parsed.get("subfamily") or "").strip()[:48]
                    tags = _norm_tags(parsed.get("tags"))
                    description = str(parsed.get("description") or "").strip()[:360]
                    used_llm = True
                    break
        except Exception:
            continue

    # Deterministic fallback if LLM is offline/busy/malformed
    if not family:
        ckpt_l = str(c.get("checkpoint") or "").lower()
        fam_l = str(c.get("family") or "").lower()
        hint_l = f"{ckpt_l} {prompt_hint or ''} {chat_title or ''}".lower()
        if c.get("seamlessTile") and c.get("seamlessTile") != "none":
            family = "Seamless Pattern"
        elif (c.get("editMode") and c.get("editMode") not in ("auto", "img2img")) or c.get("diffDiff"):
            family = "Canvas Manipulation"
        elif fam_l == "remote_anima":
            family = "Anima Studio"
        elif fam_l in ("remote_krea2", "krea2"):
            family = "Krea 2 Studio"
        elif fam_l in ("flux2", "flux3", "zimage"):
            family = "FLUX Studio"
        elif any(k in hint_l for k in ("real", "photo", "cyberrealistic", "jibmix", "editorial")):
            family = "Editorial Realism"
        elif any(k in hint_l for k in ("anime", "illustrious", "hassaku", "wai", "toon")):
            family = "Illustrious Anime"
        elif chat_category and str(chat_category).strip().lower() not in ("general", "all"):
            family = str(chat_category).strip()[:48]
        else:
            family = "Custom Studio"

    if not subfamily:
        ckpt_stem = Path(str(c.get("checkpoint") or "")).stem.replace("_", " ").strip()[:24] if c.get("checkpoint") else ""
        tweak_lbl = ""
        if c.get("guidanceMode") and c.get("guidanceMode") not in ("auto", "standard"):
            tweak_lbl = str(c["guidanceMode"]).upper()
        elif c.get("sampler") and c.get("sampler") != "auto":
            tweak_lbl = str(c["sampler"])
        elif c.get("selectedLoras"):
            tweak_lbl = f"{len(c['selectedLoras'])} LoRA"
        elif c.get("freeu"):
            tweak_lbl = "FreeU"
        elif c.get("controlnet") and c.get("controlnet") not in ("", "auto", "none"):
            tweak_lbl = "ControlNet"
        title_stem = " ".join(re.findall(r"[A-Za-z0-9]+", str(chat_title or ""))[:3])[:22]
        subfamily = " ".join(x for x in (ckpt_stem or title_stem or "Custom", tweak_lbl) if x).strip()[:48] or "Auto Setup"

    if not tags:
        tags = _norm_tags([
            c.get("family") or "",
            c.get("guidanceMode") if c.get("guidanceMode") not in ("auto", "standard") else "",
            c.get("sampler") if c.get("sampler") != "auto" else "",
            "lora" if (c.get("selectedLoras") or c.get("lora")) else "",
            "auto-filed",
        ])
    elif "auto-filed" not in tags:
        tags = (tags + ["auto-filed"])[:16]

    if not description:
        description = f"Auto-filed wiring ({summary or 'custom setup'})" + (f" from '{str(chat_title).strip()[:48]}'" if chat_title and chat_title != "New chat" else "") + "."

    # Ensure unique ID without ever overwriting an existing/locked family
    base_sub = subfamily
    n = 2
    while _make_id(family, subfamily) in existing_ids:
        subfamily = f"{base_sub[:42]} v{n}"
        n += 1
    fam_id = _make_id(family, subfamily)

    res = save_family({
        "id": fam_id,
        "family": family,
        "subfamily": subfamily,
        "tags": tags,
        "description": description,
        "director_selectable": True,
        "locked": False,
        "parent_id": parent_id,
        "source": "auto_filed",
        "config_fingerprint": fp,
        "config": c,
    }, force_overwrite=False)
    if res.get("ok"):
        res["deduped"] = False
        res["used_llm"] = used_llm
        res["model"] = model_id
    return res
