"""Dynamic LoRA & Checkpoint Metadata Classifier and Auto-Refiler for LM-Runner.

Dynamically discovers all existing immediate subfolders created by the user inside:
  - Remote 5070 Ti Stability Matrix: Lora/Illustrious/* and StableDiffusion/Illustrious/*
    (via GET /sm-api/models/manifest and optional GET /sm-api/models/folders)
  - Local Z13 ComfyUI: models/loras/* and models/checkpoints/* (plus Illustrious/ subfolders)

Scans newly downloaded models automatically (debounced background scan on /flux/remote)
and supports auditing & refiling generic root folders (Lora/Illustrious/ and
StableDiffusion/Illustrious/) using:
  1) Rich sidecar metadata (.cm-info.json, .civitai.info, .json) + cached CivitAI guides
  2) Dynamic keyword/tag scoring against the user's actual discovered subfolder names
  3) Optional local LLM tie-breaker (http://127.0.0.1:8080/v1/chat/completions) for
     low/medium-confidence items

Moves on the 5070 Ti execute through POST /sm-api/models/move (leaving PUT/DELETE on
/sm-models/ strictly read-only). Local moves use safe shutil.move with sidecar grouping.
"""

from __future__ import annotations

import html as _html
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import lm_paths

STATE_FILE: Path = lm_paths.JSON_DIR / "model_classifier_state.json"
UPDATE_AUDIT_FILE: Path = lm_paths.JSON_DIR / "civitai_update_audit.json"
_STATE_LOCK = threading.Lock()
_UPDATE_LOCK = threading.Lock()
_MOVE_PROBE_CACHE: dict[str, Any] = {"ts": 0.0, "url": "", "supported": False}
_AUTO_SCAN_STATE: dict[str, Any] = {"last_ts": 0.0, "running": False}
_AUTO_SCAN_LOCK = threading.Lock()

_MODEL_EXTS = (".safetensors", ".ckpt", ".pt")
_SIDECAR_EXTS = (".cm-info.json", ".civitai.info", ".json")
_LLM_BASE = "http://127.0.0.1:8080/v1"

# Built-in domain profiles matched dynamically ONLY when a matching subfolder exists.
# Custom user subfolders not listed here automatically match on their own folder tokens.
_QUALITY_MOD_PATTERNS = re.compile(
    r"\b(stabilizer|quality|detail|details|detailer|micro[-_ ]?detail|add[-_ ]?detail|enhanc|sharp|"
    r"contrast|lighting|fix|hand[-_ ]?fix|hands[-_ ]?fix|eye[-_ ]?detail|lazy|slider|better[-_ ]?hands|"
    r"aesthetic[-_ ]?fix|color[-_ ]?grade|saturation|depth|brightness|clarity|unblur|noise[-_ ]?offset|"
    r"masterpiece|score|bad[-_ ]?hands|deblur|upscal|clean[-_ ]?line|weight[-_ ]?slider|age[-_ ]?slider|"
    r"zoom[-_ ]?slider|thickness[-_ ]?slider|expression[-_ ]?slider|dynamic[-_ ]?lighting|rim[-_ ]?light)\b",
    re.I,
)
_QUALITY_MOD_TAGS = {
    "detail", "details", "detailer", "enhancer", "quality", "slider", "utility", "tool",
    "lighting", "fix", "anatomy", "hands", "eyes", "modifier", "stabilizer", "contrast",
    "sharpness", "color", "brightness", "concept-slider", "lora-slider",
}

_ARTIST_STYLE_PATTERNS = re.compile(
    r"\b(artist|art[-_ ]?style|style[-_ ]?of|style|styles|painterly|brushwork|lineart|watercolor|"
    r"oil[-_ ]?paint|ink[-_ ]?wash|cel[-_ ]?shad|sketch|gouache|illustration[-_ ]?style|niji|"
    r"by[-_ ]?[a-z0-9_]{3,}|aesthetic|rendering[-_ ]?style|visual[-_ ]?style|comic[-_ ]?style|"
    r"manga[-_ ]?style|retro[-_ ]?anime|90s[-_ ]?anime|pixel[-_ ]?art|chibi[-_ ]?style|flat[-_ ]?color)\b",
    re.I,
)
_ARTIST_STYLE_TAGS = {
    "style", "styles", "artist", "artist style", "art style", "artstyle", "aesthetic",
    "painterly", "lineart", "watercolor", "sketch", "illustration", "niji", "rendering",
}

_NSFW_EXPLICIT_PATTERNS = re.compile(
    r"\b(nsfw|explicit|sex|porn|hentai|nude|nudity|naked|topless|nipples?|areola|boobs?|breasts?|"
    r"pussy|vulva|vagina|labia|clit|penis|cock|dick|balls|testicles?|anus|anal|butt|ass|asshole|"
    r"cum|semen|creampie|bukkake|blowjob|fellatio|deepthroat|oral|handjob|titjob|paizuri|footjob|"
    r"threesome|foursome|gangbang|orgy|cowgirl|doggy|missionary|penetrat|masturbat|fingering|"
    r"dildo|vibrator|bondage|bdsm|shibari|tentacle|ahegao|lactation|pregnant|futa|futanari|"
    r"lingerie|underwear|panties|bra|upskirt|pantyshot|cameltoe|spread|gape|squirt|orgasm|"
    r"lewd|erotic|ecchi|r18|18\+|hentai|uncensored|genitalia|genitals?|pubic|crotch|thong|"
    r"sex[-_ ]?pose|sexual|intercourse|doggy[-_ ]?style|face[-_ ]?sitting|cunnilingus|69|rimjob|"
    r"spank|chok|gag|collar|leash|exhibition|voyeur|grope|fondl|molest|undress|stripping)\b",
    re.I,
)
_NSFW_EXPLICIT_TAGS = {
    "nsfw", "sex", "sexual", "porn", "hentai", "nude", "nudity", "naked", "genitalia", "vagina",
    "vulva", "pussy", "penis", "cock", "dick", "anal", "anus", "cum", "blowjob", "fellatio",
    "oral", "handjob", "paizuri", "titjob", "footjob", "masturbation", "fingering", "bondage",
    "bdsm", "shibari", "tentacles", "ahegao", "futanari", "futa", "erotic", "ecchi", "lewd",
    "r18", "explicit", "breasts", "boobs", "nipples", "ass", "butt", "lingerie", "panties",
    "underwear", "position", "pose", "poses", "pov", "creampie", "bukkake", "lactation",
    "crotch", "cameltoe", "upskirt", "pantyshot", "dildo", "sex toy", "spanking", "threesome",
    "gangbang", "penetration", "intercourse", "missionary", "cowgirl", "doggystyle",
}
_NSFW_STRONG_TAGS = {
    "genitalia", "vagina", "vulva", "pussy", "penis", "cock", "dick", "anal", "anus", "cum",
    "blowjob", "fellatio", "paizuri", "titjob", "footjob", "handjob", "masturbation",
    "fingering", "creampie", "bukkake", "penetration", "intercourse", "missionary",
    "cowgirl", "doggystyle", "threesome", "gangbang", "ahegao", "futanari", "sex toy",
    "dildo", "tentacles", "lactation", "bdsm", "shibari",
}

_CKPT_REALISM_PATTERNS = re.compile(
    r"\b(real|realism|realistic|photo|photoreal|photorealistic|photography|raw|35mm|dslr|film|"
    r"analog|lifelike|skin[-_ ]?texture|hyperreal|cyberrealistic|vividlense|juggernaut|"
    r"epicrealism|pony[-_ ]?real|real[-_ ]?vis|cosplay[-_ ]?real|portrait[-_ ]?photo)\b",
    re.I,
)
_CKPT_25D_PATTERNS = re.compile(
    r"\b(2\.5d|25d|semi[-_ ]?real|semireal|semi[-_ ]?realistic|3d|3dcg|cgi|blender|unreal|"
    r"octane|digital[-_ ]?painting|painterly|asian[-_ ]?mix|doll|figure|figurine|glossy|"
    r"mixreal|ilustmix|beretmix|bra[-_ ]?mix|chillout|majicmix|ghostmix|rev[-_ ]?animated|"
    r"faux[-_ ]?real|pseudo[-_ ]?real)\b",
    re.I,
)
_CKPT_TOON_PATTERNS = re.compile(
    r"\b(toon|cartoon|western|comic|comics|disney|pixar|dreamworks|cel[-_ ]?toon|chibi|"
    r"flat[-_ ]?2d|vector|furry[-_ ]?toon|rubberhose|animated[-_ ]?series|saturday[-_ ]?morning|"
    r"graphic[-_ ]?novel|caricature|retro[-_ ]?toon)\b",
    re.I,
)
_CKPT_ANIME_PATTERNS = re.compile(
    r"\b(anime|manga|illustrious|noob|noobai|hassaku|wai|cel[-_ ]?shad|2d|japanese|"
    r"light[-_ ]?novel|vn|visual[-_ ]?novel|galge|bishoujo|lineart|moe|kawaii|animagine)\b",
    re.I,
)

_META_REFUSAL_RE = re.compile(
    r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b)",
    re.I,
)


def _strip_html(raw: Any) -> str:
    if not raw:
        return ""
    s = re.sub(r"<\s*br\s*/?>", " ", str(raw), flags=re.I)
    s = re.sub(r"</\s*(?:p|div|li|h[1-6]|tr)\s*>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = _html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _stem_for_sidecar(rel_path: str) -> str:
    """Return lowercase '<dir>/<stem>' stripped of known model or sidecar suffixes."""
    p = str(rel_path or "").replace("\\", "/").lstrip("/")
    for ext in (".cm-info.json", ".civitai.info", ".json", ".safetensors", ".ckpt", ".pt"):
        if p.lower().endswith(ext):
            return p[:-len(ext)].lower()
    return p.rsplit(".", 1)[0].lower() if "." in p else p.lower()


def _load_state() -> dict[str, Any]:
    try:
        if STATE_FILE.is_file():
            d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return {
                    "initialized": bool(d.get("initialized")),
                    "auto_classify_new": bool(d.get("auto_classify_new", True)),
                    "seen_models": list(d.get("seen_models") or []),
                    "last_run": d.get("last_run") if isinstance(d.get("last_run"), dict) else None,
                    "last_auto_moves": list(d.get("last_auto_moves") or [])[-40:],
                }
    except Exception:
        pass
    return {
        "initialized": False,
        "auto_classify_new": True,
        "seen_models": [],
        "last_run": None,
        "last_auto_moves": [],
    }


def _save_state(st: dict[str, Any]) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except Exception:
        pass


def _remote_base_url() -> tuple[str, bool]:
    import comfy_tools
    cfg = comfy_tools.remote_comfy_get_config()
    url = comfy_tools._norm_comfy_url(cfg.get("url") or "")
    return url, bool(cfg.get("enabled", True) and url)


def _probe_remote_move_supported(base_url: str, force: bool = False) -> bool:
    """Check whether the 5070 Ti host exposes POST /sm-api/models/move (cached 60s)."""
    now = time.time()
    if (not force) and _MOVE_PROBE_CACHE["url"] == base_url and (now - _MOVE_PROBE_CACHE["ts"]) < 60.0:
        return bool(_MOVE_PROBE_CACHE["supported"])
    supported = False
    try:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/sm-api/models/move",
            data=b"{}",
            headers={"Content-Type": "application/json", "User-Agent": "LM-Runner/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as r:
            supported = (getattr(r, "status", 200) < 400)
    except urllib.error.HTTPError as he:
        # 400/422 means endpoint EXISTS and rejected empty {} payload; 404/405 means not implemented
        supported = he.code in (400, 422)
    except Exception:
        supported = False
    _MOVE_PROBE_CACHE.update({"ts": now, "url": base_url, "supported": supported})
    return supported


def _fetch_remote_extra_folders(base_url: str) -> list[str]:
    """Fetch empty & populated folders from optional GET /sm-api/models/folders endpoint."""
    try:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/sm-api/models/folders",
            headers={"User-Agent": "LM-Runner/1.0"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        raw = d.get("folders") if isinstance(d, dict) else (d if isinstance(d, list) else [])
        out = []
        for f in (raw or []):
            s = str(f or "").replace("\\", "/").strip("/")
            if s and ".." not in s:
                out.append(s)
        return out
    except Exception:
        return []


def discover_remote_catalog(base_url: str, timeout: float = 12.0) -> dict[str, Any]:
    """Discover existing immediate subfolders and unfiled root models on the 5070 Ti."""
    m_url = base_url.rstrip("/") + "/sm-api/models/manifest"
    req = urllib.request.Request(m_url, headers={"User-Agent": "LM-Runner/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", errors="replace"))
    files = d.get("files") if isinstance(d, dict) and isinstance(d.get("files"), list) else []

    folder_set: set[str] = set()
    for f in (d.get("folders") if isinstance(d, dict) and isinstance(d.get("folders"), list) else []):
        s = str(f or "").replace("\\", "/").strip("/")
        if s and ".." not in s:
            folder_set.add(s)
    for f in _fetch_remote_extra_folders(base_url):
        folder_set.add(f)

    sidecars_by_key: dict[str, list[str]] = {}
    all_model_paths: list[str] = []
    for item in files:
        rel = str((item.get("path") if isinstance(item, dict) else item) or "").replace("\\", "/").lstrip("/")
        if not rel or ".." in rel:
            continue
        low = rel.lower()
        if not low.startswith(("lora/", "stablediffusion/")):
            continue
        if "/" in rel:
            folder_set.add(rel.rsplit("/", 1)[0])
        if low.endswith(_SIDECAR_EXTS):
            sk = _stem_for_sidecar(rel)
            sidecars_by_key.setdefault(sk, []).append(rel)
        elif low.endswith(_MODEL_EXTS):
            all_model_paths.append(rel)

    def _immediate_subfolders(root_prefix: str) -> list[str]:
        rp_low = root_prefix.lower().rstrip("/") + "/"
        subs: set[str] = set()
        for f in folder_set:
            if f.lower().startswith(rp_low):
                rest = f[len(rp_low):]
                first = rest.split("/", 1)[0].strip()
                if first:
                    subs.add(first)
        return sorted(subs, key=lambda x: x.lower())

    def _unfiled_in(root_prefix: str, category: str) -> list[dict[str, Any]]:
        rp_low = root_prefix.lower().rstrip("/") + "/"
        out = []
        for mp in sorted(all_model_paths, key=lambda x: x.lower()):
            if not mp.lower().startswith(rp_low):
                continue
            rest = mp[len(rp_low):]
            if "/" in rest:
                continue  # Already inside a user subfolder
            sk = _stem_for_sidecar(mp)
            out.append({
                "src": mp,
                "name": rest,
                "stem": Path(rest).stem,
                "root": root_prefix,
                "category": category,
                "sidecars": sorted(sidecars_by_key.get(sk, [])),
            })
        return out

    lora_folders = _immediate_subfolders("Lora/Illustrious")
    ckpt_folders = _immediate_subfolders("StableDiffusion/Illustrious")
    unfiled_loras = _unfiled_in("Lora/Illustrious", "loras")
    unfiled_ckpts = _unfiled_in("StableDiffusion/Illustrious", "checkpoints")
    move_supported = _probe_remote_move_supported(base_url)

    return {
        "ok": True,
        "target": "remote",
        "base_url": base_url,
        "move_supported": move_supported,
        "folders": {
            "loras": lora_folders,
            "checkpoints": ckpt_folders,
        },
        "roots": {
            "loras": "Lora/Illustrious",
            "checkpoints": "StableDiffusion/Illustrious",
        },
        "unfiled": {
            "loras": unfiled_loras,
            "checkpoints": unfiled_ckpts,
        },
        "all_models": sorted(all_model_paths),
    }


def discover_local_catalog() -> dict[str, Any]:
    """Discover local ComfyUI models/loras and models/checkpoints subfolders and unfiled root files."""
    import comfy_tools
    loras_base = comfy_tools.COMFY_DIR / "models" / "loras"
    ckpts_base = comfy_tools.COMFY_DIR / "models" / "checkpoints"

    # Prefer Illustrious subfolder if present, otherwise use base folder directly
    lora_root = (loras_base / "Illustrious") if (loras_base / "Illustrious").is_dir() else loras_base
    ckpt_root = (ckpts_base / "Illustrious") if (ckpts_base / "Illustrious").is_dir() else ckpts_base

    def _scan_root(root_dir: Path, category: str) -> tuple[list[str], list[dict[str, Any]], list[str]]:
        if not root_dir.is_dir():
            return [], [], []
        folders = sorted([p.name for p in root_dir.iterdir() if p.is_dir() and not p.name.startswith(".")], key=str.lower)
        unfiled = []
        all_m = []
        for p in sorted(root_dir.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file():
                continue
            low = p.name.lower()
            if not low.endswith(_MODEL_EXTS):
                continue
            rel = p.relative_to(comfy_tools.COMFY_DIR / "models").as_posix()
            all_m.append(rel)
            stem = p.stem
            sidecars = []
            for sc_ext in _SIDECAR_EXTS:
                sp = root_dir / (stem + sc_ext)
                if sp.is_file():
                    sidecars.append(sp.relative_to(comfy_tools.COMFY_DIR / "models").as_posix())
            unfiled.append({
                "src": rel,
                "name": p.name,
                "stem": stem,
                "root": root_dir.relative_to(comfy_tools.COMFY_DIR / "models").as_posix(),
                "category": category,
                "sidecars": sidecars,
            })
        for sub in root_dir.rglob("*"):
            if sub.is_file() and sub.name.lower().endswith(_MODEL_EXTS):
                rel = sub.relative_to(comfy_tools.COMFY_DIR / "models").as_posix()
                if rel not in all_m:
                    all_m.append(rel)
        return folders, unfiled, sorted(all_m)

    lf, ul, al = _scan_root(lora_root, "loras")
    cf, uc, ac = _scan_root(ckpt_root, "checkpoints")
    return {
        "ok": True,
        "target": "local",
        "base_url": str(comfy_tools.COMFY_DIR / "models"),
        "move_supported": True,
        "folders": {"loras": lf, "checkpoints": cf},
        "roots": {
            "loras": lora_root.relative_to(comfy_tools.COMFY_DIR / "models").as_posix() if lora_root.is_dir() else "loras",
            "checkpoints": ckpt_root.relative_to(comfy_tools.COMFY_DIR / "models").as_posix() if ckpt_root.is_dir() else "checkpoints",
        },
        "unfiled": {"loras": ul, "checkpoints": uc},
        "all_models": sorted(set(al + ac)),
    }


def _parse_sidecar_json(obj: dict[str, Any], meta: dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return
    if obj.get("ModelName") and not meta["model_name"]:
        meta["model_name"] = str(obj["ModelName"]).strip()
    if obj.get("ModelType") and not meta["model_type"]:
        meta["model_type"] = str(obj["ModelType"]).strip()
    if obj.get("BaseModel") and not meta["base_model"]:
        meta["base_model"] = str(obj["BaseModel"]).strip()
    elif obj.get("sd version") and not meta["base_model"]:
        meta["base_model"] = str(obj["sd version"]).strip()
    if obj.get("Nsfw") is True:
        meta["nsfw"] = True
    desc = obj.get("ModelDescription") or obj.get("description") or obj.get("Description") or ""
    if desc:
        cleaned = _strip_html(desc)
        if cleaned and len(cleaned) > len(meta["description"]):
            meta["description"] = cleaned[:800]
    for tk in ("Tags", "tags"):
        tv = obj.get(tk)
        if isinstance(tv, list):
            for t in tv:
                ts = str(t or "").strip().lower()
                if ts and ts not in meta["tags"]:
                    meta["tags"].append(ts)
    for wk in ("TrainedWords", "trainedWords"):
        wv = obj.get(wk)
        if isinstance(wv, list):
            for w in wv:
                ws = str(w or "").strip()
                if ws and ws not in meta["trained_words"]:
                    meta["trained_words"].append(ws)
    if obj.get("activation text"):
        act = str(obj["activation text"]).strip()
        if act and act not in meta["trained_words"]:
            meta["trained_words"].append(act)


def _fetch_item_metadata(item: dict[str, Any], target: str, base_url: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "model_name": "",
        "model_type": "",
        "base_model": "",
        "nsfw": False,
        "tags": [],
        "trained_words": [],
        "description": "",
        "has_sidecar": False,
    }
    sidecars = item.get("sidecars") or []
    # Prefer .cm-info.json first (richest Stability Matrix metadata)
    ordered = sorted(sidecars, key=lambda x: (0 if x.lower().endswith(".cm-info.json") else (1 if x.lower().endswith(".civitai.info") else 2)))
    for sp in ordered[:2]:
        try:
            if target == "remote":
                u = base_url.rstrip("/") + "/sm-models/" + urllib.parse.quote(sp, safe="/")
                req = urllib.request.Request(u, headers={"User-Agent": "LM-Runner/1.0"})
                with urllib.request.urlopen(req, timeout=8.0) as r:
                    raw = r.read(1024 * 1024).decode("utf-8", errors="replace")
            else:
                import comfy_tools
                raw = (comfy_tools.COMFY_DIR / "models" / sp).read_text(encoding="utf-8", errors="replace")
            obj = json.loads(raw)
            _parse_sidecar_json(obj, meta)
            meta["has_sidecar"] = True
        except Exception:
            continue

    # Merge any cached CivitAI guide from model_guide_tools
    try:
        import model_guide_tools
        gid = item["src"]
        if item["category"] == "loras" and gid.lower().startswith("lora/"):
            gid = gid[5:]
        elif item["category"] == "checkpoints" and gid.lower().startswith("stablediffusion/"):
            gid = gid[16:]
        g = model_guide_tools.get_cached_guide(item["category"], gid)
        if isinstance(g, dict):
            if g.get("title") and not meta["model_name"]:
                meta["model_name"] = str(g["title"]).strip()
            if g.get("base_model") and not meta["base_model"]:
                meta["base_model"] = str(g["base_model"]).strip()
            for tw in (g.get("trigger_words") or [])[:12]:
                ts = str(tw or "").strip()
                if ts and ts not in meta["trained_words"]:
                    meta["trained_words"].append(ts)
            if g.get("director_brief") and not meta["description"]:
                meta["description"] = str(g["director_brief"])[:400]
    except Exception:
        pass
    return meta


def _folder_tokens(folder_name: str) -> list[str]:
    stop = {"the", "and", "for", "with", "misc", "other", "general", "concepts", "styles", "modifiers"}
    toks = [t for t in re.split(r"[^a-z0-9.]+", folder_name.lower()) if len(t) >= 3 and t not in stop]
    return toks


def _find_folder(folders: list[str], *candidates: str) -> str | None:
    low_map = {f.lower(): f for f in folders}
    for c in candidates:
        if c.lower() in low_map:
            return low_map[c.lower()]
    for c in candidates:
        cl = c.lower()
        for f in folders:
            if cl in f.lower():
                return f
    return None


def classify_item(category: str, filename: str, meta: dict[str, Any], folders: list[str]) -> dict[str, Any]:
    """Deterministically score a model against the dynamically discovered subfolder list."""
    if not folders:
        return {"dest_folder": "", "confidence": "low", "reason": "No subfolders exist yet", "score_gap": 0.0}

    stem = Path(filename).stem
    name_blob = f"{stem} {meta.get('model_name') or ''}".lower()
    tags_set = {str(t).strip().lower() for t in (meta.get("tags") or []) if str(t).strip()}
    tw_blob = " ".join(str(x) for x in (meta.get("trained_words") or [])[:12]).lower()
    desc_blob = str(meta.get("description") or "").lower()[:600]
    full_blob = f"{name_blob} {' '.join(tags_set)} {tw_blob} {desc_blob}"
    nsfw_flag = bool(meta.get("nsfw"))

    scores: dict[str, float] = {f: 0.0 for f in folders}
    reasons: dict[str, list[str]] = {f: [] for f in folders}

    def _add(f: str | None, pts: float, why: str) -> None:
        if not f or f not in scores:
            return
        scores[f] += pts
        if why and why not in reasons[f]:
            reasons[f].append(why)

    # Generic token affinity for ANY user-created subfolder (e.g. Characters, Clothing, Poses, Mecha, Furry)
    for f in folders:
        toks = _folder_tokens(f)
        if not toks:
            continue
        for tok in toks:
            if tok in tags_set:
                _add(f, 2.2, f"tag '{tok}'")
            elif re.search(rf"\b{re.escape(tok)}s?\b", name_blob):
                _add(f, 2.0, f"name '{tok}'")
            elif len(tok) >= 4 and re.search(rf"\b{re.escape(tok)}s?\b", desc_blob):
                _add(f, 0.7, f"desc '{tok}'")

    if category == "loras":
        f_qual = _find_folder(folders, "Quality Modifiers", "Quality", "Modifiers", "Utilities", "Utility", "Detailers", "Sliders")
        f_art = _find_folder(folders, "Artist Styles", "Artists", "Styles", "Style")
        f_nsfw = _find_folder(folders, "NSFW Concepts", "NSFW")
        f_sfw = _find_folder(folders, "SFW Concepts", "SFW", "Concepts")

        # 1. Quality / utility / slider LoRAs
        q_name_hits = len(_QUALITY_MOD_PATTERNS.findall(name_blob))
        q_tag_hits = len(tags_set & _QUALITY_MOD_TAGS)
        if q_name_hits:
            _add(f_qual, 3.2 + min(2.0, q_name_hits * 0.8), "quality/utility keyword")
        if q_tag_hits:
            _add(f_qual, 1.8 + min(2.0, q_tag_hits * 0.7), "quality/modifier tag")

        # 2. Artist / Style LoRAs (takes priority over generic Nsfw=true preview flags unless explicit acts dominate)
        a_name_hits = len(_ARTIST_STYLE_PATTERNS.findall(name_blob))
        a_tag_hits = len(tags_set & _ARTIST_STYLE_TAGS)
        if a_tag_hits:
            _add(f_art, 3.8 + min(2.0, a_tag_hits * 0.8), f"style/artist tag ({', '.join(sorted(tags_set & _ARTIST_STYLE_TAGS)[:2])})")
        if a_name_hits:
            _add(f_art, 2.8 + min(1.5, a_name_hits * 0.6), "style/artist name")
        if re.search(r"\b(artist|artstyle|style)\b", desc_blob[:240]):
            _add(f_art, 1.2, "style description")

        # 3. NSFW Concepts
        nsfw_tag_hits = tags_set & _NSFW_EXPLICIT_TAGS
        nsfw_strong_hits = tags_set & _NSFW_STRONG_TAGS
        nsfw_name_hits = len(_NSFW_EXPLICIT_PATTERNS.findall(name_blob))
        nsfw_desc_hits = len(_NSFW_EXPLICIT_PATTERNS.findall(desc_blob[:300]))
        if nsfw_strong_hits:
            _add(f_nsfw, 5.5 + min(2.5, len(nsfw_strong_hits) * 0.8), f"explicit tag ({', '.join(sorted(nsfw_strong_hits)[:2])})")
        elif nsfw_tag_hits:
            _add(f_nsfw, 3.2 + min(2.0, len(nsfw_tag_hits) * 0.6), f"nsfw tag ({', '.join(sorted(nsfw_tag_hits)[:2])})")
        if nsfw_name_hits:
            _add(f_nsfw, 3.4 + min(2.0, nsfw_name_hits * 0.8), "explicit keyword in name")
        if nsfw_desc_hits:
            _add(f_nsfw, 1.2 + min(1.5, nsfw_desc_hits * 0.4), "explicit keyword in desc")
        if nsfw_flag:
            # Artist previews are frequently flagged Nsfw on CivitAI even when the LoRA is purely an art style
            _add(f_nsfw, 1.4 if (a_tag_hits or a_name_hits) else 2.8, "CivitAI Nsfw=true")

        # 4. SFW Concepts fallback
        if f_sfw:
            if (not nsfw_flag) and (not nsfw_name_hits) and (not nsfw_strong_hits):
                _add(f_sfw, 1.9, "SFW metadata")
            if ("concept" in tags_set or "character" in tags_set or "clothing" in tags_set) and (not nsfw_strong_hits) and (not nsfw_flag):
                _add(f_sfw, 1.8, "SFW concept/character tag")

    else:
        # Checkpoints (Realism / 2.5D / Toon / Anime + any custom subfolder)
        f_real = _find_folder(folders, "Realism", "Realistic", "Photo", "Photoreal")
        f_25d = _find_folder(folders, "2.5D", "25D", "Semi-Real", "SemiReal", "3D")
        f_toon = _find_folder(folders, "Toon", "Cartoon", "Comic", "Western")
        f_anime = _find_folder(folders, "Anime", "2D", "Illustration")

        r_name = len(_CKPT_REALISM_PATTERNS.findall(name_blob))
        r_desc = len(_CKPT_REALISM_PATTERNS.findall(full_blob))
        d25_name = len(_CKPT_25D_PATTERNS.findall(name_blob))
        d25_desc = len(_CKPT_25D_PATTERNS.findall(full_blob))
        t_name = len(_CKPT_TOON_PATTERNS.findall(name_blob))
        t_desc = len(_CKPT_TOON_PATTERNS.findall(full_blob))
        a_name = len(_CKPT_ANIME_PATTERNS.findall(name_blob))
        a_desc = len(_CKPT_ANIME_PATTERNS.findall(full_blob))

        if "realistic" in tags_set or "photorealistic" in tags_set or "realism" in tags_set or "photo" in tags_set:
            _add(f_real, 3.6, "realism tag")
        if r_name:
            _add(f_real, 3.2 + min(2.0, r_name * 0.6), "realism name")
        elif r_desc >= 2:
            _add(f_real, 1.8 + min(1.5, r_desc * 0.3), "realism desc")

        if "2.5d" in tags_set or "3d" in tags_set or "semi-realistic" in tags_set or "semirealistic" in tags_set:
            _add(f_25d, 4.2, "2.5D/3D tag")
        if d25_name:
            _add(f_25d, 3.8 + min(2.0, d25_name * 0.6), "2.5D/3D name")
        elif d25_desc >= 2:
            _add(f_25d, 2.0 + min(1.5, d25_desc * 0.3), "2.5D/3D desc")

        if "toon" in tags_set or "cartoon" in tags_set or "comic" in tags_set or "western" in tags_set:
            _add(f_toon, 4.2, "toon/cartoon tag")
        if t_name:
            _add(f_toon, 4.0 + min(2.0, t_name * 0.6), "toon/cartoon name")
        elif t_desc >= 2:
            _add(f_toon, 2.0 + min(1.2, t_desc * 0.3), "toon/cartoon desc")

        if "anime" in tags_set or "manga" in tags_set or "illustration" in tags_set:
            _add(f_anime, 3.0, "anime tag")
        if a_name:
            _add(f_anime, 2.2 + min(1.5, a_name * 0.4), "anime name")
        elif a_desc >= 1:
            _add(f_anime, 1.0 + min(1.2, a_desc * 0.2), "anime desc")

        # Gentle default for Illustrious checkpoints when no stronger 2.5D/Realism/Toon signal exists
        if f_anime and max(scores.values()) <= 0.5:
            _add(f_anime, 1.2, "default Illustrious anime checkpoint")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_f, best_s = ranked[0]
    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
    gap = round(best_s - second_s, 2)

    if best_s >= 3.8 and gap >= 1.4:
        conf = "high"
    elif best_s >= 2.0 and gap >= 0.6:
        conf = "medium"
    else:
        conf = "low"

    why_list = reasons.get(best_f) or []
    reason_str = ", ".join(why_list[:3]) if why_list else ("fallback subfolder" if not meta.get("has_sidecar") else "weak signal")
    return {
        "dest_folder": best_f,
        "confidence": conf,
        "reason": reason_str,
        "score_gap": gap,
    }


def _llm_refine_batch(items: list[dict[str, Any]], folders: list[str], category: str) -> dict[str, tuple[str, str]]:
    """Ask the active local LLM to classify ambiguous low/medium-confidence items into exact folders."""
    if not items or not folders:
        return {}
    folder_set_low = {f.lower(): f for f in folders}
    compact_rows = []
    for i, it in enumerate(items):
        compact_rows.append({
            "i": i,
            "file": it["name"],
            "title": it.get("model_name") or "",
            "nsfw": bool(it.get("nsfw")),
            "tags": (it.get("tags") or [])[:8],
            "triggers": (it.get("trained_words") or [])[:5],
            "desc": str(it.get("description") or "")[:180],
            "guess": it["dest_folder"],
        })
    sys_msg = (
        f"You classify Stable Diffusion / Illustrious {'LoRAs' if category == 'loras' else 'checkpoints'} into the user's exact subfolders.\n"
        f"ALLOWED FOLDERS (pick EXACT string): {json.dumps(folders)}\n"
        "Rules:\n"
        "- For LoRAs: put enhancers/sliders/detailers/lighting/hand-fixes in Quality Modifiers; art/artist styles in Artist Styles (even if preview images are flagged NSFW); explicit sexual/anatomical/fetish/lingerie concepts in NSFW Concepts; non-explicit characters/outfits/objects/concepts in SFW Concepts.\n"
        "- For checkpoints: pick Realism (photorealistic), 2.5D (semi-real/3DCG/doll-like), Toon (western/cartoon/comic), or Anime (2D illustration/anime).\n"
        "- Return ONLY a JSON array of objects: [{\"i\":0,\"folder\":\"<exact folder>\",\"reason\":\"<short 3-6 words>\"}, ...]."
    )
    body = json.dumps({
        "model": "local",
        "temperature": 0.1,
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps(compact_rows, ensure_ascii=False)},
        ],
    }).encode("utf-8")
    try:
        req = urllib.request.Request(
            f"{_LLM_BASE}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=28.0) as r:
            res = json.loads(r.read().decode("utf-8", errors="replace"))
        txt = (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if not txt or _META_REFUSAL_RE.match(txt):
            return {}
        # Strip optional markdown fences or <think> blocks
        txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
        m = re.search(r"\[[\s\S]*\]", txt)
        if not m:
            return {}
        arr = json.loads(m.group(0))
        out: dict[str, tuple[str, str]] = {}
        for row in arr:
            if not isinstance(row, dict):
                continue
            idx = row.get("i")
            if not isinstance(idx, int) or idx < 0 or idx >= len(items):
                continue
            fl = str(row.get("folder") or "").strip().lower()
            exact_f = folder_set_low.get(fl)
            if exact_f:
                why = str(row.get("reason") or "LLM refined").strip()[:80]
                out[items[idx]["src"]] = (exact_f, why)
        return out
    except Exception:
        return {}


def get_status(target: str = "local") -> dict[str, Any]:
    """Return discovered folders, unfiled counts, move endpoint support, and auto-scan state."""
    st = _load_state()
    if target == "local":
        cat = discover_local_catalog()
    else:
        url, enabled = _remote_base_url()
        if not enabled:
            return {
                "ok": False,
                "online": False,
                "error": "Remote 5070 Ti peer is disabled or unconfigured.",
                "auto_classify_new": st["auto_classify_new"],
                "last_run": st["last_run"],
                "last_auto_moves": st["last_auto_moves"],
            }
        try:
            cat = discover_remote_catalog(url, timeout=8.0)
        except Exception as e:
            return {
                "ok": False,
                "online": False,
                "error": f"Could not reach {url}: {e}",
                "auto_classify_new": st["auto_classify_new"],
                "last_run": st["last_run"],
                "last_auto_moves": st["last_auto_moves"],
            }
    return {
        "ok": True,
        "online": True,
        "target": cat["target"],
        "base_url": cat["base_url"],
        "move_supported": cat["move_supported"],
        "folders": cat["folders"],
        "roots": cat["roots"],
        "unfiled_counts": {
            "loras": len(cat["unfiled"]["loras"]),
            "checkpoints": len(cat["unfiled"]["checkpoints"]),
        },
        "auto_classify_new": st["auto_classify_new"],
        "initialized": st["initialized"],
        "last_run": st["last_run"],
        "last_auto_moves": st["last_auto_moves"][-15:],
    }


def set_auto_classify(enabled: bool) -> dict[str, Any]:
    with _STATE_LOCK:
        st = _load_state()
        st["auto_classify_new"] = bool(enabled)
        _save_state(st)
    return {"ok": True, "auto_classify_new": bool(enabled)}


def _update_guide_path_after_move(category: str, old_src: str, new_src: str) -> None:
    """Best-effort update of model_guide_tools index entry after a file move."""
    try:
        import model_guide_tools
        def _strip_cat(p: str) -> str:
            s = str(p or "").replace("\\", "/").lstrip("/")
            if category == "loras" and s.lower().startswith("lora/"):
                return s[5:]
            if category == "checkpoints" and s.lower().startswith("stablediffusion/"):
                return s[16:]
            return s
        old_id = _strip_cat(old_src)
        new_id = _strip_cat(new_src)
        old_key = model_guide_tools._cache_key(category, old_id)
        new_key = model_guide_tools._cache_key(category, new_id)
        with model_guide_tools._INDEX_LOCK:
            idx = model_guide_tools._load_index()
            if old_key in idx:
                rec = dict(idx.pop(old_key))
                rec["model_id"] = new_id
                idx[new_key] = rec
                model_guide_tools._save_index(idx)
    except Exception:
        pass


def apply_moves(moves: list[dict[str, Any]], target: str = "remote", base_url: str | None = None) -> dict[str, Any]:
    """Execute model (+ sidecar) moves on remote 5070 Ti (POST /sm-api/models/move) or local Z13."""
    if not moves:
        return {"ok": True, "moved": [], "errors": [], "move_supported": True}

    moved: list[dict[str, Any]] = []
    errors: list[str] = []
    move_supported = True

    if target == "remote":
        url = base_url
        if not url:
            url, enabled = _remote_base_url()
            if not enabled:
                return {"ok": False, "moved": [], "errors": ["Remote 5070 Ti offline or disabled."], "move_supported": False}
        for mv in moves:
            src = str(mv.get("src") or "").replace("\\", "/").lstrip("/")
            dest_dir = str(mv.get("dest_dir") or "").replace("\\", "/").strip("/")
            cat = str(mv.get("category") or ("loras" if src.lower().startswith("lora/") else "checkpoints"))
            if not src or not dest_dir or ".." in src or ".." in dest_dir:
                errors.append(f"Invalid move path: {src} -> {dest_dir}")
                continue
            if not src.lower().startswith(("lora/", "stablediffusion/")) or not dest_dir.lower().startswith(("lora/", "stablediffusion/")):
                errors.append(f"Refused path outside Lora/ or StableDiffusion/: {src} -> {dest_dir}")
                continue
            payload = json.dumps({"src": src, "dest_dir": dest_dir, "include_sidecars": True}).encode("utf-8")
            req = urllib.request.Request(
                url.rstrip("/") + "/sm-api/models/move",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "LM-Runner/1.0"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20.0) as r:
                    resp = json.loads(r.read().decode("utf-8", errors="replace"))
                new_src = str(resp.get("dest") or f"{dest_dir}/{src.rsplit('/', 1)[-1]}").replace("\\", "/").lstrip("/")
                moved.append({"src": src, "dest": new_src, "dest_dir": dest_dir, "category": cat, "sidecars": resp.get("moved_sidecars") or []})
                _update_guide_path_after_move(cat, src, new_src)
            except urllib.error.HTTPError as he:
                if he.code in (404, 405):
                    move_supported = False
                    errors.append(f"5070 Ti host does not expose POST /sm-api/models/move (HTTP {he.code}). Update init.py on the 5070 Ti PC.")
                    break
                body = ""
                try:
                    body = he.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                errors.append(f"{src}: HTTP {he.code} {body}")
            except Exception as e:
                errors.append(f"{src}: {type(e).__name__}: {e}")

        if moved:
            try:
                import comfy_tools
                with comfy_tools._SM_MODELS_LOCK:
                    comfy_tools._SM_MODELS_CACHE.update({"ts": 0.0, "data": None})
            except Exception:
                pass
            with _STATE_LOCK:
                st = _load_state()
                seen = set(st.get("seen_models") or [])
                for mv_rec in moved:
                    seen.discard(mv_rec["src"])
                    seen.add(mv_rec["dest"])
                st["seen_models"] = sorted(seen)
                _save_state(st)
    else:
        import comfy_tools
        models_root = (comfy_tools.COMFY_DIR / "models").resolve()
        for mv in moves:
            src_rel = str(mv.get("src") or "").replace("\\", "/").lstrip("/")
            dest_dir_rel = str(mv.get("dest_dir") or "").replace("\\", "/").strip("/")
            cat = str(mv.get("category") or ("loras" if src_rel.lower().startswith("loras/") else "checkpoints"))
            if not src_rel or not dest_dir_rel or ".." in src_rel or ".." in dest_dir_rel:
                errors.append(f"Invalid local move path: {src_rel} -> {dest_dir_rel}")
                continue
            src_p = (models_root / src_rel).resolve()
            dest_dir_p = (models_root / dest_dir_rel).resolve()
            if models_root not in src_p.parents or models_root not in dest_dir_p.parents:
                errors.append(f"Path escape refused: {src_rel}")
                continue
            if not src_p.is_file():
                errors.append(f"Not found: {src_rel}")
                continue
            if not dest_dir_p.is_dir():
                errors.append(f"Destination folder does not exist: {dest_dir_rel}")
                continue
            dst_p = dest_dir_p / src_p.name
            if dst_p.exists():
                errors.append(f"Destination already exists: {dest_dir_rel}/{src_p.name}")
                continue
            try:
                shutil.move(str(src_p), str(dst_p))
                moved_sc = []
                for sc_ext in _SIDECAR_EXTS:
                    sp = src_p.parent / (src_p.stem + sc_ext)
                    if sp.is_file():
                        dp_sc = dest_dir_p / sp.name
                        if not dp_sc.exists():
                            shutil.move(str(sp), str(dp_sc))
                            moved_sc.append(sp.name)
                new_rel = dst_p.relative_to(models_root).as_posix()
                moved.append({"src": src_rel, "dest": new_rel, "dest_dir": dest_dir_rel, "category": cat, "sidecars": moved_sc})
                _update_guide_path_after_move(cat, src_rel, new_rel)
            except Exception as e:
                errors.append(f"{src_rel}: {type(e).__name__}: {e}")

    return {
        "ok": len(moved) > 0 or (len(errors) == 0),
        "move_supported": move_supported,
        "moved": moved,
        "errors": errors,
    }


def run_classifier(
    mode: str = "audit",
    scope: str = "both",
    dry_run: bool = True,
    use_llm: bool = True,
    limit: int = 0,
    target: str = "remote",
    base_url: str | None = None,
) -> dict[str, Any]:
    """Scan unfiled models in generic root folders, classify into discovered user subfolders,
    and optionally execute moves when dry_run=False."""
    t0 = time.time()
    mode = str(mode or "audit").strip().lower()
    scope = str(scope or "both").strip().lower()
    if target == "local":
        cat = discover_local_catalog()
    else:
        url = base_url
        if not url:
            url, enabled = _remote_base_url()
            if not enabled:
                return {"ok": False, "error": "Remote 5070 Ti peer is disabled or unconfigured."}
        cat = discover_remote_catalog(url, timeout=14.0)

    st = _load_state()
    seen_set = set(st.get("seen_models") or [])
    all_models = cat.get("all_models") or []

    # First-time baseline snapshot when checking "new" mode: don't touch pre-existing files
    if mode == "new" and not st.get("initialized"):
        with _STATE_LOCK:
            st2 = _load_state()
            st2["initialized"] = True
            st2["seen_models"] = sorted(set(st2.get("seen_models") or []) | set(all_models))
            _save_state(st2)
        return {
            "ok": True,
            "mode": mode,
            "dry_run": dry_run,
            "initialized_baseline": True,
            "move_supported": cat["move_supported"],
            "folders": cat["folders"],
            "roots": cat["roots"],
            "total_unfiled": len(cat["unfiled"]["loras"]) + len(cat["unfiled"]["checkpoints"]),
            "proposals": [],
            "moved": [],
            "errors": [],
            "secs": round(time.time() - t0, 2),
        }

    candidates: list[dict[str, Any]] = []
    if scope in ("both", "loras", "lora"):
        candidates.extend(cat["unfiled"]["loras"])
    if scope in ("both", "checkpoints", "checkpoint", "ckpt"):
        candidates.extend(cat["unfiled"]["checkpoints"])

    if mode == "new":
        candidates = [c for c in candidates if c["src"] not in seen_set]

    total_unfiled = len(candidates)
    if limit and int(limit) > 0:
        candidates = candidates[:int(limit)]

    # Fetch sidecar metadata in parallel
    with ThreadPoolExecutor(max_workers=8) as ex:
        metas = list(ex.map(lambda it: _fetch_item_metadata(it, cat["target"], cat["base_url"]), candidates))

    proposals: list[dict[str, Any]] = []
    for it, meta in zip(candidates, metas):
        f_list = cat["folders"].get(it["category"]) or []
        cls = classify_item(it["category"], it["name"], meta, f_list)
        dest_dir = f"{it['root']}/{cls['dest_folder']}" if cls["dest_folder"] else ""
        proposals.append({
            "src": it["src"],
            "name": it["name"],
            "category": it["category"],
            "root": it["root"],
            "dest_dir": dest_dir,
            "dest_folder": cls["dest_folder"],
            "confidence": cls["confidence"],
            "reason": cls["reason"],
            "nsfw": bool(meta.get("nsfw")),
            "base_model": meta.get("base_model") or "",
            "model_name": meta.get("model_name") or "",
            "tags": (meta.get("tags") or [])[:8],
            "trained_words": (meta.get("trained_words") or [])[:6],
            "description": str(meta.get("description") or "")[:240],
            "has_sidecar": bool(meta.get("has_sidecar")),
            "sidecars_count": len(it.get("sidecars") or []),
            "llm_refined": False,
        })

    # Optional Stage 2 LLM tie-breaker for ambiguous items
    if use_llm and proposals:
        for cat_key in ("loras", "checkpoints"):
            f_list = cat["folders"].get(cat_key) or []
            ambig = [p for p in proposals if p["category"] == cat_key and p["confidence"] in ("low", "medium") and f_list]
            if not ambig:
                continue
            ambig = ambig[:48]
            for bi in range(0, len(ambig), 12):
                batch = ambig[bi:bi + 12]
                refined = _llm_refine_batch(batch, f_list, cat_key)
                for p in batch:
                    hit = refined.get(p["src"])
                    if hit:
                        new_f, new_why = hit
                        p["dest_folder"] = new_f
                        p["dest_dir"] = f"{p['root']}/{new_f}"
                        p["reason"] = f"LLM: {new_why}"
                        p["confidence"] = "medium" if p["confidence"] == "low" else "high"
                        p["llm_refined"] = True

    moved: list[dict[str, Any]] = []
    errors: list[str] = []
    move_supported = bool(cat["move_supported"])
    if (not dry_run) and proposals:
        valid_moves = [p for p in proposals if p.get("dest_dir")]
        if valid_moves:
            mv_res = apply_moves(valid_moves, target=cat["target"], base_url=cat["base_url"] if cat["target"] == "remote" else None)
            moved = mv_res.get("moved") or []
            errors = mv_res.get("errors") or []
            move_supported = bool(mv_res.get("move_supported", move_supported))

    secs = round(time.time() - t0, 2)
    with _STATE_LOCK:
        st_u = _load_state()
        if mode == "new":
            st_u["initialized"] = True
            seen_u = set(st_u.get("seen_models") or []) | set(all_models)
            for m_rec in moved:
                seen_u.discard(m_rec["src"])
                seen_u.add(m_rec["dest"])
            st_u["seen_models"] = sorted(seen_u)
            if moved:
                hist = list(st_u.get("last_auto_moves") or [])
                ts_now = int(time.time())
                for m_rec in moved:
                    hist.append({"ts": ts_now, "src": m_rec["src"], "dest": m_rec["dest"]})
                st_u["last_auto_moves"] = hist[-40:]
        st_u["last_run"] = {
            "ts": int(time.time()),
            "mode": mode,
            "scope": scope,
            "dry_run": bool(dry_run),
            "scanned": len(proposals),
            "moved": len(moved),
            "errors": len(errors),
            "secs": secs,
        }
        _save_state(st_u)

    return {
        "ok": True,
        "target": cat["target"],
        "mode": mode,
        "scope": scope,
        "dry_run": bool(dry_run),
        "move_supported": move_supported,
        "folders": cat["folders"],
        "roots": cat["roots"],
        "total_unfiled": total_unfiled,
        "proposals": proposals,
        "moved": moved,
        "errors": errors,
        "secs": secs,
    }


def maybe_trigger_auto_scan(debounce_secs: float = 45.0, target: str = "local") -> None:
    """Non-blocking debounced background scan for newly downloaded local Z13 models.
    (The remote 5070 Ti PC runs its own independent Rust Smart Sorter via sorter.rs.)"""
    if target != "local":
        return
    now = time.time()
    with _AUTO_SCAN_LOCK:
        if _AUTO_SCAN_STATE["running"] or (now - _AUTO_SCAN_STATE["last_ts"]) < debounce_secs:
            return
        _AUTO_SCAN_STATE["running"] = True
        _AUTO_SCAN_STATE["last_ts"] = now

    def _worker():
        try:
            st = _load_state()
            if not st.get("auto_classify_new", True):
                return
            cat = discover_local_catalog()
            folders = cat.get("folders") or {}
            if not folders.get("loras") and not folders.get("checkpoints"):
                return
            run_classifier(
                mode="new",
                scope="both",
                dry_run=False,
                use_llm=True,
                limit=20,
                target="local",
            )
        except Exception:
            pass
        finally:
            with _AUTO_SCAN_LOCK:
                _AUTO_SCAN_STATE["running"] = False

    threading.Thread(target=_worker, daemon=True).start()


# --- Track-Based CivitAI Listing-Type & True-Update Auditor ---
# Distinguishes pure numerical progression, multi-model packs, multi-architecture pages,
# AND hybrid pages that combine multiple models/architectures with numerical version lines.

_ARCH_TOKEN_RE = re.compile(
    r"^(?:il|ill|illustrious|xl|sdxl|pony|pdxl|noob|noobai|nai|flux|f1|f1d|flx|sd15|sd1\.?5|sd2|sd21|"
    r"sd3|sd35|anima|krea|krea2|wan|v15|beta|alpha|release|version|ver|rev|build|edition|final|mix|model|lora)$",
    re.I,
)
_VARIANT_TOKEN_RE = re.compile(
    r"^(?:[ab]|fp16|bf16|fp8|fp32|int8|q4|q5|q6|q8|lite|full|pruned|ema|baked|vae|novae|no[-_]?vae|clip|inpaint|turbo|lightning|dmd2|lcm)$",
    re.I,
)
_VER_NUM_RE = re.compile(r"(?:^|[\s_\-.])(?:v|ver|rev|r|t|b)?(\d+(?:\.\d+){0,2})(?:$|[\s_\-.])", re.I)


def _norm_arch_family(base_model: str) -> str:
    b = str(base_model or "").strip().lower()
    if not b:
        return "unknown"
    if "illustrious" in b:
        return "illustrious"
    if "noob" in b:
        return "noobai"
    if "pony" in b:
        return "pony"
    if "krea" in b:
        return "krea2"
    if "anima" in b:
        return "anima"
    if "flux" in b:
        return "flux"
    if "wan" in b:
        return "wan"
    if "sd 3" in b or "sd3" in b:
        return "sd3"
    if "sd 2" in b or "sd2" in b:
        return "sd21"
    if "sd 1" in b or "sd1" in b:
        return "sd15"
    if "sdxl" in b or "xl" in b:
        return "sdxl"
    return re.sub(r"[^a-z0-9]+", "_", b).strip("_") or "other"


def _parse_version_identity(ver_name: str, primary_file: str = "") -> dict[str, Any]:
    """Extract (version_tuple, variant_tag, sub_identity) from a CivitAI version name."""
    raw = str(ver_name or "").strip()
    if not raw and primary_file:
        raw = Path(primary_file).stem

    # Normalize separators for tokenization while keeping decimal versions intact
    s = re.sub(r"[()\[\]{},/\\|]+", " ", raw)
    # Split joined tags like "ILv18.0B" or "v18B" -> "IL v18.0 B"
    s = re.sub(r"(?<=[A-Za-z])(v\d+(?:\.\d+)*)", r" \1", s, flags=re.I)
    s = re.sub(r"(\bv\d+(?:\.\d+)*)([ab])\b", r"\1 \2", s, flags=re.I)
    # Tokenize on whitespace, underscores, hyphens
    raw_toks = [t for t in re.split(r"[\s_\-]+", s) if t]

    ver_tuple: tuple[int, ...] = ()
    variant_tags: list[str] = []
    core_toks: list[str] = []

    for i, tok in enumerate(raw_toks):
        tl = tok.lower()
        # Explicit version token: v18.0, v2.1, v3, rev2, t1, ver1.5, r1
        mv = re.fullmatch(r"(?:v|ver\.?|rev\.?|r|t)(\d+(?:\.\d+){0,2})", tl)
        if mv and not ver_tuple:
            parts = [int(x) for x in mv.group(1).split(".")]
            # Strip trailing zero padding only for comparison convenience? Keep canonical padded tuple inside compare helper
            ver_tuple = tuple(parts)
            continue
        # Bare decimal/integer version token (e.g. "18.0", "2.5", "11.1", or trailing "2")
        if not ver_tuple and re.fullmatch(r"\d+\.\d+(?:\.\d+)?", tl):
            ver_tuple = tuple(int(x) for x in tl.split("."))
            continue
        if not ver_tuple and re.fullmatch(r"\d{1,3}", tl) and (i == len(raw_toks) - 1 or (i > 0 and raw_toks[i - 1].lower() in ("v", "ver", "version", "rev", "r", "il", "xl", "pony", "noob", "flux"))):
            ver_tuple = (int(tl),)
            continue
        # Trailing standalone variant marker (e.g. "A"/"B" in "IL v18.0 A", "fp16", "bf16", "baked")
        if _VARIANT_TOKEN_RE.fullmatch(tl):
            if len(tl) == 1 and not ver_tuple:
                # Single-letter core name without a version number stays part of identity
                core_toks.append(tl)
            else:
                variant_tags.append(tl)
            continue
        # Strip pure architecture / boilerplate words
        if _ARCH_TOKEN_RE.fullmatch(tl):
            continue
        core_toks.append(tl)

    # Clean sub_identity: empty string means "main model unnamed / pure versioned release" (e.g. "v2.1", "IL v18.0 B")
    sub_id = "_".join(core_toks).strip("_")
    # Treat pure version-only leftovers like "1.0" as main model
    if re.fullmatch(r"[\d.]+", sub_id):
        sub_id = ""
    return {
        "raw": raw,
        "version_tuple": ver_tuple,
        "variant_tag": " ".join(variant_tags),
        "sub_identity": sub_id,
    }


def _cmp_ver_tuples(a: tuple[int, ...] | list[int], b: tuple[int, ...] | list[int]) -> int:
    """Compare numeric version tuples normalizing trailing zeros: (18,) == (18, 0) < (18, 1)."""
    if not a and not b:
        return 0
    ln = max(len(a), len(b))
    pa = list(a) + [0] * (ln - len(a))
    pb = list(b) + [0] * (ln - len(b))
    return (pa > pb) - (pa < pb)


def classify_civitai_listing(model_data: dict[str, Any]) -> dict[str, Any]:
    """Classify a CivitAI /api/v1/models/{id} response into orthogonal tracks:
      - single_version
      - numerical_progression
      - multi_model_pack
      - multi_architecture
      - hybrid_multi_and_numerical (BOTH multiple models/architectures AND numerical upgrades)
    """
    mid = model_data.get("id")
    mname = str(model_data.get("name") or "").strip()
    mtype = str(model_data.get("type") or "").strip()
    nsfw = bool(model_data.get("nsfw"))
    raw_vers = list(model_data.get("modelVersions") or [])

    # Build normalized version rows sorted newest-first by createdAt (falling back to API order)
    parsed_vers: list[dict[str, Any]] = []
    for idx, v in enumerate(raw_vers):
        if not isinstance(v, dict):
            continue
        vid = v.get("id")
        vname = str(v.get("name") or "").strip()
        bm = str(v.get("baseModel") or "").strip()
        created = str(v.get("createdAt") or "").strip()
        pfiles = [f.get("name") for f in (v.get("files") or []) if isinstance(f, dict) and f.get("type") in ("Model", "Archive", None) and f.get("name")]
        pfile = str(pfiles[0] or "") if pfiles else ""
        pid = _parse_version_identity(vname, primary_file=pfile)
        arch = _norm_arch_family(bm)
        parsed_vers.append({
            "version_id": vid,
            "name": vname,
            "base_model": bm,
            "arch_family": arch,
            "created_at": created,
            "primary_file": pfile,
            "version_tuple": list(pid["version_tuple"]),
            "variant_tag": pid["variant_tag"],
            "sub_identity": pid["sub_identity"],
            "api_order": idx,
        })

    # Sort newest-first by created_at (tie-break by api_order ascending)
    parsed_vers.sort(key=lambda x: (x["created_at"] or "", -x["api_order"]), reverse=True)

    # Group into tracks keyed by (arch_family, sub_identity)
    tracks_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pv in parsed_vers:
        tk = (pv["arch_family"], pv["sub_identity"])
        tracks_map.setdefault(tk, []).append(pv)

    # Determine canonical sub-identities & architectures
    sub_ids_nonempty = sorted({pv["sub_identity"] for pv in parsed_vers if pv["sub_identity"]})
    all_sub_ids = sorted({pv["sub_identity"] for pv in parsed_vers})
    archs = sorted({pv["arch_family"] for pv in parsed_vers if pv["arch_family"] != "unknown"})

    # Check if ANY individual (arch, sub_id) track progresses numerically (2+ distinct version tuples)
    track_has_num = False
    tracks_out: list[dict[str, Any]] = []
    for (arch, sub_id), tvers in tracks_map.items():
        uniq_vt: list[tuple[int, ...]] = []
        for tv in tvers:
            vt = tuple(tv["version_tuple"])
            if vt and not any(_cmp_ver_tuples(vt, ex) == 0 for ex in uniq_vt):
                uniq_vt.append(vt)
        is_num_track = len(uniq_vt) >= 2
        if is_num_track:
            track_has_num = True
        # Latest inside track: prefer highest version_tuple if numeric, else newest created_at
        if any(tv["version_tuple"] for tv in tvers):
            t_sorted = sorted(
                tvers,
                key=lambda x: (tuple(x["version_tuple"]) + (0,) * (4 - len(x["version_tuple"])), x["created_at"] or "", -x["api_order"]),
                reverse=True,
            )
        else:
            t_sorted = list(tvers)
        tracks_out.append({
            "arch_family": arch,
            "sub_identity": sub_id,
            "count": len(tvers),
            "is_numerical": is_num_track,
            "latest_version_id": t_sorted[0]["version_id"],
            "latest_name": t_sorted[0]["name"],
            "latest_created_at": t_sorted[0]["created_at"],
            "version_tuples": [list(vt) for vt in sorted(uniq_vt)],
        })

    # Also detect simple linear cross-arch migration (e.g. SimplePositiveXL: v1 SDXL -> v2 SDXL -> v3 Illustrious)
    has_multiple_models = len(sub_ids_nonempty) >= 2 or (len(sub_ids_nonempty) >= 1 and "" in all_sub_ids and len(all_sub_ids) >= 2)
    linear_migration = False
    if len(archs) >= 2 and not has_multiple_models:
        # Check if all numeric versions strictly advance with no overlapping version numbers across different archs
        ver_by_arch: dict[str, list[tuple[int, ...]]] = {}
        all_have_ver = all(bool(pv["version_tuple"]) for pv in parsed_vers)
        for pv in parsed_vers:
            ver_by_arch.setdefault(pv["arch_family"], []).append(tuple(pv["version_tuple"]))
        if all_have_ver:
            # Overlap check: do two archs share the same major/exact version (e.g. Pony v1.0 & Illustrious v1.0)?
            seen_vts: dict[tuple[int, ...], str] = {}
            overlap = False
            for pv in parsed_vers:
                vt = tuple(pv["version_tuple"])
                pad = tuple(list(vt) + [0] * (3 - len(vt)))
                if pad in seen_vts and seen_vts[pad] != pv["arch_family"]:
                    overlap = True
                    break
                seen_vts[pad] = pv["arch_family"]
            # Check chronological interleaving (A -> B -> A)
            seq_archs = [pv["arch_family"] for pv in parsed_vers]
            runs = []
            for a in seq_archs:
                if not runs or runs[-1] != a:
                    runs.append(a)
            interleaved = len(runs) > len(set(runs))
            if (not overlap) and (not interleaved):
                linear_migration = True

    has_multiple_architectures = len(archs) >= 2 and not linear_migration
    has_numerical_progression = track_has_num or (linear_migration and len(parsed_vers) >= 2)

    if len(parsed_vers) <= 1:
        listing_type = "single_version"
    elif has_numerical_progression and (has_multiple_models or has_multiple_architectures):
        listing_type = "hybrid_multi_and_numerical"
    elif has_multiple_models:
        listing_type = "multi_model_pack"
    elif has_multiple_architectures:
        listing_type = "multi_architecture"
    elif has_numerical_progression:
        listing_type = "numerical_progression"
    else:
        listing_type = "multi_model_pack"

    tracks_out.sort(key=lambda t: t.get("latest_created_at") or "", reverse=True)
    return {
        "model_id": mid,
        "model_name": mname,
        "model_type": mtype,
        "nsfw": nsfw,
        "listing_type": listing_type,
        "has_numerical_progression": bool(has_numerical_progression),
        "has_multiple_models": bool(has_multiple_models),
        "has_multiple_architectures": bool(has_multiple_architectures),
        "version_count": len(parsed_vers),
        "track_count": len(tracks_out),
        "architectures": archs,
        "sub_identities": sub_ids_nonempty,
        "tracks": tracks_out,
        "versions_summary": parsed_vers,
        "civitai_url": f"https://civitai.com/models/{mid}" if mid else "",
        "cached_at": int(time.time()),
    }


def evaluate_installed_update(installed: dict[str, Any], listing: dict[str, Any] | None) -> dict[str, Any]:
    """Compare a single installed model against its CivitAI listing using track-aware matching."""
    base_res = {
        "path": installed.get("path") or "",
        "name": installed.get("name") or "",
        "category": installed.get("category") or "",
        "model_id": installed.get("model_id"),
        "installed_version_id": installed.get("version_id"),
        "installed_version_name": installed.get("version_name") or "",
        "installed_base_model": installed.get("base_model") or "",
        "installed_arch": _norm_arch_family(installed.get("base_model") or ""),
        "installed_sub_identity": "",
        "listing_type": "no_civitai_page",
        "has_numerical_progression": False,
        "has_multiple_models": False,
        "has_multiple_architectures": False,
        "civitai_url": f"https://civitai.com/models/{installed['model_id']}" if installed.get("model_id") else "",
        "civitai_name": "",
        "version_count": 0,
        "update_status": "no_civitai_page",
        "is_real_update": False,
        "update_label": "No CivitAI page linked",
        "latest_matching_version": None,
        "latest_page_version": None,
        "other_newer_uploads": [],
    }
    if not listing or not isinstance(listing, dict) or not listing.get("versions_summary"):
        return base_res

    vers = list(listing["versions_summary"])
    inst_vid = installed.get("version_id")
    inst_row = None
    if inst_vid is not None:
        inst_row = next((v for v in vers if str(v.get("version_id")) == str(inst_vid)), None)
    if inst_row is None and installed.get("version_name"):
        inm = str(installed["version_name"]).strip().lower()
        iarch = _norm_arch_family(installed.get("base_model") or "")
        inst_row = next(
            (v for v in vers if v["name"].strip().lower() == inm and (iarch == "unknown" or v["arch_family"] == iarch)),
            None,
        )
    if inst_row is not None:
        i_arch = inst_row["arch_family"]
        i_sub = inst_row["sub_identity"]
        i_vt = tuple(inst_row["version_tuple"])
        i_created = inst_row["created_at"] or ""
        i_order = int(inst_row.get("api_order", 0))
    else:
        pid = _parse_version_identity(installed.get("version_name") or "", primary_file=installed.get("name") or "")
        i_arch = _norm_arch_family(installed.get("base_model") or "")
        i_sub = pid["sub_identity"]
        i_vt = tuple(pid["version_tuple"])
        i_created = ""
        i_order = 999999

    page_latest = vers[0]
    base_res.update({
        "model_id": listing.get("model_id") or base_res["model_id"],
        "installed_arch": i_arch,
        "installed_sub_identity": i_sub,
        "listing_type": listing.get("listing_type") or "single_version",
        "has_numerical_progression": bool(listing.get("has_numerical_progression")),
        "has_multiple_models": bool(listing.get("has_multiple_models")),
        "has_multiple_architectures": bool(listing.get("has_multiple_architectures")),
        "civitai_url": listing.get("civitai_url") or base_res["civitai_url"],
        "civitai_name": listing.get("model_name") or "",
        "version_count": int(listing.get("version_count") or len(vers)),
        "latest_page_version": {
            "version_id": page_latest["version_id"],
            "name": page_latest["name"],
            "base_model": page_latest["base_model"],
            "created_at": page_latest["created_at"][:10],
        },
    })

    # Collect versions in the EXACT SAME (arch_family, sub_identity) track
    same_track = [v for v in vers if v["arch_family"] == i_arch and v["sub_identity"] == i_sub]
    other_newer_arch = []
    other_newer_sib = []
    for v in vers:
        if inst_row is not None and str(v.get("version_id")) == str(inst_row.get("version_id")):
            continue
        is_newer_time = (
            (v["created_at"] or "") > i_created
            if (v["created_at"] and i_created)
            else int(v.get("api_order", 0)) < i_order
        )
        if not is_newer_time:
            continue
        if v["sub_identity"] == i_sub and v["arch_family"] != i_arch:
            other_newer_arch.append(v)
        elif v["sub_identity"] != i_sub:
            other_newer_sib.append(v)

    other_summary = [
        {"name": x["name"], "base_model": x["base_model"], "kind": ("other_arch" if x["sub_identity"] == i_sub else "sibling")}
        for x in (other_newer_arch + other_newer_sib)[:4]
    ]
    base_res["other_newer_uploads"] = other_summary

    # 1. Check same track for a genuine numerical upgrade or same-version variant
    higher_same: list[dict[str, Any]] = []
    same_ver_variants: list[dict[str, Any]] = []
    for v in same_track:
        if inst_row is not None and str(v.get("version_id")) == str(inst_row.get("version_id")):
            continue
        v_vt = tuple(v["version_tuple"])
        if i_vt and v_vt:
            cmp_r = _cmp_ver_tuples(v_vt, i_vt)
            if cmp_r > 0:
                higher_same.append(v)
            elif cmp_r == 0:
                same_ver_variants.append(v)
        else:
            is_newer_time = (
                (v["created_at"] or "") > i_created
                if (v["created_at"] and i_created)
                else int(v.get("api_order", 0)) < i_order
            )
            if is_newer_time:
                higher_same.append(v)

    if higher_same:
        higher_same.sort(
            key=lambda x: (tuple(x["version_tuple"]) + (0,) * (4 - len(x["version_tuple"])), x["created_at"] or "", -int(x.get("api_order", 0))),
            reverse=True,
        )
        best = higher_same[0]
        base_res.update({
            "update_status": "real_update",
            "is_real_update": True,
            "update_label": f"Update available: {best['name']}" + (f" (+{len(other_summary)} other)" if other_summary else ""),
            "latest_matching_version": {
                "version_id": best["version_id"],
                "name": best["name"],
                "base_model": best["base_model"],
                "created_at": best["created_at"][:10],
            },
        })
        return base_res

    if same_ver_variants and (other_newer_arch or other_newer_sib or (page_latest and str(page_latest.get("version_id")) != str(inst_vid))):
        # Only report same_version_variant when there's actually a sibling variant listed ahead of us
        if any(str(v.get("version_id")) == str(page_latest.get("version_id")) for v in same_ver_variants) or (not other_newer_arch and not other_newer_sib):
            var0 = same_ver_variants[0]
            base_res.update({
                "update_status": "same_version_variant",
                "is_real_update": False,
                "update_label": f"Same version variant on page: {var0['name']}",
                "latest_matching_version": {
                    "version_id": var0["version_id"],
                    "name": var0["name"],
                    "base_model": var0["base_model"],
                    "created_at": var0["created_at"][:10],
                },
            })
            return base_res

    if other_newer_arch and not other_newer_sib:
        a0 = other_newer_arch[0]
        archs_lbl = ", ".join(sorted({x["base_model"] or x["arch_family"] for x in other_newer_arch[:3]}))
        base_res.update({
            "update_status": "other_architecture_upload",
            "is_real_update": False,
            "update_label": f"Different arch only: {a0['name']} ({archs_lbl})",
        })
        return base_res

    if other_newer_sib:
        s0 = other_newer_sib[0]
        extra = f" (+{len(other_newer_sib) - 1} more)" if len(other_newer_sib) > 1 else ""
        if other_newer_arch:
            base_res.update({
                "update_status": "new_sibling_upload",
                "is_real_update": False,
                "update_label": f"Other pack/arch upload: {s0['name']}{extra}",
            })
        else:
            base_res.update({
                "update_status": "new_sibling_upload",
                "is_real_update": False,
                "update_label": f"Pack sibling upload: {s0['name']}{extra}",
            })
        return base_res

    base_res.update({
        "update_status": "up_to_date",
        "is_real_update": False,
        "update_label": "Up to date",
    })
    return base_res


def _load_update_audit_cache() -> dict[str, Any]:
    try:
        if UPDATE_AUDIT_FILE.is_file():
            d = json.loads(UPDATE_AUDIT_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {"checked_at": 0, "models_by_id": {}, "items": [], "summary": {}}


def _save_update_audit_cache(data: dict[str, Any]) -> None:
    try:
        UPDATE_AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = UPDATE_AUDIT_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(UPDATE_AUDIT_FILE)
    except Exception:
        pass


def get_cached_update_audit() -> dict[str, Any]:
    """Return the most recently persisted CivitAI listing-type & update audit without hitting network."""
    with _UPDATE_LOCK:
        d = _load_update_audit_cache()
    items = list(d.get("items") or [])
    return {
        "ok": True,
        "has_cache": bool(items),
        "checked_at": d.get("checked_at") or 0,
        "summary": d.get("summary") or {},
        "items": items,
    }


def audit_civitai_updates(
    scope: str = "all",
    force: bool = False,
    limit: int = 0,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Audit installed 5070 Ti models against CivitAI API to label listing types
    (including hybrid multi-model + numerical pages) and detect TRUE same-track updates."""
    import model_guide_tools
    t0 = time.time()
    url = base_url
    if not url:
        url, enabled = _remote_base_url()
        if not enabled:
            return {"ok": False, "error": "Remote 5070 Ti peer is offline or disabled."}

    m_url = url.rstrip("/") + "/sm-api/models/manifest"
    with urllib.request.urlopen(urllib.request.Request(m_url, headers={"User-Agent": "LM-Runner/1.0"}), timeout=14.0) as r:
        man = json.loads(r.read().decode("utf-8", errors="replace"))
    files = man.get("files") if isinstance(man, dict) and isinstance(man.get("files"), list) else []

    scope_l = str(scope or "all").strip().lower()
    want_prefixes = (
        ("lora/",) if scope_l in ("lora", "loras")
        else (("stablediffusion/",) if scope_l in ("ckpt", "checkpoint", "checkpoints")
              else (("embeddings/",) if scope_l in ("ti", "tis", "embedding", "embeddings")
                    else ("lora/", "stablediffusion/", "embeddings/")))
    )

    sidecars_by_key: dict[str, list[str]] = {}
    model_files: list[str] = []
    for item in files:
        rel = str((item.get("path") if isinstance(item, dict) else item) or "").replace("\\", "/").lstrip("/")
        if not rel or ".." in rel:
            continue
        low = rel.lower()
        if not low.startswith(want_prefixes):
            continue
        if low.endswith(_SIDECAR_EXTS):
            sidecars_by_key.setdefault(_stem_for_sidecar(rel), []).append(rel)
        elif low.endswith(_MODEL_EXTS):
            model_files.append(rel)

    model_files.sort(key=str.lower)
    total_scanned_pool = len(model_files)
    if limit and int(limit) > 0:
        model_files = model_files[:int(limit)]

    def _read_installed(mp: str) -> dict[str, Any]:
        low = mp.lower()
        cat = "loras" if low.startswith("lora/") else ("checkpoints" if low.startswith("stablediffusion/") else "embeddings")
        scs = sorted(
            sidecars_by_key.get(_stem_for_sidecar(mp), []),
            key=lambda x: (0 if x.lower().endswith(".cm-info.json") else (1 if x.lower().endswith(".civitai.info") else 2)),
        )
        mid = vid = None
        vname = bm = sha256 = ""
        for sp in scs[:2]:
            try:
                u = url.rstrip("/") + "/sm-models/" + urllib.parse.quote(sp, safe="/")
                obj = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "LM-Runner/1.0"}), timeout=8.0).read().decode("utf-8", errors="replace"))
                if not isinstance(obj, dict):
                    continue
                if mid is None and (obj.get("ModelId") or obj.get("modelId")):
                    mid = int(obj.get("ModelId") or obj.get("modelId"))
                if vid is None and (obj.get("VersionId") or obj.get("modelVersionId")):
                    vid = int(obj.get("VersionId") or obj.get("modelVersionId"))
                if not vname and obj.get("VersionName"):
                    vname = str(obj["VersionName"]).strip()
                if not bm and (obj.get("BaseModel") or obj.get("sd version")):
                    bm = str(obj.get("BaseModel") or obj.get("sd version")).strip()
                if not sha256:
                    hashes = obj.get("Hashes") if isinstance(obj.get("Hashes"), dict) else {}
                    sha256 = str(hashes.get("SHA256") or obj.get("sha256") or "").strip().upper()
            except Exception:
                continue
        return {
            "path": mp,
            "name": mp.rsplit("/", 1)[-1],
            "category": cat,
            "model_id": mid,
            "version_id": vid,
            "version_name": vname,
            "base_model": bm,
            "sha256": sha256,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        installed_list = list(ex.map(_read_installed, model_files))

    # Resolve missing ModelId via SHA256 lookup where available (polite small batch)
    with _UPDATE_LOCK:
        cache = _load_update_audit_cache()
    models_by_id: dict[str, dict[str, Any]] = dict(cache.get("models_by_id") or {})
    now = time.time()
    ttl = 6 * 3600.0

    need_hash = [x for x in installed_list if not x["model_id"] and x["sha256"]][:20]
    if need_hash:
        def _lookup_hash(inst: dict[str, Any]) -> None:
            data, _, _ = model_guide_tools._civitai_api_get(f"/api/v1/model-versions/by-hash/{inst['sha256']}", timeout=8.0)
            if isinstance(data, dict) and data.get("modelId"):
                inst["model_id"] = int(data["modelId"])
                if not inst["version_id"] and data.get("id"):
                    inst["version_id"] = int(data["id"])
                if not inst["base_model"] and data.get("baseModel"):
                    inst["base_model"] = str(data["baseModel"])
        with ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(_lookup_hash, need_hash))

    uniq_mids = sorted({int(x["model_id"]) for x in installed_list if x.get("model_id")})
    to_fetch = []
    for mid in uniq_mids:
        cached = models_by_id.get(str(mid))
        if (not force) and isinstance(cached, dict) and (now - float(cached.get("cached_at") or 0)) < ttl:
            continue
        to_fetch.append(mid)

    def _fetch_civit(mid: int) -> tuple[str, dict[str, Any] | None]:
        data, _, _ = model_guide_tools._civitai_api_get(f"/api/v1/models/{mid}", timeout=10.0)
        if not data or not isinstance(data, dict):
            return str(mid), None
        return str(mid), classify_civitai_listing(data)

    fetched_count = 0
    if to_fetch:
        with ThreadPoolExecutor(max_workers=4) as ex:
            for k, listing in ex.map(_fetch_civit, to_fetch):
                if listing is not None:
                    models_by_id[k] = listing
                    fetched_count += 1

    items = []
    by_listing: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for inst in installed_list:
        lst = models_by_id.get(str(inst["model_id"])) if inst.get("model_id") else None
        ev = evaluate_installed_update(inst, lst)
        items.append(ev)
        by_listing[ev["listing_type"]] = by_listing.get(ev["listing_type"], 0) + 1
        by_status[ev["update_status"]] = by_status.get(ev["update_status"], 0) + 1

    summary = {
        "total_pool": total_scanned_pool,
        "audited": len(items),
        "unique_civitai_pages": len(uniq_mids),
        "fetched_fresh": fetched_count,
        "by_listing_type": by_listing,
        "by_update_status": by_status,
        "secs": round(time.time() - t0, 2),
    }
    saved = {
        "checked_at": int(time.time()),
        "models_by_id": models_by_id,
        "summary": summary,
        "items": items,
    }
    with _UPDATE_LOCK:
        _save_update_audit_cache(saved)

    return {
        "ok": True,
        "has_cache": True,
        "checked_at": saved["checked_at"],
        "summary": summary,
        "items": items,
    }
