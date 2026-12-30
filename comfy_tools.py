"""ComfyUI helpers for LM-Runner: run fixed, known-good workflows through a local ComfyUI (127.0.0.1:8188) and save the
results into the agent workspace. Only these workflows are exposed; the agent picks parameters, never raw graphs.
    multiview(prompt, out_dir, seed, steps, image=None)  6 views of one object (MV-Adapter on SDXL): front, front-right,
                                                         right, back, left, front-left (azimuth 0, 45, 90, 180, 270, 315)
Usable from the bridge (agent tools) and from the command line:  python comfy_tools.py "<prompt>" <out_dir>"""
import json, math, re, shutil, struct, sys, threading, time, urllib.request, uuid
from pathlib import Path
import lm_paths

COMFY = "http://127.0.0.1:8188"
COMFY_WS = "ws://127.0.0.1:8188/ws"
COMFY_DIR = Path(r"D:\LocalAI\ComfyUI_windows_portable\ComfyUI")
FLUX_HISTORY_FILE = lm_paths.JSON_DIR / "director_history.jsonl"
REMOTE_COMFY_CONFIG = lm_paths.JSON_DIR / "remote_config.json"
REMOTE_COMFY_DEFAULT_URL = "https://jaspers-pc.tail56c836.ts.net"
VIEW_NAMES = ["front", "front_right", "right", "back", "left", "front_left"]
NEGATIVE = "watermark, text, ugly, deformed, noisy, blurry, low contrast, cropped, multiple objects, shadow, background clutter"
SDXL_DEFAULT_NEGATIVE = "lowres, bad anatomy, bad hands, mutated hands, poorly drawn hands, extra fingers, too many fingers, six fingers, fused fingers, missing fingers, polydactyly, malformed limbs, text, error, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"
SDXL_HAND_POSITIVE = "masterpiece, best quality, anatomically correct hand, five fingers, four fingers and one thumb, natural hand pose, well-drawn hands, clean finger proportions, detailed knuckles, sharp focus"
SDXL_HAND_NEGATIVE = "extra fingers, too many fingers, six fingers, seven fingers, fused fingers, mutated hands, malformed hands, poorly drawn hands, bad hands, missing fingers, polydactyly, deformed fingers, extra digits, twisted fingers, merged fingers, lowres, blurry, worst quality, low quality"

_FLUX_HIST_LOCK = threading.Lock()
_REMOTE_LOCK = threading.Lock()
_REMOTE_CACHE = {"ts": 0.0, "url": "", "data": None}
_ACTIVE_JOB_BACKEND = {}  # job_id -> base_url for interrupt routing
_LAST_LOCAL_RENDER_SIG = {"key": None, "thumb": None}


def _img_thumb_sig(path):
    """Return (mean_tuple, std_tuple, bytes_64x64_rgb) for stuck-framebuffer / NaN-frame detection."""
    from PIL import Image, ImageStat
    im = Image.open(path).convert("RGB")
    st = ImageStat.Stat(im)
    tb = im.resize((64, 64), Image.Resampling.BILINEAR).tobytes()
    return tuple(st.mean), tuple(st.stddev), tb


def _thumb_mad(b1, b2):
    if not b1 or not b2 or len(b1) != len(b2):
        return 255.0
    return sum(abs(x - y) for x, y in zip(b1, b2)) / len(b1)


def _norm_comfy_url(url):
    u = str(url or "").strip().rstrip("/")
    if u and not u.startswith(("http://", "https://")):
        u = "https://" + u
    return u


def _ws_url_for(base_url):
    b = _norm_comfy_url(base_url or COMFY)
    if b.startswith("https://"):
        return "wss://" + b[len("https://"):] + "/ws"
    if b.startswith("http://"):
        return "ws://" + b[len("http://"):] + "/ws"
    return COMFY_WS


def remote_comfy_get_config():
    cfg = {"url": REMOTE_COMFY_DEFAULT_URL, "enabled": True, "label": "RTX 5070 Ti (Jasper's PC)"}
    try:
        if REMOTE_COMFY_CONFIG.is_file():
            raw = json.loads(REMOTE_COMFY_CONFIG.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("url"):
                    cfg["url"] = _norm_comfy_url(raw["url"])
                if "enabled" in raw:
                    cfg["enabled"] = bool(raw["enabled"])
                if raw.get("label"):
                    cfg["label"] = str(raw["label"])[:64]
    except Exception:
        pass
    return cfg


def remote_comfy_set_config(url=None, enabled=None, label=None):
    cfg = remote_comfy_get_config()
    if url is not None:
        cfg["url"] = _norm_comfy_url(url) or REMOTE_COMFY_DEFAULT_URL
    if enabled is not None:
        cfg["enabled"] = bool(enabled)
    if label is not None and str(label).strip():
        cfg["label"] = str(label).strip()[:64]
    REMOTE_COMFY_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    REMOTE_COMFY_CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with _REMOTE_LOCK:
        _REMOTE_CACHE["ts"] = 0.0
    return cfg


def _extract_combo_options(node_info, field):
    """Extract ComfyUI combo list from both legacy [[opts]] and v0.50+ ['COMBO', {'options': [...]}] formats."""
    try:
        spec = (node_info.get("input") or {}).get("required", {}).get(field)
        if not spec:
            return []
        first = spec[0]
        if isinstance(first, list):
            return [str(x) for x in first if isinstance(x, str)]
        if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
            opts = spec[1].get("options") or []
            return [str(x) for x in opts if isinstance(x, str)]
    except Exception:
        pass
    return []


_ANIMA_ARCH_RE = re.compile(r"(?:^|[\\/_ .-])anima(?![a-z])", re.I)
_KREA2_ARCH_RE = re.compile(r"krea\s*[-_]?2", re.I)
_FLUX_ARCH_RE = re.compile(r"(?:(?:^|[\\/_ .-])flux(?![a-z])|z[-_]?image)", re.I)


def _classify_remote_model_arch(name):
    s = str(name or "").replace("/", "\\")
    if _KREA2_ARCH_RE.search(s):
        return "krea2"
    if _ANIMA_ARCH_RE.search(s):
        return "anima"
    return "illustrious"


def _classify_remote_lora_arch(name):
    s = str(name or "").replace("/", "\\")
    if _KREA2_ARCH_RE.search(s):
        return "krea2"
    if _ANIMA_ARCH_RE.search(s):
        return "anima"
    if _FLUX_ARCH_RE.search(s):
        return "flux"
    return "illustrious"


def _remote_arch_to_family(arch):
    if arch == "anima":
        return "remote_anima"
    if arch == "krea2":
        return "remote_krea2"
    return "remote_sdxl"


def remote_comfy_status(force=False, timeout=2.5):
    """Fast cached probe of the optional remote ComfyUI peer (e.g. RTX 5070 Ti over Tailscale).
    Returns online status, GPU stats, checkpoints, UNETs, LoRAs (with category counts), and upscalers."""
    cfg = remote_comfy_get_config()
    url = cfg["url"]
    now = time.time()
    with _REMOTE_LOCK:
        if (not force) and _REMOTE_CACHE["data"] is not None and _REMOTE_CACHE["url"] == url and (now - _REMOTE_CACHE["ts"]) < 30.0:
            return dict(_REMOTE_CACHE["data"])

    res = {
        "ok": True,
        "enabled": cfg["enabled"],
        "url": url,
        "label": cfg["label"],
        "online": False,
        "comfyui_version": "",
        "gpu_name": "",
        "vram_total_gb": None,
        "vram_free_gb": None,
        "running": 0,
        "pending": 0,
        "checkpoints": [],
        "sdxl_checkpoints": [],
        "unets": [],
        "clips": [],
        "vaes": [],
        "loras": [],
        "lora_categories": {},
        "families": {},
        "controlnets": [],
        "upscalers": [],
        "detectors": [],
        "sam_models": [],
        "embeddings": [],
        "embeddings_catalog": [],
        "has_facedetailer": False,
        "checked_at": int(now),
    }
    if not cfg["enabled"] or not url:
        with _REMOTE_LOCK:
            _REMOTE_CACHE.update({"ts": now, "url": url, "data": res})
        return dict(res)

    try:
        st = json.load(urllib.request.urlopen(url + "/system_stats", timeout=timeout))
        res["online"] = True
        res["comfyui_version"] = str((st.get("system") or {}).get("comfyui_version") or "")
        devs = st.get("devices") or []
        if devs:
            d0 = devs[0]
            raw_name = str(d0.get("name") or "")
            g_clean = raw_name.split(":")[1].strip() if ":" in raw_name else raw_name
            res["gpu_name"] = re.sub(r"^\d+\s+", "", g_clean).strip() if "re" in globals() else g_clean.lstrip("0123456789 ").strip()
            if d0.get("vram_total") is not None:
                res["vram_total_gb"] = round(float(d0["vram_total"]) / (1024 ** 3), 1)
            if d0.get("vram_free") is not None:
                res["vram_free_gb"] = round(float(d0["vram_free"]) / (1024 ** 3), 1)
        try:
            q = json.load(urllib.request.urlopen(url + "/queue", timeout=timeout))
            res["running"] = len(q.get("queue_running") or [])
            res["pending"] = len(q.get("queue_pending") or [])
        except Exception:
            pass
        for node_cls, field, key in (
            ("CheckpointLoaderSimple", "ckpt_name", "checkpoints"),
            ("UNETLoader", "unet_name", "unets"),
            ("CLIPLoader", "clip_name", "clips"),
            ("VAELoader", "vae_name", "vaes"),
            ("LoraLoader", "lora_name", "loras"),
            ("ControlNetLoader", "control_net_name", "controlnets"),
            ("UpscaleModelLoader", "model_name", "upscalers"),
            ("UltralyticsDetectorProvider", "model_name", "detectors"),
            ("SAMLoader", "model_name", "sam_models"),
        ):
            try:
                oi = json.load(urllib.request.urlopen(f"{url}/object_info/{node_cls}", timeout=max(timeout, 4.0)))
                res[key] = _extract_combo_options(oi.get(node_cls) or {}, field)
            except Exception:
                pass
        res["has_facedetailer"] = bool(res["detectors"])
        try:
            embs = json.load(urllib.request.urlopen(f"{url}/embeddings", timeout=max(timeout, 4.0)))
            if isinstance(embs, list):
                res["embeddings"] = [str(e).strip() for e in embs if str(e or "").strip()]
        except Exception:
            pass
        if res["embeddings"]:
            try:
                res["embeddings_catalog"] = remote_embeddings_catalog(url, res["embeddings"], timeout=max(timeout, 5.0))
            except Exception:
                res["embeddings_catalog"] = []
        if res["has_facedetailer"]:
            try:
                fd_oi = json.load(urllib.request.urlopen(f"{url}/object_info/FaceDetailer", timeout=max(timeout, 4.0)))
                res["has_facedetailer"] = "FaceDetailer" in fd_oi
            except Exception:
                res["has_facedetailer"] = False
        cats = {}
        for l in res["loras"]:
            parts = l.replace("/", "\\").split("\\")
            ck = (parts[0] + "\\" + parts[1]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "Root")
            cats[ck] = cats.get(ck, 0) + 1
        res["lora_categories"] = cats

        # Classify remote models & LoRAs by architecture (Illustrious/SDXL, Anima, Krea 2)
        sdxl_models = [x for x in res["checkpoints"] if _classify_remote_model_arch(x) == "illustrious"]
        sdxl_loras = [x for x in res["loras"] if _classify_remote_lora_arch(x) == "illustrious"]

        anima_models = (
            [{"id": x, "loader": "unet"} for x in res["unets"] if _classify_remote_model_arch(x) == "anima"]
            + [{"id": x, "loader": "ckpt"} for x in res["checkpoints"] if _classify_remote_model_arch(x) == "anima"]
        )
        anima_loras = [x for x in res["loras"] if _classify_remote_lora_arch(x) == "anima"]
        anima_clip = next((c for c in res["clips"] if re.search(r"qwen[_-]?3[_-]?0\.?6b|anima", c, re.I)), "")
        anima_vae = next((v for v in res["vaes"] if re.search(r"qwen[_-]?image[_-]?vae|wan[_-]?2\.?1[_-]?vae|anima", v, re.I)), "")
        anima_missing = (
            (["qwen_3_06b_base.safetensors -> TextEncoders/"] if not anima_clip else [])
            + (["qwen_image_vae.safetensors -> VAE/"] if not anima_vae else [])
        )

        krea_models = (
            [{"id": x, "loader": "unet"} for x in res["unets"] if _classify_remote_model_arch(x) == "krea2"]
            + [{"id": x, "loader": "ckpt"} for x in res["checkpoints"] if _classify_remote_model_arch(x) == "krea2"]
        )
        krea_loras = [x for x in res["loras"] if _classify_remote_lora_arch(x) == "krea2"]
        krea_clip = next((c for c in res["clips"] if re.search(r"qwen[_-]?3[_-]?vl|krea\s*[-_]?2", c, re.I)), "")
        krea_vae = next((v for v in res["vaes"] if re.search(r"qwen[_-]?image[_-]?vae", v, re.I)), "")
        krea_missing = (
            (["qwen3vl_4b_bf16.safetensors -> TextEncoders/"] if not krea_clip else [])
            + (["qwen_image_vae.safetensors -> VAE/"] if not krea_vae else [])
        )

        res["sdxl_checkpoints"] = sdxl_models
        res["families"] = {
            "remote_sdxl": {
                "label": "Illustrious",
                "arch": "illustrious",
                "models": [{"id": x, "loader": "ckpt"} for x in sdxl_models],
                "model_ids": sdxl_models,
                "loras": sdxl_loras,
                "embeddings": res["embeddings"],
                "clip": "baked",
                "vae": "sdxl",
                "missing": [],
                "ready": bool(sdxl_models),
            },
            "remote_anima": {
                "label": "Anima",
                "arch": "anima",
                "models": anima_models,
                "model_ids": [m["id"] for m in anima_models],
                "loras": anima_loras,
                "clip": anima_clip,
                "vae": anima_vae,
                "missing": anima_missing,
                "ready": bool(anima_models and anima_clip and anima_vae),
            },
            "remote_krea2": {
                "label": "Krea 2",
                "arch": "krea2",
                "models": krea_models,
                "model_ids": [m["id"] for m in krea_models],
                "loras": krea_loras,
                "clip": krea_clip,
                "vae": krea_vae,
                "missing": krea_missing,
                "ready": bool(krea_models and krea_clip and krea_vae),
            },
        }
    except Exception:
        res["online"] = False

    with _REMOTE_LOCK:
        _REMOTE_CACHE.update({"ts": now, "url": url, "data": res})
    return dict(res)


# --- Stability Matrix (/sm-models/ & /sm-images/) Thumbnails, Metadata & Two-Way Sync ---
_SM_MODELS_LOCK = threading.Lock()
_SM_MODELS_CACHE = {"ts": 0.0, "url": "", "data": None}
_SM_META_CACHE = {}  # (url, cat, id) -> (ts, dict)
_SM_SYNC_LOCK = threading.Lock()
_SM_COMFY_OUTPUT_REL = "Text2Img"
SM_SYNC_STATE_FILE = lm_paths.JSON_DIR / "sm_sync_state.json"

_SM_IMG_EXTS = (".preview.jpeg", ".preview.jpg", ".preview.png", ".preview.webp", ".jpeg", ".jpg", ".png", ".webp")
_SM_META_EXTS = (".cm-info.json", ".civitai.info", ".json")
_SM_CAT_ROOTS = {
    "checkpoints": ["/sm-models/StableDiffusion/"],
    "loras": ["/sm-models/Lora/"],
    "embeddings": ["/sm-models/Embeddings/"],
    "adetailers": ["/sm-models/Ultralytics/", "/sm-models/AfterDetailer/"],
    "vaes": ["/sm-models/VAE/"],
    "upscalers": ["/sm-models/ESRGAN/", "/sm-models/RealESRGAN/"],
}

_TI_CACHE_LOCK = threading.Lock()
_TI_CATALOG_CACHE = {"ts": 0.0, "url": "", "data": []}
_TI_NEG_NAME_RE = re.compile(r"(?:neg(?:ative)?|n3g|badhand|lazyhand|lazywet|unaesthetic|easyneg|deepneg|ng_deep|worst|bad[-_ ]?prompt|bad[-_ ]?artist)", re.I)
_TI_POS_NAME_RE = re.compile(r"(?:pos(?:itive)?|p0s|lazyreal|lazynsfw|lazypos|detail|quality|aesthetic|score)", re.I)
_TI_NEG_DESC_RE = re.compile(r"(?:add (?:this )?(?:to|into) (?:your )?negatives?|in the negative prompt|negative prompt section|use (?:this )?(?:embedding )?in (?:the )?negative|negative embedding)", re.I)
_TI_POS_DESC_RE = re.compile(r"(?:in the (?:positive )?prompt section|positive prompt|add (?:this )?to (?:your )?positive|positive embedding)", re.I)
_TI_WEIGHT_HINT_RE = re.compile(r"\b(0?\.[2-9]|1\.[0-3])\s*(?:or\s*(?:even\s*)?(?:less|lower)|とか|以下|weight|strength)", re.I)
_TI_CIVIT_ID_RE = re.compile(r"_\d{5,}$")


def _ti_strip_html(raw):
    import html as _html
    s = re.sub(r"<\s*br\s*/?>", " ", str(raw or ""), flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", _html.unescape(s)).strip()


def _classify_ti_entry(emb_id, sidecar_obj=None):
    """Build a structured Textual Inversion metadata entry with polarity, preset keywords & weight hint."""
    norm_id = str(emb_id or "").strip().replace("/", "\\")
    comfy_rel = norm_id.replace("\\", "/")
    stem = Path(norm_id).stem
    base_kw = _TI_CIVIT_ID_RE.sub("", stem).strip("._- ")
    obj = sidecar_obj if isinstance(sidecar_obj, dict) else {}

    keywords = []
    for cand in (list(obj.get("TrainedWords") or []) + [base_kw, stem]):
        c = str(cand or "").strip()
        if c and c.lower() not in [k.lower() for k in keywords]:
            keywords.append(c)
    title = str(obj.get("ModelName") or base_kw or stem).strip()
    base_model = str(obj.get("BaseModel") or "").strip()
    nsfw = bool(obj.get("Nsfw"))
    ver_desc = _ti_strip_html(obj.get("VersionDescription") or "")
    mod_desc = _ti_strip_html(obj.get("ModelDescription") or "")
    open_desc = (ver_desc + " " + mod_desc[:360]).strip()
    stem_check = f"{stem} {base_kw} {ver_desc[:180]}"

    # Polarity classification: explicit stem/keyword wins over shared pack descriptions
    if _TI_NEG_NAME_RE.search(stem) or _TI_NEG_NAME_RE.search(base_kw):
        polarity = "negative"
    elif _TI_POS_NAME_RE.search(stem) or _TI_POS_NAME_RE.search(base_kw):
        polarity = "positive"
    elif "lazyloli" in stem.lower():
        polarity = "either"
    elif _TI_NEG_DESC_RE.search(ver_desc):
        polarity = "negative"
    elif _TI_POS_DESC_RE.search(ver_desc):
        polarity = "positive"
    elif ("negative" in title.lower() and "positive" not in title.lower()) or (
        _TI_NEG_DESC_RE.search(mod_desc[:240]) and not _TI_POS_DESC_RE.search(mod_desc[:240])
    ):
        polarity = "negative"
    elif ("positive" in title.lower() and "negative" not in title.lower()) or (
        _TI_POS_DESC_RE.search(mod_desc[:240]) and not _TI_NEG_DESC_RE.search(mod_desc[:240])
    ):
        polarity = "positive"
    else:
        polarity = "either"

    # Parse optional recommended weight (e.g. SimplePositiveXLv3 recommends ~0.6)
    rec_weight = 1.0
    wm = _TI_WEIGHT_HINT_RE.search(ver_desc + " " + mod_desc[:400])
    if wm:
        try:
            wv = float(wm.group(1))
            if 0.2 <= wv <= 1.3:
                rec_weight = round(wv, 2)
        except Exception:
            pass

    # Build a crisp one-line summary for the Director
    low_s = (stem + " " + base_kw + " " + open_desc[:160]).lower()
    if "lazyhand" in low_s:
        summary = "Hand-fix negative embedding (use with lazyneg when hands/fingers matter)"
    elif "lazywet" in low_s:
        summary = "Negative embedding to remove unwanted wet/shiny skin texture"
    elif "lazyneg" in low_s:
        summary = "Illustrious/NoobAI quality negative preset (low quality, bad anatomy, watermarks)"
    elif "lazypos" in low_s:
        summary = "Illustrious/NoobAI quality positive preset (masterpiece, aesthetic, ultra-detailed)"
    elif "lazyreal" in low_s:
        summary = "Photorealistic / semi-real positive preset for realism checkpoints"
    elif "lazynsfw" in low_s:
        summary = "NSFW/explicit scene enhancer positive preset (only for explicit NSFW requests)"
    elif "lazyloli" in low_s:
        summary = "Specialty embedding (skip unless explicitly requested)"
    elif "simplepositivexl" in low_s:
        summary = "Subtle Illustrious 2 positive detail boost (best at weight ~0.6)"
    elif "waiil25pos" in low_s:
        summary = "Semi-realistic anime / 2.5D style positive preset"
    elif "stable_yogis_illustrious_negatives" in low_s:
        summary = "All-purpose Illustrious negative quality preset"
    elif "stable_yogis_illustrious_positives" in low_s:
        summary = "All-purpose Illustrious positive quality preset"
    elif "illusn3g" in low_s:
        summary = "Illustrious negative score preset"
    elif "illusp0s" in low_s:
        summary = "Illustrious positive score preset"
    else:
        summary = (ver_desc or mod_desc or title)[:120].strip()

    return {
        "id": norm_id,
        "comfy_token": f"embedding:{comfy_rel}",
        "stem": stem,
        "keyword": keywords[0] if keywords else base_kw,
        "keywords": keywords,
        "polarity": polarity,
        "recommended_weight": rec_weight,
        "base_model": base_model,
        "title": title,
        "summary": summary,
        "nsfw": nsfw,
    }


def remote_embeddings_catalog(base_url, emb_ids, force=False, timeout=5.0):
    """Fetch and cache structured metadata for all Textual Inversions installed on the 5070 Ti."""
    import urllib.parse
    from concurrent.futures import ThreadPoolExecutor
    url = _norm_comfy_url(base_url or "")
    now = time.time()
    emb_list = [str(e).strip() for e in (emb_ids or []) if str(e or "").strip()]
    if not url or not emb_list:
        return []
    with _TI_CACHE_LOCK:
        if (not force) and _TI_CATALOG_CACHE["url"] == url and (now - _TI_CATALOG_CACHE["ts"]) < 300.0 and len(_TI_CATALOG_CACHE["data"]) == len(emb_list):
            return list(_TI_CATALOG_CACHE["data"])

    def _fetch_one(eid):
        rel = eid.replace("\\", "/").lstrip("/")
        sidecar = None
        for ext in (".cm-info.json", ".civitai.info", ".json"):
            sc_url = f"{url}/sm-models/Embeddings/{urllib.parse.quote(rel + ext, safe='/')}"
            try:
                req = urllib.request.Request(sc_url, headers={"User-Agent": "LM-Runner/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    sidecar = json.loads(r.read().decode("utf-8", errors="replace"))
                    break
            except Exception:
                continue
        return _classify_ti_entry(eid, sidecar)

    with ThreadPoolExecutor(max_workers=6) as ex:
        cat = list(ex.map(_fetch_one, emb_list))
    with _TI_CACHE_LOCK:
        _TI_CATALOG_CACHE.update({"ts": now, "url": url, "data": cat})
    return list(cat)


def _fmt_ti_token(entry, weight=None):
    tok = entry["comfy_token"]
    w = entry.get("recommended_weight", 1.0) if weight is None else float(weight)
    if abs(w - 1.0) < 0.02:
        return tok
    return f"({tok}:{w:.2g})"


def _lookup_ti_entry(raw_spec, by_key):
    """Parse '[+|-]<ti_name_or_kw>[:weight]' and match in by_key lookup dict.
    Returns (entry_or_None, explicit_polarity_or_None, weight_or_None)."""
    s = str(raw_spec or "").strip()
    if not s:
        return None, None, None
    exp_pol = None
    if s[0] == "+":
        exp_pol = "positive"
        s = s[1:].strip()
    elif s[0] == "-":
        exp_pol = "negative"
        s = s[1:].strip()
    if s.lower().startswith("embedding:"):
        s = s[10:].strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    w = None
    lp, sep, ls = s.rpartition(":")
    if sep and lp.strip():
        try:
            fv = float(ls.strip())
            if 0.05 <= fv <= 2.0:
                w = round(fv, 2)
                s = lp.strip()
        except Exception:
            pass
    low = s.replace("/", "\\").lower()
    hit = by_key.get(low) or by_key.get(s.lower()) or by_key.get(Path(s).stem.lower())
    return hit, exp_pol, w


def _apply_textual_inversions(pos_prompt, neg_prompt, ti_catalog, director_pos_tis=None, director_neg_tis=None, user_tis=None):
    """Upgrade preset TI keywords in positive/negative prompts to valid ComfyUI `embedding:<rel>`
    tokens and inject Director-/user-selected TIs into their respective polarity fields."""
    pos = str(pos_prompt or "").strip()
    neg = str(neg_prompt or "").strip()
    catalog = list(ti_catalog or [])
    if not catalog:
        return pos, neg, {"positive": [], "negative": []}

    by_key = {}
    kw_pairs = []  # (keyword, entry)
    for ent in catalog:
        eid = ent["id"]
        by_key[eid.lower()] = ent
        by_key[eid.replace("\\", "/").lower()] = ent
        by_key[ent["stem"].lower()] = ent
        for kw in (ent.get("keywords") or []):
            kl = str(kw).strip().lower()
            if kl:
                by_key.setdefault(kl, ent)
                if len(kl) >= 4:
                    kw_pairs.append((kw, ent))
    kw_pairs.sort(key=lambda kv: len(kv[0]), reverse=True)

    def _upgrade_text(txt):
        if not txt:
            return txt
        # 1) Upgrade bare embedding:<short> -> embedding:<full_rel>
        def _repl_emb(m):
            raw_tok = m.group(1)
            ent = by_key.get(raw_tok.replace("/", "\\").lower()) or by_key.get(Path(raw_tok).stem.lower())
            return ent["comfy_token"] if ent else m.group(0)
        out = re.sub(r"\bembedding:([^\s,()]+)", _repl_emb, txt, flags=re.I)

        # 2) Upgrade weighted preset keyword (kw:0.6) -> (embedding:full:0.6) and standalone bare keyword
        for kw, ent in kw_pairs:
            esc_kw = re.escape(kw)
            tok = ent["comfy_token"]
            # Weighted form first: (lazypos:0.8) -> (embedding:Illustrious/lazypos:0.8)
            out = re.sub(
                rf"\(\s*(?!embedding:){esc_kw}\s*:\s*([0-9]*\.?[0-9]+)\s*\)",
                lambda m, t=tok: f"({t}:{m.group(1)})",
                out,
                flags=re.I,
            )
            # Standalone bare preset keyword (skip if already prefixed by embedding: or path slash)
            repl_str = _fmt_ti_token(ent)
            out = re.sub(
                rf"(?<![\w:/\\]){esc_kw}(?![\w/\\])",
                repl_str,
                out,
                flags=re.I,
            )
        return out

    pos = _upgrade_text(pos)
    neg = _upgrade_text(neg)

    def _present_ids(txt):
        low = str(txt or "").lower()
        found = set()
        for ent in catalog:
            if ent["comfy_token"].lower() in low:
                found.add(ent["id"].lower())
        return found

    pos_present = _present_ids(pos)
    neg_present = _present_ids(neg)
    pos_to_add = []
    neg_to_add = []

    def _queue_ti(ent, target_pol, weight=None):
        eid_l = ent["id"].lower()
        if target_pol == "negative":
            if eid_l in neg_present:
                return
            neg_present.add(eid_l)
            neg_to_add.append(_fmt_ti_token(ent, weight=weight))
        else:
            if eid_l in pos_present:
                return
            pos_present.add(eid_l)
            pos_to_add.append(_fmt_ti_token(ent, weight=weight))

    # User-specified TIs (explicit +/- or auto-routed by polarity)
    u_list = [x.strip() for x in (user_tis.split(",") if isinstance(user_tis, str) else list(user_tis or [])) if str(x or "").strip()]
    for raw_u in u_list:
        ent, exp_pol, uw = _lookup_ti_entry(raw_u, by_key)
        if not ent:
            continue
        tgt = exp_pol or ("negative" if ent["polarity"] == "negative" else "positive")
        _queue_ti(ent, tgt, weight=uw)

    # Director-suggested positive & negative TIs (strictly enforce polarity safety!)
    for raw_dp in (director_pos_tis or []):
        ent, _, dw = _lookup_ti_entry(raw_dp, by_key)
        if not ent or ent["polarity"] == "negative":
            continue
        _queue_ti(ent, "positive", weight=dw)
    for raw_dn in (director_neg_tis or []):
        ent, _, dw = _lookup_ti_entry(raw_dn, by_key)
        if not ent or ent["polarity"] == "positive":
            continue
        _queue_ti(ent, "negative", weight=dw)

    if pos_to_add:
        pos = ", ".join(pos_to_add + ([pos] if pos else []))
    if neg_to_add:
        neg = ", ".join(neg_to_add + ([neg] if neg else []))

    applied_pos = [ent["id"] for ent in catalog if ent["id"].lower() in _present_ids(pos)]
    applied_neg = [ent["id"] for ent in catalog if ent["id"].lower() in _present_ids(neg)]
    return pos, neg, {"positive": applied_pos, "negative": applied_neg}


def _sm_list_dir(base_url, rel_url_path, timeout=8.0):
    """Parse an aiohttp autoindex directory listing into [(href, label, is_dir), ...]."""
    import re
    import urllib.parse
    full = base_url.rstrip("/") + "/" + rel_url_path.lstrip("/")
    if not full.endswith("/"):
        full += "/"
    req = urllib.request.Request(full, headers={"User-Agent": "LM-Runner/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read().decode("utf-8", errors="replace")
    out = []
    for href, label in re.findall(r'<a href="([^"]+)">([^<]+)</a>', html):
        if label in ("../", "./") or href.startswith("?") or href.startswith("http"):
            continue
        is_dir = label.endswith("/")
        out.append((href, label.rstrip("/"), is_dir))
    return out


def _sm_walk_files(base_url, start_path, max_depth=4, timeout=8.0):
    """Recursively list files under an aiohttp autoindex directory using bounded concurrency."""
    from concurrent.futures import ThreadPoolExecutor
    files = []
    queue = [(start_path, 0)]
    seen_dirs = set()
    with ThreadPoolExecutor(max_workers=8) as ex:
        while queue:
            batch = []
            while queue and len(batch) < 12:
                p, depth = queue.pop(0)
                if p in seen_dirs or depth > max_depth:
                    continue
                seen_dirs.add(p)
                batch.append((p, depth))
            if not batch:
                break
            futs = [(p, depth, ex.submit(_sm_list_dir, base_url, p, timeout)) for p, depth in batch]
            for p, depth, fut in futs:
                try:
                    rows = fut.result()
                except Exception:
                    continue
                for href, label, is_dir in rows:
                    if is_dir:
                        if depth + 1 <= max_depth:
                            queue.append((href, depth + 1))
                    else:
                        files.append((href, label))
    return files


def _sm_stem_from_filename(name):
    low = name.lower()
    for suf in (".cm-info.json", ".civitai.info", ".preview.jpeg", ".preview.jpg", ".preview.png", ".preview.webp", ".safetensors", ".ckpt", ".pth", ".pt", ".json", ".html", ".jpeg", ".jpg", ".png", ".webp"):
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


def _sm_norm_model_keys(cat, model_id):
    """Build ordered lookup keys (exact subfolder+stem, then stem-only) for matching a ComfyUI model id."""
    import urllib.parse
    s = str(model_id or "").strip().replace("\\", "/")
    if cat == "loras" and s.lower().startswith("lora/"):
        s = s[5:]
    s = s.lstrip("/")
    parent = s.rsplit("/", 1)[0] if "/" in s else ""
    fname = s.rsplit("/", 1)[-1]
    stem = _sm_stem_from_filename(fname)
    keys = []
    if parent:
        keys.append(f"{parent}/{stem}".lower())
    keys.append(stem.lower())
    return keys


def remote_sm_models_index(force=False):
    """Index Stability Matrix /sm-models/ on the remote 5070 Ti peer and map every model to its
    preview thumbnail path and metadata sidecar files (.cm-info.json, .civitai.info, .json).
    Uses the fast single-request GET /sm-api/models/manifest endpoint when available, falling back
    to HTML directory crawling on older peers."""
    import urllib.parse
    from concurrent.futures import ThreadPoolExecutor

    cfg = remote_comfy_get_config()
    url = _norm_comfy_url(cfg.get("url") or "")
    if not cfg.get("enabled", True) or not url:
        return {"ok": False, "url": url, "categories": {}}

    now = time.time()
    with _SM_MODELS_LOCK:
        if (not force) and _SM_MODELS_CACHE["data"] is not None and _SM_MODELS_CACHE["url"] == url and (now - _SM_MODELS_CACHE["ts"]) < 600:
            return _SM_MODELS_CACHE["data"]

    def _m_rank(p):
        pl = p.lower()
        if pl.endswith(".cm-info.json"):
            return 0
        if pl.endswith(".civitai.info"):
            return 1
        return 2

    def _add_entry(by_key, rel, href):
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        fname = rel.rsplit("/", 1)[-1]
        low = fname.lower()
        is_img = any(low.endswith(e) for e in _SM_IMG_EXTS)
        is_meta = any(low.endswith(e) for e in _SM_META_EXTS)
        if not (is_img or is_meta):
            return
        stem = _sm_stem_from_filename(fname)
        k_full = (f"{parent}/{stem}" if parent else stem).lower()
        k_stem = stem.lower()
        for k in (k_full, k_stem):
            rec = by_key.setdefault(k, {"preview": "", "meta": []})
            if is_img:
                if (not rec["preview"]) or (".preview." in low and ".preview." not in rec["preview"].lower()):
                    rec["preview"] = href
            if is_meta and href not in rec["meta"]:
                rec["meta"].append(href)

    categories = {cat: {} for cat in _SM_CAT_ROOTS}
    used_manifest = False
    try:
        m_url = url + "/sm-api/models/manifest?ext=.json,.info,.png,.jpg,.jpeg,.webp"
        req = urllib.request.Request(m_url, headers={"User-Agent": "LM-Runner/1.0"})
        with urllib.request.urlopen(req, timeout=12.0) as r:
            mdata = json.loads(r.read().decode("utf-8", errors="replace"))
        if isinstance(mdata, dict) and isinstance(mdata.get("files"), list):
            prefix_map = []
            for cat, roots in _SM_CAT_ROOTS.items():
                for rt in roots:
                    p = rt.removeprefix("/sm-models/").strip("/") + "/"
                    prefix_map.append((p.lower(), len(p), cat))
            for item in mdata["files"]:
                rel_all = str(item.get("path") or "").replace("\\", "/").lstrip("/")
                if not rel_all or ".." in rel_all:
                    continue
                low_all = rel_all.lower()
                for pref_low, pref_len, cat in prefix_map:
                    if low_all.startswith(pref_low):
                        sub_rel = rel_all[pref_len:].lstrip("/")
                        href = "/sm-models/" + urllib.parse.quote(rel_all, safe="/")
                        _add_entry(categories[cat], sub_rel, href)
                        break
            for by_key in categories.values():
                for rec in by_key.values():
                    rec["meta"].sort(key=_m_rank)
            used_manifest = True
    except Exception:
        used_manifest = False

    if not used_manifest:
        def _scan_cat(cat, roots):
            by_key = {}
            for rt in roots:
                root_norm = rt.rstrip("/") + "/"
                for href, label in _sm_walk_files(url, rt, max_depth=4, timeout=8.0):
                    dec = urllib.parse.unquote(href)
                    if not dec.lower().startswith(root_norm.lower()):
                        continue
                    rel = dec[len(root_norm):].lstrip("/")
                    _add_entry(by_key, rel, href)
            for rec in by_key.values():
                rec["meta"].sort(key=_m_rank)
            return cat, by_key

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(_scan_cat, cat, roots) for cat, roots in _SM_CAT_ROOTS.items()]
            for fut in futs:
                try:
                    cat, by_key = fut.result()
                    categories[cat] = by_key
                except Exception:
                    pass

    out = {"ok": True, "url": url, "manifest": used_manifest, "categories": categories}
    with _SM_MODELS_LOCK:
        _SM_MODELS_CACHE.update({"ts": now, "url": url, "data": out})
    return out


def remote_sm_model_lookup(cat, model_id, idx=None):
    """Return {'preview': href, 'meta': [hrefs...]} for a ComfyUI model id."""
    idx = idx or remote_sm_models_index(force=False)
    by_key = (idx.get("categories") or {}).get(cat) or {}
    for k in _sm_norm_model_keys(cat, model_id):
        if k in by_key:
            return by_key[k]
    return {"preview": "", "meta": []}


def _strip_html(raw_html):
    import re, html as _html
    if not raw_html:
        return ""
    s = re.sub(r"<\s*br\s*/?>", "\n", str(raw_html), flags=re.I)
    s = re.sub(r"</\s*(?:p|div|li|h[1-6]|tr)\s*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = _html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def remote_sm_model_info(cat, model_id):
    """Fetch and normalize Stability Matrix / CivitAI / A1111 JSON metadata for one remote model."""
    cfg = remote_comfy_get_config()
    url = _norm_comfy_url(cfg.get("url") or "")
    ck = (url, str(cat), str(model_id))
    now = time.time()
    cached = _SM_META_CACHE.get(ck)
    if cached and (now - cached[0]) < 600:
        return cached[1]

    idx = remote_sm_models_index(force=False)
    hit = remote_sm_model_lookup(cat, model_id, idx=idx)
    preview = hit.get("preview") or ""
    meta_hrefs = list(hit.get("meta") or [])

    merged = {
        "ok": True,
        "cat": cat,
        "id": model_id,
        "title": Path(str(model_id)).stem,
        "version": "",
        "base_model": "",
        "trained_words": [],
        "preferred_weight": None,
        "tags": [],
        "description": "",
        "notes": "",
        "civitai_url": "",
        "preview": preview,
        "sidecars": meta_hrefs,
        "raw": {},
    }
    words_seen = set()
    tags_seen = set()
    for href in meta_hrefs[:3]:
        try:
            req = urllib.request.Request(url + href, headers={"User-Agent": "LM-Runner/1.0"})
            with urllib.request.urlopen(req, timeout=8.0) as r:
                d = json.loads(r.read().decode("utf-8", errors="replace"))
            if not isinstance(d, dict):
                continue
            merged["raw"][Path(href).name] = d
            # Title & version
            m_sub = d.get("model") if isinstance(d.get("model"), dict) else {}
            t_cand = d.get("ModelName") or d.get("UserTitle") or m_sub.get("name") or ""
            if t_cand and merged["title"] == Path(str(model_id)).stem:
                merged["title"] = str(t_cand).strip()
            v_cand = d.get("VersionName") or (d.get("name") if m_sub else "") or ""
            if v_cand and not merged["version"]:
                merged["version"] = str(v_cand).strip()
            bm = d.get("BaseModel") or d.get("baseModel") or d.get("sd version") or ""
            if bm and str(bm).lower() != "unknown" and not merged["base_model"]:
                merged["base_model"] = str(bm).strip()
            # Trigger words
            tws = []
            for key in ("TrainedWords", "trainedWords"):
                val = d.get(key)
                if isinstance(val, list):
                    tws.extend(str(x) for x in val if x)
                elif isinstance(val, str) and val.strip():
                    tws.append(val)
            if isinstance(d.get("activation text"), str) and d["activation text"].strip():
                tws.append(d["activation text"])
            for raw_w in tws:
                for part in str(raw_w).split(","):
                    w = part.strip()
                    if w and w.lower() not in words_seen:
                        words_seen.add(w.lower())
                        merged["trained_words"].append(w)
            # Preferred weight
            pw = d.get("preferred weight")
            if pw is None and isinstance(d.get("InferenceDefaults"), dict):
                pw = d["InferenceDefaults"].get("Weight") or d["InferenceDefaults"].get("weight")
            if pw not in (None, "", 0) and merged["preferred_weight"] is None:
                try:
                    merged["preferred_weight"] = float(pw)
                except Exception:
                    pass
            # Tags
            for tk in ("Tags", "tags"):
                tv = d.get(tk)
                if isinstance(tv, list):
                    for tg in tv:
                        ts = str(tg or "").strip()
                        if ts and ts.lower() not in tags_seen:
                            tags_seen.add(ts.lower())
                            merged["tags"].append(ts)
            # Description & notes
            for dk in ("ModelDescription", "VersionDescription", "description"):
                dv = d.get(dk)
                if dv and not merged["description"]:
                    clean_d = _strip_html(dv)
                    if clean_d:
                        merged["description"] = clean_d[:3200]
            if not merged["description"] and m_sub.get("description"):
                merged["description"] = _strip_html(m_sub["description"])[:3200]
            if d.get("notes") and not merged["notes"]:
                merged["notes"] = _strip_html(d["notes"])[:1200]
            # CivitAI URL
            mid = d.get("ModelId") or d.get("modelId") or d.get("CivitaiModelId")
            vid = d.get("VersionId") or d.get("modelVersionId") or (d.get("id") if m_sub else None)
            if mid and not merged["civitai_url"]:
                merged["civitai_url"] = f"https://civitai.com/models/{mid}" + (f"?modelVersionId={vid}" if vid else "")
        except Exception:
            continue

    _SM_META_CACHE[ck] = (now, merged)
    return merged


def proxy_remote_sm_asset(rel_path):
    """Safely fetch an image/preview asset from the remote 5070 Ti /sm-models/ or /sm-images/."""
    import urllib.parse
    p = str(rel_path or "").strip()
    dec = urllib.parse.unquote(p)
    if ".." in dec or not (dec.startswith("/sm-models/") or dec.startswith("/sm-images/")):
        raise ValueError("Only /sm-models/ and /sm-images/ paths are allowed.")
    cfg = remote_comfy_get_config()
    url = _norm_comfy_url(cfg.get("url") or "")
    if not url:
        raise RuntimeError("Remote 5070 Ti URL is not configured.")
    req = urllib.request.Request(url + p, headers={"User-Agent": "LM-Runner/1.0"})
    with urllib.request.urlopen(req, timeout=15.0) as r:
        data = r.read(20 * 1024 * 1024)
        ctype = r.headers.get("Content-Type") or "application/octet-stream"
    return data, ctype


def _load_sm_sync_state():
    try:
        if SM_SYNC_STATE_FILE.is_file():
            d = json.loads(SM_SYNC_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("synced", {})
                d.setdefault("deleted_remote", [])
                return d
    except Exception:
        pass
    return {"synced": {}, "deleted_remote": []}


def _save_sm_sync_state(st):
    try:
        SM_SYNC_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SM_SYNC_STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        tmp.replace(SM_SYNC_STATE_FILE)
    except Exception:
        pass


def _sm_prune_empty_local_dirs(path_obj, stop_root):
    """Remove empty parent directories up to (not including) stop_root."""
    try:
        root = Path(stop_root).resolve()
        cur = Path(path_obj).resolve().parent
        while cur != root and root in cur.parents:
            if any(cur.iterdir()):
                break
            cur.rmdir()
            cur = cur.parent
    except Exception:
        pass


def _sm_fetch_images_manifest(base_url, timeout=10.0):
    """Fetch remote /sm-images/ listing via fast JSON manifest (/sm-api/images/manifest),
    falling back to HTML autoindex walking if unavailable.
    Returns (remote_imgs_dict, writable_bool) where remote_imgs_dict maps
    href -> {'rel': str, 'size': int|None, 'mtime': float|None}."""
    global _SM_COMFY_OUTPUT_REL
    import urllib.parse
    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".gif")
    try:
        m_url = base_url.rstrip("/") + "/sm-api/images/manifest?ext=.png,.jpg,.jpeg,.webp,.gif"
        req = urllib.request.Request(m_url, headers={"User-Agent": "LM-Runner/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        if isinstance(d, dict) and isinstance(d.get("files"), list):
            cor = str(d.get("comfy_output_rel") or "").replace("\\", "/").strip("/")
            if cor and ".." not in cor:
                _SM_COMFY_OUTPUT_REL = cor
            out = {}
            for item in d["files"]:
                rel = str(item.get("path") or "").replace("\\", "/").lstrip("/")
                if not rel or ".." in rel or not rel.lower().endswith(img_exts):
                    continue
                href = "/sm-images/" + urllib.parse.quote(rel, safe="/")
                out[href] = {"rel": rel, "size": item.get("size"), "mtime": item.get("mtime")}
            return out, bool(d.get("writable", True))
    except Exception:
        pass

    remote_files = _sm_walk_files(base_url, "/sm-images/", max_depth=4, timeout=timeout)
    out = {}
    for href, label in remote_files:
        if not label.lower().endswith(img_exts):
            continue
        dec = urllib.parse.unquote(href)
        if not dec.lower().startswith("/sm-images/"):
            continue
        rel = dec[len("/sm-images/"):].lstrip("/")
        if ".." in rel:
            continue
        out[href] = {"rel": rel, "size": None, "mtime": None}
    return out, False


def _sm_recycle_remote_path(base_url, rel_path, timeout=12.0):
    """Move a remote /sm-images/{rel_path} file to the 5070 Ti Windows Recycle Bin
    via DELETE /sm-images/{path}?prune_empty_dirs=1. Returns (ok, supported, detail)."""
    import urllib.error, urllib.parse
    rel = str(rel_path or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel:
        return False, False, "invalid path"
    del_url = base_url.rstrip("/") + "/sm-images/" + urllib.parse.quote(rel, safe="/") + "?prune_empty_dirs=1"
    req = urllib.request.Request(del_url, method="DELETE", headers={"User-Agent": "LM-Runner/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            try:
                j = json.loads(body) if body else {}
            except Exception:
                j = {}
            return True, True, j
    except urllib.error.HTTPError as he:
        if he.code == 404:
            # Already deleted on 5070 Ti — treat as confirmed synced deletion
            return True, True, {"already_gone": True}
        if he.code == 405:
            return False, False, "HTTP 405"
        return False, True, f"HTTP {he.code}"
    except Exception as e:
        return False, False, str(e)


def _sm_upload_remote_file(base_url, rel_path, local_path, timeout=30.0):
    """Upload a local image to the 5070 Ti via PUT /sm-images/{path} with X-Mtime preservation."""
    import urllib.parse
    rel = str(rel_path or "").replace("\\", "/").lstrip("/")
    p = Path(local_path)
    if not rel or ".." in rel or not p.is_file():
        return False, "invalid source"
    data = p.read_bytes()
    st = p.stat()
    put_url = base_url.rstrip("/") + "/sm-images/" + urllib.parse.quote(rel, safe="/")
    headers = {
        "User-Agent": "LM-Runner/1.0",
        "Content-Type": "application/octet-stream",
        "Content-Length": str(len(data)),
        "X-Mtime": str(int(st.st_mtime)),
    }
    req = urllib.request.Request(put_url, data=data, headers=headers, method="PUT")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        code = getattr(r, "status", 200)
        return code in (200, 201, 204), f"HTTP {code}"


def _sm_remote_rel_for_comfy_output(img_info, output_rel=None):
    """Map a ComfyUI output dict ({filename, subfolder}) to its /sm-images/{rel} path."""
    if not isinstance(img_info, dict):
        return ""
    fn = str(img_info.get("filename") or "").replace("\\", "/").strip("/")
    if not fn or ".." in fn:
        return ""
    sub = str(img_info.get("subfolder") or "").replace("\\", "/").strip("/")
    if ".." in sub:
        return ""
    prefix = str(output_rel if output_rel is not None else _SM_COMFY_OUTPUT_REL).replace("\\", "/").strip("/")
    if ".." in prefix:
        prefix = "Text2Img"
    rel = f"{sub}/{fn}" if sub else fn
    if prefix:
        if not (rel.lower() == prefix.lower() or rel.lower().startswith(prefix.lower() + "/")):
            rel = f"{prefix}/{rel}"
    return rel


def _sm_fetch_tombstones(base_url, since=0, timeout=6.0):
    """Fetch deleted-image tombstones from GET /sm-api/images/tombstones (returns [] if unsupported)."""
    t_url = base_url.rstrip("/") + "/sm-api/images/tombstones"
    if since and int(since) > 0:
        t_url += f"?since={int(since)}"
    try:
        req = urllib.request.Request(t_url, headers={"User-Agent": "LM-Runner/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        raw_list = d.get("tombstones") if isinstance(d, dict) else (d if isinstance(d, list) else [])
        out = []
        for item in (raw_list or []):
            if isinstance(item, dict):
                rel = str(item.get("path") or "").replace("\\", "/").lstrip("/")
            else:
                rel = str(item or "").replace("\\", "/").lstrip("/")
            if rel and ".." not in rel:
                out.append(rel)
        return out
    except Exception:
        return []


def _register_remote_output_link(local_out_path, img_info, base_url, push_updated_meta=True):
    """Link a freshly saved local file to its single canonical /sm-images/{rel} copy on the 5070 Ti.
    Optionally PUTs the post-processed local file (with Vision Tag / preserved lmrunner_meta) back
    in-place onto the 5070 Ti so both sides hold identical bytes/metadata with zero duplicates."""
    import urllib.parse
    try:
        lp = Path(local_out_path).resolve()
        root = lm_paths.IMAGES_DIR.resolve()
        if root not in lp.parents:
            return None
        loc_rel = lp.relative_to(root).as_posix()
    except Exception:
        return None
    rem_rel = _sm_remote_rel_for_comfy_output(img_info)
    if not rem_rel:
        return None
    r_href = "/sm-images/" + urllib.parse.quote(rem_rel, safe="/")
    if push_updated_meta and lp.is_file() and base_url:
        try:
            _sm_upload_remote_file(base_url, rem_rel, lp, timeout=20.0)
        except Exception:
            pass
    with _SM_SYNC_LOCK:
        st = _load_sm_sync_state()
        synced = dict(st.get("synced") or {})
        aliases = dict(st.get("aliases") or {})
        deleted_set = set(st.get("deleted_remote") or [])
        # Link canonical 1:1 mapping and clear any stale aliases or tombstones for this path
        synced[r_href] = loc_rel
        low_loc = loc_rel.lower()
        for ak, av in list(aliases.items()):
            if ak == low_loc or av == r_href:
                aliases.pop(ak, None)
        deleted_set.discard(r_href)
        st["synced"] = synced
        st["aliases"] = aliases
        st["deleted_remote"] = sorted(deleted_set)
        _save_sm_sync_state(st)
    return r_href


def notify_remote_sm_delete(local_rels):
    """When synced 5070 Ti images are deleted from local Documents\\LM-Runner\\Images:
    1) Prune empty local parent folders under Documents\\LM-Runner\\Images and remove any duplicate
       local sibling copy mapped to the same remote /sm-images/{rel} href.
    2) Immediately send DELETE /sm-images/{rel}?prune_empty_dirs=1 to move the file to the
       5070 Ti Windows Recycle Bin (and prune empty remote parent dirs).
    3) If the 5070 Ti is currently offline, queue the tombstone in sm_sync_state.json so the
       next sync automatically Recycle-Bin-deletes it once the 5070 Ti comes back online."""
    import urllib.parse
    remote_pairs = []  # [(r_href, rel_path), ...]
    with _SM_SYNC_LOCK:
        st = _load_sm_sync_state()
        synced = st.get("synced") or {}
        aliases = st.get("aliases") or {}
        deleted_set = set(st.get("deleted_remote") or [])
        for lr in (local_rels or []):
            norm = str(lr or "").replace("\\", "/").strip().lstrip("/")
            if norm.lower().startswith("flux/"):
                norm = norm[5:]
            # Clean empty local parent dirs (e.g. 5070ti/Text2Img/lmrunner)
            _sm_prune_empty_local_dirs(lm_paths.IMAGES_DIR / norm, lm_paths.IMAGES_DIR)
            matched_href = None
            for r_href, loc_sub in list(synced.items()):
                if loc_sub.lower() == norm.lower():
                    matched_href = r_href
                    del synced[r_href]
                    break
            if not matched_href and norm.lower() in aliases:
                matched_href = aliases.pop(norm.lower(), None)
            if not matched_href and norm.lower().startswith("5070ti/"):
                sub = norm[7:]
                matched_href = "/sm-images/" + urllib.parse.quote(sub, safe="/")
            if matched_href:
                # Also remove any other local sibling copy / alias pointing to this same remote file
                dup_locals = []
                for r_h, loc_sub in list(synced.items()):
                    if r_h == matched_href:
                        dup_locals.append(loc_sub)
                        del synced[r_h]
                for ak, av in list(aliases.items()):
                    if av == matched_href:
                        dup_locals.append(ak)
                        aliases.pop(ak, None)
                for dl in dup_locals:
                    if dl.lower() == norm.lower():
                        continue
                    try:
                        dp = lm_paths.IMAGES_DIR / dl
                        if dp.is_file():
                            dp.unlink()
                            _sm_prune_empty_local_dirs(dp, lm_paths.IMAGES_DIR)
                    except Exception:
                        pass
                deleted_set.add(matched_href)
                rel = urllib.parse.unquote(matched_href).removeprefix("/sm-images/").lstrip("/")
                remote_pairs.append((matched_href, rel))
        st["synced"] = synced
        st["aliases"] = aliases
        st["deleted_remote"] = sorted(deleted_set)
        _save_sm_sync_state(st)

    remote_deleted = []
    remote_supported = False
    if remote_pairs:
        cfg = remote_comfy_get_config()
        url = _norm_comfy_url(cfg.get("url") or "")
        if cfg.get("enabled", True) and url:
            confirmed_hrefs = set()
            for r_href, rel in remote_pairs:
                ok, sup, _ = _sm_recycle_remote_path(url, rel, timeout=12.0)
                if sup:
                    remote_supported = True
                if ok:
                    remote_deleted.append(rel)
                    confirmed_hrefs.add(r_href)
                elif not sup:
                    # Stop trying if peer is unreachable or doesn't support DELETE
                    break
            if confirmed_hrefs:
                with _SM_SYNC_LOCK:
                    st2 = _load_sm_sync_state()
                    ds = set(st2.get("deleted_remote") or []) - confirmed_hrefs
                    st2["deleted_remote"] = sorted(ds)
                    _save_sm_sync_state(st2)
    return {
        "tracked": len(remote_pairs),
        "remote_supported": remote_supported,
        "remote_deleted": remote_deleted,
        "recycled": bool(remote_deleted),
    }


def sync_remote_sm_images(force=False, mirror_deletions=True, push_local=True, max_download=80, max_upload=40):
    """Full two-way sync between remote Stability Matrix /sm-images/ and local Documents\\LM-Runner\\Images:
    - Uses fast single-request GET /sm-api/images/manifest
    - Flushes queued local deletions to 5070 Ti Recycle Bin (DELETE /sm-images/{path}?prune_empty_dirs=1)
    - Applies remote tombstones from GET /sm-api/images/tombstones and mirrors vanished synced files
    - Promotes existing aliased local files instead of downloading duplicate 5070ti/ copies
    - Downloads new 5070 Ti images into Documents\\LM-Runner\\Images\\5070ti\\ preserving timestamps
    - Uploads local-only Documents\\LM-Runner\\Images\\ images to /sm-images/rog-flow/{rel} via PUT with X-Mtime
      (deduplicating against already-present 5070 Ti files by size/alias so remote outputs are never uploaded twice)."""
    import urllib.parse
    from concurrent.futures import ThreadPoolExecutor

    cfg = remote_comfy_get_config()
    url = _norm_comfy_url(cfg.get("url") or "")
    if not cfg.get("enabled", True) or not url:
        return {"ok": False, "error": "Remote 5070 Ti peer is disabled or unconfigured."}

    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".gif")
    with _SM_SYNC_LOCK:
        st = _load_sm_sync_state()
        if force:
            st["deleted_remote"] = []
        synced = dict(st.get("synced") or {})
        aliases = dict(st.get("aliases") or {})
        deleted_remote = set(st.get("deleted_remote") or [])

        try:
            remote_imgs, remote_writable = _sm_fetch_images_manifest(url, timeout=10.0)
        except Exception as e:
            return {"ok": False, "error": f"Could not reach {url}/sm-images/: {e}"}

        # 1. Flush any queued offline local deletions -> 5070 Ti Recycle Bin
        remote_deleted = []
        if deleted_remote and remote_writable:
            for r_href in list(deleted_remote):
                if r_href not in remote_imgs:
                    deleted_remote.discard(r_href)
                    continue
                rel = remote_imgs[r_href]["rel"]
                ok, sup, _ = _sm_recycle_remote_path(url, rel, timeout=12.0)
                if ok:
                    remote_deleted.append(rel)
                    deleted_remote.discard(r_href)
                    remote_imgs.pop(r_href, None)
                    synced.pop(r_href, None)
                elif not sup:
                    break

        removed_local = []
        removed_by_remote_set = set()
        tombstones_applied = 0

        def _unlink_local_rel(loc_sub):
            norm = str(loc_sub or "").replace("\\", "/").lstrip("/")
            if not norm:
                return
            removed_by_remote_set.add(norm.lower())
            lp = lm_paths.IMAGES_DIR / norm
            try:
                if lp.is_file():
                    lp.unlink()
                    _sm_prune_empty_local_dirs(lp, lm_paths.IMAGES_DIR)
                    removed_local.append("flux/" + norm)
            except Exception:
                pass

        # 1b. Apply explicit remote tombstones from GET /sm-api/images/tombstones
        if mirror_deletions:
            for t_rel in _sm_fetch_tombstones(url, timeout=6.0):
                t_href = "/sm-images/" + urllib.parse.quote(t_rel, safe="/")
                if t_href in remote_imgs:
                    continue
                did_hit = False
                if t_href in synced:
                    _unlink_local_rel(synced.pop(t_href))
                    did_hit = True
                for ak, av in list(aliases.items()):
                    if av == t_href:
                        _unlink_local_rel(ak)
                        aliases.pop(ak, None)
                        did_hit = True
                if t_rel.lower().startswith("rog-flow/"):
                    cand_sub = t_rel[len("rog-flow/"):].lstrip("/")
                    if cand_sub:
                        _unlink_local_rel(cand_sub)
                        did_hit = True
                if did_hit:
                    tombstones_applied += 1

        # 2. Mirror remote deletions locally: if a previously synced file vanished from 5070 Ti, remove local copy + any alias duplicates
        if mirror_deletions:
            for r_href, loc_sub in list(synced.items()):
                if r_href not in remote_imgs:
                    _unlink_local_rel(loc_sub)
                    for ak, av in list(aliases.items()):
                        if av == r_href:
                            _unlink_local_rel(ak)
                            aliases.pop(ak, None)
                    del synced[r_href]

        # Build reverse alias lookup so Step 3 promotes existing local files instead of downloading duplicates
        alias_by_href = {}
        for ak, av in list(aliases.items()):
            if av and (lm_paths.IMAGES_DIR / ak).is_file():
                alias_by_href.setdefault(av, ak)

        # 3. Download new remote images into Documents\LM-Runner\Images\5070ti\<rel>
        to_dl = []
        for r_href, info in remote_imgs.items():
            if (not force) and (r_href in deleted_remote):
                continue
            existing_loc = synced.get(r_href)
            if existing_loc and (lm_paths.IMAGES_DIR / existing_loc).is_file():
                continue
            # Promote existing aliased local copy instead of downloading a second copy into 5070ti/
            alias_loc = alias_by_href.get(r_href)
            if alias_loc and (lm_paths.IMAGES_DIR / alias_loc).is_file():
                synced[r_href] = alias_loc
                aliases.pop(alias_loc, None)
                continue
            rel = info["rel"]
            # If this file lives under rog-flow/<local_rel> and already exists at Documents/Images/<local_rel>, link it instead of duplicating
            if rel.lower().startswith("rog-flow/"):
                cand_sub = rel[len("rog-flow/"):].lstrip("/")
                if cand_sub and (lm_paths.IMAGES_DIR / cand_sub).is_file():
                    synced[r_href] = cand_sub
                    continue
            loc_sub = "5070ti/" + rel
            dst = lm_paths.IMAGES_DIR / loc_sub
            if not dst.is_file():
                to_dl.append((r_href, loc_sub, dst, info.get("mtime")))
            else:
                synced[r_href] = loc_sub

        downloaded = []
        errors = []
        def _dl_one(item):
            r_href, loc_sub, dst, rmtime = item
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(url + r_href, headers={"User-Agent": "LM-Runner/1.0"})
                with urllib.request.urlopen(req, timeout=20.0) as r:
                    data = r.read(30 * 1024 * 1024)
                tmp = dst.with_suffix(dst.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                if rmtime:
                    try:
                        os.utime(dst, (float(rmtime), float(rmtime)))
                    except Exception:
                        pass
                return r_href, loc_sub, None
            except Exception as e:
                return r_href, loc_sub, str(e)

        with ThreadPoolExecutor(max_workers=6) as ex:
            for r_href, loc_sub, err in ex.map(_dl_one, to_dl[:max_download]):
                if err:
                    errors.append(f"dl {loc_sub}: {err}")
                else:
                    synced[r_href] = loc_sub
                    downloaded.append("flux/" + loc_sub)

        # 4. Two-way push: upload local-only Documents\LM-Runner\Images\ files to /sm-images/rog-flow/{rel}
        uploaded = []
        to_up = []
        if push_local and remote_writable and lm_paths.IMAGES_DIR.is_dir():
            synced_locals = {v.lower() for v in synced.values()}
            alias_keys_low = {k.lower() for k in aliases.keys()}
            remote_size_to_href = {}
            for r_href, info in remote_imgs.items():
                sz = info.get("size")
                if sz:
                    remote_size_to_href[int(sz)] = r_href
            for lp in sorted(lm_paths.IMAGES_DIR.rglob("*"), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True):
                if not lp.is_file() or lp.suffix.lower() not in img_exts:
                    continue
                loc_rel = lp.relative_to(lm_paths.IMAGES_DIR).as_posix()
                low_rel = loc_rel.lower()
                if low_rel.startswith("5070ti/") or low_rel in synced_locals or low_rel in alias_keys_low or low_rel in removed_by_remote_set:
                    continue
                try:
                    sz = lp.stat().st_size
                except Exception:
                    continue
                # Skip uploading if an identical-size file is already on the 5070 Ti (e.g. a remote generation saved locally)
                if sz in remote_size_to_href:
                    aliases[low_rel] = remote_size_to_href[sz]
                    continue
                rem_rel = "rog-flow/" + loc_rel
                r_href = "/sm-images/" + urllib.parse.quote(rem_rel, safe="/")
                if r_href in remote_imgs:
                    synced[r_href] = loc_rel
                    continue
                if (not force) and (r_href in deleted_remote):
                    continue
                to_up.append((r_href, rem_rel, loc_rel, lp))

            def _up_one(item):
                r_href, rem_rel, loc_rel, lp = item
                try:
                    ok, msg = _sm_upload_remote_file(url, rem_rel, lp, timeout=30.0)
                    return r_href, loc_rel, (None if ok else msg)
                except Exception as e:
                    return r_href, loc_rel, str(e)

            with ThreadPoolExecutor(max_workers=4) as ex:
                for r_href, loc_rel, err in ex.map(_up_one, to_up[:max_upload]):
                    if err:
                        errors.append(f"up {loc_rel}: {err}")
                    else:
                        synced[r_href] = loc_rel
                        remote_imgs[r_href] = {"rel": "rog-flow/" + loc_rel, "size": None, "mtime": None}
                        uploaded.append("flux/" + loc_rel)

        st["synced"] = synced
        st["aliases"] = aliases
        st["deleted_remote"] = sorted(deleted_remote)
        _save_sm_sync_state(st)

    return {
        "ok": True,
        "remote_total": len(remote_imgs),
        "downloaded": len(downloaded),
        "uploaded": len(uploaded),
        "removed_local": len(removed_local),
        "remote_deleted": len(remote_deleted),
        "tombstones_applied": tombstones_applied,
        "remote_write_enabled": remote_writable,
        "pending_more": max(0, len(to_dl) - max_download) + max(0, len(to_up) - max_upload),
        "errors": errors[:8],
    }


def _shortlist_remote_loras(prompt, loras, chat_context=None, limit=42):
    """Score remote LoRAs against the user's prompt & chat context so the LLM Director gets a compact, relevant catalog."""
    import re
    if not loras:
        return []
    ctx_txt = " ".join(str(t.get("content") or "")[:300] for t in (chat_context or [])[-6:] if isinstance(t, dict))
    tokens = set(re.findall(r"[a-z0-9]{3,}", (str(prompt or "") + " " + ctx_txt).lower()))
    stop = {"the", "and", "with", "for", "from", "that", "this", "into", "over", "under", "make", "image", "draw", "photo", "picture", "style", "look", "like", "very", "more", "some", "have", "her", "his", "she", "him"}
    tokens -= stop

    scored = []
    style_defaults = []
    for l in loras:
        norm = l.replace("/", "\\")
        low = norm.lower()
        # Keep the Director's auto-shortlist focused on general-purpose Styles, Quality, Characters, LyCORIS, and Concepts
        parts = norm.split("\\")
        stem = Path(norm).stem.lower()
        ltoks = set(re.findall(r"[a-z0-9]{3,}", stem.replace("_", " ").replace("-", " ")))
        hits = 0
        for tk in tokens:
            if tk in ltoks:
                hits += 3
            elif len(tk) >= 4 and tk in stem:
                hits += 2
        if hits > 0:
            scored.append((hits, norm))
        elif len(parts) >= 2 and parts[1].lower() in ("quality modifiers", "styles"):
            style_defaults.append(norm)
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = [x[1] for x in scored[:limit]]
    if len(picked) < limit:
        for s in style_defaults:
            if s not in picked:
                picked.append(s)
                if len(picked) >= limit:
                    break
    return picked[:limit]


def flux_history_record(entry):
    """Append a generated image + Director prompt record to persistent cross-chat history (director_history.jsonl)."""
    if not isinstance(entry, dict) or not entry.get("rel"):
        return
    rec = dict(entry)
    rec.setdefault("ts", int(time.time()))
    rec.setdefault("filename", Path(str(rec["rel"])).name)
    try:
        FLUX_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _FLUX_HIST_LOCK:
            with open(FLUX_HISTORY_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def flux_history_list(limit=25, rel=None):
    """Return newest-first generated image history entries, or filter to a specific workspace rel / filename."""
    if not FLUX_HISTORY_FILE.is_file():
        return []
    rows = []
    try:
        with _FLUX_HIST_LOCK:
            lines = FLUX_HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
    except Exception:
        return []
    rows.reverse()
    if rel:
        q = str(rel).strip().replace("\\", "/").lower()
        qname = Path(q).name
        rows = [r for r in rows if str(r.get("rel") or "").replace("\\", "/").lower() == q or str(r.get("filename") or "").lower() == qname]
    return rows[:max(1, min(100, int(limit or 25)))]


def flux_history_context_block(ref_rels=None, limit=6):
    """Build a compact cross-chat memory block of attached reference image Director prompts + recent generations."""
    seen = set()
    ref_lines = []
    for rr in (ref_rels or []):
        matches = flux_history_list(limit=1, rel=rr)
        if matches:
            m = matches[0]
            key = m.get("rel") or m.get("filename")
            seen.add(key)
            dp = str(m.get("director_prompt") or m.get("user_prompt") or "").strip()
            ref_lines.append(
                f"- ATTACHED REF ({m.get('filename')}, {m.get('width')}x{m.get('height')}, {m.get('variant')}): "
                f"user asked \"{str(m.get('user_prompt') or '')[:160]}\" | Director prompt used: {dp[:650]}"
            )
    recent_lines = []
    for m in flux_history_list(limit=max(1, int(limit or 6)) + len(seen)):
        key = m.get("rel") or m.get("filename")
        if key in seen:
            continue
        seen.add(key)
        dp = str(m.get("director_prompt") or m.get("user_prompt") or "").strip()
        vc = str(m.get("vision_caption") or "").strip()
        title_s = f" (chat: {m.get('chat_title')})" if m.get("chat_title") else ""
        line = (
            f"- [{m.get('filename')}{title_s}] user: \"{str(m.get('user_prompt') or '')[:120]}\" | "
            f"Director prompt: {dp[:360]}"
        )
        if vc:
            line += f" | Visual reality (vision): {vc[:450]}"
        recent_lines.append(line)
        if len(recent_lines) >= int(limit or 6):
            break
    parts = []
    if ref_lines:
        parts.append("ORIGINAL DIRECTOR PROMPTS FOR ATTACHED REFERENCE IMAGES:\n" + "\n".join(ref_lines))
    if recent_lines:
        parts.append("RECENT GENERATED IMAGES FROM PRIOR TURNS / CHATS (for cross-chat continuity if referenced):\n" + "\n".join(recent_lines))
    return "\n\n".join(parts)


_META_REFUSAL_RE = re.compile(
    r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b|"
    r"i\s+(?:cannot|can't|won't|will not)\s+(?:fulfill|generate|assist|comply|create|expand|write|provide)|"
    r"unable to (?:fulfill|generate|assist|comply|create))",
    re.I,
)


def _summarize_comfy_prompt_json(raw_prompt_json):
    """Extract compact human-readable generation summary from a ComfyUI `prompt` PNG chunk."""
    out = {
        "positive_prompts": [],
        "negative_prompts": [],
        "checkpoints": [],
        "loras": [],
        "vaes": [],
        "adetailers": [],
        "upscalers": [],
        "controlnets": [],
        "seed": None,
        "steps": None,
        "cfg": None,
        "clip_skip": None,
        "alpha": None,
        "family": None,
        "sampler_name": None,
        "scheduler": None,
    }
    try:
        wf = json.loads(raw_prompt_json) if isinstance(raw_prompt_json, str) else raw_prompt_json
        if not isinstance(wf, dict):
            return out
        pos_ids, neg_ids = set(), set()
        for _, node in wf.items():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            inp = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
            if ct in ("KSampler", "KSamplerAdvanced"):
                if out["seed"] is None and inp.get("seed") is not None:
                    out["seed"] = inp.get("seed")
                if out["seed"] is None and inp.get("noise_seed") is not None:
                    out["seed"] = inp.get("noise_seed")
                if out["steps"] is None and inp.get("steps") is not None:
                    out["steps"] = inp.get("steps")
                if out["cfg"] is None and inp.get("cfg") is not None:
                    out["cfg"] = inp.get("cfg")
                if out["sampler_name"] is None and inp.get("sampler_name"):
                    out["sampler_name"] = str(inp.get("sampler_name"))
                if out["scheduler"] is None and inp.get("scheduler"):
                    out["scheduler"] = str(inp.get("scheduler"))
                if isinstance(inp.get("positive"), list) and inp["positive"]:
                    pos_ids.add(str(inp["positive"][0]))
                if isinstance(inp.get("negative"), list) and inp["negative"]:
                    neg_ids.add(str(inp["negative"][0]))
            elif ct in ("CFGGuider",):
                if out["cfg"] is None and inp.get("cfg") is not None:
                    out["cfg"] = inp.get("cfg")
                if isinstance(inp.get("positive"), list) and inp["positive"]:
                    pos_ids.add(str(inp["positive"][0]))
                if isinstance(inp.get("negative"), list) and inp["negative"]:
                    neg_ids.add(str(inp["negative"][0]))
            elif ct == "RandomNoise" and out["seed"] is None and inp.get("noise_seed") is not None:
                out["seed"] = inp.get("noise_seed")
            elif ct == "KSamplerSelect" and out["sampler_name"] is None and inp.get("sampler_name"):
                out["sampler_name"] = str(inp.get("sampler_name"))
            elif ct in ("BasicScheduler", "Flux2Scheduler") and out["steps"] is None and inp.get("steps") is not None:
                out["steps"] = inp.get("steps")
                if out["scheduler"] is None and inp.get("scheduler"):
                    out["scheduler"] = str(inp.get("scheduler"))
            elif ct in ("CheckpointLoaderSimple", "UNETLoader"):
                ck = inp.get("ckpt_name") or inp.get("unet_name")
                if ck and str(ck) not in out["checkpoints"]:
                    out["checkpoints"].append(str(ck))
            elif ct == "CLIPLoader" and inp.get("type") and out["family"] is None:
                ctype = str(inp["type"]).strip().lower()
                if ctype in ("flux3", "flux2", "krea2"):
                    out["family"] = ctype
                elif ctype == "lumina2":
                    out["family"] = "zimage"
            elif ct == "CLIPSetLastLayer" and inp.get("stop_at_clip_layer") is not None and out["clip_skip"] is None:
                try:
                    out["clip_skip"] = int(inp["stop_at_clip_layer"])
                except Exception:
                    pass
            elif ct == "ModelSamplingFlux" and inp.get("max_shift") is not None and out["alpha"] is None:
                try:
                    ms = float(inp["max_shift"])
                    if ms > 1.5:
                        out["alpha"] = round(math.exp(ms), 1)
                except Exception:
                    pass
            elif ct in ("LoraLoader", "LoraLoaderModelOnly"):
                ln = inp.get("lora_name")
                if ln:
                    st_m = inp.get("strength_model")
                    lbl = f"{ln}:{st_m}" if st_m is not None else str(ln)
                    if lbl not in out["loras"]:
                        out["loras"].append(lbl)
            elif ct == "VAELoader" and inp.get("vae_name"):
                vn = str(inp.get("vae_name"))
                if vn not in out["vaes"]:
                    out["vaes"].append(vn)
            elif ct == "UltralyticsDetectorProvider" and inp.get("model_name"):
                dn = str(inp.get("model_name"))
                if dn not in out["adetailers"]:
                    out["adetailers"].append(dn)
            elif ct == "UpscaleModelLoader" and inp.get("model_name"):
                un = str(inp.get("model_name"))
                if un not in out["upscalers"]:
                    out["upscalers"].append(un)
            elif ct == "ControlNetLoader" and inp.get("control_net_name"):
                cn = str(inp.get("control_net_name"))
                if cn not in out["controlnets"]:
                    out["controlnets"].append(cn)
        for nid, node in wf.items():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            inp = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
            if ct in ("CLIPTextEncode", "TextEncodeQwenImageEditPlus"):
                txt = str(inp.get("text") or inp.get("prompt") or "").strip()
                if not txt:
                    continue
                if str(nid) in neg_ids:
                    if txt not in out["negative_prompts"]:
                        out["negative_prompts"].append(txt)
                elif str(nid) in pos_ids or not out["positive_prompts"]:
                    if txt not in out["positive_prompts"]:
                        out["positive_prompts"].append(txt)
    except Exception:
        pass
    return out


def _parse_a1111_parameters(param_txt):
    """Parse A1111 / Forge / Stability Matrix `parameters` PNG text chunk into structured metadata."""
    s = str(param_txt or "").strip()
    if not s:
        return None
    out = {
        "positive_prompt": "",
        "clean_positive_prompt": "",
        "negative_prompt": "",
        "seed": None,
        "steps": None,
        "cfg": None,
        "sampler_name": None,
        "checkpoint": "",
        "vae": "",
        "loras": [],
        "width": None,
        "height": None,
    }
    try:
        lines = s.splitlines()
        settings_line = ""
        if lines and re.search(r"\bSteps:\s*\d+", lines[-1]):
            settings_line = lines.pop().strip()
        body = "\n".join(lines).strip()
        if "Negative prompt:" in body:
            pos_part, neg_part = body.split("Negative prompt:", 1)
            out["positive_prompt"] = pos_part.strip()
            out["negative_prompt"] = neg_part.strip()
        else:
            out["positive_prompt"] = body
        lora_re = re.compile(r"<lora:([^:>]+):([+-]?\d*\.?\d+)(?::[^>]+)?>", re.I)
        for lm in lora_re.finditer(out["positive_prompt"]):
            out["loras"].append(f"{lm.group(1).strip()}:{lm.group(2).strip()}")
        clean_p = lora_re.sub("", out["positive_prompt"])
        clean_p = re.sub(r",\s*,+", ", ", clean_p)
        clean_p = re.sub(r"\s{2,}", " ", clean_p).strip(" ,")
        out["clean_positive_prompt"] = clean_p
        if settings_line:
            kv = {}
            for m in re.finditer(r"([A-Za-z0-9 _-]+):\s*([^,]+)(?:,|$)", settings_line):
                kv[m.group(1).strip().lower()] = m.group(2).strip()
            if kv.get("steps"):
                try: out["steps"] = int(float(kv["steps"]))
                except Exception: pass
            if kv.get("cfg scale"):
                try: out["cfg"] = float(kv["cfg scale"])
                except Exception: pass
            if kv.get("seed"):
                try: out["seed"] = int(kv["seed"])
                except Exception: pass
            if kv.get("sampler"):
                out["sampler_name"] = kv["sampler"]
            if kv.get("model"):
                out["checkpoint"] = kv["model"]
            if kv.get("vae"):
                out["vae"] = kv["vae"]
            if kv.get("size"):
                sm = re.match(r"(\d+)\s*x\s*(\d+)", kv["size"], re.I)
                if sm:
                    out["width"], out["height"] = int(sm.group(1)), int(sm.group(2))
    except Exception:
        return None
    if not (out["positive_prompt"] or out["seed"] is not None or out["checkpoint"] or out["loras"]):
        return None
    return out


def read_image_metadata(image_path):
    """Read PNG/image metadata chunks including LM-Runner vision caption and ComfyUI prompt summary."""
    from PIL import Image
    p = Path(image_path)
    if not p.is_file():
        return {"ok": False, "error": f"Image not found: {image_path}"}
    try:
        size_bytes = p.stat().st_size
        with Image.open(p) as im:
            w, h = im.size
            fmt = str(im.format or p.suffix.lstrip(".").upper())
            raw_info = dict(im.info or {})
        str_info = {str(k): v for k, v in raw_info.items() if isinstance(v, str)}
        lm_meta = None
        if str_info.get("lmrunner_meta"):
            try:
                parsed = json.loads(str_info["lmrunner_meta"])
                if isinstance(parsed, dict):
                    lm_meta = parsed
            except Exception:
                lm_meta = None
        comfy_summary = _summarize_comfy_prompt_json(str_info["prompt"]) if str_info.get("prompt") else None
        a1111_summary = _parse_a1111_parameters(str_info.get("parameters") or "")
        vis_cap = str(str_info.get("lmrunner_vision_caption") or "").strip()
        desc = str(str_info.get("Description") or str_info.get("Comment") or "").strip()
        if not vis_cap and isinstance(lm_meta, dict) and lm_meta.get("vision_caption"):
            vis_cap = str(lm_meta["vision_caption"]).strip()
        return {
            "ok": True,
            "path": str(p.name),
            "width": w,
            "height": h,
            "format": fmt,
            "size": size_bytes,
            "vision_caption": vis_cap,
            "description": desc,
            "parameters": str(str_info.get("parameters") or "").strip(),
            "lmrunner_meta": lm_meta,
            "comfy_summary": comfy_summary,
            "a1111_summary": a1111_summary,
            "has_comfy_prompt": bool(str_info.get("prompt")),
            "has_comfy_workflow": bool(str_info.get("workflow")),
            "raw_keys": sorted(list(str_info.keys())),
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _capture_png_metadata(src_path):
    """Snapshot all string PNG metadata chunks + (width, height) BEFORE any overwrite/post-op."""
    from PIL import Image
    p = Path(src_path)
    if not p.is_file():
        return {}, None
    try:
        with Image.open(p) as im:
            size = im.size
            raw_info = dict(im.info or {})
        str_info = {str(k): v for k, v in raw_info.items() if isinstance(v, str)}
        return str_info, size
    except Exception:
        return {}, None


def _apply_preserved_png_metadata(out_path, src_info, src_name="", src_size=None, op_meta=None):
    """Preserve original PNG metadata chunks verbatim on an upscaled or ADetailer output PNG.
    Saves the post-op workflow's own `prompt`/`workflow` under `lmrunner_post_prompt`/`lmrunner_post_workflow`
    so the original generation metadata remains intact for Iterate & inspection."""
    import os
    from PIL import Image, PngImagePlugin
    p = Path(out_path)
    if not p.is_file():
        return False
    src_info = dict(src_info or {})
    op_meta = dict(op_meta or {})
    try:
        im_out = Image.open(p)
        is_png = (str(im_out.format or "").upper() == "PNG") or (p.suffix.lower() == ".png")
        if not is_png:
            im_out.close()
            return False
        post_info = {str(k): v for k, v in dict(im_out.info or {}).items() if isinstance(v, str)}
        im_out.load()
        pnginfo = PngImagePlugin.PngInfo()

        # Copy all original string metadata chunks verbatim (except lmrunner_meta which we merge below)
        for k, v in src_info.items():
            if k == "lmrunner_meta":
                continue
            pnginfo.add_text(k, v)

        # Keep the post-op workflow's own prompt/workflow chunks separately without clobbering originals
        if post_info.get("prompt"):
            pnginfo.add_text("lmrunner_post_prompt", post_info["prompt"])
        if post_info.get("workflow"):
            pnginfo.add_text("lmrunner_post_workflow", post_info["workflow"])

        # Merge/create lmrunner_meta preserving original generation fields + recording post_ops
        meta_obj = {}
        if src_info.get("lmrunner_meta"):
            try:
                parsed = json.loads(src_info["lmrunner_meta"])
                if isinstance(parsed, dict):
                    meta_obj = dict(parsed)
            except Exception:
                meta_obj = {}
        if src_size and len(src_size) == 2 and not meta_obj.get("source_width"):
            meta_obj["source_width"] = int(src_size[0])
            meta_obj["source_height"] = int(src_size[1])
        if src_name and not meta_obj.get("source_file"):
            meta_obj["source_file"] = str(src_name)
        post_ops = list(meta_obj.get("post_ops") or [])
        op_rec = {k: v for k, v in op_meta.items() if v is not None}
        op_rec["ts"] = int(time.time())
        post_ops.append(op_rec)
        meta_obj["post_ops"] = post_ops
        if op_meta.get("op") in ("upscale", "impact_upscale") or op_meta.get("scale") is not None:
            meta_obj["upscaled"] = {
                "scale": op_meta.get("scale"),
                "model": op_meta.get("model"),
                "hires": bool(op_meta.get("hires")),
                "width": im_out.size[0],
                "height": im_out.size[1],
            }
        pnginfo.add_text("lmrunner_meta", json.dumps(meta_obj, ensure_ascii=False))

        tmp_path = p.with_name(f"{p.stem}.pmeta_tmp.png")
        im_out.save(tmp_path, format="PNG", pnginfo=pnginfo)
        im_out.close()
        os.replace(tmp_path, p)
        return True
    except Exception:
        try:
            tmp_path = p.with_name(f"{p.stem}.pmeta_tmp.png")
            if tmp_path.is_file():
                tmp_path.unlink()
        except Exception:
            pass
        return False


def _embed_lmrunner_meta(out_path, meta, prompt=""):
    """Embed `lmrunner_meta` (including `lora_plan` + base dimensions) on a generated PNG
    when vision captioning is skipped or unavailable, preserving ComfyUI chunks verbatim."""
    import os
    from PIL import Image, PngImagePlugin
    p = Path(out_path)
    if not p.is_file():
        return False
    try:
        im_src = Image.open(p)
        is_png = (str(im_src.format or "").upper() == "PNG") or (p.suffix.lower() == ".png")
        if not is_png:
            im_src.close()
            return False
        info_copy = {str(k): v for k, v in dict(im_src.info or {}).items() if isinstance(v, str)}
        w_cur, h_cur = im_src.size
        im_src.load()
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in info_copy.items():
            if k == "lmrunner_meta":
                continue
            pnginfo.add_text(k, v)
        prev = {}
        if info_copy.get("lmrunner_meta"):
            try:
                parsed = json.loads(info_copy["lmrunner_meta"])
                if isinstance(parsed, dict):
                    prev = parsed
            except Exception:
                prev = {}
        meta_obj = dict(prev)
        meta_obj.update({
            "original_prompt": str(prompt or prev.get("original_prompt") or ""),
            "director_prompt": str(meta.get("upsampled_prompt") or prompt or prev.get("director_prompt") or ""),
            "negative_prompt": str(meta.get("negative_prompt") or prev.get("negative_prompt") or ""),
            "variant": str(meta.get("variant") or prev.get("variant") or ""),
            "model_info": str(meta.get("checkpoint") or meta.get("unet") or prev.get("model_info") or ""),
            "loras": list(meta.get("loras") or prev.get("loras") or []),
            "lora_plan": list(meta.get("lora_plan") or prev.get("lora_plan") or []),
            "pipeline": list(meta.get("pipeline") or prev.get("pipeline") or []),
            "wiring_family": meta.get("wiring_family") or prev.get("wiring_family") or None,
            "seed": meta.get("seed") if meta.get("seed") is not None else prev.get("seed"),
            "source_width": int(meta.get("width") or prev.get("source_width") or w_cur),
            "source_height": int(meta.get("height") or prev.get("source_height") or h_cur),
            "updated_at": int(time.time()),
        })
        pnginfo.add_text("lmrunner_meta", json.dumps(meta_obj, ensure_ascii=False))
        tmp_path = p.with_name(f"{p.stem}.lmeta_tmp.png")
        im_src.save(tmp_path, format="PNG", pnginfo=pnginfo)
        im_src.close()
        os.replace(tmp_path, p)
        return True
    except Exception:
        try:
            tmp_path = p.with_name(f"{p.stem}.lmeta_tmp.png")
            if tmp_path.is_file():
                tmp_path.unlink()
        except Exception:
            pass
        return False


def vision_caption_and_tag_image(
    image_path,
    original_prompt="",
    director_prompt="",
    negative_prompt="",
    model_info="",
    loras=None,
    lora_plan=None,
    variant="",
    seed=None,
    llm_base="http://127.0.0.1:8080/v1",
):
    """Scan a generated image with the active LLM's vision layer and atomically write an
    image-model-friendly description into the PNG's metadata (reorganizing & replacing prior
    prompt/description elements while preserving ComfyUI `prompt` and `workflow` chunks verbatim)."""
    import base64, io, os, urllib.error
    from PIL import Image, PngImagePlugin

    t0 = time.time()
    p = Path(image_path)
    if not p.is_file():
        return {"ok": False, "error": f"Image not found: {image_path}"}

    meta_before = read_image_metadata(p)
    prior_candidates = []
    if meta_before.get("ok"):
        if meta_before.get("vision_caption"):
            prior_candidates.append(meta_before["vision_caption"])
        elif meta_before.get("description"):
            prior_candidates.append(meta_before["description"])
        lm_prev = meta_before.get("lmrunner_meta") or {}
        if not original_prompt and lm_prev.get("original_prompt"):
            original_prompt = str(lm_prev["original_prompt"])
        if not director_prompt and lm_prev.get("director_prompt"):
            director_prompt = str(lm_prev["director_prompt"])
        if not negative_prompt and lm_prev.get("negative_prompt"):
            negative_prompt = str(lm_prev["negative_prompt"])
        if not model_info and lm_prev.get("model_info"):
            model_info = str(lm_prev["model_info"])
        if not loras and lm_prev.get("loras"):
            loras = list(lm_prev["loras"])
        if not variant and lm_prev.get("variant"):
            variant = str(lm_prev["variant"])
        if seed is None and lm_prev.get("seed") is not None:
            seed = lm_prev["seed"]
        cs = meta_before.get("comfy_summary") or {}
        if not director_prompt and cs.get("positive_prompts"):
            director_prompt = str(cs["positive_prompts"][0])
        if not model_info and cs.get("checkpoints"):
            model_info = str(cs["checkpoints"][0])
        if not loras and cs.get("loras"):
            loras = list(cs["loras"])
        if seed is None and cs.get("seed") is not None:
            seed = cs.get("seed")
    if director_prompt and director_prompt not in prior_candidates:
        prior_candidates.append(director_prompt)
    elif original_prompt and original_prompt not in prior_candidates:
        prior_candidates.append(original_prompt)
    prior_desc = "\n".join(x.strip() for x in prior_candidates if str(x or "").strip())[:2400]

    # Encode resized JPEG for fast multimodal inference
    try:
        with Image.open(p) as im_enc:
            im_rgb = im_enc.convert("RGB")
            im_rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im_rgb.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as e:
        return {"ok": False, "error": f"Failed to encode image: {e}"}

    # Load local Danbooru Tag Taxonomy knowledge for taxonomy-aware vision tagging
    _dt_mod = None
    _dt_guide = ""
    try:
        import danbooru_tags as _dt_mod
        if _dt_mod.ensure_loaded_sync():
            _dt_guide = _dt_mod.build_vision_taxonomy_prompt_guide(prior_desc)
    except Exception:
        _dt_mod = None
        _dt_guide = ""

    sys_msg = (
        "You are an expert visual tagger and image-prompt engineer.\n"
        "Inspect the attached image carefully and write ONE crisp, concrete, image-model-friendly description "
        "of what is ACTUALLY visibly rendered in the image.\n"
        "Organize elements cleanly in this order:\n"
        "1) Primary subject(s), appearance, pose, expression, and gaze\n"
        "2) Clothing, hair, accessories, and textures\n"
        "3) Props, objects, and action\n"
        "4) Environment, architecture, and background details\n"
        "5) Lighting, color palette, and atmosphere\n"
        "6) Camera framing/angle and visual medium/art style\n\n"
        "Critical reorganization rules:\n"
        "- If prior prompt/metadata text is provided, keep accurate subject/character terms ONLY where visibly present.\n"
        "- REMOVE any prompt element, creature, object, color, or detail that did NOT actually render in the image.\n"
        "- CORRECT details that rendered differently than requested.\n"
        "- REORGANIZE and REPLACE the entire description cleanly — zero duplication, zero leftover stale phrases.\n"
        "- Write directly in comma-separated canonical Danbooru tags and concise descriptive phrases suitable for feeding back into an image generator.\n"
        "- No preamble ('This image shows...'), no markdown fences, no bullet lists, no meta-commentary."
        + _dt_guide
    )
    user_txt = (
        (f"PRIOR PROMPT / DESCRIPTION METADATA (reorganize and replace inaccurate or missing elements with what is visibly in the image):\n{prior_desc}\n\n" if prior_desc else "")
        + "Output ONLY the single reorganized image-model-friendly description."
    )
    user_content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": user_txt},
    ]

    caption = None
    used_mid = None
    saw_text_only = False
    last_err = ""
    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=4) as mr:
                md = json.load(mr)
                m0 = (md.get("data") or [{}])[0]
                mid = m0.get("id") or "local"
                arch = m0.get("architecture") if isinstance(m0.get("architecture"), dict) else {}
                mods = arch.get("input_modalities")
                if isinstance(mods, list) and mods and ("image" not in [str(x).lower() for x in mods]):
                    saw_text_only = True
                    continue
            payload = json.dumps({
                "model": mid,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.3,
                "max_tokens": 450,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as cr:
                ch = (json.load(cr).get("choices") or [{}])[0]
                txt = ((ch.get("message") or {}).get("content") or "").strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = re.sub(r"^```[a-z]*\s*|\s*```$", "", txt, flags=re.I).strip()
            if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
                txt = txt[1:-1].strip()
            txt = re.sub(r"\s{2,}", " ", txt.replace("\r", " ").replace("\n", " ")).strip()
            if len(txt) >= 15 and not _META_REFUSAL_RE.match(txt):
                caption = txt
                used_mid = mid
                break
        except urllib.error.HTTPError as he:
            if he.code in (400, 422):
                saw_text_only = True
                last_err = f"HTTP {he.code} (text-only)"
                continue
            last_err = f"HTTP {he.code}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            continue

    if not caption:
        if saw_text_only:
            return {"ok": False, "skipped": True, "reason": "Active LLM is text-only (no vision input support)"}
        return {"ok": False, "skipped": True, "reason": last_err or "Vision LLM unavailable"}

    # Canonicalize & order recognized Danbooru tags using the local taxonomy DB
    danbooru_info = {"caption": caption, "danbooru_tags": [], "matched_count": 0, "canonicalized_count": 0}
    if _dt_mod is not None:
        try:
            danbooru_info = _dt_mod.canonicalize_vision_tags(caption)
            if danbooru_info.get("caption"):
                caption = danbooru_info["caption"]
        except Exception:
            pass

    # Atomically rewrite PNG metadata preserving ComfyUI `prompt` & `workflow` chunks verbatim
    written_to_png = False
    replace_keys = {"Description", "Comment", "lmrunner_vision_caption", "lmrunner_meta"}
    try:
        im_src = Image.open(p)
        is_png = (str(im_src.format or "").upper() == "PNG") or (p.suffix.lower() == ".png")
        if is_png:
            info_copy = dict(im_src.info or {})
            im_src.load()
            pnginfo = PngImagePlugin.PngInfo()
            for k, v in info_copy.items():
                if k in replace_keys or not isinstance(v, str):
                    continue
                pnginfo.add_text(k, v)
            prev_lm = {}
            if info_copy.get("lmrunner_meta"):
                try:
                    parsed = json.loads(info_copy["lmrunner_meta"])
                    if isinstance(parsed, dict):
                        prev_lm = parsed
                except Exception:
                    prev_lm = {}
            meta_obj = dict(prev_lm)
            meta_obj.update({
                "vision_caption": caption,
                "vision_model": used_mid,
                "vision_danbooru_tags": danbooru_info.get("danbooru_tags") or [],
                "original_prompt": str(original_prompt or ""),
                "director_prompt": str(director_prompt or ""),
                "negative_prompt": str(negative_prompt or ""),
                "variant": str(variant or ""),
                "model_info": str(model_info or ""),
                "loras": list(loras or []),
                "lora_plan": list(lora_plan if lora_plan is not None else (prev_lm.get("lora_plan") or [])),
                "seed": seed,
                "source_width": int(prev_lm.get("source_width") or im_src.size[0]),
                "source_height": int(prev_lm.get("source_height") or im_src.size[1]),
                "reorganized_from_prior": bool(prior_desc),
                "updated_at": int(time.time()),
            })
            pnginfo.add_text("Description", caption)
            pnginfo.add_text("lmrunner_vision_caption", caption)
            pnginfo.add_text("lmrunner_meta", json.dumps(meta_obj, ensure_ascii=False))
            tmp_path = p.with_name(f"{p.stem}.vtag_tmp.png")
            im_src.save(tmp_path, format="PNG", pnginfo=pnginfo)
            im_src.close()
            os.replace(tmp_path, p)
            written_to_png = True
        else:
            im_src.close()
    except Exception as e:
        try:
            tmp_path = p.with_name(f"{p.stem}.vtag_tmp.png")
            if tmp_path.is_file():
                tmp_path.unlink()
        except Exception:
            pass
        return {
            "ok": True,
            "caption": caption,
            "model": used_mid,
            "secs": round(time.time() - t0, 2),
            "written_to_png": False,
            "reorganized": bool(prior_desc),
            "danbooru_tags": danbooru_info.get("danbooru_tags") or [],
            "danbooru_matched": int(danbooru_info.get("matched_count") or 0),
            "danbooru_canonicalized": int(danbooru_info.get("canonicalized_count") or 0),
            "write_error": f"{type(e).__name__}: {e}",
        }

    return {
        "ok": True,
        "caption": caption,
        "model": used_mid,
        "secs": round(time.time() - t0, 2),
        "written_to_png": written_to_png,
        "reorganized": bool(prior_desc),
        "danbooru_tags": danbooru_info.get("danbooru_tags") or [],
        "danbooru_matched": int(danbooru_info.get("matched_count") or 0),
        "danbooru_canonicalized": int(danbooru_info.get("canonicalized_count") or 0),
    }


def _finalize_flux_output(out_path, meta, prompt, vision_tag=True, job_id=None):
    """Optionally run active-LLM vision captioning & PNG metadata rewrite, always embedding
    `lmrunner_meta` (including `lora_plan` + base size) when vision tagging is skipped/unavailable."""
    wrote_meta = False
    if vision_tag and Path(out_path).is_file():
        if job_id:
            flux_job_update(job_id, stage="captioning", pct=96, label="👁️ Vision model scanning image & updating PNG metadata…")
        try:
            vr = vision_caption_and_tag_image(
                out_path,
                original_prompt=str(prompt or ""),
                director_prompt=str(meta.get("upsampled_prompt") or prompt or ""),
                negative_prompt=str(meta.get("negative_prompt") or ""),
                model_info=str(meta.get("checkpoint") or meta.get("unet") or ""),
                loras=list(meta.get("loras") or []),
                lora_plan=list(meta.get("lora_plan") or []),
                variant=str(meta.get("variant") or ""),
                seed=meta.get("seed"),
            )
            if vr.get("ok") and vr.get("caption"):
                meta["vision_caption"] = vr["caption"]
                meta["vision_model"] = vr.get("model")
                meta["vision_secs"] = vr.get("secs")
                meta["vision_reorganized"] = bool(vr.get("reorganized"))
                meta["vision_png_tagged"] = bool(vr.get("written_to_png"))
                wrote_meta = bool(vr.get("written_to_png"))
        except Exception:
            pass
    if (not wrote_meta) and Path(out_path).is_file():
        try:
            _embed_lmrunner_meta(out_path, meta, prompt=prompt)
        except Exception:
            pass
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Syncing output & metadata…", pct=99)
    return meta

# Live FLUX/ComfyUI job progress & iteration preview store (polled by LM Chat via /flux/progress & /flux/preview)
_FLUX_JOBS = {}
_FLUX_JOBS_LOCK = threading.Lock()
_FLUX_LATEST_JOB = None

_NODE_STAGE_LABELS = {
    "CheckpointLoaderSimple": ("loading", "Loading checkpoint weights…"),
    "CLIPSetLastLayer": ("loading", "Configuring CLIP layers…"),
    "UNETLoader": ("loading", "Loading diffusion transformer weights…"),
    "CLIPLoader": ("loading", "Loading text/vision encoder…"),
    "VAELoader": ("loading", "Loading VAE…"),
    "LoraLoader": ("loading", "Applying LoRA…"),
    "LoraLoaderModelOnly": ("loading", "Applying LoRA…"),
    "PerturbedAttentionGuidance": ("loading", "Applying PAG guidance…"),
    "RescaleCFG": ("loading", "Applying RescaleCFG…"),
    "FreeU_V2": ("loading", "Applying FreeU v2…"),
    "ControlNetLoader": ("loading", "Loading ControlNet / T2I-Adapter…"),
    "Canny": ("encoding", "Extracting Canny edges…"),
    "ControlNetApplyAdvanced": ("encoding", "Applying ControlNet guidance…"),
    "UltralyticsDetectorProvider": ("loading", "Loading ADetailer YOLO detector…"),
    "SAMLoader": ("loading", "Loading SAM mask model…"),
    "FaceDetailer": ("sampling", "Running ADetailer (Face/Hands)…"),
    "SegmDetectorSEGS": ("encoding", "Segmenting subject (YOLO-Seg)…"),
    "DetailerForEach": ("sampling", "Running Impact DetailerForEach…"),
    "ImpactMakeTileSEGS": ("encoding", "Building Impact tile grid…"),
    "RegionalSampler": ("sampling", "Running Impact Regional Sampler…"),
    "IterativeImageUpscale": ("upscaling", "Running Impact Iterative Upscale…"),
    "LoadImage": ("encoding", "Loading reference image…"),
    "ImageScaleToTotalPixels": ("encoding", "Scaling reference image…"),
    "VAEEncode": ("encoding", "Encoding reference latent…"),
    "ReferenceLatent": ("encoding", "Binding reference latent…"),
    "ReferenceMultiLatent": ("encoding", "Binding reference latents…"),
    "TextEncodeQwenImageEditPlus": ("encoding", "Encoding style reference…"),
    "CLIPTextEncode": ("encoding", "Encoding prompt…"),
    "ModelSamplingFlux": ("sampling", "Preparing timestep schedule…"),
    "KSampler": ("sampling", "Sampling…"),
    "SamplerCustomAdvanced": ("sampling", "Sampling…"),
    "VAEDecode": ("decoding", "Decoding final image (VAE)…"),
    "VAEDecodeTiled": ("decoding", "Decoding final image (Tiled VAE)…"),
    "UpscaleModelLoader": ("upscaling", "Loading Real-ESRGAN upscaler…"),
    "ImageUpscaleWithModel": ("upscaling", "Running Real-ESRGAN upscale…"),
    "ImageScale": ("upscaling", "Resizing target canvas…"),
    "LocalAIConsistencyFilter": ("scoring", "Running consistency & OCR scoring…"),
    "SaveImage": ("saving", "Saving output image…"),
}


def flux_job_init(job_id, variant="", width=1024, height=1024, prompt="", chat_id=""):
    global _FLUX_LATEST_JOB
    if not job_id:
        return None
    now = time.time()
    rec = {
        "job_id": str(job_id),
        "chat_id": str(chat_id or ""),
        "stage": "starting",
        "label": "Starting ComfyUI pipeline…",
        "node": "",
        "node_class": "",
        "step": 0,
        "max_steps": 0,
        "pct": 0,
        "variant": str(variant or ""),
        "width": int(width or 1024),
        "height": int(height or 1024),
        "prompt": str(prompt or ""),
        "upsampled_prompt": None,
        "upsample_model": None,
        "upsample_secs": 0.0,
        "director_note": None,
        "lora_plan": [],
        "started_at": now,
        "sample_started_at": None,
        "updated_at": now,
        "finished_at": None,
        "preview_bytes": None,
        "preview_mime": "image/jpeg",
        "preview_seq": 0,
        "done": False,
        "error": None,
        "result": None,
    }
    with _FLUX_JOBS_LOCK:
        _FLUX_JOBS[str(job_id)] = rec
        _FLUX_LATEST_JOB = str(job_id)
        if len(_FLUX_JOBS) > 24:
            oldest = sorted(_FLUX_JOBS.items(), key=lambda kv: kv[1].get("updated_at", 0))[:len(_FLUX_JOBS) - 24]
            for k, _ in oldest:
                if k != _FLUX_LATEST_JOB:
                    _FLUX_JOBS.pop(k, None)
    return rec


def flux_job_finish(job_id, result=None):
    if not job_id:
        return
    with _FLUX_JOBS_LOCK:
        rec = _FLUX_JOBS.get(str(job_id))
        if not rec:
            return
        now = time.time()
        rec["stage"] = "done"
        rec["label"] = "Done"
        rec["pct"] = 100
        rec["done"] = True
        rec["finished_at"] = now
        rec["updated_at"] = now
        if result is not None:
            rec["result"] = result


def _snapshot_job(rec, now):
    elapsed = max(0.0, (float(rec["finished_at"]) if rec.get("finished_at") else now) - float(rec.get("started_at") or now))
    step = int(rec.get("step") or 0)
    max_steps = int(rec.get("max_steps") or 0)
    eta_s = None
    if not rec.get("done") and rec.get("stage") == "sampling" and step >= 1 and max_steps > step:
        s0 = rec.get("sample_started_at")
        if s0 and now > s0:
            per_step = (now - s0) / float(step)
            eta_s = round(max(0.0, per_step * (max_steps - step)), 1)
    out = {k: v for k, v in rec.items() if k not in ("preview_bytes", "started_at", "sample_started_at", "updated_at")}
    out["ok"] = True
    out["found"] = True
    out["has_preview"] = bool(rec.get("preview_bytes"))
    out["elapsed_s"] = round(elapsed, 1)
    out["eta_s"] = eta_s
    return out


def flux_active_jobs(recent_secs=180):
    now = time.time()
    active, recent = [], []
    with _FLUX_JOBS_LOCK:
        for rec in sorted(_FLUX_JOBS.values(), key=lambda r: float(r.get("started_at") or 0), reverse=True):
            if not rec.get("done"):
                # Auto-expire orphaned jobs untouched for >20 min
                if now - float(rec.get("updated_at") or now) < 1200:
                    active.append(_snapshot_job(rec, now))
            else:
                fin = float(rec.get("finished_at") or rec.get("updated_at") or 0)
                if (now - fin) <= float(recent_secs) and (rec.get("result") or rec.get("error")):
                    recent.append(_snapshot_job(rec, now))
    return {"ok": True, "active": active, "recent": recent[:6]}


def flux_job_update(job_id, **kw):
    if not job_id:
        return
    with _FLUX_JOBS_LOCK:
        rec = _FLUX_JOBS.get(str(job_id))
        if not rec:
            return
        now = time.time()
        for k, v in kw.items():
            rec[k] = v
        if kw.get("stage") == "sampling" and rec.get("sample_started_at") is None:
            rec["sample_started_at"] = now
        if kw.get("step") == 0 and kw.get("stage") in ("upscaling", "loading", "starting"):
            rec["sample_started_at"] = None
        if kw.get("done") and rec.get("finished_at") is None:
            rec["finished_at"] = now
        rec["updated_at"] = now


def flux_job_set_preview(job_id, raw_bytes, mime="image/jpeg"):
    if not job_id or not raw_bytes:
        return
    with _FLUX_JOBS_LOCK:
        rec = _FLUX_JOBS.get(str(job_id))
        if not rec:
            return
        rec["preview_bytes"] = raw_bytes
        rec["preview_mime"] = mime or "image/jpeg"
        rec["preview_seq"] = int(rec.get("preview_seq") or 0) + 1
        rec["updated_at"] = time.time()


def flux_job_status(job_id=None):
    with _FLUX_JOBS_LOCK:
        jid = str(job_id or _FLUX_LATEST_JOB or "")
        rec = _FLUX_JOBS.get(jid)
        if not rec:
            return {"ok": False, "found": False, "job_id": jid}
        return _snapshot_job(rec, time.time())


def flux_job_preview(job_id=None):
    with _FLUX_JOBS_LOCK:
        jid = str(job_id or _FLUX_LATEST_JOB or "")
        rec = _FLUX_JOBS.get(jid)
        if not rec or not rec.get("preview_bytes"):
            return None, None
        return rec["preview_bytes"], rec.get("preview_mime") or "image/jpeg"


def flux_interrupt(base_url=None):
    ok = False
    targets = [base_url] if base_url else list(dict.fromkeys([COMFY] + list(_ACTIVE_JOB_BACKEND.values()) + [remote_comfy_get_config().get("url")]))
    for t in targets:
        if not t:
            continue
        try:
            req = urllib.request.Request(_norm_comfy_url(t) + "/interrupt", b"{}", {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=4) as r:
                r.read()
                if r.status < 300:
                    ok = True
        except Exception:
            pass
    return ok


def flux_queue_status():
    """Return live ComfyUI queue counts and device stats for the Studio drawer."""
    out = {"ok": True, "comfy_up": False, "running": 0, "pending": 0, "vram_free_gb": None, "vram_total_gb": None, "active_jobs": len(flux_active_jobs().get("active") or [])}
    try:
        q = json.load(urllib.request.urlopen(COMFY + "/queue", timeout=2.5))
        out["comfy_up"] = True
        out["running"] = len(q.get("queue_running") or [])
        out["pending"] = len(q.get("queue_pending") or [])
        st = json.load(urllib.request.urlopen(COMFY + "/system_stats", timeout=2.5))
        devs = st.get("devices") or []
        if devs:
            d0 = devs[0]
            if d0.get("vram_free") is not None:
                out["vram_free_gb"] = round(float(d0["vram_free"]) / (1024 ** 3), 1)
            if d0.get("vram_total") is not None:
                out["vram_total_gb"] = round(float(d0["vram_total"]) / (1024 ** 3), 1)
    except Exception:
        pass
    return out


def _parse_comfy_preview(raw):
    """Parse ComfyUI binary WebSocket preview frames (BinaryEventTypes 1=PREVIEW_IMAGE, 4=PREVIEW_IMAGE_WITH_METADATA)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) <= 8:
        return None, None
    ev = struct.unpack(">I", raw[:4])[0]
    if ev == 1:  # PREVIEW_IMAGE: 4B event + 4B img_type (1=JPEG, 2=PNG) + image bytes
        itype = struct.unpack(">I", raw[4:8])[0]
        return bytes(raw[8:]), ("image/png" if itype == 2 else "image/jpeg")
    if ev == 4:  # PREVIEW_IMAGE_WITH_METADATA: 4B event + 4B meta_len + json + image bytes
        mlen = struct.unpack(">I", raw[4:8])[0]
        if len(raw) <= 8 + mlen:
            return None, None
        mime = "image/jpeg"
        try:
            meta = json.loads(raw[8:8 + mlen].decode("utf-8", errors="replace"))
            mime = str(meta.get("image_type") or "image/jpeg")
        except Exception:
            pass
        return bytes(raw[8 + mlen:]), mime
    return None, None


def up(base_url=None):
    try:
        urllib.request.urlopen(_norm_comfy_url(base_url or COMFY) + "/system_stats", timeout=3)
        return True
    except Exception:
        return False


def _post(path, obj, base_url=None):
    base = _norm_comfy_url(base_url or COMFY)
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def _fetch_output_image(img_info, dst_path, base_url=None):
    """Copy a local ComfyUI output image or download it over HTTP /view from a remote ComfyUI peer."""
    import urllib.parse
    base = _norm_comfy_url(base_url or COMFY)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if base == COMFY:
        src = COMFY_DIR / "output" / img_info.get("subfolder", "") / img_info["filename"]
        shutil.copy(src, dst)
        return dst
    qs = urllib.parse.urlencode({
        "filename": img_info.get("filename") or "",
        "subfolder": img_info.get("subfolder") or "",
        "type": img_info.get("type") or "output",
    })
    with urllib.request.urlopen(f"{base}/view?{qs}", timeout=60) as resp:
        dst.write_bytes(resp.read())
    return dst


def _run(wf, timeout=1800, job_id=None, stage_prefix="", base_url=None):
    base = _norm_comfy_url(base_url or COMFY)
    ws_base = _ws_url_for(base)
    cid = f"lmrunner-{uuid.uuid4().hex[:8]}"
    stop_ws = threading.Event()
    ws_ready = threading.Event()
    ws_prompt_id = {"pid": None}
    if job_id:
        _ACTIVE_JOB_BACKEND[str(job_id)] = base

    def _ws_loop():
        try:
            from websockets.sync.client import connect as ws_connect
        except Exception:
            ws_ready.set()
            return
        try:
            with ws_connect(f"{ws_base}?clientId={cid}", open_timeout=5, close_timeout=2, max_size=16 * 1024 * 1024) as ws:
                ws_ready.set()
                while not stop_ws.is_set():
                    try:
                        msg = ws.recv(timeout=0.4)
                    except TimeoutError:
                        continue
                    except Exception:
                        break
                    if isinstance(msg, (bytes, bytearray)):
                        img_b, mime = _parse_comfy_preview(msg)
                        if img_b and job_id:
                            flux_job_set_preview(job_id, img_b, mime)
                        continue
                    if not isinstance(msg, str) or not job_id:
                        continue
                    try:
                        ev = json.loads(msg)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    d = ev.get("data") or {}
                    pid_cur = ws_prompt_id["pid"]
                    if pid_cur and d.get("prompt_id") and d.get("prompt_id") != pid_cur:
                        continue
                    pfx = (stage_prefix + " · ") if stage_prefix else ""
                    if etype == "executing":
                        nid = d.get("node")
                        if nid is None:
                            flux_job_update(job_id, stage="finishing", label=f"{pfx}Finalizing output…", pct=100)
                        else:
                            ctype = (wf.get(str(nid)) or {}).get("class_type", "")
                            st, lbl = _NODE_STAGE_LABELS.get(ctype, ("running", f"Running {ctype or 'node'}…"))
                            upd = {"stage": st, "node": str(nid), "node_class": ctype, "label": f"{pfx}{lbl}"}
                            if st == "decoding":
                                upd["pct"] = 96
                            elif st == "saving":
                                upd["pct"] = 99
                            flux_job_update(job_id, **upd)
                    elif etype == "progress":
                        val = int(d.get("value") or 0)
                        mx = int(d.get("max") or 0)
                        pct = int(round(100.0 * val / mx)) if mx > 0 else 0
                        lbl = f"{pfx}Sampling · Step {val} / {mx} ({pct}%)" if mx > 0 else f"{pfx}Sampling…"
                        flux_job_update(job_id, stage="sampling", step=val, max_steps=mx, pct=min(95, pct), label=lbl)
                    elif etype == "progress_state":
                        nodes_st = d.get("nodes") or {}
                        for nid, ns in nodes_st.items():
                            if ns.get("state") == "running":
                                val = int(ns.get("value") or 0)
                                mx = int(ns.get("max") or 0)
                                ctype = (wf.get(str(nid)) or {}).get("class_type", "")
                                if mx > 1 and ctype in ("KSampler", "SamplerCustomAdvanced"):
                                    pct = int(round(100.0 * val / mx))
                                    flux_job_update(
                                        job_id, stage="sampling", node=str(nid), node_class=ctype,
                                        step=val, max_steps=mx, pct=min(95, pct),
                                        label=f"{pfx}Sampling · Step {val} / {mx} ({pct}%)",
                                    )
                                    break
        except Exception:
            ws_ready.set()

    ws_thread = None
    if job_id:
        ws_thread = threading.Thread(target=_ws_loop, daemon=True)
        ws_thread.start()
        ws_ready.wait(timeout=3.0)

    try:
        pid = _post("/prompt", {"prompt": wf, "client_id": cid}, base_url=base)["prompt_id"]
        ws_prompt_id["pid"] = pid
        t0 = time.time()
        while time.time() - t0 < timeout:
            h = json.load(urllib.request.urlopen(f"{base}/history/{pid}", timeout=30))
            if pid in h and h[pid].get("status", {}).get("completed") is not None:
                st = h[pid]["status"]
                if st.get("status_str") != "success":
                    msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                    raise RuntimeError("ComfyUI error: " + (msgs[0][1].get("exception_message", "")[:300] if msgs else str(st)[:300]))
                return [i for n in h[pid]["outputs"].values() for i in n.get("images", [])], time.time() - t0
            time.sleep(0.45)
        raise TimeoutError("ComfyUI did not finish in time")
    finally:
        stop_ws.set()
        if job_id:
            _ACTIVE_JOB_BACKEND.pop(str(job_id), None)
        if ws_thread is not None:
            ws_thread.join(timeout=1.5)


def multiview(prompt, out_dir, seed=42, steps=30, image=None):
    """6 consistent views of one object on a white background, saved as <out_dir>/<view>.png. With image (a path to a
    front view), MV-Adapter image-to-multiview is used instead of text-to-multiview."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    t2mv = image is None
    wf = {
        "1": {"class_type": "LdmPipelineLoader", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors",
                                                             "pipeline_name": "MVAdapterT2MVSDXLPipeline" if t2mv else "MVAdapterI2MVSDXLPipeline"}},
        "2": {"class_type": "LdmVaeLoader", "inputs": {"vae_name": "sdxl_vae_fp16_fix.safetensors", "upcast_fp32": False}},
        "3": {"class_type": "DiffusersMVSchedulerLoader", "inputs": {"pipeline": ["1", 0], "scheduler_name": "DDIM", "shift_snr": True,
                                                                      "shift_mode": "interpolated", "shift_scale": 8.0}},
        "4": {"class_type": "DiffusersMVModelMakeup", "inputs": {"pipeline": ["1", 0], "scheduler": ["3", 0], "autoencoder": ["2", 0],
                                                                  "load_mvadapter": True, "adapter_path": "huanngzh/mv-adapter",
                                                                  "adapter_name": "mvadapter_t2mv_sdxl.safetensors" if t2mv else "mvadapter_i2mv_sdxl.safetensors",
                                                                  "num_views": 6, "enable_vae_slicing": False, "enable_vae_tiling": False}},      # newer diffusers dropped pipeline-level slicing
        "5": {"class_type": "DiffusersMVSampler", "inputs": {"pipeline": ["4", 0], "num_views": 6,
                                                              "prompt": f"{prompt}, single object, centered, plain white background, high quality",
                                                              "negative_prompt": NEGATIVE, "width": 768, "height": 768, "steps": int(steps),
                                                              "cfg": 7.0 if t2mv else 3.0, "seed": int(seed)}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "lmrunner_mv"}},
    }
    if not t2mv:      # the reference image goes through ComfyUI's input folder
        name = f"lmrunner_ref_{int(time.time())}.png"
        shutil.copy(image, COMFY_DIR / "input" / name)
        wf["7"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf["5"]["inputs"]["reference_image"] = ["7", 0]
    imgs, secs = _run(wf)
    saved = []
    for k, i in enumerate(imgs[:6]):
        src = COMFY_DIR / "output" / i.get("subfolder", "") / i["filename"]
        dst = out / f"{VIEW_NAMES[k]}.png"
        shutil.copy(src, dst); saved.append(dst)
    return saved, secs


def _whiten(src, dst):
    """Make the plain backdrop white (flood fill from the corners, tolerant of the soft grey MV-Adapter backdrop)."""
    from PIL import Image, ImageDraw
    im = Image.open(src).convert("RGB")
    w, h = im.size
    for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        ImageDraw.floodfill(im, xy, (255, 255, 255), thresh=28)
    im.save(dst)


def _upload(path, name, base_url=None):
    base = _norm_comfy_url(base_url or COMFY)
    if base == COMFY:
        shutil.copy(path, COMFY_DIR / "input" / name)
        return name
    raw = Path(path).read_bytes()
    boundary = f"----LMRBoundary{uuid.uuid4().hex}"
    ext = Path(name).suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + raw + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        base + "/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    resp = json.load(urllib.request.urlopen(req, timeout=45))
    return resp.get("name") or name


def views_to_mesh(view_dir, out_glb, seed=42, steps=30, swap_sides=True, previews=True, octree=256):
    """Hunyuan3D-2mv: 4 views (front, left, back, right) -> mesh (.glb, untextured). Tested: MV-Adapter's 90-degree view
    ('right.png') is Hunyuan's 'left' input and its 270-degree view is Hunyuan's 'right', so swap_sides=True is the
    correct default (False gives a worse back and sides). Also saves clay previews
    (front and side) next to the .glb when previews is True. Returns (glb path, preview paths, seconds)."""
    vd, out = Path(view_dir), Path(out_glb)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    names = {}
    for view in ("front", "left", "back", "right"):
        src = vd / f"{view}.png"
        tmp = COMFY_DIR / "input" / f"lmr_{stamp}_{view}.png"
        _whiten(src, tmp)
        names[view] = tmp.name
    if swap_sides:
        names["left"], names["right"] = names["right"], names["left"]
    wf = {"ck": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": "hunyuan3d-dit-v2-mv_fp16.safetensors"}}}
    for view in ("front", "left", "back", "right"):
        wf[f"img_{view}"] = {"class_type": "LoadImage", "inputs": {"image": names[view]}}
        wf[f"enc_{view}"] = {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["ck", 1], "image": [f"img_{view}", 0], "crop": "none"}}
    wf.update({
        "cond": {"class_type": "Hunyuan3Dv2ConditioningMultiView", "inputs": {v: [f"enc_{v}", 0] for v in ("front", "left", "back", "right")}},
        "lat": {"class_type": "EmptyLatentHunyuan3Dv2", "inputs": {"resolution": 3072, "batch_size": 1}},
        "ms": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["ck", 0], "shift": 1.0}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["ms", 0], "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["lat", 0],
                                                    "seed": int(seed), "steps": int(steps), "cfg": 7.5, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecodeHunyuan3D", "inputs": {"samples": ["ks", 0], "vae": ["ck", 2], "num_chunks": 8000, "octree_resolution": int(octree)}},
        "mesh": {"class_type": "VoxelToMesh", "inputs": {"voxel": ["dec", 0], "algorithm": "surface net", "threshold": 0.6}},
        "save": {"class_type": "SaveGLB", "inputs": {"mesh": ["mesh", 0], "filename_prefix": f"lmrunner/mesh_{stamp}"}},
    })
    if previews:
        wf["r_front"] = {"class_type": "RenderMesh", "inputs": {"mesh": ["mesh", 0], "mode": "solid", "width": 512, "height": 512, "background": "#ffffff"}}
        wf["s_front"] = {"class_type": "SaveImage", "inputs": {"images": ["r_front", 0], "filename_prefix": f"lmrunner/prev_front_{stamp}"}}
    imgs, secs = _run(wf)
    glbs = sorted((COMFY_DIR / "output" / "lmrunner").glob(f"mesh_{stamp}*.glb"))
    if not glbs:
        raise RuntimeError("no .glb was written")
    shutil.copy(glbs[-1], out)
    prevs = []
    for i in imgs:
        tag = "front" if "prev_front" in i["filename"] else "side"
        dst = out.with_name(out.stem + f"_preview_{tag}.png")
        shutil.copy(COMFY_DIR / "output" / i.get("subfolder", "") / i["filename"], dst); prevs.append(dst)
    return out, prevs, secs


def segment_parts(view_dir, parts, box_threshold=0.25, object_name=""):
    """Part segmenter (LocalAI-PartSeg node: Grounding DINO finds each named part, SAM 2.1 cuts it out) on the 6 views.
    Writes <view>_labels.png (0 background, 1 rest of the object, 2.. the parts in the order given) + <view>_labels.json,
    and a coloured overlay sheet parts_sheet.png. Returns ({view: [found parts]}, sheet path, seconds)."""
    from PIL import Image
    vd = Path(view_dir); stamp = int(time.time())
    wf, found, t0 = {}, {}, time.time()
    for view in VIEW_NAMES:
        if not (vd / f"{view}.png").exists():
            continue
        name = _upload(vd / f"{view}.png", f"lmr_seg_{stamp}_{view}.png")
        wf[f"img_{view}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf[f"seg_{view}"] = {"class_type": "LocalAIPartSegment", "inputs": {"images": [f"img_{view}", 0], "parts": ", ".join(parts),
                                                                             "filename_prefix": f"lmrunner/seg_{stamp}_{view}", "box_threshold": float(box_threshold), "object_name": object_name}}
    _run(wf)
    tiles = []
    for view in VIEW_NAMES:
        src = COMFY_DIR / "output" / "lmrunner" / f"seg_{stamp}_{view}_0_labels.png"
        if not src.exists():
            continue
        shutil.copy(src, vd / f"{view}_labels.png")
        shutil.copy(src.with_suffix(".json"), vd / f"{view}_labels.json")
        found[view] = [f["part"] for f in json.load(open(src.with_suffix(".json")))["found"]]
        lab = Image.open(src); pal = [40, 40, 40, 200, 200, 200, 230, 60, 60, 60, 170, 230, 250, 200, 40, 120, 210, 90, 200, 90, 220, 255, 140, 60]
        lab.putpalette(pal + [0] * (768 - len(pal)))
        tiles.append(Image.blend(Image.open(vd / f"{view}.png").convert("RGB").resize((384, 384)), lab.convert("RGB").resize((384, 384)), 0.6))
    sheet = Image.new("RGB", (384 * 3, 384 * 2), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 3) * 384, (i // 3) * 384))
    sheet.save(vd / "parts_sheet.png")
    return found, vd / "parts_sheet.png", time.time() - t0


FLUX_PRESETS = [
    ("FLUX 3 Image Klein", "flux3-image-klein-bf16.safetensors", "qwen3vl_4b_bf16.safetensors", 16, 1.0, "flux3"),
    ("FLUX 3 Image Klein Base", "flux3-image-klein-base-bf16.safetensors", "qwen3vl_4b_bf16.safetensors", 36, 3.5, "flux3"),
    ("Krea 2 Turbo", "krea2_turbo_bf16.safetensors", "qwen3vl_4b_bf16.safetensors", 8, 1.0, "krea2"),
    ("Krea 2 Turbo FP8", "krea2_turbo_fp8_scaled.safetensors", "qwen3vl_4b_bf16.safetensors", 8, 1.0, "krea2"),
    ("Krea 2 RAW", "krea2_raw_bf16.safetensors", "qwen3vl_4b_bf16.safetensors", 52, 3.5, "krea2"),
    ("Z-Image Turbo", "z_image_turbo_bf16.safetensors", "qwen_3_4b.safetensors", 9, 1.0, "zimage"),
    ("FLUX.2 Klein 9B FP8", "flux-2-klein-9b-fp8.safetensors", "qwen_3_8b_fp8mixed.safetensors", 4, 1.0, "flux2"),
    ("FLUX.2 Klein 9B", "flux-2-klein-9b.safetensors", "qwen_3_8b.safetensors", 4, 1.0, "flux2"),
    ("FLUX.2 Klein 4B", "flux-2-klein-4b.safetensors", "qwen_3_4b.safetensors", 4, 1.0, "flux2"),
    ("FLUX.2 Klein 4B Base", "flux-2-klein-base-4b.safetensors", "qwen_3_4b.safetensors", 20, 5.0, "flux2"),
]

FLUX3_T2I_UPSAMPLE_SYS = (
    "You are the prompt upsampler of a text-to-image model. Expand the user's short request into ONE detailed, "
    "self-contained caption: the exact text the image model receives. Output only the caption, with no greetings, "
    "explanations, refusals, questions, Markdown, headings, JSON, coordinates, ids or angle-bracket tokens, and no "
    "quotes around it. If the input is not clearly an image request, caption a visualization of its concept. The "
    "request may begin with a \"TARGET CANVAS: W:H\" line: compose for that canvas (wide spreads content sideways, "
    "tall stacks it) and never mention the ratio or the canvas.\n\n"
    "Fidelity and planning: keep every explicit subject, attribute, count, spatial constraint, style cue and piece "
    "of wording; never contradict, substitute, drop or narrow the request, and keep an abstract concept abstract. "
    "Decide everything left open as ONE concrete, consistent plan; never offer alternatives or hedge. Never "
    "re-express a stated constraint through another mechanism; add camera optics (depth of field, bokeh, blur) only "
    "when asked for or implied. Without a stated style, plan an actual photograph and open with the medium convention "
    "(\"Full-color outdoor photograph, ...\", \"Full-color indoor photograph, ...\", \"Studio photograph, ...\", "
    "\"Close-up photograph, ...\"); keep \"Photorealistic\" for renders, and turn \"photorealistic\" or \"realistic\" "
    "requests for photos into the photograph convention. Give a photograph a few ordinary, non-ideal specifics drawn "
    "from the scene's own objects instead of the stock-photo ideal. Do not invent names, brands, logos or celebrities; "
    "keep user-named ones. Time of day is lighting, not rendered text.\n\n"
    "Caption format: one continuous prose block in the generative voice, never \"this image shows\", \"we can see\" "
    "or \"is visible\". Lead with medium and style, then scene, lighting and camera, then the subjects with concrete "
    "colors, materials and state. Every person in focus gets an observable profile: ethnicity, gender, age range, "
    "skin tone, hair and clothing. Make the layout reconstructable from words: frame-relative positions (frame-left, "
    "frame-right, upper, lower, foreground, midground, background), sentence-initial anchors, relations and a "
    "consistent order. Rendered text: transcribe every wording verbatim inside double quotes in its original language "
    "and script, keep the line breaks of multi-line text, and give its typography, color and placement. Typical length "
    "is 100 to 280 words. Output only the caption."
)

FLUX3_I2I_UPSAMPLE_SYS = (
    "You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order "
    "(the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, "
    "self-contained instruction: the caption the editing model receives. Output only the instruction, with no "
    "greetings, explanations, refusals, Markdown, JSON, or quotes around it.\n\n"
    "When editing the first image directly, state the exact edit concretely (colors, scale, pose, materials, lighting, "
    "shadows, reflections, perspective, what fills any removed region) and close with one compact clause naming what "
    "stays unchanged. When combining references into a newly composed frame, write a generation request naming what to "
    "take from each image by ordinal (first image, second image, ...) and what is newly generated. Transcribe on-image "
    "text verbatim inside double quotes and match font, size and color when replacing it. Ground everything in what is "
    "actually visible; keep transferred people's identity, face and accessories unless asked otherwise. Typical length "
    "is 60 to 160 words. Output only the instruction."
)


_ASPECT_MAP = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "3:2": (1248, 832),
    "2:3": (832, 1248),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "21:9": (1440, 608),
}


def upsample_flux3_prompt(
    prompt,
    width=1024,
    height=1024,
    refs=None,
    user_set_size=False,
    user_set_steps=False,
    fast=None,
    chat_context=None,
    ref_rels=None,
    use_cross_chat=False,
    research_brief="",
    avail_loras=None,
    user_lora="",
    looped_director=True,
    job_id=None,
    llm_base="http://127.0.0.1:8080/v1",
):
    """Context-Aware LLM Director + Prompt Upsampler for local FLUX 3 / Krea 2 / Z-Image.
    Supports Looped Director mode when local LoRAs are available or selected.
    Returns (caption, secs, model_id, tweaks_dict). Falls back cleanly to raw prompt if offline."""
    import base64, io, math, re
    raw = str(prompt or "").strip()
    if not raw:
        return raw, 0.0, None, {}
    t0 = time.time()
    g = math.gcd(int(width), int(height)) or 1
    rw, rh = int(width) // g, int(height) // g
    is_edit = bool(refs)

    # Optional Looped Director pass for local LoRAs (excludes krea2_style_reference which is auto-wired for refs)
    local_avail_loras = [x for x in (avail_loras or []) if "krea2_style_reference" not in x.lower()]
    user_lora_ids = []
    for raw_l in [x.strip() for x in str(user_lora or "").split(",") if x.strip()][:4]:
        ln, _, _ = _split_lora_spec_ex(raw_l, default=1.0, lo=-10.0, hi=10.0)
        if ln:
            user_lora_ids.append(ln)
    loop_meta = {}
    loop_dossier = ""
    if looped_director and (user_lora_ids or local_avail_loras):
        scout = _scout_models_and_loras(
            raw, "local", [], local_avail_loras,
            user_ckpt="local",
            user_lora_entries=[(x, 1.0, True) for x in user_lora_ids] if user_lora_ids else None,
            chat_context=chat_context, research_brief=research_brief,
            llm_base=llm_base, job_id=job_id,
        )
        eff_lora_ids = user_lora_ids or list(scout.get("loras") or [])
        if eff_lora_ids:
            loop_dossier, guides_used, _ = _load_looped_model_context("", eff_lora_ids, llm_base=llm_base, job_id=job_id)
            loop_meta = {
                "looped": True,
                "scouted_loras": list(scout.get("loras") or []) if scout.get("ran_scout") else [],
                "guides_used": guides_used,
                "scout_intent": scout.get("intent") or "",
                "scout_secs": scout.get("secs") or 0.0,
            }
            if not user_lora_ids and scout.get("loras"):
                loop_meta["loras"] = [f"{ln}:0.85" for ln in scout["loras"][:2]]

    # If user already wrote a long, richly detailed standalone T2I caption (>=115 words) with no chat context or LoRA dossier needed, keep it verbatim
    if (not is_edit) and (not chat_context) and (not loop_dossier) and len(raw.split()) >= 115:
        return raw, 0.0, None, {"skipped": "already detailed", **loop_meta}

    # Format compact prior conversation transcript (most recent turns, capped for fast prefill)
    ctx_lines = []
    if isinstance(chat_context, list) and chat_context:
        budget = 4200
        used = 0
        picked = []
        for turn in reversed(chat_context[-14:]):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "user").upper()
            txt = str(turn.get("content") or "").strip()
            if not txt:
                continue
            if len(txt) > 900:
                txt = txt[:880].rstrip() + "…"
            line = f"[{role}]: {txt}"
            if used + len(line) > budget and picked:
                break
            picked.append(line)
            used += len(line)
        picked.reverse()
        ctx_lines = picked

    hist_block = flux_history_context_block(ref_rels=ref_rels, limit=5) if use_cross_chat else ""
    context_preamble = ""
    rb = str(research_brief or "").strip()
    if rb:
        context_preamble += (
            "CREATIVE & WEB RESEARCH BRIEF (generated right before this render via Thinking / Looped Thought / Web Search / Online Image Inspection — "
            "treat these concrete visual details, colors, proportions, architecture, costumes, materials, lighting, and references as authoritative ground truth for your caption):\n"
            + rb[:4500] + "\n\n"
        )
    if ctx_lines:
        context_preamble += (
            "PRIOR CONVERSATION CONTEXT (consult this to resolve vague requests, pronouns like 'her/him/it/that', "
            "named characters, lore, outfits, settings, or earlier concepts accurately into concrete visual details):\n"
            + "\n".join(ctx_lines) + "\n\n"
        )
    if hist_block:
        context_preamble += hist_block + "\n\n"
    if loop_dossier:
        context_preamble += (
            "LOOPED DIRECTOR — SELECTED LORA INSTRUCTION GUIDES (weave their trigger words, stylistic insight, "
            "and complementary visual details naturally into `caption`):\n"
            + loop_dossier[:3600] + "\n\n"
        )

    director_addendum = (
        "\n\nContext awareness: If the user's request is brief, vague, or refers to anything from the PRIOR CONVERSATION "
        "CONTEXT or RECENT GENERATED IMAGES (e.g. 'her by the window', 'make a movie poster for that', 'same character in winter', "
        "'the cafe from earlier'), pull in the exact relevant visual facts (character appearance, clothing, setting, palette, exact "
        "text wording, and style) into your concrete self-contained `caption`. Only pull details relevant to the request; if the "
        "request is completely unrelated to prior chat, ignore prior chat cleanly.\n\n"
        "Return ONLY a single compact JSON object (no markdown fences, no extra prose) with keys:\n"
        "- \"caption\": string (the full expanded self-contained caption/edit instruction following all rules above; keep every quoted text verbatim)\n"
        "- \"aspect\": one of \"keep\", \"1:1\", \"16:9\", \"9:16\", \"3:2\", \"2:3\", \"4:3\", \"3:4\" "
        + ("(MUST be \"keep\" because the user locked the canvas size)\n" if user_set_size else "(pick the most natural composition ratio when the prompt implies landscape/portrait/cinematic/wallpaper, else \"keep\")\n")
        + "- \"steps\": integer 12 to 16 (12-14 for simple clean scenes/edits, 15-16 for crowded multi-subject scenes or dense small text)\n"
        "- \"alpha\": float 7.5 to 17.0 (timestep shift: 14-16 for rich from-scratch composition, 8-11 for subtle edits or fine texture tweaks)\n"
        "- \"note\": very short 3-7 word tuning rationale (mention if chat context was used)"
    )

    _META_REFUSAL_RE = re.compile(
        r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b|"
        r"i\s+(?:cannot|can't|won't|will not)\s+(?:fulfill|generate|assist|comply|create|expand|write|provide)|"
        r"unable to (?:fulfill|generate|assist|comply|create))",
        re.I,
    )

    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=3) as mr:
                md = json.load(mr)
                m0 = (md.get("data") or [{}])[0]
                mid = m0.get("id") or "local"
            user_text = ""
            if is_edit:
                user_text = (
                    context_preamble
                    + "Reference images follow in order (the first image, the second image, ...).\n"
                    f"User request: {raw}\nReturn the JSON object."
                )
                content = []
                from PIL import Image
                for rp in list(refs)[:4]:
                    try:
                        with Image.open(rp) as im:
                            im = im.convert("RGB")
                            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            im.save(buf, format="JPEG", quality=85)
                            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                    except Exception:
                        pass
                content.append({"type": "text", "text": user_text})
                user_msg = content if len(content) > 1 else user_text
                sys_msg = FLUX3_I2I_UPSAMPLE_SYS + director_addendum
            else:
                user_msg = f"{context_preamble}TARGET CANVAS: {rw}:{rh}\nCURRENT IMAGE REQUEST:\n{raw}"
                sys_msg = FLUX3_T2I_UPSAMPLE_SYS + director_addendum

            def _call_director(u_msg):
                payload = json.dumps({
                    "model": mid,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": u_msg},
                    ],
                    "temperature": 0.55,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode("utf-8")
                req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=45) as cr:
                    ch = (json.load(cr).get("choices") or [{}])[0]
                    return ((ch.get("message") or {}).get("content") or "").strip(), str(ch.get("finish_reason") or "")

            try:
                txt, finish_reason = _call_director(user_msg)
            except urllib.error.HTTPError as he:
                # Non-vision servers (e.g. Gufo text-only Qwen4 builds) return HTTP 400/422 on image_url payloads:
                # retry text-only so I2I Director expansion still runs using the user request + chat context.
                if is_edit and isinstance(user_msg, list) and he.code in (400, 422):
                    txt, finish_reason = _call_director(
                        context_preamble
                        + f"({len(refs)} reference image(s) are attached directly to the image editor; do not invent unseen details from them.)\n"
                        + f"User edit request: {raw}\nReturn the JSON object."
                    )
                else:
                    raise

            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()

            tweaks = {}
            caption = None
            idx = txt_clean.find("{")
            if idx >= 0:
                try:
                    obj, _ = json.JSONDecoder().raw_decode(txt_clean[idx:])
                    if isinstance(obj, dict) and isinstance(obj.get("caption"), str) and len(obj["caption"].strip()) >= 20:
                        cand = obj["caption"].strip()
                        if not _META_REFUSAL_RE.match(cand):
                            caption = cand
                            asp = str(obj.get("aspect") or "keep").strip()
                            if (not user_set_size) and asp in _ASPECT_MAP:
                                tweaks["aspect"] = asp
                                tweaks["width"], tweaks["height"] = _ASPECT_MAP[asp]
                            if (not user_set_steps) and (not fast) and isinstance(obj.get("steps"), (int, float)):
                                tweaks["steps"] = max(12, min(16, int(round(obj["steps"]))))
                            if isinstance(obj.get("alpha"), (int, float)):
                                tweaks["alpha"] = round(max(7.0, min(18.0, float(obj["alpha"]))), 2)
                            if obj.get("note"):
                                tweaks["note"] = str(obj["note"]).strip()[:80]
                except Exception:
                    pass
            if caption is None and finish_reason != "length":
                if len(txt_clean) >= 2 and ((txt_clean[0] == '"' and txt_clean[-1] == '"') or (txt_clean[0] == "'" and txt_clean[-1] == "'")):
                    txt_clean = txt_clean[1:-1].strip()
                if len(txt_clean) >= 24 and not txt_clean.startswith("{") and not _META_REFUSAL_RE.match(txt_clean):
                    caption = txt_clean
            if caption:
                if loop_meta:
                    for lk, lv in loop_meta.items():
                        tweaks.setdefault(lk, lv)
                return caption, round(time.time() - t0, 2), mid, tweaks
        except Exception:
            continue
    return raw, round(time.time() - t0, 2), None, dict(loop_meta)


_SDXL_SAMPLERS = {"euler_ancestral", "dpmpp_2m_sde", "dpmpp_2m", "dpmpp_sde", "euler", "heun", "uni_pc"}
_SDXL_SCHEDULERS = {"normal", "karras", "sgm_uniform", "simple", "beta", "exponential"}
_FLUX_SAMPLERS = {"euler", "heun", "dpmpp_2m", "uni_pc"}
_FLUX_SCHEDULERS = {"simple", "sgm_uniform", "beta", "normal"}


def route_engine_director(prompt, refs=None, chat_context=None, research_brief="", llm_base="http://127.0.0.1:8080/v1"):
    """Auto-Router: picks the optimal image engine (remote_sdxl on 5070 Ti vs krea2 vs flux3)
    based on what hardware/models are live right now, reference count, quoted text, and style."""
    raw = str(prompt or "").strip()
    n_refs = len(refs or [])
    has_quotes = ('"' in raw) or ('\u201c' in raw)
    # Hard technical routing rules first (instant, 0 latency)
    if n_refs >= 2:
        return "flux3", "multi-ref (2+ images) → FLUX 3 Klein"
    rem = remote_comfy_status(force=False)
    local_info = flux_models()
    avail_fams = {a["family"] for a in (local_info.get("available") or [])}
    rem_ok = bool(rem.get("online") and rem.get("checkpoints"))

    rem_fams = (rem.get("families") or {}) if rem_ok else {}
    sdxl_f = rem_fams.get("remote_sdxl") or {}
    anima_f = rem_fams.get("remote_anima") or {}
    krea_rem_f = rem_fams.get("remote_krea2") or {}

    opts = []
    valid_remote = []
    if rem_ok and sdxl_f.get("ready", True):
        n_ck = len(sdxl_f.get("model_ids") or rem.get("checkpoints") or [])
        n_lr = len(sdxl_f.get("loras") or rem.get("loras") or [])
        opts.append(f"- \"remote_sdxl\": Remote RTX 5070 Ti with {n_ck} Illustrious/NoobAI/SDXL checkpoints (Anime, 2.5D, Realism, Toon), {n_lr} compatible LoRAs, SDXL Canny ControlNet, PAG/RescaleCFG/FreeU, and ESRGAN upscalers. Best for anime, 2.5D, toon, stylized art, specialized LoRA styles, or fast high-res renders.")
        valid_remote.append("remote_sdxl")
    if rem_ok and anima_f.get("ready"):
        opts.append(f"- \"remote_anima\": Remote RTX 5070 Ti running Anima (2B anime/illustration DiT, {len(anima_f.get('loras') or [])} compatible LoRAs). Best for crisp modern anime/illustrative artwork.")
        valid_remote.append("remote_anima")
    if rem_ok and krea_rem_f.get("ready"):
        opts.append(f"- \"remote_krea2\": Remote RTX 5070 Ti running Krea 2 Turbo (12B INT8 DiT, 8 steps, {len(krea_rem_f.get('loras') or [])} compatible LoRAs). Best for natural editorial/analog photography, organic textures, rich painterly scenes.")
        valid_remote.append("remote_krea2")
    if "krea2" in avail_fams:
        opts.append("- \"krea2\": Local Krea 2 Turbo (12B BF16, 8 steps + style-ref). Best for natural editorial/analog photography, organic textures, rich painterly T2I without generic AI gloss.")
    if "zimage" in avail_fams:
        opts.append("- \"zimage\": Local Z-Image Turbo (6B BF16, 9 steps). Fast local photorealistic/general T2I (~2x faster than Krea 2 on the Radeon 8060S).")
    if "flux3" in avail_fams:
        opts.append("- \"flux3\": Local FLUX 3 Image Klein (BF16). Best for exact quoted text/typography/signage/UI, complex compositional edits with a reference image, or general photorealistic scenes.")
    if len(opts) <= 1:
        if rem_ok:
            return (valid_remote[0] if valid_remote else "remote_sdxl"), "5070 Ti online"
        return ("flux3" if "flux3" in avail_fams else ("zimage" if "zimage" in avail_fams else ("krea2" if "krea2" in avail_fams else "flux3"))), "single engine available"
    if has_quotes and "flux3" in avail_fams:
        return "flux3", "quoted text/typography → FLUX 3 Klein"

    valid_choices = valid_remote + [f for f in ("krea2", "zimage", "flux3") if f in avail_fams]
    sys_msg = (
        "Pick the single best image engine for the user's request from the options below. "
        "Return ONLY compact JSON: {\"engine\": \"<choice>\", \"reason\": \"3-6 word reason\"}.\n\n"
        + "\n".join(opts)
    )
    ctx_snip = ""
    rb_snip = str(research_brief or "").strip()[:800]
    if rb_snip:
        ctx_snip += "Visual research brief: " + rb_snip + "\n"
    if isinstance(chat_context, list) and chat_context:
        last_u = [str(t.get("content") or "")[:200] for t in chat_context[-3:] if isinstance(t, dict)]
        if last_u:
            ctx_snip += "Recent context: " + " | ".join(last_u) + "\n"
    user_msg = f"{ctx_snip}Reference images attached: {n_refs}\nRequest: {raw}"
    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=3) as mr:
                mid = ((json.load(mr).get("data") or [{}])[0]).get("id") or "local"
            payload = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.1,
                "max_tokens": 90,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as cr:
                txt = (((json.load(cr).get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            idx = txt.find("{")
            if idx >= 0:
                obj, _ = json.JSONDecoder().raw_decode(txt[idx:])
                eng = str(obj.get("engine") or "").strip().lower()
                if eng in valid_choices:
                    return eng, str(obj.get("reason") or f"Auto → {eng}").strip()[:60]
        except Exception:
            continue
    return ("remote_sdxl" if rem_ok else "flux3"), "default route"


def _attach_facedetailer(
    wf, img_ref, model_ref, clip_ref, vae_ref, pos_ref, neg_ref,
    mode, detectors, sam_models, seed, cfg=5.5, sampler_name="euler_ancestral", scheduler_name="normal",
    denoise=None, noise_hook=False, detail_prompt="", cfg_min=4.0, steps_override=None,
):
    """Attach ComfyUI-Impact-Pack detailer pipeline onto `img_ref`.
    `mode` may be a preset ('face', 'hands', 'face+hands', 'person', 'person+face', 'all', 'tile')
    OR one or more exact model names from the ultralytics/ folder (e.g. 'bbox/face_yolov8m.pt',
    'segm/person_yolov8m-seg.pt', or any newly installed .pt detector).
    Optionally attaches NoiseInjectionDetailerHookProvider. Returns (new_img_ref, list_of_applied_tags)."""
    raw_mode = str(mode or "").strip()
    m = raw_mode.lower()
    if not m or m in ("none", "off", "false", "0"):
        return img_ref, []
    dets = list(detectors or [])
    sams = list(sam_models or [])
    det_lookup = {d.replace("\\", "/").lower(): d for d in dets}
    det_stem_lookup = {Path(d).stem.lower(): d for d in dets}
    face_det = next((d for d in dets if "face" in d.lower() and d.lower().startswith("bbox/")), None) or next((d for d in dets if "face" in d.lower()), None)
    hand_det = next((d for d in dets if "hand" in d.lower() and d.lower().startswith("bbox/")), None) or next((d for d in dets if "hand" in d.lower()), None)
    person_det = next((d for d in dets if "person" in d.lower() and "seg" in d.lower()), None)
    sam_file = sams[0] if sams else None

    hook_ref = None
    if noise_hook:
        wf["ad_nhook"] = {"class_type": "NoiseInjectionDetailerHookProvider", "inputs": {
            "schedule_for_cycle": "from_start", "source": "CPU", "seed": int(seed) + 77,
            "start_strength": 1.4, "end_strength": 0.6,
        }}
        hook_ref = ["ad_nhook", 0]

    cur_img = img_ref
    applied = []
    eff_cfg = round(max(float(cfg_min), min(6.5, float(cfg or 5.5))), 2)
    wc = str(detail_prompt or "").strip()

    # 1. Tile Detailer (ImpactMakeTileSEGS -> DetailerForEach)
    if m == "tile":
        wf["ad_tiles"] = {"class_type": "ImpactMakeTileSEGS", "inputs": {
            "images": cur_img, "bbox_size": 512, "crop_factor": 1.6, "min_overlap": 48,
            "filter_segs_dilation": 16, "mask_irregularity": 0.0, "irregular_mask_mode": "Reuse fast",
        }}
        dfe_inp = {
            "image": cur_img, "segs": ["ad_tiles", 0], "model": model_ref, "clip": clip_ref, "vae": vae_ref,
            "guide_size": 640.0, "guide_size_for": True, "max_size": 1024.0,
            "seed": int(seed) + 5, "steps": (int(steps_override) if steps_override else 14), "cfg": eff_cfg,
            "sampler_name": sampler_name, "scheduler": scheduler_name,
            "positive": pos_ref, "negative": neg_ref,
            "denoise": float(denoise) if denoise else 0.28, "feather": 24,
            "noise_mask": True, "force_inpaint": True, "wildcard": wc, "cycle": 1,
            "noise_mask_feather": 24,
        }
        if hook_ref:
            dfe_inp["detailer_hook"] = hook_ref
        wf["ad_tile_dfe"] = {"class_type": "DetailerForEach", "inputs": dfe_inp}
        return ["ad_tile_dfe", 0], ["tile"]

    # Resolve exact folder model path(s) if provided (e.g. "bbox/face_yolov8m.pt" or "segm/person_yolov8m-seg.pt")
    segm_models = []
    bbox_models = []
    tokens = [t.strip().replace("\\", "/") for t in raw_mode.split(",") if t.strip()]
    exact_hits = []
    for tok in tokens:
        tl = tok.lower()
        hit = det_lookup.get(tl) or det_stem_lookup.get(Path(tl).stem.lower())
        if hit and hit not in exact_hits:
            exact_hits.append(hit)

    if exact_hits:
        for hit in exact_hits:
            hl = hit.replace("\\", "/").lower()
            # Only route true segmentation checkpoints (-seg) to SegmDetectorSEGS so bbox YOLO files
            # accidentally placed in segm/ never crash with NO_SEGM_DETECTOR.
            if "-seg" in hl:
                segm_models.append((Path(hit).stem, hit))
            else:
                bbox_models.append((Path(hit).stem, hit))
    else:
        # Preset resolution
        if m in ("person", "person+face", "all", "person+face+hands") and person_det:
            segm_models.append(("person", person_det))
        if m == "all":
            # Include all installed segm/bbox detectors dynamically
            for d in dets:
                dl = d.replace("\\", "/").lower()
                if "-seg" in dl:
                    if not any(x[1] == d for x in segm_models):
                        segm_models.append((Path(d).stem, d))
                else:
                    tag = "hands" if "hand" in dl else ("face" if "face" in dl else Path(d).stem)
                    if not any(x[1] == d for x in bbox_models):
                        bbox_models.append((tag, d))
        else:
            if m in ("face", "face+hands", "person+face", "both", "person+face+hands", "auto") and face_det:
                bbox_models.append(("face", face_det))
            if m in ("hands", "hand", "face+hands", "both", "person+face+hands") and hand_det:
                bbox_models.append(("hands", hand_det))

    # 2. Segmentation Passes (SegmDetectorSEGS -> DetailerForEach)
    for sidx, (stag, sdet) in enumerate(segm_models):
        pdet_k, psegs_k, pdfe_k = f"ad_sdet_{sidx}", f"ad_ssegs_{sidx}", f"ad_sdfe_{sidx}"
        wf[pdet_k] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": sdet}}
        wf[psegs_k] = {"class_type": "SegmDetectorSEGS", "inputs": {
            "segm_detector": [pdet_k, 1], "image": cur_img,
            "threshold": 0.45, "dilation": 10, "crop_factor": 1.8, "drop_size": 24, "labels": "all",
        }}
        pdfe_inp = {
            "image": cur_img, "segs": [psegs_k, 0], "model": model_ref, "clip": clip_ref, "vae": vae_ref,
            "guide_size": 640.0, "guide_size_for": True, "max_size": 1024.0,
            "seed": int(seed) + 7 + sidx, "steps": (int(steps_override) if steps_override else 16), "cfg": eff_cfg,
            "sampler_name": sampler_name, "scheduler": scheduler_name,
            "positive": pos_ref, "negative": neg_ref,
            "denoise": float(denoise) if denoise else 0.34, "feather": 12,
            "noise_mask": True, "force_inpaint": True, "wildcard": wc, "cycle": 1,
            "noise_mask_feather": 20,
        }
        if hook_ref:
            pdfe_inp["detailer_hook"] = hook_ref
        wf[pdfe_k] = {"class_type": "DetailerForEach", "inputs": pdfe_inp}
        cur_img = [pdfe_k, 0]
        applied.append(stag)

    # 3. BBox + SAM Passes (FaceDetailer)
    # Any detector matching "hand" automatically gets dedicated hand-anatomy conditioning, NO noise hook,
    # wider crop context (3.2x for wrist/forearm), 640 guide_size, 24 steps, and denoise=0.48.
    if not bbox_models:
        return cur_img, applied

    passes = []
    for tag, det_name in bbox_models:
        is_hand = ("hand" in det_name.lower() or "hand" in tag.lower())
        if is_hand:
            passes.append((tag, det_name, True, float(denoise) if denoise else 0.48, 3.2, 0.40, 640.0, (int(steps_override) if steps_override else 24), 16, 6, 12))
        else:
            passes.append((tag, det_name, False, float(denoise) if denoise else 0.40, 2.8, 0.45, 512.0, (int(steps_override) if steps_override else 18), 10, 0, 8))

    sam_ref = None
    if sam_file:
        wf["ad_sam"] = {"class_type": "SAMLoader", "inputs": {"model_name": sam_file, "device_mode": "AUTO"}}
        sam_ref = ["ad_sam", 0]

    hand_pos_ref, hand_neg_ref = pos_ref, neg_ref
    if any(p[2] for p in passes):
        wf["ad_hand_pos"] = {"class_type": "CLIPTextEncode", "inputs": {"text": SDXL_HAND_POSITIVE, "clip": clip_ref}}
        wf["ad_hand_neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": SDXL_HAND_NEGATIVE, "clip": clip_ref}}
        hand_pos_ref, hand_neg_ref = ["ad_hand_pos", 0], ["ad_hand_neg", 0]

    for idx, (tag, det_name, is_hand, dn, crop_fac, thr, gsize, nsteps, bdil, sdil, fth) in enumerate(passes):
        dnode = f"ad_det_{idx}"
        fnode = f"ad_fd_{idx}"
        wf[dnode] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": det_name}}
        fd_inp = {
            "image": cur_img, "model": model_ref, "clip": clip_ref, "vae": vae_ref,
            "guide_size": gsize, "guide_size_for": True, "max_size": 1024.0,
            "seed": int(seed) + 10 + idx, "steps": nsteps, "cfg": eff_cfg,
            "sampler_name": sampler_name, "scheduler": scheduler_name,
            "positive": (hand_pos_ref if is_hand else pos_ref),
            "negative": (hand_neg_ref if is_hand else neg_ref),
            "denoise": dn, "feather": fth, "noise_mask": True, "force_inpaint": True,
            "bbox_threshold": thr, "bbox_dilation": bdil, "bbox_crop_factor": crop_fac,
            "sam_detection_hint": "center-1" if sam_ref else "none",
            "sam_dilation": sdil, "sam_threshold": 0.93, "sam_bbox_expansion": (6 if is_hand else 0),
            "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False",
            "drop_size": 10, "bbox_detector": [dnode, 0], "wildcard": ("" if is_hand else wc), "cycle": 1,
            "noise_mask_feather": 20,
        }
        if sam_ref:
            fd_inp["sam_model_opt"] = sam_ref
        if hook_ref and (not is_hand):
            fd_inp["detailer_hook"] = hook_ref
        wf[fnode] = {"class_type": "FaceDetailer", "inputs": fd_inp}
        cur_img = [fnode, 0]
        applied.append(tag)
    return cur_img, applied


def _build_impact_regional_sampler(
    wf, lat_ref, model_ref, clip_ref, vae_ref, pos_ref, neg_ref,
    regions, w, h, seed, steps, cfg, sampler_name, scheduler_name, denoise=1.0,
):
    """Build Impact Pack RegionalSampler graph for multi-subject spatial separation (left/right/top/bottom/center).
    Returns the output LATENT reference."""
    region_boxes = {
        "left": (0, 0, int(w * 0.54), h),
        "right": (int(w * 0.46), 0, w - int(w * 0.46), h),
        "top": (0, 0, w, int(h * 0.54)),
        "bottom": (0, int(h * 0.46), w, h - int(h * 0.46)),
        "center": (int(w * 0.2), int(h * 0.1), int(w * 0.6), int(h * 0.8)),
        "left_third": (0, 0, int(w * 0.38), h),
        "mid_third": (int(w * 0.31), 0, int(w * 0.38), h),
        "right_third": (int(w * 0.62), 0, w - int(w * 0.62), h),
    }
    wf["reg_base_pipe"] = {"class_type": "ToBasicPipe", "inputs": {
        "model": model_ref, "clip": clip_ref, "vae": vae_ref, "positive": pos_ref, "negative": neg_ref,
    }}
    wf["reg_base_samp"] = {"class_type": "KSamplerAdvancedProvider", "inputs": {
        "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler_name,
        "sigma_factor": 1.0, "basic_pipe": ["reg_base_pipe", 0],
    }}
    rp_nodes = []
    for idx, reg in enumerate(regions[:3]):
        side = str(reg.get("side") or "").strip().lower()
        r_prompt = str(reg.get("prompt") or "").strip()
        if side not in region_boxes or len(r_prompt) < 6:
            continue
        rx, ry, rw, rh = region_boxes[side]
        mnode, cnode, pnode, snode, rpnode = f"reg_m_{idx}", f"reg_c_{idx}", f"reg_p_{idx}", f"reg_s_{idx}", f"reg_rp_{idx}"
        wf[mnode] = {"class_type": "MaskRectAreaAdvanced", "inputs": {
            "x": rx, "y": ry, "width": rw, "height": rh,
            "image_width": w, "image_height": h, "blur_radius": 16,
        }}
        wf[cnode] = {"class_type": "CLIPTextEncode", "inputs": {"text": r_prompt, "clip": clip_ref}}
        wf[pnode] = {"class_type": "ToBasicPipe", "inputs": {
            "model": model_ref, "clip": clip_ref, "vae": vae_ref, "positive": [cnode, 0], "negative": neg_ref,
        }}
        wf[snode] = {"class_type": "KSamplerAdvancedProvider", "inputs": {
            "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler_name,
            "sigma_factor": 1.0, "basic_pipe": [pnode, 0],
        }}
        wf[rpnode] = {"class_type": "RegionalPrompt", "inputs": {
            "mask": [mnode, 0], "advanced_sampler": [snode, 0],
        }}
        rp_nodes.append([rpnode, 0])
    if len(rp_nodes) < 2:
        return None
    comb_in = {f"regional_prompts{i + 1}": rp_nodes[i] for i in range(len(rp_nodes))}
    wf["reg_comb"] = {"class_type": "CombineRegionalPrompts", "inputs": comb_in}
    wf["reg_sampler"] = {"class_type": "RegionalSampler", "inputs": {
        "seed": seed, "seed_2nd": seed + 333, "seed_2nd_mode": "ignore",
        "steps": steps, "base_only_steps": 3, "denoise": denoise,
        "samples": lat_ref, "base_sampler": ["reg_base_samp", 0],
        "regional_prompts": ["reg_comb", 0],
        "overlap_factor": 16, "restore_latent": True,
        "additional_mode": "ratio between", "additional_sampler": "AUTO", "additional_sigma_ratio": 0.3,
    }}
    return ["reg_sampler", 0]


def _parse_lora_strength(raw_val, default=1.0, lo=-10.0, hi=10.0):
    try:
        v = float(str(raw_val).strip())
        if math.isnan(v) or math.isinf(v):
            return default
        return round(max(lo, min(hi, v)), 3)
    except Exception:
        return default


_AUTO_LORA_TOKENS = {"auto", "director", "inf", "infinity", "∞", "?"}
_LORA_TWEAK_RE = re.compile(r"@([+-]?\d+(?:\.\d+)?)%?\s*$")


def _parse_lora_tweak_pct(raw_val, default=0):
    """Clamp dynamic per-LoRA relative tweak percentage to integer [-100, 100]."""
    try:
        v = float(str(raw_val).strip().rstrip("%"))
        if math.isnan(v) or math.isinf(v):
            return int(default)
        return int(round(max(-100.0, min(100.0, v))))
    except Exception:
        return int(default)


def _split_lora_spec_full(raw_l, default=1.0, lo=-10.0, hi=10.0):
    """Split '<name>:<strength|auto>[@±N%]' cleanly supporting negative/leading-dot floats,
    auto (∞) tokens, and relative tweak percentages in [-100, +100].
    Returns (name, strength_or_None, is_auto, tweak_pct)."""
    s = str(raw_l or "").strip()
    tweak_pct = 0
    tm = _LORA_TWEAK_RE.search(s)
    if tm:
        tweak_pct = _parse_lora_tweak_pct(tm.group(1), 0)
        s = s[:tm.start()].strip()
    lp, sep, ls = s.rpartition(":")
    if sep and lp.strip():
        tok = ls.strip()
        if tok.lower() in _AUTO_LORA_TOKENS:
            return lp.strip(), None, True, tweak_pct
        try:
            v = float(tok)
            if not (math.isnan(v) or math.isinf(v)):
                return lp.strip(), round(max(lo, min(hi, v)), 3), False, tweak_pct
        except Exception:
            pass
    return s, default, False, tweak_pct


def _split_lora_spec_ex(raw_l, default=1.0, lo=-10.0, hi=10.0):
    """Split '<name>:<strength|auto>[@±N%]' cleanly returning (name, strength_or_None, is_auto)."""
    lname, val, is_auto, _ = _split_lora_spec_full(raw_l, default=default, lo=lo, hi=hi)
    return lname, val, is_auto


def _split_lora_spec(raw_l, default=1.0, lo=-10.0, hi=10.0):
    """Split '<name>:<strength>[@±N%]' cleanly, applying the relative tweak percentage."""
    lname, val, is_auto, tweak_pct = _split_lora_spec_full(raw_l, default=default, lo=lo, hi=hi)
    base = default if (is_auto or val is None) else val
    mult = 1.0 + (tweak_pct / 100.0)
    return lname, round(max(lo, min(hi, base * mult)), 3)


_LORA_ROLE_DEFAULTS = {
    "character": 0.85,
    "style": 0.75,
    "concept": 0.75,
    "detail": 0.60,
    "slider": 1.0,
}


def _classify_lora_role(lora_name, guide=None, raw_weight=None):
    """Classify a LoRA into slider | character | style | detail | concept for multi-LoRA stacking."""
    g = guide if isinstance(guide, dict) else {}
    if raw_weight is not None and (float(raw_weight) < 0 or abs(float(raw_weight)) > 1.5):
        return "slider"
    wmin = g.get("weight_min")
    wmax = g.get("weight_max")
    if (wmin is not None and float(wmin) < 0) or (wmax is not None and float(wmax) >= 2.0):
        return "slider"
    blob = " ".join([
        str(lora_name or ""),
        str(g.get("title") or ""),
        str(g.get("director_brief") or ""),
    ]).lower()
    if "slider" in blob:
        return "slider"
    if re.search(r"stabilizer|detail|quality|hand|finger|anatomy|micro|lighting|contrast|sharp|fix|enhanc|add_detail|lazy", blob):
        return "detail"
    if re.search(r"style|art|anime|paint|3d|cg|2\.5d|sketch|watercolor|oil|cinematic|aesthetic|lineart|cel|flat|ink|retro|niji|journey|ill_style", blob):
        return "style"
    if re.search(r"char|character|girl|boy|waifu|cosplay|face|portrait|person|\boc\b", blob):
        return "character"
    return "concept"


def compute_dynamic_lora_weights(entries, guides_map=None, director_weights=None):
    """Research-backed dynamic multi-LoRA weight balancer.
    Accounts for linear superposition (sum of deltas), role-based subspace interference,
    global Frobenius-norm budget capping across stacked non-slider LoRAs, and separate
    CLIP vs UNet strength attenuation as LoRA count rises.
    entries: list of (lora_name, raw_weight, is_locked) or (lora_name, raw_weight, is_locked, tweak_pct) tuples."""
    if not entries:
        return []
    gmap = {}
    if isinstance(guides_map, dict):
        for k, v in guides_map.items():
            if isinstance(v, dict):
                if isinstance(k, tuple) and len(k) == 2:
                    gmap[str(k[1]).lower()] = v
                    gmap[Path(str(k[1])).stem.lower()] = v
                else:
                    gmap[str(k).lower()] = v
                    gmap[Path(str(k)).stem.lower()] = v
    dw_map = {}
    if isinstance(director_weights, dict):
        for k, v in director_weights.items():
            try:
                fv = float(v)
                dw_map[str(k).lower()] = fv
                dw_map[Path(str(k)).stem.lower()] = fv
            except Exception:
                pass

    try:
        import model_guide_tools as _mgt
    except Exception:
        _mgt = None

    items = []
    for entry in entries[:5]:
        if len(entry) >= 4:
            raw_name, raw_w, is_locked, raw_tweak = entry[0], entry[1], entry[2], entry[3]
        else:
            raw_name, raw_w, is_locked = entry[0], entry[1], entry[2]
            raw_tweak = 0
        tweak_pct = _parse_lora_tweak_pct(raw_tweak, 0)
        nm = str(raw_name or "").strip()
        if not nm:
            continue
        lk = nm.lower()
        sk = Path(nm).stem.lower()
        g = gmap.get(lk) or gmap.get(sk)
        if g is None and _mgt is not None:
            try:
                g = _mgt.get_cached_guide("loras", nm)
            except Exception:
                g = None
        g = g if isinstance(g, dict) else {}
        g_rec = g.get("weight_recommended")
        g_min = g.get("weight_min")
        g_max = g.get("weight_max")
        d_w = dw_map.get(lk)
        if d_w is None:
            d_w = dw_map.get(sk)
        role = _classify_lora_role(nm, guide=g, raw_weight=(raw_w if is_locked else d_w))

        if is_locked:
            w0 = _parse_lora_strength(raw_w, default=1.0, lo=-10.0, hi=10.0)
            src = "locked"
        elif g_rec is not None and d_w is not None:
            gr = float(g_rec)
            dw = float(d_w)
            if (gr >= 0 and dw >= 0) or (gr < 0 and dw < 0):
                w0 = 0.55 * dw + 0.45 * gr
                if g_min is not None and g_max is not None and float(g_min) <= float(g_max):
                    w0 = max(float(g_min), min(float(g_max), w0))
            else:
                # Respect intentional negative inversion suggested by Director
                w0 = dw
            src = "guide+director"
        elif g_rec is not None:
            w0 = float(g_rec)
            src = "guide"
        elif d_w is not None:
            w0 = float(d_w)
            src = "director"
        else:
            w0 = float(_LORA_ROLE_DEFAULTS.get(role, 0.75))
            src = "default"

        w0 = max(-10.0, min(10.0, float(w0)))
        items.append({
            "name": nm,
            "base_weight": round(w0, 2),
            "w": w0,
            "role": role,
            "locked": bool(is_locked),
            "source": src,
            "tweak_pct": tweak_pct,
            "g_min": float(g_min) if g_min is not None else None,
        })

    n = len(items)
    n_styles = sum(1 for it in items if it["role"] == "style")
    f_count = 1.0 if n <= 1 else (1.0 / (1.0 + 0.14 * ((n - 1) ** 0.85)))

    # Step 1: count + role stacking attenuation on unlocked LoRAs
    for it in items:
        if it["locked"]:
            it["scale_factor"] = 1.0
            continue
        r = it["role"]
        if n <= 1:
            factor = 1.0
        elif r == "character":
            factor = min(1.0, f_count * 1.06)
        elif r == "style":
            factor = f_count * (0.86 if n_styles >= 2 else 0.96)
        elif r == "detail":
            factor = f_count * 0.92
        elif r == "slider":
            factor = 0.92 if n >= 4 else 1.0
        else:
            factor = f_count
        it["w"] = it["base_weight"] * factor
        it["scale_factor"] = factor

    # Step 2: global norm budget cap across non-slider LoRAs (locked LoRAs reserve budget first)
    std_auto = [it for it in items if it["role"] != "slider" and not it["locked"]]
    if n >= 2 and std_auto:
        budget = min(2.15, 1.15 + 0.30 * max(0, n - 1))
        locked_std_sum = sum(abs(it["w"]) for it in items if it["role"] != "slider" and it["locked"])
        auto_std_sum = sum(abs(it["w"]) for it in std_auto)
        avail_budget = max(0.35 * len(std_auto), budget - locked_std_sum)
        if auto_std_sum > avail_budget and auto_std_sum > 0:
            cap_ratio = avail_budget / auto_std_sum
            for it in std_auto:
                sign = -1.0 if it["w"] < 0 else 1.0
                floor_mag = max(0.25, (it["g_min"] * 0.75) if (it["g_min"] is not None and it["g_min"] > 0) else 0.25)
                scaled = abs(it["w"]) * cap_ratio
                if abs(it["base_weight"]) >= floor_mag:
                    scaled = max(floor_mag, scaled)
                it["w"] = sign * scaled
                if abs(it["base_weight"]) > 1e-6:
                    it["scale_factor"] = abs(it["w"] / it["base_weight"])

    # Step 3: model vs CLIP strength separation (prevents text-encoder prompt hijacking on 2+ LoRAs)
    # Step 4: apply relative per-LoRA dynamic slider tweak (-100%..+100%) on top of the balanced strength
    plan = []
    for it in items:
        pre_sm = round(max(-10.0, min(10.0, it["w"])), 2)
        if it["locked"] or n <= 1:
            pre_sc = pre_sm
        elif n == 2:
            cm = 0.95 if it["role"] == "character" else (1.0 if it["role"] == "slider" else 0.90)
            pre_sc = round(max(-10.0, min(10.0, pre_sm * cm)), 2)
        else:
            cm = 0.90 if it["role"] == "character" else (0.92 if it["role"] == "slider" else 0.80)
            pre_sc = round(max(-10.0, min(10.0, pre_sm * cm)), 2)
        tp = int(it.get("tweak_pct") or 0)
        mult = 1.0 + (tp / 100.0)
        sm = round(max(-10.0, min(10.0, pre_sm * mult)), 2)
        sc = round(max(-10.0, min(10.0, pre_sc * mult)), 2)
        plan.append({
            "name": it["name"],
            "strength_model": sm,
            "strength_clip": sc,
            "untweaked_model": pre_sm,
            "base_weight": it["base_weight"],
            "role": it["role"],
            "locked": it["locked"],
            "source": it["source"],
            "tweak_pct": tp,
            "scale_factor": round(it["scale_factor"], 3),
        })
    return plan


def _extract_md_bullets(md_text, heading, max_items=4):
    """Extract bullet lines from a `## <heading>` section of a model guide Markdown file."""
    if not md_text:
        return []
    m = re.search(rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s+|\Z)", str(md_text), re.M | re.S)
    if not m:
        return []
    out = []
    for ln in m.group(1).splitlines():
        s = ln.strip()
        if s.startswith(("- ", "* ")):
            item = s[2:].strip()
            if item:
                out.append(item[:180])
                if len(out) >= max_items:
                    break
    return out


def _build_rich_guide_dossier(cat, model_id, guide):
    """Format a rich multi-line context dossier for Pass 2 of the Looped Director."""
    if not isinstance(guide, dict):
        return ""
    tag = "CKPT" if str(cat).startswith("check") else "LoRA"
    title = str(guide.get("title") or Path(str(model_id)).stem).strip()
    base_m = str(guide.get("base_model") or "").strip()
    lines = [f"[{tag}] `{model_id}` — {title}" + (f" ({base_m})" if base_m else "")]
    tws = [str(w).strip() for w in (guide.get("trigger_words") or []) if str(w).strip()]
    if tws:
        lines.append("  Trigger words: " + ", ".join(tws[:14]))
    if tag == "LoRA":
        wmin = guide.get("weight_min")
        wrec = guide.get("weight_recommended")
        wmax = guide.get("weight_max")
        wparts = []
        if wrec is not None:
            wparts.append(f"recommended={wrec}")
        if wmin is not None or wmax is not None:
            wparts.append(f"range={wmin}..{wmax}")
        if wparts:
            lines.append("  Weights: " + ", ".join(wparts) + " (negative / ±10 sliders supported)")
    pipe = []
    for lbl, key in (
        ("sampler", "recommended_sampler"),
        ("scheduler", "recommended_scheduler"),
        ("steps", "recommended_steps"),
        ("cfg", "recommended_cfg"),
        ("clip_skip", "recommended_clip_skip"),
        ("vae", "recommended_vae"),
    ):
        v = guide.get(key)
        if v not in (None, "", []):
            pipe.append(f"{lbl}={v}")
    if pipe:
        lines.append("  Recommended pipeline: " + ", ".join(pipe))
    md_txt = str(guide.get("markdown") or "")
    bps = guide.get("best_practices") or _extract_md_bullets(md_txt, "Best Practices", max_items=4)
    if isinstance(bps, list) and bps:
        lines.append("  Best practices: " + " | ".join(str(x).strip()[:160] for x in bps[:4] if str(x).strip()))
    pits = guide.get("pitfalls") or _extract_md_bullets(md_txt, "Pitfalls / Avoid", max_items=3)
    if isinstance(pits, list) and pits:
        lines.append("  Avoid / pitfalls: " + " | ".join(str(x).strip()[:160] for x in pits[:3] if str(x).strip()))
    if len(lines) == 1 and guide.get("director_brief"):
        lines.append("  Brief: " + str(guide["director_brief"])[:260])
    return "\n".join(lines)


def _load_looped_model_context(ckpt, lora_ids, llm_base="http://127.0.0.1:8080/v1", job_id=None):
    """Run Pass 1.5 of the Looped Director: load/research model guides in parallel and build a rich dossier."""
    from concurrent.futures import ThreadPoolExecutor
    targets = []
    seen = set()
    if ckpt and str(ckpt).strip().lower() not in ("", "local"):
        ck_s = str(ckpt).strip()
        targets.append(("checkpoints", ck_s))
        seen.add(("checkpoints", ck_s.lower()))
    for lid in (lora_ids or []):
        ls = str(lid or "").strip()
        if ls and ("loras", ls.lower()) not in seen:
            targets.append(("loras", ls))
            seen.add(("loras", ls.lower()))
    if not targets:
        return "", [], {}
    if job_id:
        short_names = ", ".join(Path(t[1]).stem[:20] for t in targets[:3])
        flux_job_update(job_id, stage="upsampling", pct=6, label=f"🔁 Looped Director: Loading guides for {short_names}…")
    guides_map = {}
    dossier_blocks = []
    guides_used = []
    try:
        import model_guide_tools
        def _fetch(item):
            cat, mid = item
            try:
                res = model_guide_tools.ensure_model_guide(cat, mid, llm_base=llm_base)
                return cat, mid, res
            except Exception:
                return cat, mid, None
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_fetch, targets))
        for cat, mid, res in results:
            if res and res.get("ok"):
                guides_map[(cat, mid.lower())] = res
                block = _build_rich_guide_dossier(cat, mid, res)
                if block:
                    dossier_blocks.append(block)
                    guides_used.append(Path(mid).stem[:32])
    except Exception:
        return "", [], {}
    return "\n\n".join(dossier_blocks), guides_used, guides_map


def _scout_models_and_loras(
    prompt,
    arch,
    checkpoints,
    loras,
    user_ckpt="",
    user_lora_entries=None,
    chat_context=None,
    research_brief="",
    llm_base="http://127.0.0.1:8080/v1",
    job_id=None,
):
    """Pass 1 of the Looped Director: pick the optimal checkpoint + 2-4 (up to 5) complementary LoRAs FIRST
    so their verified CivitAI/metadata guides can inform the prompt and ComfyUI node wiring in Pass 2.
    When user adds LoRAs in ∞ auto mode, keeps/respects all of them AND may proactively add complementary ones."""
    t0 = time.time()
    all_user_loras = []
    locked_user_loras = []
    auto_user_loras = []
    for e in (user_lora_entries or []):
        if not e or not e[0]:
            continue
        nm = e[0]
        is_auto = bool(e[2]) if len(e) >= 3 else True
        if nm not in all_user_loras:
            all_user_loras.append(nm)
            if is_auto:
                auto_user_loras.append(nm)
            else:
                locked_user_loras.append(nm)
    max_add = max(0, 5 - len(all_user_loras))
    need_ckpt = (not user_ckpt) and len(checkpoints or []) > 1
    # Only skip LoRA scouting if all user LoRAs are explicitly locked, catalog empty, or already at 5 cap
    need_loras = bool(loras) and max_add > 0 and (not locked_user_loras or bool(auto_user_loras))
    if not need_ckpt and not need_loras:
        return {
            "checkpoint": user_ckpt or (checkpoints[0] if checkpoints else ""),
            "loras": list(all_user_loras),
            "added_loras": [],
            "intent": "",
            "ran_scout": False,
            "secs": 0.0,
        }

    if job_id:
        flux_job_update(job_id, stage="upsampling", pct=3, label="🔁 Looped Director (Pass 1/2): Selecting checkpoint & LoRAs…")

    ckpt_lookup = {c.replace("/", "\\").lower(): c for c in (checkpoints or [])}
    ckpt_stem_lookup = {Path(c).stem.lower(): c for c in (checkpoints or [])}
    lora_lookup = {l.replace("/", "\\").lower(): l for l in (loras or [])}
    lora_stem_lookup = {Path(l).stem.lower(): l for l in (loras or [])}

    cached_brief_map = {}
    try:
        import model_guide_tools
        for ln in (loras or [])[:65]:
            cg = model_guide_tools.get_cached_guide("loras", ln)
            if cg and cg.get("director_brief"):
                cached_brief_map[ln] = str(cg["director_brief"])[:110]
    except Exception:
        pass

    ctx_snip = ""
    if isinstance(chat_context, list) and chat_context:
        turns = []
        for t in chat_context[-4:]:
            if isinstance(t, dict) and str(t.get("content") or "").strip():
                turns.append(f"[{str(t.get('role') or 'user').upper()}]: {str(t['content']).strip()[:240]}")
        ctx_snip = "\n".join(turns)

    user_low_set = {x.replace("/", "\\").lower() for x in all_user_loras}
    lora_lines = [
        (f"{l}  # {cached_brief_map[l]}" if l in cached_brief_map else l)
        for l in (loras or [])[:65]
        if l.replace("/", "\\").lower() not in user_low_set
    ]
    sys_msg = (
        f"You are Pass 1 (Model & LoRA Scout) of a 2-pass ComfyUI Creative Director ({arch}).\n"
        "You are encouraged to confidently stack 2 to 4 (up to 5) complementary LoRAs whenever they meaningfully elevate "
        "the scene (e.g., pairing a Style LoRA + Subject/Character LoRA + Lighting/Atmosphere LoRA + Quality/Detail Stabilizer + Pose/Outfit). "
        "Our dynamic multi-LoRA weight balancer automatically scales stacked weights to avoid overcooking, so don't hesitate to combine "
        "worthwhile LoRAs from different roles (avoid two directly contradictory styles unless blending is requested). "
        "Pair LoRAs only with compatible base architectures (e.g. Illustrious LoRAs with Illustrious checkpoints).\n"
        "Return ONLY one compact JSON object (no markdown fences):\n"
        "{\"checkpoint\": \"<exact filename or empty>\", \"loras\": [\"<exact_lora_name>\"], \"intent\": \"<short 1-sentence reason>\"}"
    )
    parts = []
    if str(research_brief or "").strip():
        parts.append("RESEARCH BRIEF:\n" + str(research_brief).strip()[:1200])
    if ctx_snip:
        parts.append("RECENT CHAT:\n" + ctx_snip)
    if user_ckpt:
        parts.append(f"LOCKED CHECKPOINT (keep exact): {user_ckpt}")
    elif checkpoints:
        parts.append("AVAILABLE CHECKPOINTS:\n" + "\n".join(checkpoints[:35]))
    if auto_user_loras:
        parts.append(
            "USER-SELECTED AUTO LORAS (MUST KEEP & RESPECT ALL OF THESE): " + ", ".join(auto_user_loras)
            + f" — integrate their themes/style AND proactively pick up to {max_add} additional complementary LoRAs "
            "from AVAILABLE LORAS below if they enhance the image (return only the NEW additions in `loras`, or [] if already complete)."
        )
    elif locked_user_loras:
        parts.append("LOCKED LORAS (keep exact): " + ", ".join(locked_user_loras))
    if need_loras and lora_lines:
        parts.append("AVAILABLE LORAS:\n" + "\n".join(lora_lines))
    parts.append(f"USER REQUEST:\n{str(prompt or '').strip()}\nReturn ONLY the JSON object.")
    user_msg = "\n\n".join(parts)

    picked_ckpt = user_ckpt or (checkpoints[0] if len(checkpoints or []) == 1 else "")
    added_loras = []
    intent = ""
    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=3) as mr:
                mid = ((json.load(mr).get("data") or [{}])[0]).get("id") or "local"
            payload = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.4,
                "max_tokens": 360,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as cr:
                ch = (json.load(cr).get("choices") or [{}])[0]
                txt = ((ch.get("message") or {}).get("content") or "").strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
            idx = txt_clean.find("{")
            if idx < 0:
                continue
            obj, _ = json.JSONDecoder().raw_decode(txt_clean[idx:])
            if not isinstance(obj, dict):
                continue
            if not user_ckpt and isinstance(obj.get("checkpoint"), str) and obj["checkpoint"].strip():
                ck_raw = obj["checkpoint"].strip().replace("/", "\\")
                ck_hit = ckpt_lookup.get(ck_raw.lower()) or ckpt_stem_lookup.get(Path(ck_raw).stem.lower())
                if ck_hit:
                    picked_ckpt = ck_hit
            if need_loras and isinstance(obj.get("loras"), list):
                out_l = []
                for item in obj["loras"][:max_add]:
                    ln, _, _ = _split_lora_spec_ex(str(item or "").strip(), default=1.0, lo=-10.0, hi=10.0)
                    ln = ln.replace("/", "\\")
                    lhit = lora_lookup.get(ln.lower()) or lora_stem_lookup.get(Path(ln).stem.lower())
                    if lhit and lhit.replace("/", "\\").lower() not in user_low_set and lhit not in out_l:
                        out_l.append(lhit)
                added_loras = out_l
            intent = str(obj.get("intent") or "").strip()[:160]
            break
        except Exception:
            continue
    combined_loras = list(all_user_loras)
    for ln in added_loras:
        if ln not in combined_loras and len(combined_loras) < 5:
            combined_loras.append(ln)
    return {
        "checkpoint": picked_ckpt,
        "loras": combined_loras,
        "added_loras": added_loras,
        "intent": intent,
        "ran_scout": True,
        "secs": round(time.time() - t0, 2),
    }


def direct_remote_sdxl_prompt(
    prompt,
    checkpoints,
    loras,
    vaes=None,
    upscalers=None,
    controlnets=None,
    embeddings_catalog=None,
    has_ref=False,
    has_facedetailer=False,
    user_adetailer="",
    width=1024,
    height=1024,
    user_set_size=False,
    user_set_steps=False,
    user_ckpt="",
    user_lora="",
    user_vae="",
    user_upscaler="",
    user_negative="",
    user_embeddings="",
    user_post_pass=False,
    chat_context=None,
    ref_rels=None,
    use_cross_chat=False,
    research_brief="",
    looped_director=True,
    caps=None,
    job_id=None,
    llm_base="http://127.0.0.1:8080/v1",
):
    """Full-Toolset LLM Director for the remote RTX 5070 Ti ComfyUI peer.
    Controls checkpoint, 0-5 LoRAs, VAE, CLIP skip, sampler/scheduler, PAG/SAG/APG/Mahiro/CFGZero*/TCFG/PerpNeg/RescaleCFG/FreeU_V2/HyperTile,
    latent CFG ops, seamless tiling, area-percentage regional prompting, prompt scheduling & blending,
    img2img/outpaint/semantic inpainting/DifferentialDiffusion/multi-mode ControlNet & T2I-Adapters,
    and opt-in 2-pass Hires Fix + ESRGAN upscaling.
    Returns (caption, negative, secs, model_id, tweaks_dict)."""
    import re
    raw = str(prompt or "").strip()
    t0 = time.time()
    if not raw:
        return raw, SDXL_DEFAULT_NEGATIVE, 0.0, None, {}

    try:
        import comfy_pipelines
        if caps is None:
            rcfg = remote_comfy_get_config()
            rurl = _norm_comfy_url(rcfg.get("url") or "")
            caps = comfy_pipelines.get_capabilities(rurl) if rurl else None
    except Exception:
        comfy_pipelines = None

    short_loras = _shortlist_remote_loras(raw, loras, chat_context=chat_context, limit=45)
    vaes = list(vaes or [])
    upscalers = list(upscalers or [])
    controlnets = list(controlnets or ((caps or {}).get("controlnets") or []))
    has_sdxl_canny = any("canny" in c.lower() and "sdxl" in c.lower() for c in controlnets)

    ctx_lines = []
    if isinstance(chat_context, list) and chat_context:
        budget, used, picked = 3200, 0, []
        for turn in reversed(chat_context[-10:]):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "user").upper()
            txt = str(turn.get("content") or "").strip()[:700]
            if not txt:
                continue
            line = f"[{role}]: {txt}"
            if used + len(line) > budget and picked:
                break
            picked.append(line)
            used += len(line)
        picked.reverse()
        ctx_lines = picked
    hist_block = flux_history_context_block(ref_rels=ref_rels, limit=4) if use_cross_chat else ""

    sys_msg = (
        "You are the Full-Toolset ComfyUI Creative Director for an RTX 5070 Ti running Illustrious / NoobAI / SDXL.\n"
        "Translate the user's request (and any relevant prior chat context) into an optimal ComfyUI pipeline plan:\n"
        "1) `caption`: crisp Illustrious/SDXL positive prompt combining quality tags + concrete visual descriptors.\n"
        "2) `negative`: tailored negative prompt (always include hand anatomy guards like 'extra fingers, too many fingers, six fingers, fused fingers, mutated hands' whenever people/hands appear).\n"
        "3) `checkpoint`: exact filename from AVAILABLE CHECKPOINTS (Anime\\ for anime, 2.5D\\ for painterly/2.5D/3DCG, Realism\\ for photographic, Toon\\ for cartoon).\n"
        "4) `loras`: 0 to 5 items like \"<exact_lora_name>:<strength>\" (range -10.0..10.0). Confidently stack 2–4 complementary LoRAs (style, character, lighting, detail/stabilizer, concept) whenever worthwhile — our dynamic multi-LoRA weight balancer automatically attenuates stacked weights to prevent overcooking! Use negative / stronger weights up to ±7.0 for slider LoRAs, strong trait inversion/suppression, or when requested (for complex character poses/hands on Illustrious, `Lora\\Quality Modifiers\\illustriousXLv01_stabilizer_v1.198.safetensors:0.55` helps keep 5-finger anatomy clean!).\n"
        "5) Full ComfyUI node controls:\n"
        "   - `sampler`: one of euler_ancestral (anime/expressive), dpmpp_2m_sde (detailed/realistic), dpmpp_2m (clean/fast), dpmpp_sde, euler, heun, uni_pc\n"
        "   - `scheduler`: one of normal, karras (best with dpmpp), sgm_uniform, simple, beta, exponential\n"
        "   - `clip_skip`: -2 (Illustrious/Anime/2.5D) or -1 (pure Realism)\n"
        "   - `vae`: strongly prefer `sharpspectrumvaexl_v1.safetensors` (user's favorite SDXL VAE — use it on most renders for crisp contrast & vivid color), or choose `baked` / another SDXL VAE from AVAILABLE VAES only when a soft/vintage/specific look benefits\n"
        "   - `pag_scale`: float 0.0 (recommended default — keep 0.0 on Realism checkpoints!) or 1.5..2.5 ONLY on complex Anime/2.5D scenes\n"
        "   - `rescale_cfg`: float 0.0 (recommended default; only use 0.65 if cfg >= 7.0 on Anime/2.5D — NEVER combine with FreeU or PAG on Realism)\n"
        "   - `freeu`: boolean (default FALSE — NEVER enable on Realism checkpoints; only true occasionally on crisp Anime/2.5D when pag_scale is 0)\n"
        + ("   - `denoise`: float 0.30..0.85 (reference image attached: lower preserves more, higher reimagines)\n"
           + ("   - `controlnet`: \"none\" or \"canny\" (use \"canny\" to lock the reference image's exact outline/pose/architecture)\n"
              "   - `cn_strength`: float 0.45..0.85\n" if has_sdxl_canny else "")
           if has_ref else "")
        + ("   - `adetailer`: one of \"none\", \"face\", \"face+hands\", \"person+face\", \"all\" (Impact Pack YOLO+SAM detailer on 5070 Ti: use \"face\" on portraits/characters, \"face+hands\" when gestures matter, \"person+face\" or \"all\" for full-body characters, \"none\" for landscapes/objects)\n"
           "   - `noise_hook`: boolean (true adds Impact NoiseInjectionDetailerHook for natural micro-texture during ADetailer)\n"
           "   - `regions`: OPTIONAL array of 2 objects `[{\"side\":\"left\",\"prompt\":\"...\"},{\"side\":\"right\",\"prompt\":\"...\"}]` (or top/bottom) ONLY when the user explicitly wants 2 distinct characters/subjects side-by-side so Impact RegionalSampler prevents color/outfit bleed; omit or empty array for single-subject scenes!\n" if (has_facedetailer and not user_adetailer) else "")
        + ("   - `upscaler`: leave empty unless user requested upscale\n"
           + ("6) Textual Inversions (Embeddings folder):\n"
              "   - `positive_tis`: 0 to 2 preset keywords chosen STRICTLY from AVAILABLE TEXTUAL INVERSIONS below with polarity POSITIVE matching the scene/style (never invent unlisted names!).\n"
              "   - `negative_tis`: 1 to 2 preset keywords chosen STRICTLY from AVAILABLE TEXTUAL INVERSIONS below with polarity NEGATIVE (include `lazyhand` if listed when people/hands appear).\n"
              "   - Do NOT put negative TIs in `caption`/`positive_tis` or positive TIs in `negative`/`negative_tis`, and skip `lazyloli` unless explicitly requested or `lazynsfw` unless explicitly NSFW.\n" if embeddings_catalog else ""))
        + (comfy_pipelines.build_director_toolset_prompt(caps, arch="sdxl", has_ref=has_ref, has_facedetailer=has_facedetailer) + "\n\n" if comfy_pipelines is not None else "\n")
        + "Return ONLY one compact JSON object (no markdown fences, no commentary) with keys:\n"
        "caption, negative, checkpoint, loras"
        + (", positive_tis, negative_tis" if embeddings_catalog else "")
        + ", aspect (\"keep\"|\"1:1\"|\"16:9\"|\"9:16\"|\"3:2\"|\"2:3\"|\"4:3\"|\"3:4\""
        + (" - MUST be \"keep\"" if user_set_size else "")
        + "), steps (24..36), cfg (4.5..7.5), sampler, scheduler, clip_skip, vae, pag_scale, rescale_cfg, freeu"
        + (", guidance_mode, sag_scale, hypertile, latent_op, seamless_tile, area_regions, prompt_schedule, blend_prompt, blend_ratio, sharpen" if comfy_pipelines is not None else "")
        + (", denoise, edit_mode, outpaint, differential_diffusion, controlnet, cn_strength, cn_start, cn_end, cn_pure" if has_ref else "")
        + (", adetailer, noise_hook, regions" if (has_facedetailer and not user_adetailer) else "")
        + ", wiring_family_id (optional), civitai_workflow_url (optional — ONLY if the user explicitly provided a CivitAI workflow URL/ID), civitai_workflow_query (optional — ONLY if the user explicitly asked to search/download a CivitAI ComfyUI workflow), note (very short 4-9 word rationale)."
    )

    parts = []
    rb = str(research_brief or "").strip()
    if rb:
        parts.append(
            "CREATIVE & WEB RESEARCH BRIEF (generated just now via Thinking / Looped Thought / Web Search / Online Image Inspection — "
            "faithfully incorporate these verified visual details, proportions, outfits, architecture, materials, colors, lighting, and mood into `caption`, `checkpoint`, and `loras`):\n"
            + rb[:4500]
        )
    if ctx_lines:
        parts.append("PRIOR CONVERSATION CONTEXT:\n" + "\n".join(ctx_lines))
    if hist_block:
        parts.append(hist_block)
    try:
        import wiring_families as _wf_mod
        wf_ctx = _wf_mod.build_director_families_context(raw, limit=8)
        if wf_ctx:
            parts.append(wf_ctx)
    except Exception:
        pass
    if user_ckpt:
        parts.append(f"LOCKED CHECKPOINT (keep exact): {user_ckpt}")
    else:
        parts.append("AVAILABLE CHECKPOINTS (for photorealistic scenes Realism\\cyberrealistic_v120.safetensors, Realism\\realismIllustriousBy_v55BF16.safetensors, Realism\\jibMixIllustrious_v40Ascension.safetensors, and Realism\\vividlense_v10_1880336.safetensors all work well; only pair Illustrious LoRAs with Illustrious checkpoints):\n" + "\n".join(checkpoints[:40]))
    lora_lookup = {l.replace("/", "\\").lower(): l for l in loras}
    lora_stem_lookup = {Path(l).stem.lower(): l for l in loras}

    user_lora_entries = []
    for raw_l in [x.strip() for x in str(user_lora or "").split(",") if x.strip()][:5]:
        ln, lstr, is_auto = _split_lora_spec_ex(raw_l, default=1.0, lo=-10.0, hi=10.0)
        ln_norm = ln.replace("/", "\\")
        lhit = lora_lookup.get(ln_norm.lower()) or lora_stem_lookup.get(Path(ln_norm).stem.lower()) or ln_norm
        user_lora_entries.append((lhit, lstr, is_auto))
    locked_lora_entries = [(h, s) for h, s, a in user_lora_entries if not a]
    auto_lora_entries = [h for h, s, a in user_lora_entries if a]

    loop_meta = {}
    scout_ckpt = ""
    scout_loras = []
    scout_added_loras = []
    loop_dossier = ""
    guides_used = []
    if looped_director:
        scout = _scout_models_and_loras(
            raw, "illustrious/sdxl", checkpoints, short_loras or loras,
            user_ckpt=user_ckpt,
            user_lora_entries=user_lora_entries or None,
            chat_context=chat_context,
            research_brief=research_brief,
            llm_base=llm_base,
            job_id=job_id,
        )
        scout_ckpt = scout.get("checkpoint") or ""
        scout_added_loras = list(scout.get("added_loras") or [])
        scout_loras = list(scout.get("loras") or []) if not user_lora_entries else list(scout_added_loras)
        eff_ckpt_for_guide = user_ckpt or scout_ckpt
        eff_loras_for_guide = list(dict.fromkeys([h for h, _, _ in user_lora_entries] + scout_added_loras)) if user_lora_entries else scout_loras
        loop_dossier, guides_used, _ = _load_looped_model_context(
            eff_ckpt_for_guide, eff_loras_for_guide, llm_base=llm_base, job_id=job_id,
        )
        loop_meta = {
            "looped": True,
            "scouted_loras": eff_loras_for_guide,
            "added_loras": scout_added_loras,
            "guides_used": guides_used,
            "scout_intent": scout.get("intent") or "",
            "scout_secs": scout.get("secs") or 0.0,
        }
        if job_id:
            flux_job_update(job_id, stage="upsampling", pct=8, label=f"🔁 Looped Director (Pass 2/2): Enriching prompt & wiring ComfyUI ({len(guides_used)} guide(s))…")
        if (not user_ckpt) and scout_ckpt:
            parts.append(f"PASS 1 CHOSEN CHECKPOINT (keep unless guide flags incompatibility): {scout_ckpt}" + (f" — {scout['intent']}" if scout.get("intent") else ""))

    if auto_lora_entries:
        ul_lines = ["USER-SELECTED LORAS (MUST use & respect ALL of these exact LoRAs):"]
        for h, s in locked_lora_entries:
            ul_lines.append(f"- LOCKED WEIGHT (do not change): {h}:{s:.2f}")
        for h in auto_lora_entries:
            ul_lines.append(
                f"- DIRECTOR DECIDES WEIGHT (∞): {h} — you MUST return \"{h}:<weight>\" in the JSON loras array "
                "choosing the optimal weight (-10.0..10.0) using the MODEL INSTRUCTION GUIDES and user request."
            )
        if scout_added_loras:
            ul_lines.append("PASS 1 COMPLEMENTARY LORAS ADDED BY DIRECTOR (return \"<exact_lora>:<weight>\" for each unless its guide flags incompatibility):")
            for h in scout_added_loras:
                ul_lines.append(f"- {h}")
        parts.append("\n".join(ul_lines))
    elif user_lora:
        parts.append(f"LOCKED LORA (keep user's; return empty loras array): {user_lora}")
    elif looped_director and scout_loras:
        parts.append(
            "PASS 1 CHOSEN LORAS (return \"<exact_lora>:<weight>\" for each in JSON `loras`, choosing solo-ideal weights from the dossier below — our balancer handles multi-LoRA attenuation; "
            "you may drop one ONLY if its guide flags incompatibility with the checkpoint or scene):\n"
            + "\n".join(f"- {ln}" for ln in scout_loras)
        )
    elif short_loras:
        parts.append("AVAILABLE LORAS (shortlist relevant to request):\n" + "\n".join(short_loras))
    if user_vae:
        parts.append(f"LOCKED VAE (keep exact): {user_vae}")
    elif vaes:
        sdxl_vaes = [v for v in vaes if not any(bad in v.lower() for bad in ("flux", "pixel_space")) and v.lower() != "ae.safetensors"]
        parts.append("AVAILABLE VAES (prefer sharpspectrumvaexl_v1.safetensors for most renders):\n" + "\n".join(sdxl_vaes[:12]) + "\nbaked")
    if upscalers and not user_upscaler:
        fast_ups = [u for u in upscalers if not any(slow in u.lower() for slow in ("dat", "swinir", "yandereneoxl", "8x"))]
        parts.append("AVAILABLE UPSCALERS:\n" + "\n".join((fast_ups or upscalers)[:12]))
    if embeddings_catalog:
        ti_lines = []
        for ent in embeddings_catalog[:24]:
            w_tag = f", w={ent['recommended_weight']:g}" if abs(float(ent.get('recommended_weight', 1.0)) - 1.0) >= 0.02 else ""
            ti_lines.append(f"- `{ent['keyword']}` [{ent['polarity'].upper()}{w_tag}]: {ent.get('summary') or ent.get('title') or ''}")
        parts.append("AVAILABLE TEXTUAL INVERSIONS (Embeddings folder — place POSITIVE in `positive_tis` and NEGATIVE in `negative_tis`):\n" + "\n".join(ti_lines))
    if user_embeddings:
        parts.append(f"USER-SELECTED TEXTUAL INVERSIONS (keep & respect polarity): {user_embeddings}")
    if user_negative:
        parts.append(f"USER NEGATIVE CONSTRAINTS (preserve every term in `negative` alongside anatomy/quality guards): {user_negative}")
    if loop_dossier:
        parts.append(
            "LOOPED DIRECTOR — VERIFIED MODEL & LORA DOSSIER (Pass 2 instructions: weave exact trigger words naturally into `caption`, "
            "add complementary visual details/styling/composition cues informed by these LoRA guides, add pitfall guards to `negative`, "
            "and wire sampler/scheduler/CFG/CLIP skip/VAE/ADetailer to match this exact model stack!):\n"
            + loop_dossier[:5200]
        )
    else:
        # Non-looped fallback: Run-once CivitAI & sidecar instruction guides (locked models auto-research once; shortlisted read from cache)
        try:
            import model_guide_tools
            guide_lines = []
            if user_ckpt:
                cg = model_guide_tools.ensure_model_guide("checkpoints", user_ckpt, llm_base=llm_base)
                if cg and cg.get("ok") and cg.get("director_brief"):
                    guide_lines.append(f"- [CKPT] `{user_ckpt}`: {cg['director_brief']}")
            if user_lora_entries:
                for lhit, _, _ in user_lora_entries:
                    lg = model_guide_tools.ensure_model_guide("loras", lhit, llm_base=llm_base)
                    if lg and lg.get("ok") and lg.get("director_brief"):
                        guide_lines.append(f"- [LoRA] `{lhit}`: {lg['director_brief']}")
            guide_lines.extend(model_guide_tools.get_cached_briefs("checkpoints", checkpoints[:30], max_items=6))
            guide_lines.extend(model_guide_tools.get_cached_briefs("loras", short_loras, max_items=8))
            if guide_lines:
                dedup = list(dict.fromkeys(guide_lines))[:14]
                parts.append("MODEL INSTRUCTION GUIDES (follow these verified CivitAI/metadata weights, trigger words, and best practices):\n" + "\n".join(dedup))
        except Exception:
            pass
    parts.append(f"USER REQUEST:\n{raw}\nReturn the JSON object.")
    user_msg = "\n\n".join(parts)

    ckpt_lookup = {c.lower(): c for c in checkpoints}
    vae_lookup = {v.lower(): v for v in vaes}
    up_lookup = {u.replace("/", "\\").lower(): u for u in upscalers}
    up_stem_lookup = {Path(u).stem.lower(): u for u in upscalers}

    _META_REFUSAL_RE = re.compile(
        r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b|"
        r"i\s+(?:cannot|can't|won't|will not)\s+(?:fulfill|generate|assist|comply|create|expand|write|provide))",
        re.I,
    )

    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=3) as mr:
                md = json.load(mr)
                mid = ((md.get("data") or [{}])[0]).get("id") or "local"
            payload = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.45,
                "max_tokens": 1100,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as cr:
                ch = (json.load(cr).get("choices") or [{}])[0]
                txt = ((ch.get("message") or {}).get("content") or "").strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
            idx = txt_clean.find("{")
            if idx < 0:
                continue
            obj, _ = json.JSONDecoder().raw_decode(txt_clean[idx:])
            if not isinstance(obj, dict):
                continue
            cap = str(obj.get("caption") or "").strip()
            if len(cap) < 16 or _META_REFUSAL_RE.match(cap):
                continue
            neg = str(obj.get("negative") or "").strip() or SDXL_DEFAULT_NEGATIVE
            tw = {}
            if (not user_ckpt) and isinstance(obj.get("checkpoint"), str):
                ck_raw = obj["checkpoint"].strip().replace("/", "\\")
                ck_hit = ckpt_lookup.get(ck_raw.lower()) or next((c for c in checkpoints if Path(c).stem.lower() == Path(ck_raw).stem.lower()), None)
                if ck_hit:
                    tw["checkpoint"] = ck_hit
            if auto_lora_entries and isinstance(obj.get("loras"), list):
                lora_weights = {}
                added_picked = []
                user_auto_low = {h.replace("/", "\\").lower() for h in auto_lora_entries}
                user_all_low = {h.replace("/", "\\").lower() for h, _, _ in user_lora_entries}
                for item in obj["loras"][:7]:
                    s = str(item or "").strip()
                    if not s:
                        continue
                    lname, lstr, item_auto = _split_lora_spec_ex(s, default=0.80, lo=-10.0, hi=10.0)
                    lname = lname.replace("/", "\\")
                    hit = lora_lookup.get(lname.lower()) or lora_stem_lookup.get(Path(lname).stem.lower())
                    if not hit:
                        continue
                    if (not item_auto) and (lstr is not None) and abs(lstr) >= 0.01:
                        lora_weights[hit.lower()] = lstr
                        lora_weights[Path(hit).stem.lower()] = lstr
                    hl = hit.replace("/", "\\").lower()
                    if hl not in user_all_low and hl not in user_auto_low and not any(x.startswith(hit + ":") for x in added_picked):
                        w_use = 0.80 if (item_auto or lstr is None or abs(lstr) < 0.01) else lstr
                        added_picked.append(f"{hit}:{w_use:.2f}")
                if lora_weights:
                    tw["lora_weights"] = lora_weights
                if added_picked:
                    tw["loras"] = added_picked[:max(0, 5 - len(user_lora_entries))]
            elif (not user_lora) and isinstance(obj.get("loras"), list):
                picked_loras = []
                for item in obj["loras"][:5]:
                    s = str(item or "").strip()
                    if not s:
                        continue
                    lname, lstr = _split_lora_spec(s, default=0.75, lo=-10.0, hi=10.0)
                    lname = lname.replace("/", "\\")
                    if abs(lstr) < 1e-4:
                        continue
                    hit = lora_lookup.get(lname.lower()) or lora_stem_lookup.get(Path(lname).stem.lower())
                    if hit and not any(x.startswith(hit + ":") for x in picked_loras):
                        picked_loras.append(f"{hit}:{lstr:.2f}")
                if picked_loras:
                    tw["loras"] = picked_loras
            asp = str(obj.get("aspect") or "keep").strip()
            if (not user_set_size) and asp in _ASPECT_MAP:
                tw["aspect"] = asp
                tw["width"], tw["height"] = _ASPECT_MAP[asp]
            if (not user_set_steps) and isinstance(obj.get("steps"), (int, float)):
                tw["steps"] = max(20, min(40, int(round(obj["steps"]))))
            if isinstance(obj.get("cfg"), (int, float)):
                tw["cfg"] = round(max(3.5, min(8.5, float(obj["cfg"]))), 2)
            smp = str(obj.get("sampler") or "").strip().lower()
            if smp in _SDXL_SAMPLERS:
                tw["sampler"] = smp
            sch = str(obj.get("scheduler") or "").strip().lower()
            if sch in _SDXL_SCHEDULERS:
                tw["scheduler"] = sch
            if isinstance(obj.get("clip_skip"), (int, float)):
                tw["clip_skip"] = -1 if int(round(obj["clip_skip"])) == -1 else -2
            vae_raw = str(obj.get("vae") or "").strip()
            if (not user_vae) and vae_raw:
                if vae_raw.lower() == "baked":
                    tw["vae"] = "baked"
                else:
                    vhit = vae_lookup.get(vae_raw.lower())
                    if vhit and vhit.lower() not in ("pixel_space", "ae.safetensors") and "flux" not in vhit.lower():
                        tw["vae"] = vhit
            if isinstance(obj.get("pag_scale"), (int, float)) and float(obj["pag_scale"]) >= 1.0:
                tw["pag_scale"] = round(min(4.5, float(obj["pag_scale"])), 2)
            if isinstance(obj.get("rescale_cfg"), (int, float)) and 0.2 <= float(obj["rescale_cfg"]) <= 0.9:
                tw["rescale_cfg"] = round(float(obj["rescale_cfg"]), 2)
            if isinstance(obj.get("freeu"), bool) and obj["freeu"]:
                tw["freeu"] = True
            if has_ref:
                if isinstance(obj.get("denoise"), (int, float)):
                    tw["denoise"] = round(max(0.25, min(0.92, float(obj["denoise"]))), 2)
                if has_sdxl_canny and str(obj.get("controlnet") or "").strip().lower() == "canny":
                    tw["controlnet"] = "canny"
                    cns = obj.get("cn_strength")
                    tw["cn_strength"] = round(max(0.35, min(0.95, float(cns))), 2) if isinstance(cns, (int, float)) else 0.65
            # Keep upscaling strictly opt-in on 5070 Ti (default OFF unless user explicitly requested upscale/hires)
            if user_post_pass and (not user_upscaler) and isinstance(obj.get("upscaler"), str) and obj["upscaler"].strip():
                uraw = obj["upscaler"].strip().replace("/", "\\")
                uhit = up_lookup.get(uraw.lower()) or up_stem_lookup.get(Path(uraw).stem.lower())
                if uhit:
                    tw["upscaler"] = uhit
            if has_facedetailer and (not user_adetailer):
                ad_v = str(obj.get("adetailer") or "").strip().lower()
                if ad_v in ("none", "face", "hands", "face+hands", "person", "person+face", "all"):
                    tw["adetailer"] = ad_v
                if isinstance(obj.get("noise_hook"), bool) and obj["noise_hook"]:
                    tw["noise_hook"] = True
                if isinstance(obj.get("regions"), list) and len(obj["regions"]) >= 2:
                    clean_regs = [
                        {"side": str(r.get("side") or "").strip().lower(), "prompt": str(r.get("prompt") or "").strip()}
                        for r in obj["regions"][:3] if isinstance(r, dict) and r.get("side") and r.get("prompt")
                    ]
                    if len(clean_regs) >= 2:
                        tw["regions"] = clean_regs
            if comfy_pipelines is not None:
                pipe_tw = comfy_pipelines.parse_director_pipeline_tweaks(obj, caps, arch="sdxl", has_ref=has_ref)
                tw.update(pipe_tw)
            if isinstance(obj.get("wiring_family_id"), str) and obj["wiring_family_id"].strip():
                tw["wiring_family_id"] = obj["wiring_family_id"].strip()
            if isinstance(obj.get("civitai_workflow_url"), str) and obj["civitai_workflow_url"].strip():
                tw["civitai_workflow_url"] = obj["civitai_workflow_url"].strip()
            if isinstance(obj.get("civitai_workflow_query"), str) and obj["civitai_workflow_query"].strip():
                tw["civitai_workflow_query"] = obj["civitai_workflow_query"].strip()
            if isinstance(obj.get("positive_tis"), list):
                tw["positive_tis"] = [str(x).strip() for x in obj["positive_tis"][:3] if str(x or "").strip()]
            if isinstance(obj.get("negative_tis"), list):
                tw["negative_tis"] = [str(x).strip() for x in obj["negative_tis"][:3] if str(x or "").strip()]
            if obj.get("note"):
                tw["note"] = str(obj["note"]).strip()[:90]
            if loop_meta:
                tw.update(loop_meta)
            return cap, neg, round(time.time() - t0, 2), mid, tw
        except Exception:
            continue
    return raw, SDXL_DEFAULT_NEGATIVE, round(time.time() - t0, 2), None, dict(loop_meta)


def direct_remote_dit_prompt(
    prompt,
    arch,
    models,
    loras,
    has_ref=False,
    width=1024,
    height=1024,
    user_set_size=False,
    user_set_steps=False,
    user_model="",
    user_lora="",
    chat_context=None,
    ref_rels=None,
    use_cross_chat=False,
    research_brief="",
    looped_director=True,
    caps=None,
    job_id=None,
    llm_base="http://127.0.0.1:8080/v1",
):
    """Dedicated LLM Director for non-SDXL remote 5070 Ti DiT architectures (`anima` and `krea2`).
    Never mixes in SDXL/Illustrious LoRAs or CLIPSetLastLayer assumptions."""
    raw = str(prompt or "").strip()
    t0 = time.time()
    is_anima = (arch == "anima")
    def_neg = SDXL_DEFAULT_NEGATIVE if is_anima else ""
    if not raw:
        return raw, def_neg, 0.0, None, {}
    try:
        import comfy_pipelines
        if caps is None:
            rcfg = remote_comfy_get_config()
            rurl = _norm_comfy_url(rcfg.get("url") or "")
            caps = comfy_pipelines.get_capabilities(rurl) if rurl else None
    except Exception:
        comfy_pipelines = None

    model_ids = list(models or [])
    compat_loras = list(loras or [])
    is_turbo = any("turbo" in m.lower() for m in ([user_model] if user_model else model_ids))

    ctx_lines = []
    if isinstance(chat_context, list) and chat_context:
        budget, used, picked = 2400, 0, []
        for turn in reversed(chat_context[-8:]):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "user").upper()
            txt = str(turn.get("content") or "").strip()[:600]
            if not txt:
                continue
            line = f"[{role}]: {txt}"
            if used + len(line) > budget and picked:
                break
            picked.append(line)
            used += len(line)
        picked.reverse()
        ctx_lines = picked
    hist_block = flux_history_context_block(ref_rels=ref_rels, limit=4) if use_cross_chat else ""

    if is_anima:
        sys_msg = (
            "You are the ComfyUI Creative Director for Anima (2B CircleStone Labs / Comfy-Org anime & illustration DiT on RTX 5070 Ti).\n"
            "Write vivid anime/illustration prompts (quality descriptors + danbooru-friendly tags & natural phrases). "
            + ("This is Anima-Turbo: use steps=8, cfg=1.0, sampler='euler', scheduler='simple'.\n" if is_turbo else "Use steps=28, cfg=4.0, sampler='er_sde', scheduler='simple'.\n")
            + "ONLY choose LoRAs from AVAILABLE COMPATIBLE LORAS (never invent Illustrious/SDXL LoRAs).\n"
            "Return ONLY one compact JSON object (no markdown fences) with keys: "
            "caption, negative, model, loras, aspect (\"keep\"|\"1:1\"|\"16:9\"|\"9:16\"|\"3:2\"|\"2:3\"|\"4:3\"|\"3:4\""
            + (" - MUST be \"keep\"" if user_set_size else "")
            + "), steps, cfg, sampler, scheduler, guidance_mode, hypertile, latent_op, seamless_tile, area_regions, prompt_schedule, blend_prompt, blend_ratio, sharpen, note (4-8 words)."
            + (comfy_pipelines.build_director_toolset_prompt(caps, arch=arch, has_ref=has_ref, has_facedetailer=False) if comfy_pipelines is not None else "")
        )
    else:
        sys_msg = (
            "You are the ComfyUI Creative Director for Krea 2 (12B natural editorial/painterly DiT on RTX 5070 Ti).\n"
            "Write rich, concrete natural-language photographic/artistic descriptions without buzzword spam or danbooru tag soup. "
            + ("This is Krea 2 Turbo: use steps=8, cfg=1.0, sampler='euler', scheduler='simple'.\n" if is_turbo else "Use steps=36, cfg=3.5, sampler='euler', scheduler='simple'.\n")
            + "ONLY choose LoRAs from AVAILABLE COMPATIBLE LORAS (never invent Illustrious/SDXL LoRAs).\n"
            "Return ONLY one compact JSON object (no markdown fences) with keys: "
            "caption, negative (empty string for turbo), model, loras, aspect (\"keep\"|\"1:1\"|\"16:9\"|\"9:16\"|\"3:2\"|\"2:3\"|\"4:3\"|\"3:4\""
            + (" - MUST be \"keep\"" if user_set_size else "")
            + "), steps, cfg, sampler, scheduler, guidance_mode, hypertile, latent_op, seamless_tile, area_regions, prompt_schedule, blend_prompt, blend_ratio, sharpen, note (4-8 words)."
            + (comfy_pipelines.build_director_toolset_prompt(caps, arch=arch, has_ref=has_ref, has_facedetailer=False) if comfy_pipelines is not None else "")
        )

    parts = []
    if str(research_brief or "").strip():
        parts.append("VISUAL RESEARCH BRIEF:\n" + str(research_brief).strip()[:3500])
    if ctx_lines:
        parts.append("PRIOR CONVERSATION CONTEXT:\n" + "\n".join(ctx_lines))
    if hist_block:
        parts.append(hist_block)
    if user_model:
        parts.append(f"LOCKED MODEL (keep exact): {user_model}")
    elif model_ids:
        parts.append("AVAILABLE MODELS:\n" + "\n".join(model_ids[:20]))

    lora_lookup = {l.replace("/", "\\").lower(): l for l in compat_loras}
    lora_stem_lookup = {Path(l).stem.lower(): l for l in compat_loras}
    user_lora_entries = []
    for raw_l in [x.strip() for x in str(user_lora or "").split(",") if x.strip()][:5]:
        ln, lstr, is_auto = _split_lora_spec_ex(raw_l, default=1.0, lo=-10.0, hi=10.0)
        ln_norm = ln.replace("/", "\\")
        lhit = lora_lookup.get(ln_norm.lower()) or lora_stem_lookup.get(Path(ln_norm).stem.lower())
        if lhit:
            user_lora_entries.append((lhit, lstr, is_auto))
    locked_lora_entries = [(h, s) for h, s, a in user_lora_entries if not a]
    auto_lora_entries = [h for h, s, a in user_lora_entries if a]

    loop_meta = {}
    scout_model = ""
    scout_loras = []
    scout_added_loras = []
    loop_dossier = ""
    if looped_director:
        scout = _scout_models_and_loras(
            raw, arch, model_ids, compat_loras,
            user_ckpt=user_model,
            user_lora_entries=user_lora_entries or None,
            chat_context=chat_context,
            research_brief=research_brief,
            llm_base=llm_base,
            job_id=job_id,
        )
        scout_model = scout.get("checkpoint") or ""
        scout_added_loras = list(scout.get("added_loras") or [])
        scout_loras = list(scout.get("loras") or []) if not user_lora_entries else list(scout_added_loras)
        eff_model_g = user_model or scout_model
        eff_loras_g = list(dict.fromkeys([h for h, _, _ in user_lora_entries] + scout_added_loras)) if user_lora_entries else scout_loras
        loop_dossier, guides_used, _ = _load_looped_model_context(
            eff_model_g, eff_loras_g, llm_base=llm_base, job_id=job_id,
        )
        loop_meta = {
            "looped": True,
            "scouted_loras": eff_loras_g,
            "added_loras": scout_added_loras,
            "guides_used": guides_used,
            "scout_intent": scout.get("intent") or "",
            "scout_secs": scout.get("secs") or 0.0,
        }
        if job_id:
            flux_job_update(job_id, stage="upsampling", pct=8, label=f"🔁 Looped Director (Pass 2/2): Enriching {arch} prompt ({len(guides_used)} guide(s))…")
        if (not user_model) and scout_model:
            parts.append(f"PASS 1 CHOSEN MODEL (keep exact): {scout_model}")

    if auto_lora_entries:
        ul_lines = ["USER-SELECTED COMPATIBLE LORAS (MUST use & respect ALL):"]
        for h, s in locked_lora_entries:
            ul_lines.append(f"- LOCKED WEIGHT: {h}:{s:.2f}")
        for h in auto_lora_entries:
            ul_lines.append(f"- DIRECTOR DECIDES WEIGHT (∞): return \"{h}:<weight>\" in JSON loras (-10.0..10.0).")
        if scout_added_loras:
            ul_lines.append("PASS 1 COMPLEMENTARY LORAS ADDED BY DIRECTOR:")
            for h in scout_added_loras:
                ul_lines.append(f"- {h}")
        parts.append("\n".join(ul_lines))
    elif locked_lora_entries:
        parts.append("LOCKED COMPATIBLE LORAS (return empty loras array): " + ", ".join(f"{h}:{s:.2f}" for h, s in locked_lora_entries))
    elif looped_director and scout_loras:
        parts.append("PASS 1 CHOSEN COMPATIBLE LORAS (return \"<exact_lora>:<weight>\" in JSON `loras`):\n" + "\n".join(f"- {ln}" for ln in scout_loras))
    elif compat_loras:
        parts.append("AVAILABLE COMPATIBLE LORAS:\n" + "\n".join(compat_loras[:35]))
    else:
        parts.append(f"AVAILABLE COMPATIBLE LORAS: none installed for {arch} (return empty loras array).")

    if loop_dossier:
        parts.append(
            "LOOPED DIRECTOR — VERIFIED MODEL & LORA DOSSIER (weave trigger words & complementary detail naturally into `caption`, "
            "set LoRA weights and pipeline params accordingly):\n" + loop_dossier[:4500]
        )
    else:
        try:
            import model_guide_tools
            guide_lines = []
            if user_model:
                cg = model_guide_tools.ensure_model_guide("checkpoints", user_model, llm_base=llm_base)
                if cg and cg.get("ok") and cg.get("director_brief"):
                    guide_lines.append(f"- [MODEL] `{user_model}`: {cg['director_brief']}")
            for lhit, _, _ in user_lora_entries:
                lg = model_guide_tools.ensure_model_guide("loras", lhit, llm_base=llm_base)
                if lg and lg.get("ok") and lg.get("director_brief"):
                    guide_lines.append(f"- [LoRA] `{lhit}`: {lg['director_brief']}")
            if guide_lines:
                parts.append("MODEL INSTRUCTION GUIDES:\n" + "\n".join(dict.fromkeys(guide_lines)))
        except Exception:
            pass
    parts.append(f"USER REQUEST:\n{raw}\nReturn the JSON object.")
    user_msg = "\n\n".join(parts)

    _META_REFUSAL_RE = re.compile(
        r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b|"
        r"i\s+(?:cannot|can't|won't|will not)\s+(?:fulfill|generate|assist|comply|create|expand|write|provide))",
        re.I,
    )
    valid_samplers = _SDXL_SAMPLERS | {"er_sde", "res_multistep"}
    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=3) as mr:
                mid = ((json.load(mr).get("data") or [{}])[0]).get("id") or "local"
            payload = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.45,
                "max_tokens": 900,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as cr:
                ch = (json.load(cr).get("choices") or [{}])[0]
                txt = ((ch.get("message") or {}).get("content") or "").strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
            idx = txt_clean.find("{")
            if idx < 0:
                continue
            obj, _ = json.JSONDecoder().raw_decode(txt_clean[idx:])
            if not isinstance(obj, dict):
                continue
            cap = str(obj.get("caption") or "").strip()
            if len(cap) < 12 or _META_REFUSAL_RE.match(cap):
                continue
            neg = str(obj.get("negative") or "").strip() if is_anima else str(obj.get("negative") or "").strip()
            tw = {}
            if (not user_model) and isinstance(obj.get("model"), str):
                mk = obj["model"].strip().replace("/", "\\").lower()
                mhit = next((x for x in model_ids if x.replace("/", "\\").lower() == mk or Path(x).stem.lower() == Path(mk).stem.lower()), None)
                if mhit:
                    tw["model"] = mhit
            if auto_lora_entries and isinstance(obj.get("loras"), list):
                lw = {}
                for item in obj["loras"][:6]:
                    ln, ls, ia = _split_lora_spec_ex(str(item or "").strip(), default=1.0, lo=-10.0, hi=10.0)
                    if ia or ls is None or abs(ls) < 0.01:
                        continue
                    hit = lora_lookup.get(ln.replace("/", "\\").lower()) or lora_stem_lookup.get(Path(ln).stem.lower())
                    if hit:
                        lw[hit.lower()] = ls
                        lw[Path(hit).stem.lower()] = ls
                if lw:
                    tw["lora_weights"] = lw
            elif (not user_lora_entries) and isinstance(obj.get("loras"), list):
                picked_l = []
                for item in obj["loras"][:3]:
                    ln, ls = _split_lora_spec(str(item or "").strip(), default=1.0, lo=-10.0, hi=10.0)
                    if abs(ls) < 0.01:
                        continue
                    hit = lora_lookup.get(ln.replace("/", "\\").lower()) or lora_stem_lookup.get(Path(ln).stem.lower())
                    if hit and not any(x.startswith(hit + ":") for x in picked_l):
                        picked_l.append(f"{hit}:{ls:.2f}")
                if picked_l:
                    tw["loras"] = picked_l
            asp = str(obj.get("aspect") or "keep").strip()
            if (not user_set_size) and asp in _ASPECT_MAP:
                tw["aspect"] = asp
                tw["width"], tw["height"] = _ASPECT_MAP[asp]
            if (not user_set_steps) and isinstance(obj.get("steps"), (int, float)):
                tw["steps"] = max(4, min(50, int(round(obj["steps"]))))
            if isinstance(obj.get("cfg"), (int, float)):
                tw["cfg"] = round(max(1.0, min(8.0, float(obj["cfg"]))), 2)
            smp = str(obj.get("sampler") or "").strip().lower()
            if smp in valid_samplers:
                tw["sampler"] = smp
            sch = str(obj.get("scheduler") or "").strip().lower()
            if sch in _SDXL_SCHEDULERS:
                tw["scheduler"] = sch
            if comfy_pipelines is not None:
                pipe_tw = comfy_pipelines.parse_director_pipeline_tweaks(obj, caps, arch=arch, has_ref=has_ref)
                tw.update(pipe_tw)
            if isinstance(obj.get("positive_tis"), list):
                tw["positive_tis"] = [str(x).strip() for x in obj["positive_tis"][:3] if str(x or "").strip()]
            if isinstance(obj.get("negative_tis"), list):
                tw["negative_tis"] = [str(x).strip() for x in obj["negative_tis"][:3] if str(x or "").strip()]
            if obj.get("note"):
                tw["note"] = str(obj["note"]).strip()[:90]
            if loop_meta:
                tw.update(loop_meta)
            return cap, neg, round(time.time() - t0, 2), mid, tw
        except Exception:
            continue
    return raw, def_neg, round(time.time() - t0, 2), None, dict(loop_meta)


def flux_models(family=None):
    """Detect installed FLUX 3 Klein / Krea 2 / FLUX.2 Klein stacks in local ComfyUI/models plus optional remote 5070 Ti peer."""
    dm = COMFY_DIR / "models" / "diffusion_models"
    te = COMFY_DIR / "models" / "text_encoders"
    vd = COMFY_DIR / "models" / "vae"
    flux_vae = next((n for n in ("flux2-vae.safetensors", "full_encoder_small_decoder.safetensors") if (vd / n).is_file()), None)
    krea_vae = next((n for n in ("qwen_image_vae.safetensors",) if (vd / n).is_file()), None)
    zimg_vae = next((n for n in ("ae.safetensors",) if (vd / n).is_file()), None)
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    workflows = sorted(p.name for p in wf_dir.glob("*.json") if ("flux" in p.name.lower() or "krea" in p.name.lower() or "zimage" in p.name.lower() or "z_image" in p.name.lower())) if wf_dir.is_dir() else []
    lora_dir = COMFY_DIR / "models" / "loras"
    loras = sorted(p.name for p in lora_dir.glob("*.safetensors")) if lora_dir.is_dir() else []
    emb_dir = COMFY_DIR / "models" / "embeddings"
    embeddings = sorted(
        p.relative_to(emb_dir).as_posix()
        for p in emb_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".safetensors", ".pt", ".bin")
    ) if emb_dir.is_dir() else []
    up_dir = COMFY_DIR / "models" / "upscale_models"
    upscalers = sorted(p.name for p in up_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pth", ".safetensors", ".pt")) if up_dir.is_dir() else []
    det_dir = COMFY_DIR / "models" / "ultralytics"
    detectors = []
    if det_dir.is_dir():
        for sub in ("bbox", "segm"):
            sd = det_dir / sub
            if sd.is_dir():
                detectors.extend(sorted(f"{sub}/{p.name}" for p in sd.iterdir() if p.is_file() and p.suffix.lower() in (".pt", ".pth")))
    sam_dir = COMFY_DIR / "models" / "sams"
    sam_models = sorted(p.name for p in sam_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pth", ".safetensors")) if sam_dir.is_dir() else []
    impact_installed = (COMFY_DIR / "custom_nodes" / "ComfyUI-Impact-Pack").is_dir()
    impact_extra = {
        "detectors": detectors,
        "sam_models": sam_models,
        "has_facedetailer": bool(impact_installed and detectors),
        "has_impact_upscale": bool(impact_installed),
    }
    want_fam = (str(family or "").strip().lower() or None)
    available = []
    chosen = None
    for label, unet, clip, def_steps, def_cfg, fam in FLUX_PRESETS:
        need_vae = krea_vae if fam == "krea2" else (zimg_vae if fam == "zimage" else flux_vae)
        if (dm / unet).is_file() and (te / clip).is_file() and need_vae:
            available.append({"variant": label, "family": fam, "unet": unet, "clip": clip, "vae": need_vae, "default_steps": def_steps, "default_cfg": def_cfg})
            if chosen is None and (want_fam is None or fam == want_fam):
                chosen = (label, unet, clip, need_vae, def_steps, def_cfg, fam)
    rem = remote_comfy_status(force=False)
    if chosen is not None:
        label, unet, clip, use_vae, def_steps, def_cfg, fam = chosen
        return {
            "ready": True, "variant": label, "family": fam, "unet": unet, "clip": clip, "vae": use_vae,
            "default_steps": def_steps, "default_cfg": def_cfg,
            "comfy_up": up(), "comfy_url": COMFY, "workflows": workflows, "loras": loras, "embeddings": embeddings, "upscalers": upscalers,
            "available": available, "missing": [], "remote": rem, **impact_extra,
        }
    missing = []
    if not any((dm / u).is_file() for _, u, _, _, _, f in FLUX_PRESETS if want_fam is None or f == want_fam):
        missing.append("diffusion_models/z_image_turbo_bf16.safetensors" if want_fam == "zimage" else ("diffusion_models/krea2_turbo_bf16.safetensors" if want_fam == "krea2" else ("diffusion_models/flux3-image-klein-bf16.safetensors" if want_fam != "flux2" else "diffusion_models/flux-2-klein-9b.safetensors")))
    if not any((te / c).is_file() for _, _, c, _, _, f in FLUX_PRESETS if want_fam is None or f == want_fam):
        missing.append("text_encoders/qwen_3_4b.safetensors" if want_fam == "zimage" else ("text_encoders/qwen3vl_4b_bf16.safetensors" if want_fam != "flux2" else "text_encoders/qwen_3_8b.safetensors"))
    if (want_fam == "zimage" and not zimg_vae) or (want_fam == "krea2" and not krea_vae) or (want_fam not in ("krea2", "zimage") and not flux_vae):
        missing.append("vae/ae.safetensors" if want_fam == "zimage" else ("vae/qwen_image_vae.safetensors" if want_fam == "krea2" else "vae/flux2-vae.safetensors"))
    return {
        "ready": False, "variant": "", "family": want_fam or "", "unet": None, "clip": None, "vae": zimg_vae if want_fam == "zimage" else (krea_vae if want_fam == "krea2" else flux_vae),
        "default_steps": 9 if want_fam == "zimage" else (8 if want_fam == "krea2" else (16 if want_fam != "flux2" else 4)), "default_cfg": 1.0,
        "comfy_up": up(), "comfy_url": COMFY, "workflows": workflows, "loras": loras, "embeddings": embeddings, "upscalers": upscalers,
        "available": available, "missing": missing, "remote": rem, **impact_extra,
    }


_LAST_FLUX_FAMILY = None


def flux_generate(
    prompt,
    out_path,
    width=1024,
    height=1024,
    steps=None,
    cfg=None,
    seed=None,
    image=None,
    images=None,
    best_of=1,
    expected_text="",
    strict=False,
    max_retries=2,
    ref_method="index_timestep_zero",
    lora="",
    upscale=0,
    upscale_anime=False,
    hires=False,
    upscaler="",
    model_family=None,
    upsample=None,
    job_id=None,
    fast=None,
    alpha=None,
    user_set_size=False,
    user_set_steps=False,
    chat_context=None,
    ref_rels=None,
    use_cross_chat=False,
    checkpoint="",
    adetailer="",
    vae="",
    controlnet="",
    negative_prompt="",
    embeddings="",
    locked_layout=None,
    pipeline_overrides=None,
    wiring_family=None,
    research_brief="",
    looped_director=True,
    vision_tag=True,
):
    """Run FLUX 3 Image Klein (default), Krea 2 Turbo (12B), FLUX.2 Klein, or Remote RTX 5070 Ti Illustrious/SDXL
    (with its 300+ LoRA catalog & 32 checkpoints, auto-falling back to local FLUX 3 if offline) via ComfyUI API.
    Returns (Path, seconds, meta_dict)."""
    global _LAST_FLUX_FAMILY
    import math, random

    ll = locked_layout if isinstance(locked_layout, dict) else None
    if ll:
        if ll.get("family") and not str(model_family or "").strip():
            model_family = ll["family"]
        if ll.get("checkpoint") and not str(checkpoint or "").strip():
            checkpoint = str(ll["checkpoint"])
        if ll.get("vae") and not str(vae or "").strip():
            vae = str(ll["vae"])
        if ll.get("adetailer") is not None and not str(adetailer or "").strip():
            adetailer = str(ll["adetailer"] or "none")
        if ll.get("lora") is not None and not str(lora or "").strip():
            lora = str(ll["lora"] or "")
        if ll.get("controlnet") and not str(controlnet or "").strip():
            controlnet = str(ll["controlnet"])
        if ll.get("cfg") is not None and cfg is None:
            cfg = float(ll["cfg"])
        if ll.get("steps") is not None and steps is None:
            steps = int(ll["steps"])
            user_set_steps = True
        if ll.get("width") and ll.get("height"):
            width, height = int(ll["width"]), int(ll["height"])
            user_set_size = True
        if ll.get("alpha") is not None and alpha is None:
            alpha = float(ll["alpha"])

    req_fam = str(model_family or "").strip().lower()
    route_note = ""
    if req_fam in ("auto", "auto_best"):
        all_refs_preview = ([image] if image else []) + [im for im in (images or []) if im]
        if job_id:
            flux_job_update(job_id, stage="upsampling", label="LLM Director choosing best GPU & engine…", pct=2)
        picked_fam, route_reason = route_engine_director(prompt, refs=all_refs_preview, chat_context=chat_context, research_brief=research_brief)
        req_fam = picked_fam
        model_family = picked_fam
        route_note = f"Auto → {picked_fam} ({route_reason})"

    if str(checkpoint or "").strip() and req_fam in ("auto", "remote", "remote_sdxl", "illustrious", "5070ti"):
        ckpt_arch = _classify_remote_model_arch(checkpoint)
        if ckpt_arch in ("anima", "krea2"):
            req_fam = _remote_arch_to_family(ckpt_arch)
            model_family = req_fam

    want_remote = req_fam in ("remote", "remote_sdxl", "illustrious", "5070ti")
    want_remote_dit = req_fam in ("remote_anima", "anima", "remote_krea2", "remote_krea")
    fallback_prefix = route_note

    # --- Optional Remote RTX 5070 Ti ComfyUI Peer (Full-Toolset Illustrious / SDXL) ---
    if want_remote:
        rem = remote_comfy_status(force=True, timeout=3.0)
        rem_fams = rem.get("families") or {}
        sdxl_fam = rem_fams.get("remote_sdxl") or {}
        sdxl_ckpts = list(sdxl_fam.get("model_ids") or [x for x in (rem.get("checkpoints") or []) if _classify_remote_model_arch(x) == "illustrious"])
        sdxl_loras = list(sdxl_fam.get("loras") or [x for x in (rem.get("loras") or []) if _classify_remote_lora_arch(x) == "illustrious"])
        if rem.get("online") and sdxl_ckpts:
            base_url = rem["url"]
            gpu_lbl = rem.get("gpu_name") or rem.get("label") or "Remote GPU"
            w = max(512, min(1536, int(round(int(width) / 16) * 16)))
            h = max(512, min(1536, int(round(int(height) / 16) * 16)))
            st = max(12, min(50, int(steps))) if steps is not None else 28
            c = float(cfg) if cfg is not None else 5.5
            refs = []
            if image:
                refs.append(image)
            for im in (images or []):
                if im:
                    refs.append(im)
            refs = refs[:1]
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)

            ckpts = sdxl_ckpts
            rem_loras = sdxl_loras
            rem_vaes = rem.get("vaes") or []
            rem_upscalers = rem.get("upscalers") or []
            rem_cns = rem.get("controlnets") or []
            rem_dets = rem.get("detectors") or []
            rem_sams = rem.get("sam_models") or []
            rem_embs = rem.get("embeddings") or []
            rem_emb_cat = rem.get("embeddings_catalog") or (remote_embeddings_catalog(base_url, rem_embs) if rem_embs else [])
            rem_has_ad = bool(rem.get("has_facedetailer"))
            chosen_ckpt = ""
            if str(checkpoint or "").strip():
                cq = str(checkpoint).strip().replace("/", "\\").lower()
                chosen_ckpt = next((x for x in ckpts if x.replace("/", "\\").lower() == cq or Path(x).stem.lower() == Path(cq).stem.lower()), "")
            user_locked_ckpt = bool(chosen_ckpt)
            user_post_pass = bool(hires or int(upscale or 0) in (2, 4))
            user_ad = str(adetailer or "").strip()
            if user_ad.lower() == "auto":
                user_ad = ""
            user_vae_raw = str(vae or "").strip()
            if user_vae_raw.lower() == "auto":
                user_vae_raw = ""
            vae_lookup_r = {v.lower(): v for v in rem_vaes}
            locked_vae = ""
            if user_vae_raw:
                if user_vae_raw.lower() == "baked":
                    locked_vae = "baked"
                else:
                    locked_vae = vae_lookup_r.get(user_vae_raw.lower()) or next((v for v in rem_vaes if Path(v).stem.lower() == Path(user_vae_raw).stem.lower()), "")

            try:
                import comfy_pipelines as _cp
                rem_caps = _cp.get_capabilities(base_url)
            except Exception:
                _cp = None
                rem_caps = None
            do_dir = (True if upsample is None else bool(upsample))
            effective_prompt = str(prompt)
            neg_prompt = str(negative_prompt or "").strip() or SDXL_DEFAULT_NEGATIVE
            upsampled_prompt = None
            upsample_secs = 0.0
            upsample_model = None
            director_tweaks = {}
            dir_loras = []
            if do_dir:
                if job_id:
                    flux_job_update(job_id, variant=f"{gpu_lbl} · Illustrious", width=w, height=h, max_steps=st,
                                    stage="upsampling", label=f"LLM Director planning full 5070 Ti pipeline ({len(rem_loras)} LoRAs" + (", ADetailer" if rem_has_ad else "") + ")…", pct=4)
                cap, neg, up_s, up_mid, tw = direct_remote_sdxl_prompt(
                    prompt, ckpts, rem_loras, vaes=rem_vaes, upscalers=rem_upscalers, controlnets=rem_cns,
                    embeddings_catalog=rem_emb_cat,
                    has_ref=bool(refs), has_facedetailer=rem_has_ad, user_adetailer=user_ad, width=w, height=h,
                    user_set_size=bool(user_set_size), user_set_steps=bool(user_set_steps or steps is not None),
                    user_ckpt=chosen_ckpt, user_lora=str(lora or "").strip(), user_vae=locked_vae,
                    user_upscaler=str(upscaler or "").strip(), user_negative=str(negative_prompt or "").strip(),
                    user_embeddings=str(embeddings or "").strip(), user_post_pass=user_post_pass,
                    chat_context=chat_context, ref_rels=ref_rels, use_cross_chat=bool(use_cross_chat),
                    research_brief=research_brief, looped_director=bool(looped_director), caps=rem_caps, job_id=job_id,
                )
                director_tweaks = tw or {}
                if (not user_locked_ckpt) and director_tweaks.get("checkpoint"):
                    chosen_ckpt = director_tweaks["checkpoint"]
                if (not user_set_size) and director_tweaks.get("width") and director_tweaks.get("height"):
                    w, h = int(director_tweaks["width"]), int(director_tweaks["height"])
                if (not user_set_steps) and (steps is None) and director_tweaks.get("steps"):
                    st = int(director_tweaks["steps"])
                if cfg is None and director_tweaks.get("cfg"):
                    c = float(director_tweaks["cfg"])
                if director_tweaks.get("loras"):
                    user_has_auto = any(_split_lora_spec_ex(x, default=1.0)[2] for x in str(lora or "").split(",") if x.strip())
                    if (not str(lora or "").strip()) or user_has_auto:
                        dir_loras = list(director_tweaks["loras"])
                if up_mid and cap:
                    effective_prompt = cap
                    neg_prompt = neg or SDXL_DEFAULT_NEGATIVE
                    user_neg_clean = str(negative_prompt or "").strip()
                    if user_neg_clean and user_neg_clean.lower() not in neg_prompt.lower():
                        neg_prompt = f"{neg_prompt}, {user_neg_clean}"
                    upsampled_prompt = cap
                    upsample_secs = up_s
                    upsample_model = up_mid

            # Resolve active Wiring Family (explicit user pin > CivitAI workflow URL/request > Director-chosen saved family)
            # and apply explicit Advanced/Wiring Family overrides BEFORE resolving sampler/patchers/tools.
            eff_wf_info = None
            wf_overrides = {}
            civitai_wf_imported = None
            if isinstance(wiring_family, dict) and wiring_family.get("id"):
                eff_wf_info = {
                    "id": str(wiring_family["id"]),
                    "family": str(wiring_family.get("family") or ""),
                    "subfamily": str(wiring_family.get("subfamily") or ""),
                    "tags": list(wiring_family.get("tags") or []),
                }
            else:
                _cw_url = str(director_tweaks.get("civitai_workflow_url") or "").strip()
                _cw_query = str(director_tweaks.get("civitai_workflow_query") or "").strip()
                if not _cw_url:
                    import re as _cw_re
                    _cw_m = _cw_re.search(r"https?://(?:www\.)?civitai\.(?:com|red)/models/\d+(?:\?[^\s\"']*)?", str(prompt or ""), _cw_re.I)
                    if _cw_m:
                        _cw_url = _cw_m.group(0)
                if _cw_url or _cw_query:
                    try:
                        import civitai_workflows as _cw_mod
                        import wiring_families as _wf_mod
                        if job_id:
                            flux_job_update(job_id, stage="upsampling", pct=9, label="🌐 Downloading & auditing CivitAI ComfyUI workflow…")
                        cw_res = _cw_mod.director_resolve_workflow(query=_cw_query, url_or_id=_cw_url, base_model="Illustrious")
                        if cw_res.get("ok") and cw_res.get("family"):
                            picked_wf = cw_res["family"]
                            eff_wf_info = {
                                "id": picked_wf["id"],
                                "family": picked_wf.get("family") or "",
                                "subfamily": picked_wf.get("subfamily") or "",
                                "tags": list(picked_wf.get("tags") or []),
                                "source": picked_wf.get("source") or "civitai",
                                "source_url": picked_wf.get("source_url") or "",
                            }
                            wf_overrides = _wf_mod.config_to_pipeline_overrides(picked_wf.get("config"))
                            civitai_wf_imported = {
                                "id": picked_wf["id"],
                                "name": f"{picked_wf.get('family', '')} / {picked_wf.get('subfamily', '')}",
                                "source_url": picked_wf.get("source_url") or "",
                                "cached": bool(cw_res.get("cached")),
                                "compatibility_pct": (cw_res.get("audit") or {}).get("compatibility_pct"),
                            }
                    except Exception:
                        pass
                if eff_wf_info is None and director_tweaks.get("wiring_family_id"):
                    try:
                        import wiring_families as _wf_mod
                        picked_wf = _wf_mod.get_family(director_tweaks["wiring_family_id"])
                        if picked_wf and picked_wf.get("director_selectable", True):
                            eff_wf_info = {
                                "id": picked_wf["id"],
                                "family": picked_wf.get("family") or "",
                                "subfamily": picked_wf.get("subfamily") or "",
                                "tags": list(picked_wf.get("tags") or []),
                            }
                            wf_overrides = _wf_mod.config_to_pipeline_overrides(picked_wf.get("config"))
                    except Exception:
                        pass
            user_ov = dict(pipeline_overrides) if isinstance(pipeline_overrides, dict) else {}
            merged_ov = dict(wf_overrides)
            for ok_k, ok_v in user_ov.items():
                if ok_v is not None and ok_v != "" and ok_v != "auto":
                    merged_ov[ok_k] = ok_v
            if merged_ov:
                director_tweaks.update(merged_ov)
                if merged_ov.get("cfg") is not None and cfg is None:
                    c = float(merged_ov["cfg"])
                if merged_ov.get("vae") and not locked_vae:
                    locked_vae = str(merged_ov["vae"])
                if merged_ov.get("adetailer") and not user_ad:
                    user_ad = str(merged_ov["adetailer"])

            # Upgrade any preset TI keywords in positive/negative prompts to ComfyUI `embedding:<rel>` tokens
            # and inject Director-/user-selected TIs into their respective polarity fields
            applied_tis = {"positive": [], "negative": []}
            if rem_emb_cat:
                effective_prompt, neg_prompt, applied_tis = _apply_textual_inversions(
                    effective_prompt,
                    neg_prompt,
                    rem_emb_cat,
                    director_pos_tis=(director_tweaks.get("positive_tis") if do_dir else None),
                    director_neg_tis=(director_tweaks.get("negative_tis") if do_dir else None),
                    user_tis=embeddings,
                )
                if upsampled_prompt is not None:
                    upsampled_prompt = effective_prompt

            if not chosen_ckpt:
                chosen_ckpt = next((x for x in ckpts if "hassaku" in x.lower() or "waiillustrious" in x.lower() or "jibmix" in x.lower()), ckpts[0])

            # Resolve user-specified + Director-picked LoRAs (additive when user used ∞ auto mode) & balance weights dynamically
            lora_lookup = {x.replace("/", "\\").lower(): x for x in rem_loras}
            lora_stem_lookup = {Path(x).stem.lower(): x for x in rem_loras}
            dir_weight_map = dict(director_tweaks.get("lora_weights") or {})
            user_lora_specs = [x.strip() for x in str(lora or "").split(",") if x.strip()]
            raw_lora_specs = list(user_lora_specs)
            for dl in dir_loras:
                d_nm, d_val, d_auto = _split_lora_spec_ex(dl, default=0.80, lo=-10.0, hi=10.0)
                d_hit = lora_lookup.get(d_nm.replace("/", "\\").lower()) or lora_stem_lookup.get(Path(d_nm).stem.lower())
                if not d_hit:
                    continue
                if not d_auto and d_val is not None and abs(d_val) >= 0.01:
                    dir_weight_map.setdefault(d_hit.lower(), d_val)
                    dir_weight_map.setdefault(Path(d_hit).stem.lower(), d_val)
                if not any((lora_lookup.get(_split_lora_spec_ex(x)[0].replace("/", "\\").lower()) or _split_lora_spec_ex(x)[0]).lower() == d_hit.lower() for x in raw_lora_specs):
                    raw_lora_specs.append(dl)

            merged_entries = []
            seen_hits = set()
            for raw_l in raw_lora_specs[:5]:
                lname, lstr, is_auto, ltweak = _split_lora_spec_full(raw_l, default=1.0, lo=-10.0, hi=10.0)
                lname = lname.replace("/", "\\")
                hit = lora_lookup.get(lname.lower()) or lora_stem_lookup.get(Path(lname).stem.lower())
                if hit and hit.lower() not in seen_hits:
                    seen_hits.add(hit.lower())
                    is_user_locked = (raw_l in user_lora_specs) and (not is_auto)
                    if not is_user_locked and not is_auto and lstr is not None and abs(lstr) >= 0.01:
                        dir_weight_map.setdefault(hit.lower(), lstr)
                        dir_weight_map.setdefault(Path(hit).stem.lower(), lstr)
                    merged_entries.append((hit, lstr if is_user_locked else None, is_user_locked, ltweak))

            # First-use run-once CivitAI / metadata research for any newly-used checkpoint or LoRA (before dynamic weighting!)
            try:
                import model_guide_tools
                from concurrent.futures import ThreadPoolExecutor
                missing_guides = []
                if chosen_ckpt and not model_guide_tools.has_guide("checkpoints", chosen_ckpt):
                    missing_guides.append(("checkpoints", chosen_ckpt))
                for entry in merged_entries:
                    ln = entry[0]
                    if not model_guide_tools.has_guide("loras", ln):
                        missing_guides.append(("loras", ln))
                if missing_guides:
                    short_names = ", ".join(Path(x[1]).stem[:22] for x in missing_guides[:3])
                    if job_id:
                        flux_job_update(job_id, stage="loading", pct=9, label=f"Researching CivitAI guide for {short_names} (first use)…")
                    with ThreadPoolExecutor(max_workers=3) as ex:
                        list(ex.map(lambda item: model_guide_tools.ensure_model_guide(item[0], item[1]), missing_guides))
            except Exception:
                pass

            lora_plan = compute_dynamic_lora_weights(merged_entries, director_weights=dir_weight_map)
            resolved_loras = [(it["name"], it["strength_model"], it["strength_clip"]) for it in lora_plan]

            try:
                import model_guide_tools
                # Append top 1-2 missing trigger words from verified LoRA guides onto effective_prompt
                low_ep = str(effective_prompt or "").lower()
                added_tw = []
                for ln, lstr, _ in resolved_loras:
                    if abs(lstr) < 0.05:
                        continue
                    lg = model_guide_tools.get_cached_guide("loras", ln)
                    if not lg:
                        continue
                    for tw in (lg.get("trigger_words") or [])[:2]:
                        tws = str(tw or "").strip()
                        if tws and len(tws) >= 2 and tws.lower() not in low_ep and tws.lower() not in [x.lower() for x in added_tw]:
                            added_tw.append(tws)
                if added_tw:
                    effective_prompt = (effective_prompt.rstrip(", ") + ", " + ", ".join(added_tw[:8])).strip(", ")
            except Exception:
                pass

            # Resolve full ComfyUI pipeline controls (honoring locked_layout when re-rolling prompt-only or seed-only)
            sampler_name = (ll.get("sampler") if (ll and ll.get("sampler") in _SDXL_SAMPLERS) else None) or director_tweaks.get("sampler") or "euler_ancestral"
            scheduler_name = (ll.get("scheduler") if (ll and ll.get("scheduler") in _SDXL_SCHEDULERS) else None) or director_tweaks.get("scheduler") or "normal"
            clip_skip = int(ll["clip_skip"]) if (ll and ll.get("clip_skip") is not None) else int(director_tweaks.get("clip_skip") or -2)
            pref_sharp = next((v for v in rem_vaes if "sharpspectrum" in v.lower()), "")
            fp16_fix_vae = next((v for v in rem_vaes if "fixfp16" in v.lower() or "fp16_fix" in v.lower()), "")
            if locked_vae == "baked":
                ext_vae = ""
            elif locked_vae:
                ext_vae = locked_vae
            elif director_tweaks.get("vae") == "baked":
                ext_vae = ""
            elif director_tweaks.get("vae"):
                ext_vae = director_tweaks["vae"]
            else:
                ext_vae = pref_sharp
            pag_scale = float(ll["pag_scale"] or 0.0) if (ll and "pag_scale" in ll) else float(director_tweaks.get("pag_scale") or 0.0)
            rescale_cfg = float(ll["rescale_cfg"] or 0.0) if (ll and "rescale_cfg" in ll) else float(director_tweaks.get("rescale_cfg") or 0.0)
            use_freeu = bool(ll["freeu"]) if (ll and "freeu" in ll) else bool(director_tweaks.get("freeu"))

            # Safety guards:
            # 1) Realism checkpoints (vividlense / cyberrealistic / etc.) produce grey static noise if FreeU_V2 + PAG + RescaleCFG are stacked.
            # 2) Non-Illustrious Realism SDXL checkpoints (like cyberrealistic_v120) produce pure black NaN if passed through ComfyUI's
            #    CLIPSetLastLayer node (even at -1!); wire raw ["1", 1] CLIP directly whenever clip_skip == -1 or on non-Illustrious Realism.
            ckpt_low = chosen_ckpt.replace("/", "\\").lower()
            is_realism_ckpt = ckpt_low.startswith("realism\\")
            is_illustrious_ckpt = ("illustrious" in ckpt_low) or ("noob" in ckpt_low) or ("hassaku" in ckpt_low) or ("wai" in ckpt_low)
            is_cyberrealistic = "cyberrealistic" in ckpt_low
            if is_realism_ckpt:
                use_freeu = False
                rescale_cfg = 0.0
                pag_scale = 0.0
                if not is_illustrious_ckpt:
                    clip_skip = -1
                    if not str(lora or "").strip():
                        # Don't apply Illustrious-only LoRAs onto base SDXL Realism checkpoints like CyberRealistic / VividLense
                        resolved_loras = [(ln, lm, lc) for ln, lm, lc in resolved_loras if "illustrious" not in ln.lower() and "noob" not in ln.lower()]
                        lora_plan = [it for it in lora_plan if "illustrious" not in it["name"].lower() and "noob" not in it["name"].lower()]
            else:
                # Never stack PAG + RescaleCFG + FreeU simultaneously; keep at most PAG or FreeU
                if pag_scale >= 1.0 and use_freeu:
                    use_freeu = False
                if pag_scale >= 1.0 and rescale_cfg > 0 and c < 7.0:
                    rescale_cfg = 0.0

            user_cn_raw = str(controlnet or "").strip()
            canny_cn = ""
            if refs:
                if user_cn_raw and user_cn_raw.lower() not in ("none", "off", "auto"):
                    cn_q = user_cn_raw.replace("/", "\\").lower()
                    canny_cn = next((x for x in rem_cns if x.replace("/", "\\").lower() == cn_q or Path(x).stem.lower() == Path(cn_q).stem.lower()), "")
                elif director_tweaks.get("controlnet") == "canny":
                    canny_cn = next((x for x in rem_cns if "canny" in x.lower() and "sdxl" in x.lower()), "")
            cn_strength = float(director_tweaks.get("cn_strength") or 0.65)
            up_pref = str(upscaler or "").strip()
            up_disabled = up_pref.lower() in ("off", "none")
            do_hires = bool(hires) and (not up_disabled)
            do_upscale_only = (not do_hires) and (not up_disabled) and int(upscale or 0) in (2, 4)
            eff_adetailer = user_ad if user_ad else (director_tweaks.get("adetailer") or "none")
            if not rem_has_ad:
                eff_adetailer = "none"
            chosen_up = ""
            if do_hires or do_upscale_only:
                if up_pref and up_pref.lower() != "auto" and up_pref in rem_upscalers:
                    chosen_up = up_pref
                elif director_tweaks.get("upscaler") and director_tweaks["upscaler"] in rem_upscalers:
                    chosen_up = director_tweaks["upscaler"]
                elif rem_upscalers:
                    chosen_up = next((x for x in rem_upscalers if "ultrasharp" in x.lower() or "faceupsharp" in x.lower() or "realesrgan_x4plus" in x.lower()), rem_upscalers[0])

            ckpt_short = Path(chosen_ckpt).stem
            v_label = f"5070 Ti · {ckpt_short}"
            tools_used = [f"{sampler_name}/{scheduler_name}"]
            if pag_scale >= 1.0:
                tools_used.append(f"PAG={pag_scale:g}")
            if rescale_cfg > 0:
                tools_used.append(f"RescaleCFG={rescale_cfg:g}")
            if use_freeu:
                tools_used.append("FreeU")
            if canny_cn:
                tools_used.append(f"CannyCN={cn_strength:g}")
            if ext_vae:
                tools_used.append(f"VAE={Path(ext_vae).stem[:16]}")
            if do_hires and chosen_up:
                tools_used.append(f"HiresFix({Path(chosen_up).stem[:18]})")
            elif do_upscale_only and chosen_up:
                tools_used.append(f"Upscale {int(upscale)}×")
            use_noise_hook = bool(director_tweaks.get("noise_hook"))
            reg_list = list(director_tweaks.get("regions") or []) if (rem_has_ad and not refs) else []
            if reg_list:
                tools_used.append(f"Regional({len(reg_list)})")
            if eff_adetailer not in ("", "none", "off"):
                tools_used.append(f"ADetailer({eff_adetailer}{'+Noise' if use_noise_hook else ''})")
            if applied_tis.get("positive") or applied_tis.get("negative"):
                ti_tags = [f"+{Path(x).stem.split('_')[0]}" for x in applied_tis.get("positive") or []] + [f"-{Path(x).stem.split('_')[0]}" for x in applied_tis.get("negative") or []]
                tools_used.append(f"TI({','.join(ti_tags)})")

            dn_parts = []
            if route_note:
                dn_parts.append(route_note)
            if eff_wf_info and eff_wf_info.get("family"):
                dn_parts.append(f"🧬 {eff_wf_info['family']}" + (f" / {eff_wf_info['subfamily']}" if eff_wf_info.get("subfamily") else ""))
            dn_parts.extend([gpu_lbl, ckpt_short])
            if lora_plan:
                bal_tag = " · dyn-balanced" if len(lora_plan) >= 2 else ""
                lp_strs = []
                for it in lora_plan:
                    tp = int(it.get("tweak_pct") or 0)
                    tsuf = (f"({tp:+d}%)" if tp else "")
                    lp_strs.append(f"{Path(it['name']).stem[:20]}:{it['strength_model']:g}{tsuf}")
                dn_parts.append(f"+{len(lora_plan)} LoRA" + ("s" if len(lora_plan) > 1 else "") + " (" + ", ".join(lp_strs) + bal_tag + ")")
            if director_tweaks.get("guides_used"):
                dn_parts.append(f"🔁 Looped ({len(director_tweaks['guides_used'])} guide(s))")
            dn_parts.append(" ".join(tools_used))
            if director_tweaks.get("note"):
                dn_parts.append(director_tweaks["note"])
            director_note = " · ".join(dn_parts)

            if job_id:
                flux_job_update(
                    job_id, variant=v_label, width=w, height=h, max_steps=st, stage="loading", pct=10,
                    label=f"Dispatching to {gpu_lbl} ({ckpt_short})…",
                    upsampled_prompt=upsampled_prompt, upsample_model=upsample_model, upsample_secs=upsample_secs,
                    director_note=director_note, lora_plan=lora_plan,
                )

            sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
            stamp = int(time.time() * 1000)
            wf = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": chosen_ckpt}},
            }
            if clip_skip <= -2:
                wf["2"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": clip_skip}}
                clip_ref = ["2", 0]
            else:
                clip_ref = ["1", 1]
            model_ref, vae_ref = ["1", 0], ["1", 2]
            if ext_vae:
                wf["1v"] = {"class_type": "VAELoader", "inputs": {"vae_name": ext_vae}}
                vae_ref = ["1v", 0]
            applied_loras = []
            for lidx, (lname, lstr_m, lstr_c) in enumerate(resolved_loras):
                applied_loras.append(f"{lname}:{lstr_m:.2f}")
                if abs(lstr_m) < 0.005 and abs(lstr_c) < 0.005:
                    continue
                lnode = f"lora_{lidx}"
                wf[lnode] = {"class_type": "LoraLoader", "inputs": {
                    "model": model_ref, "clip": clip_ref, "lora_name": lname,
                    "strength_model": lstr_m, "strength_clip": lstr_c,
                }}
                model_ref, clip_ref = [lnode, 0], [lnode, 1]

            model_base_ref = model_ref
            pipe_plan = dict(director_tweaks or {})
            pipe_plan["freeu"] = use_freeu
            pipe_plan["pag_scale"] = pag_scale
            pipe_plan["rescale_cfg"] = rescale_cfg
            if canny_cn and not pipe_plan.get("controlnet"):
                pipe_plan["controlnet"] = canny_cn
            pipe_plan["cn_strength"] = cn_strength
            patcher_node_ids = []
            pipe_labels = []
            if _cp is not None:
                model_ref, vae_ref, p_lbls, p_nids = _cp.apply_model_patchers(
                    wf, model_ref, vae_ref, clip_ref, pipe_plan, rem_caps,
                    arch="sdxl", is_realism=is_realism_ckpt,
                )
                pipe_labels.extend(p_lbls)
                patcher_node_ids.extend(p_nids)
            else:
                if use_freeu:
                    wf["m_freeu"] = {"class_type": "FreeU_V2", "inputs": {"model": model_ref, "b1": 1.1, "b2": 1.2, "s1": 0.9, "s2": 0.2}}
                    model_ref = ["m_freeu", 0]; patcher_node_ids.append("m_freeu")
                if pag_scale >= 1.0:
                    wf["m_pag"] = {"class_type": "PerturbedAttentionGuidance", "inputs": {"model": model_ref, "scale": min(2.5, pag_scale)}}
                    model_ref = ["m_pag", 0]; patcher_node_ids.append("m_pag")
                if rescale_cfg > 0:
                    wf["m_rcfg"] = {"class_type": "RescaleCFG", "inputs": {"model": model_ref, "multiplier": rescale_cfg}}
                    model_ref = ["m_rcfg", 0]; patcher_node_ids.append("m_rcfg")

            wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": clip_ref}}
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_prompt, "clip": clip_ref}}
            pos_ref, neg_ref = ["4", 0], ["5", 0]
            if _cp is not None:
                pos_ref, neg_ref, c_lbls = _cp.apply_conditioning_ops(wf, clip_ref, pos_ref, neg_ref, pipe_plan, rem_caps)
                pipe_labels.extend(c_lbls)
            denoise_v = 1.0
            out_w, out_h = w, h
            if refs:
                ref_name = _upload(refs[0], f"lmr_rem_ref_{stamp}{Path(refs[0]).suffix or '.png'}", base_url=base_url)
                if _cp is not None:
                    rw = _cp.wire_ref_manipulation(
                        wf, ref_name, model_ref, vae_ref, pos_ref, neg_ref, w, h,
                        pipe_plan, rem_caps, arch="sdxl",
                        detectors=rem_dets, sam_models=rem_sams, controlnets=rem_cns,
                        default_denoise=float(director_tweaks.get("denoise") or 0.65),
                    )
                    model_ref = rw["model_ref"]
                    pos_ref = rw["pos_ref"]
                    neg_ref = rw["neg_ref"]
                    denoise_v = rw["denoise"]
                    out_w, out_h = rw["width"], rw["height"]
                    if rw.get("controlnet"):
                        canny_cn = rw["controlnet"]
                    pipe_labels.extend(rw.get("labels") or [])
                    patcher_node_ids.extend(rw.get("extra_node_ids") or [])
                else:
                    wf["6a"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                    wf["6b"] = {"class_type": "ImageScale", "inputs": {"image": ["6a", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
                    wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["6b", 0], "vae": vae_ref}}
                    denoise_v = float(director_tweaks.get("denoise") or 0.65)
            else:
                wf["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}

            reg_lat = None
            if reg_list and len(reg_list) >= 2:
                reg_lat = _build_impact_regional_sampler(
                    wf, ["6", 0], model_ref, clip_ref, vae_ref, pos_ref, neg_ref,
                    regions=reg_list, w=out_w, h=out_h, seed=sd, steps=st, cfg=c,
                    sampler_name=sampler_name, scheduler_name=scheduler_name, denoise=denoise_v,
                )
            if reg_lat is not None:
                wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": reg_lat, "vae": vae_ref}}
            else:
                wf["11"] = {"class_type": "KSampler", "inputs": {
                    "model": model_ref, "positive": pos_ref, "negative": neg_ref, "latent_image": ["6", 0],
                    "seed": sd, "steps": st, "cfg": c, "sampler_name": sampler_name, "scheduler": scheduler_name, "denoise": denoise_v,
                }}
                wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": vae_ref}}
            final_img_ref = ["12", 0]
            upscaled_meta = None
            ad_applied = []
            if eff_adetailer not in ("", "none", "off"):
                final_img_ref, ad_applied = _attach_facedetailer(
                    wf, final_img_ref, model_base_ref, clip_ref, vae_ref, ["4", 0], ["5", 0],
                    mode=eff_adetailer, detectors=rem_dets, sam_models=rem_sams,
                    seed=sd, cfg=c, sampler_name=sampler_name, scheduler_name=scheduler_name,
                    noise_hook=use_noise_hook,
                )

            if (do_hires or do_upscale_only) and chosen_up:
                sc_fac = 1.5 if do_hires else (4.0 if int(upscale or 2) >= 4 else 2.0)
                tw = int(round((w * sc_fac) / 16) * 16)
                th = int(round((h * sc_fac) / 16) * 16)
                if do_hires and max(tw, th) > 1920:
                    rat = 1920.0 / max(tw, th)
                    tw = int(round((tw * rat) / 16) * 16)
                    th = int(round((th * rat) / 16) * 16)
                wf["20"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": chosen_up}}
                wf["21"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["20", 0], "image": ["12", 0]}}
                wf["22"] = {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "upscale_method": "lanczos", "width": tw, "height": th, "crop": "disabled"}}
                if do_hires:
                    wf["23"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["22", 0], "vae": vae_ref}}
                    wf["24"] = {"class_type": "KSampler", "inputs": {
                        "model": model_base_ref, "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["23", 0],
                        "seed": sd + 1, "steps": 10, "cfg": max(4.5, c - 0.5), "sampler_name": sampler_name, "scheduler": scheduler_name, "denoise": 0.36,
                    }}
                    wf["25"] = {"class_type": "VAEDecode", "inputs": {"samples": ["24", 0], "vae": vae_ref}}
                    final_img_ref = ["25", 0]
                else:
                    final_img_ref = ["22", 0]
                out_w, out_h = tw, th
                upscaled_meta = {"scale": (1.5 if do_hires else int(upscale or 2)), "model": chosen_up, "hires": do_hires, "width": tw, "height": th}

            if _cp is not None:
                final_img_ref, fx_lbls = _cp.apply_post_fx(wf, final_img_ref, pipe_plan, rem_caps)
                pipe_labels.extend(fx_lbls)
            wf["13"] = {"class_type": "SaveImage", "inputs": {"images": final_img_ref, "filename_prefix": f"lmrunner/rem_{stamp}"}}

            if pipe_labels:
                extra_pl = [x for x in pipe_labels if x not in director_note]
                if extra_pl:
                    director_note = director_note + " · " + " ".join(extra_pl)

            imgs, secs = _run(wf, timeout=360, job_id=job_id, stage_prefix="5070 Ti", base_url=base_url)
            if not imgs:
                raise RuntimeError("Remote 5070 Ti workflow completed without producing an image")
            final_img_info = imgs[0]
            _fetch_output_image(final_img_info, out, base_url=base_url)
            # Guard against NaN black frames (CLIPSetLastLayer mismatch, FP16 VAE overflow, or unstable sampler/guidance combos):
            # retry once cleanly without CLIPSetLastLayer/hooks/patchers and with FP16-safe SDXL VAE
            try:
                from PIL import Image, ImageStat
                st_chk = ImageStat.Stat(Image.open(out).convert("RGB"))
                if max(st_chk.mean) < 3.0 and max(st_chk.stddev) < 2.0:
                    if job_id:
                        flux_job_update(job_id, stage="sampling", label="5070 Ti · Detected blank NaN frame, retrying cleanly…", step=0, pct=15)
                    for k_drop in set(["m_freeu", "m_pag", "m_rcfg", "2"] + patcher_node_ids):
                        wf.pop(k_drop, None)
                    for nobj in wf.values():
                        inp = nobj.get("inputs") if isinstance(nobj, dict) else None
                        if isinstance(inp, dict):
                            for ik, iv in list(inp.items()):
                                if iv == ["2", 0]:
                                    inp[ik] = ["1", 1]
                                elif iv == ["v_tile", 0]:
                                    inp[ik] = (["1v", 0] if "1v" in wf else ["1", 2])
                    if fp16_fix_vae and ext_vae != fp16_fix_vae:
                        wf["1v"] = {"class_type": "VAELoader", "inputs": {"vae_name": fp16_fix_vae}}
                        for nobj in wf.values():
                            inp = nobj.get("inputs") if isinstance(nobj, dict) else None
                            if isinstance(inp, dict) and "vae" in inp:
                                inp["vae"] = ["1v", 0]
                        ext_vae = fp16_fix_vae
                    if "11" in wf:
                        wf["11"]["inputs"]["model"] = model_base_ref
                        wf["11"]["inputs"]["sampler_name"] = "euler_ancestral"
                        wf["11"]["inputs"]["scheduler"] = "normal"
                        wf["11"]["inputs"]["seed"] = sd + 777
                    imgs2, secs2 = _run(wf, timeout=240, job_id=job_id, stage_prefix="5070 Ti (clean retry)", base_url=base_url)
                    if imgs2:
                        old_rem_rel = _sm_remote_rel_for_comfy_output(final_img_info)
                        if old_rem_rel:
                            _sm_recycle_remote_path(base_url, old_rem_rel, timeout=10.0)
                        final_img_info = imgs2[0]
                        _fetch_output_image(final_img_info, out, base_url=base_url)
                        secs += secs2
            except Exception:
                pass
            total_secs = upsample_secs + secs
            meta = {
                "variant": v_label, "family": "remote_sdxl", "remote": True, "remote_url": base_url,
                "checkpoint": chosen_ckpt, "unet": chosen_ckpt, "clip": f"CLIP {clip_skip}", "clip_skip": clip_skip, "vae": ext_vae or "baked",
                "width": out_w, "height": out_h, "steps": st, "cfg": c, "alpha": None,
                "sampler": sampler_name, "scheduler": scheduler_name,
                "pag_scale": pag_scale or None, "rescale_cfg": rescale_cfg or None, "freeu": use_freeu,
                "pipeline": pipe_labels,
                "wiring_family": eff_wf_info,
                "civitai_workflow_imported": civitai_wf_imported,
                "controlnet": canny_cn or None, "upscaled": upscaled_meta,
                "adetailer": ("+".join(ad_applied) if ad_applied else None),
                "fast": None, "seed": sd, "refs": len(refs), "best_of": 1, "attempts": 1,
                "loras": applied_loras, "lora_plan": lora_plan, "embeddings": applied_tis, "upsampled_prompt": upsampled_prompt,
                "upsample_model": upsample_model, "upsample_secs": upsample_secs,
                "director_note": director_note, "negative_prompt": neg_prompt,
                "looped_director": {
                    "enabled": bool(looped_director),
                    "guides_used": list(director_tweaks.get("guides_used") or []),
                    "scouted_loras": list(director_tweaks.get("scouted_loras") or []),
                    "scout_intent": str(director_tweaks.get("scout_intent") or ""),
                },
                "secs": round(total_secs, 2), "grid_path": None, "consistency": None,
            }
            _finalize_flux_output(out, meta, prompt, vision_tag=bool(vision_tag), job_id=job_id)
            _register_remote_output_link(out, final_img_info, base_url, push_updated_meta=True)
            return out, total_secs, meta
        else:
            fallback_prefix = "5070 Ti offline → local FLUX 3"
            model_family = "flux3"

    # --- Optional Remote RTX 5070 Ti DiT Architectures (Anima & Krea 2) ---
    if want_remote_dit:
        dit_fam = "remote_anima" if req_fam in ("remote_anima", "anima") else "remote_krea2"
        dit_arch = "anima" if dit_fam == "remote_anima" else "krea2"
        dit_label = "Anima" if dit_arch == "anima" else "Krea 2"
        rem = remote_comfy_status(force=True, timeout=3.0)
        finfo = ((rem.get("families") or {}).get(dit_fam)) or {}
        fmodels = list(finfo.get("models") or [])
        if rem.get("online") and fmodels:
            missing = list(finfo.get("missing") or [])
            if missing:
                msg = (
                    f"5070 Ti {dit_label} needs companion files before running: "
                    + ", ".join(missing)
                    + " (place under Stability Matrix Data\\Models\\, then click ↻ in ComfyUI Studio)."
                )
                if job_id:
                    flux_job_update(job_id, stage="error", done=True, error=msg)
                raise RuntimeError(msg)
            base_url = rem["url"]
            gpu_lbl = rem.get("gpu_name") or rem.get("label") or "Remote GPU"
            w = max(512, min(1536, int(round(int(width) / 16) * 16)))
            h = max(512, min(1536, int(round(int(height) / 16) * 16)))
            refs = []
            if image:
                refs.append(image)
            for im in (images or []):
                if im:
                    refs.append(im)
            refs = refs[:1]
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)

            model_ids = [m["id"] for m in fmodels]
            loader_map = {m["id"]: m["loader"] for m in fmodels}
            compat_loras = list(finfo.get("loras") or [])
            chosen_model = ""
            if str(checkpoint or "").strip():
                cq = str(checkpoint).strip().replace("/", "\\").lower()
                chosen_model = next((x for x in model_ids if x.replace("/", "\\").lower() == cq or Path(x).stem.lower() == Path(cq).stem.lower()), "")
            user_locked_model = bool(chosen_model)
            is_turbo_default = any("turbo" in (chosen_model or x).lower() for x in ([chosen_model] if chosen_model else model_ids))
            st = max(4, min(50, int(steps))) if steps is not None else (8 if is_turbo_default else (28 if dit_arch == "anima" else 36))
            c = float(cfg) if cfg is not None else (1.0 if is_turbo_default else (4.0 if dit_arch == "anima" else 3.5))
            sampler_name = "euler" if is_turbo_default else ("er_sde" if dit_arch == "anima" else "euler")
            scheduler_name = "simple"

            try:
                import comfy_pipelines as _cp_d
                dit_caps = _cp_d.get_capabilities(base_url)
            except Exception:
                _cp_d = None
                dit_caps = None
            do_dir = (True if upsample is None else bool(upsample))
            effective_prompt = str(prompt)
            neg_prompt = str(negative_prompt or "").strip() or (SDXL_DEFAULT_NEGATIVE if (dit_arch == "anima" and c > 1.05) else "")
            upsampled_prompt = None
            upsample_secs = 0.0
            upsample_model = None
            director_tweaks = {}
            dir_loras = []
            if do_dir:
                if job_id:
                    flux_job_update(job_id, variant=f"{gpu_lbl} · {dit_label}", width=w, height=h, max_steps=st,
                                    stage="upsampling", label=f"LLM Director planning 5070 Ti {dit_label} ({len(compat_loras)} compatible LoRAs)…", pct=4)
                cap, neg, up_s, up_mid, tw = direct_remote_dit_prompt(
                    prompt, dit_arch, model_ids, compat_loras,
                    has_ref=bool(refs), width=w, height=h,
                    user_set_size=bool(user_set_size), user_set_steps=bool(user_set_steps or steps is not None),
                    user_model=chosen_model, user_lora=str(lora or "").strip(),
                    chat_context=chat_context, ref_rels=ref_rels, use_cross_chat=bool(use_cross_chat),
                    research_brief=research_brief, looped_director=bool(looped_director), caps=dit_caps, job_id=job_id,
                )
                director_tweaks = tw or {}
                if (not user_locked_model) and director_tweaks.get("model"):
                    chosen_model = director_tweaks["model"]
                if (not user_set_size) and director_tweaks.get("width") and director_tweaks.get("height"):
                    w, h = int(director_tweaks["width"]), int(director_tweaks["height"])
                if (not user_set_steps) and (steps is None) and director_tweaks.get("steps"):
                    st = int(director_tweaks["steps"])
                if cfg is None and director_tweaks.get("cfg") is not None:
                    c = float(director_tweaks["cfg"])
                if director_tweaks.get("sampler"):
                    sampler_name = director_tweaks["sampler"]
                if director_tweaks.get("scheduler"):
                    scheduler_name = director_tweaks["scheduler"]
                if director_tweaks.get("loras"):
                    user_has_auto = any(_split_lora_spec_ex(x, default=1.0)[2] for x in str(lora or "").split(",") if x.strip())
                    if (not str(lora or "").strip()) or user_has_auto:
                        dir_loras = list(director_tweaks["loras"])
                if up_mid and cap:
                    effective_prompt = cap
                    neg_prompt = neg if dit_arch == "anima" else str(neg or "")
                    upsampled_prompt = cap
                    upsample_secs = up_s
                    upsample_model = up_mid

            if not chosen_model:
                chosen_model = model_ids[0]
            if "turbo" in chosen_model.lower() and steps is None and not director_tweaks.get("steps"):
                st = 8
            if "turbo" in chosen_model.lower() and cfg is None:
                c = min(c, 1.0)
            loader_kind = loader_map.get(chosen_model, "ckpt")

            # Resolve ONLY compatible LoRAs for this DiT architecture (additive when user used ∞ auto mode) & balance weights dynamically
            lora_lookup = {x.replace("/", "\\").lower(): x for x in compat_loras}
            lora_stem_lookup = {Path(x).stem.lower(): x for x in compat_loras}
            dir_weight_map = dict(director_tweaks.get("lora_weights") or {})
            user_lora_specs = [x.strip() for x in str(lora or "").split(",") if x.strip()]
            raw_lora_specs = list(user_lora_specs)
            for dl in dir_loras:
                d_nm, d_val, d_auto = _split_lora_spec_ex(dl, default=0.80, lo=-10.0, hi=10.0)
                d_hit = lora_lookup.get(d_nm.replace("/", "\\").lower()) or lora_stem_lookup.get(Path(d_nm).stem.lower())
                if not d_hit:
                    continue
                if not d_auto and d_val is not None and abs(d_val) >= 0.01:
                    dir_weight_map.setdefault(d_hit.lower(), d_val)
                    dir_weight_map.setdefault(Path(d_hit).stem.lower(), d_val)
                if not any((lora_lookup.get(_split_lora_spec_ex(x)[0].replace("/", "\\").lower()) or _split_lora_spec_ex(x)[0]).lower() == d_hit.lower() for x in raw_lora_specs):
                    raw_lora_specs.append(dl)

            merged_entries = []
            seen_hits = set()
            for raw_l in raw_lora_specs[:5]:
                lname, lstr, is_auto, ltweak = _split_lora_spec_full(raw_l, default=1.0, lo=-10.0, hi=10.0)
                lname = lname.replace("/", "\\")
                hit = lora_lookup.get(lname.lower()) or lora_stem_lookup.get(Path(lname).stem.lower())
                if hit and hit.lower() not in seen_hits:
                    seen_hits.add(hit.lower())
                    is_user_locked = (raw_l in user_lora_specs) and (not is_auto)
                    if not is_user_locked and not is_auto and lstr is not None and abs(lstr) >= 0.01:
                        dir_weight_map.setdefault(hit.lower(), lstr)
                        dir_weight_map.setdefault(Path(hit).stem.lower(), lstr)
                    merged_entries.append((hit, lstr if is_user_locked else None, is_user_locked, ltweak))

            try:
                import model_guide_tools
                from concurrent.futures import ThreadPoolExecutor
                missing_guides = []
                if chosen_model and not model_guide_tools.has_guide("checkpoints", chosen_model):
                    missing_guides.append(("checkpoints", chosen_model))
                for entry in merged_entries:
                    ln = entry[0]
                    if not model_guide_tools.has_guide("loras", ln):
                        missing_guides.append(("loras", ln))
                if missing_guides:
                    short_names = ", ".join(Path(x[1]).stem[:22] for x in missing_guides[:3])
                    if job_id:
                        flux_job_update(job_id, stage="loading", pct=9, label=f"Researching CivitAI guide for {short_names} (first use)…")
                    with ThreadPoolExecutor(max_workers=3) as ex:
                        list(ex.map(lambda item: model_guide_tools.ensure_model_guide(item[0], item[1]), missing_guides))
            except Exception:
                pass

            lora_plan = compute_dynamic_lora_weights(merged_entries, director_weights=dir_weight_map)
            resolved_loras = [(it["name"], it["strength_model"]) for it in lora_plan]

            eff_wf_dit = (
                {
                    "id": str(wiring_family["id"]),
                    "family": str(wiring_family.get("family") or ""),
                    "subfamily": str(wiring_family.get("subfamily") or ""),
                    "tags": list(wiring_family.get("tags") or []),
                }
                if (isinstance(wiring_family, dict) and wiring_family.get("id"))
                else None
            )
            if isinstance(pipeline_overrides, dict):
                for ok_k, ok_v in pipeline_overrides.items():
                    if ok_v is not None and ok_v != "" and ok_v != "auto":
                        director_tweaks[ok_k] = ok_v
                        if ok_k == "cfg" and cfg is None:
                            c = float(ok_v)
                        elif ok_k == "sampler":
                            sampler_name = str(ok_v)
                        elif ok_k == "scheduler":
                            scheduler_name = str(ok_v)
            model_short = Path(chosen_model).stem
            v_label = f"5070 Ti · {dit_label} · {model_short}"
            dn_parts = ([route_note] if route_note else []) + ([f"🧬 {eff_wf_dit['family']} / {eff_wf_dit['subfamily']}"] if eff_wf_dit else []) + [gpu_lbl, f"{dit_label} ({model_short})"]
            if lora_plan:
                lp_strs = [f"{Path(it['name']).stem[:20]}:{it['strength_model']:g}" + (f"({int(it['tweak_pct']):+d}%)" if it.get("tweak_pct") else "") for it in lora_plan]
                dn_parts.append(f"+{len(lora_plan)} LoRA" + ("s" if len(lora_plan) > 1 else "") + " (" + ", ".join(lp_strs) + ")")
            if director_tweaks.get("guides_used"):
                dn_parts.append(f"🔁 Looped ({len(director_tweaks['guides_used'])} guide(s))")
            dn_parts.append(f"{sampler_name}/{scheduler_name} {st}st CFG={c:g}")
            if director_tweaks.get("note"):
                dn_parts.append(director_tweaks["note"])
            director_note = " · ".join(dn_parts)

            if job_id:
                flux_job_update(
                    job_id, variant=v_label, width=w, height=h, max_steps=st, stage="loading", pct=10,
                    label=f"Dispatching {dit_label} to {gpu_lbl} ({model_short})…",
                    upsampled_prompt=upsampled_prompt, upsample_model=upsample_model, upsample_secs=upsample_secs,
                    director_note=director_note, lora_plan=lora_plan,
                )

            sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
            stamp = int(time.time() * 1000)
            clip_type = "krea2" if dit_arch == "krea2" else "stable_diffusion"
            wf = {
                "1": (
                    {"class_type": "UNETLoader", "inputs": {"unet_name": chosen_model, "weight_dtype": "default"}}
                    if loader_kind == "unet"
                    else {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": chosen_model}}
                ),
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": finfo["clip"], "type": clip_type, "device": "default"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": finfo["vae"]}},
            }
            model_ref = ["1", 0]
            vae_ref = ["3", 0]
            applied_loras = []
            for lidx, (lname, lstr) in enumerate(resolved_loras):
                applied_loras.append(f"{lname}:{lstr:.2f}")
                if abs(lstr) < 0.005:
                    continue
                lnode = f"lora_{lidx}"
                wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstr}}
                model_ref = [lnode, 0]
            dit_pipe_labels = []
            if _cp_d is not None:
                model_ref, vae_ref, dp_l, _ = _cp_d.apply_model_patchers(
                    wf, model_ref, vae_ref, ["2", 0], director_tweaks, dit_caps, arch=dit_arch, is_realism=False,
                )
                dit_pipe_labels.extend(dp_l)
            wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": ["2", 0]}}
            if c <= 1.05:
                wf["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
            else:
                wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_prompt, "clip": ["2", 0]}}
            pos_ref, neg_ref = ["4", 0], ["5", 0]
            if _cp_d is not None:
                pos_ref, neg_ref, dc_l = _cp_d.apply_conditioning_ops(wf, ["2", 0], pos_ref, neg_ref, director_tweaks, dit_caps)
                dit_pipe_labels.extend(dc_l)
            denoise_v = 1.0
            if refs:
                ref_name = _upload(refs[0], f"lmr_{dit_arch}_ref_{stamp}{Path(refs[0]).suffix or '.png'}", base_url=base_url)
                wf["6a"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                wf["6b"] = {"class_type": "ImageScale", "inputs": {"image": ["6a", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
                wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["6b", 0], "vae": vae_ref}}
                denoise_v = float(director_tweaks.get("denoise") or 0.65)
            else:
                lat_cls = "EmptySD3LatentImage" if dit_arch == "anima" else "EmptyLatentImage"
                wf["6"] = {"class_type": lat_cls, "inputs": {"width": w, "height": h, "batch_size": 1}}
            wf["11"] = {"class_type": "KSampler", "inputs": {
                "model": model_ref, "positive": pos_ref, "negative": neg_ref, "latent_image": ["6", 0],
                "seed": sd, "steps": st, "cfg": c, "sampler_name": sampler_name, "scheduler": scheduler_name, "denoise": denoise_v,
            }}
            wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": vae_ref}}
            final_img_ref = ["12", 0]
            out_w, out_h = w, h
            upscaled_meta = None
            rem_upscalers = rem.get("upscalers") or []
            dit_up_pref = str(upscaler or "").strip()
            if dit_up_pref.lower() not in ("off", "none") and int(upscale or 0) in (2, 4) and rem_upscalers:
                chosen_up = dit_up_pref if (dit_up_pref and dit_up_pref.lower() != "auto" and dit_up_pref in rem_upscalers) else next((x for x in rem_upscalers if "ultrasharp" in x.lower() or "realesrgan_x4plus" in x.lower()), rem_upscalers[0])
                sc_fac = 4.0 if int(upscale or 2) >= 4 else 2.0
                tw = int(round((w * sc_fac) / 16) * 16)
                th = int(round((h * sc_fac) / 16) * 16)
                wf["20"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": chosen_up}}
                wf["21"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["20", 0], "image": ["12", 0]}}
                wf["22"] = {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "upscale_method": "lanczos", "width": tw, "height": th, "crop": "disabled"}}
                final_img_ref = ["22", 0]
                out_w, out_h = tw, th
                upscaled_meta = {"scale": int(upscale or 2), "model": chosen_up, "hires": False, "width": tw, "height": th}
            if _cp_d is not None:
                final_img_ref, dfx_l = _cp_d.apply_post_fx(wf, final_img_ref, director_tweaks, dit_caps)
                dit_pipe_labels.extend(dfx_l)
            if dit_pipe_labels:
                director_note = director_note + " · " + " ".join(dit_pipe_labels)
            wf["13"] = {"class_type": "SaveImage", "inputs": {"images": final_img_ref, "filename_prefix": f"lmrunner/{dit_arch}_{stamp}"}}

            imgs, secs = _run(wf, timeout=360, job_id=job_id, stage_prefix=f"5070 Ti {dit_label}", base_url=base_url)
            if not imgs:
                raise RuntimeError(f"Remote 5070 Ti {dit_label} workflow completed without producing an image")
            _fetch_output_image(imgs[0], out, base_url=base_url)
            total_secs = upsample_secs + secs
            meta = {
                "variant": v_label, "family": dit_fam, "remote": True, "remote_url": base_url,
                "checkpoint": chosen_model, "unet": chosen_model, "clip": finfo["clip"], "clip_skip": None, "vae": finfo["vae"],
                "width": out_w, "height": out_h, "steps": st, "cfg": c, "alpha": None,
                "sampler": sampler_name, "scheduler": scheduler_name,
                "pag_scale": None, "rescale_cfg": None, "freeu": False,
                "pipeline": dit_pipe_labels,
                "wiring_family": eff_wf_dit,
                "controlnet": None, "upscaled": upscaled_meta, "adetailer": None,
                "fast": None, "seed": sd, "refs": len(refs), "best_of": 1, "attempts": 1,
                "loras": applied_loras, "lora_plan": lora_plan, "embeddings": applied_tis, "upsampled_prompt": upsampled_prompt,
                "upsample_model": upsample_model, "upsample_secs": upsample_secs,
                "director_note": director_note, "negative_prompt": neg_prompt,
                "looped_director": {
                    "enabled": bool(looped_director),
                    "guides_used": list(director_tweaks.get("guides_used") or []),
                    "scouted_loras": list(director_tweaks.get("scouted_loras") or []),
                    "scout_intent": str(director_tweaks.get("scout_intent") or ""),
                },
                "secs": round(total_secs, 2), "grid_path": None, "consistency": None,
            }
            _finalize_flux_output(out, meta, prompt, vision_tag=bool(vision_tag), job_id=job_id)
            _register_remote_output_link(out, imgs[0], base_url, push_updated_meta=True)
            return out, total_secs, meta
        else:
            fallback_prefix = f"5070 Ti {dit_label} unavailable → local FLUX 3"
            model_family = "flux3"

    # Pre-flight dedicated-VRAM guard on local Z13 (Radeon 8060S / Strix Halo unified memory):
    # Under tight dedicated GPU memory (e.g. flash-next occupying ~86.6 GB of 96 GB), comfy-aimdo
    # DynamicVRAM aliases WDDM GPU pages inside KSampler (producing NaNs / 3.6e37 / 4-band static
    # PNGs even though the live latent-RGB preview looks normal). Fail fast with an actionable error.
    try:
        import creative_tools
        ded_free_gb, ded_pool_gb, ded_used_gb, _, _ = creative_tools._ded_free_vram_gb()
        if ded_used_gb >= 8.0 and ded_free_gb < 12.0:
            msg = (
                f"Insufficient free dedicated GPU VRAM for local Z13 image generation: "
                f"only {ded_free_gb:.1f} GB free ({ded_used_gb:.1f} / {ded_pool_gb:.0f} GB used by the active LLM). "
                f"Running local ComfyUI under this tight headroom causes WDDM page aliasing and corrupted/static PNGs. "
                f"Switch to the RTX 5070 Ti or load a smaller LLM (e.g. qwen4-35b-q6) before generating locally."
            )
            if job_id:
                flux_job_update(job_id, stage="error", done=True, error=msg)
            raise RuntimeError(msg)
    except RuntimeError:
        raise
    except Exception:
        pass

    if not up():
        try:
            import creative_tools
            if job_id:
                flux_job_update(job_id, stage="starting", label="Starting local ComfyUI backend…", pct=2)
            creative_tools._ensure_comfy()
        except Exception:
            pass

    info = flux_models(family=model_family)
    if not info["ready"]:
        if job_id:
            flux_job_update(job_id, stage="error", done=True, error="Image models not ready.")
        raise RuntimeError("Image models not ready. Missing: " + ", ".join(info["missing"]))
    is_flux3 = (info.get("family") == "flux3")
    is_krea2 = (info.get("family") == "krea2")
    is_zimage = (info.get("family") == "zimage")
    cur_fam = info.get("family") or ("flux3" if is_flux3 else "flux2")
    fast_mode = ("turbo" if str(fast or "").lower() == "turbo" else ("fast" if fast else None))
    w = max(512, min(1536, int(round(int(width) / 16) * 16)))
    h = max(512, min(1536, int(round(int(height) / 16) * 16)))
    if steps is not None:
        st = max(1, min(60, int(steps)))
    elif is_krea2 or is_zimage:
        st = max(4, min(60, int(info["default_steps"])))
    elif is_flux3 and fast_mode == "turbo":
        st = 4
    elif is_flux3 and fast_mode == "fast":
        st = 6
    else:
        st = max(1, min(60, int(info["default_steps"])))
    if job_id:
        if job_id not in _FLUX_JOBS:
            flux_job_init(job_id, variant=info["variant"], width=w, height=h, prompt=prompt)
        v_tag = info["variant"] + ((" · Turbo" if fast_mode == "turbo" else (" · Fast Draft" if fast_mode == "fast" else "")) if is_flux3 else "")
        flux_job_update(job_id, variant=v_tag, width=w, height=h, max_steps=st, stage="loading", label=f"Preparing {v_tag}…")
    # Always recycle local ComfyUI cleanly when switching between FLUX 3 / Krea 2 / Z-Image / FLUX 2.
    # On Windows ROCm, POST /free inside comfy-aimdo DynamicVRAM under tight VRAM can leave stale
    # framebuffer mappings causing every subsequent model to emit identical rainbow noise.
    if _LAST_FLUX_FAMILY and _LAST_FLUX_FAMILY != cur_fam:
        try:
            import creative_tools
            if job_id:
                flux_job_update(job_id, stage="loading", label=f"Recycling local ComfyUI for {info['variant']}…", pct=3)
            creative_tools._restart_comfy()
        except Exception:
            _comfy_free()
    _LAST_FLUX_FAMILY = cur_fam
    c = float(cfg if cfg is not None else info["default_cfg"])
    has_quoted_text = bool((expected_text or "").strip()) or ('"' in str(prompt)) or ('\u201c' in str(prompt))
    # Auto-enable Best-of-4 + strict OCR only on FLUX.2; FLUX 3, Krea 2, and Z-Image run single-pass unless user opts in
    if (not is_flux3) and (not is_krea2) and (not is_zimage) and has_quoted_text and int(best_of or 1) <= 1:
        batch = 4
    else:
        batch = max(1, min(4, int(best_of or 1)))
    effective_strict = bool(strict) or ((not is_flux3) and (not is_krea2) and (not is_zimage) and has_quoted_text)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    refs = []
    if image:
        refs.append(image)
    for im in (images or []):
        if im:
            refs.append(im)
    refs = refs[:10 if is_flux3 else (1 if (is_krea2 or is_zimage) else 4)]
    use_filter = (batch > 1) or bool(strict) or bool((expected_text or "").strip()) or ((not is_flux3) and (not is_krea2) and (not is_zimage) and has_quoted_text)

    # FLUX 3 Image Klein, Krea 2 Turbo & Z-Image Turbo: single-pass LLM Director + prompt upsampler unless --raw
    do_upsample = ((is_flux3 or is_krea2 or is_zimage) if upsample is None else bool(upsample))
    effective_prompt = str(prompt)
    upsampled_prompt = None
    upsample_secs = 0.0
    upsample_model = None
    director_tweaks = {}
    director_note = None
    eff_alpha = float(alpha) if (alpha is not None and float(alpha) > 1.0) else 16.0
    if do_upsample:
        if job_id:
            flux_job_update(job_id, stage="upsampling", label="LLM Director optimizing prompt & settings…", pct=4)
        up_txt, up_s, up_mid, tw = upsample_flux3_prompt(
            prompt, width=w, height=h, refs=refs or None,
            user_set_size=bool(user_set_size), user_set_steps=bool(user_set_steps or steps is not None or is_krea2 or is_zimage),
            fast=(fast_mode if is_flux3 else None), chat_context=chat_context, ref_rels=ref_rels, use_cross_chat=bool(use_cross_chat),
            research_brief=research_brief,
            avail_loras=list(info.get("loras") or []),
            user_lora=str(lora or "").strip(),
            looped_director=bool(looped_director),
            job_id=job_id,
        )
        director_tweaks = tw or {}
        if (not str(lora or "").strip()) and director_tweaks.get("loras"):
            lora = ",".join(director_tweaks["loras"])
        if (not user_set_size) and director_tweaks.get("width") and director_tweaks.get("height"):
            w, h = int(director_tweaks["width"]), int(director_tweaks["height"])
        if is_flux3 and (not user_set_steps) and (steps is None) and (not fast_mode) and director_tweaks.get("steps"):
            st = int(director_tweaks["steps"])
        if is_flux3 and alpha is None and director_tweaks.get("alpha"):
            eff_alpha = float(director_tweaks["alpha"])
        if up_mid and up_txt and up_txt != effective_prompt:
            effective_prompt = up_txt
            upsampled_prompt = up_txt
            upsample_secs = up_s
            upsample_model = up_mid

    # Apply Lightning Fast-Draft / Turbo resolution scaling AFTER any Director aspect pick (preserving aspect ratio!)
    if is_flux3 and fast_mode:
        max_draft = 640 if fast_mode == "turbo" else 768
        if max(w, h) > max_draft:
            sc_f = float(max_draft) / float(max(w, h))
            w = max(512, int(round((w * sc_f) / 16) * 16))
            h = max(512, int(round((h * sc_f) / 16) * 16))

    # Build concise Director summary string for UI transparency
    dn_parts = []
    if fallback_prefix:
        dn_parts.append(fallback_prefix)
    if director_tweaks.get("aspect"):
        dn_parts.append(director_tweaks["aspect"])
    if is_flux3 and fast_mode == "turbo":
        dn_parts.append(f"Turbo {st}st")
    elif is_flux3 and fast_mode == "fast":
        dn_parts.append(f"Fast Draft {st}st")
    elif is_krea2:
        dn_parts.append(f"Krea 2 · {st} steps")
    elif is_zimage:
        dn_parts.append(f"Z-Image Turbo · {st} steps")
    elif director_tweaks.get("steps"):
        dn_parts.append(f"{st} steps")
    if is_flux3 and abs(eff_alpha - 16.0) >= 0.25:
        dn_parts.append(f"α={eff_alpha:g}")
    if director_tweaks.get("guides_used"):
        dn_parts.append(f"🔁 Looped ({len(director_tweaks['guides_used'])} guide(s))")
    if director_tweaks.get("note"):
        dn_parts.append(director_tweaks["note"])
    if dn_parts:
        director_note = " · ".join(dn_parts)

    if job_id and (upsampled_prompt or director_note):
        v_tag = info["variant"] + ((" · Turbo" if fast_mode == "turbo" else (" · Fast Draft" if fast_mode == "fast" else "")) if is_flux3 else "")
        flux_job_update(
            job_id, stage="loading", pct=8, width=w, height=h, max_steps=st, variant=v_tag,
            label=f"Director ready ({upsample_secs}s) · Queuing {v_tag}…",
            upsampled_prompt=upsampled_prompt, upsample_model=upsample_model, upsample_secs=upsample_secs,
            director_note=director_note,
        )

    attempts = (1 + max(0, int(max_retries if strict else 1))) if effective_strict else 1
    base_seed = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    best_overall = None
    total_secs = upsample_secs

    for attempt in range(attempts):
        sd = base_seed if attempt == 0 else random.randint(1, 2**48 - 1)
        stamp = int(time.time() * 1000)

        if is_krea2:
            # Official Comfy-Org Krea 2 Turbo / RAW graph (Qwen3-VL-4B type="krea2" + qwen_image_vae)
            lora_dir = COMFY_DIR / "models" / "loras"
            applied_loras = []
            first_ref_load = None
            wf = {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "krea2", "device": "default"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
                "6": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": batch}},
            }
            model_ref = ["1", 0]
            use_style_ref = bool(refs) and (lora_dir / "krea2_style_reference.safetensors").is_file()
            if use_style_ref:
                wf["lora_sref"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": "krea2_style_reference.safetensors", "strength_model": 1.0}}
                model_ref = ["lora_sref", 0]
                applied_loras.append("krea2_style_reference.safetensors:1.0")
            if (lora or "").strip():
                for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
                    lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
                    if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                        lname += ".safetensors"
                    if (lora_dir / lname).is_file():
                        lnode = f"lora_{lidx}"
                        wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                        model_ref = [lnode, 0]
                        applied_loras.append(f"{lname}:{lstrength}")
            if use_style_ref:
                ref_name = _upload(refs[0], f"lmr_krea2_ref_{stamp}{Path(refs[0]).suffix or '.png'}")
                first_ref_load = "ref_load_0"
                wf["ref_load_0"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                wf["4a"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {
                    "clip": ["2", 0], "vae": ["3", 0], "image1": ["ref_load_0", 0], "prompt": effective_prompt,
                }}
                wf["4"] = {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {
                    "conditioning": ["4a", 0], "reference_latents_method": "index_timestep_zero",
                }}
                wf["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
                wf["10"] = {"class_type": "ModelSamplingFlux", "inputs": {"model": model_ref, "max_shift": 1.15, "base_shift": 0.5, "width": w, "height": h}}
                wf["7"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": sd}}
                wf["8"] = {"class_type": "CFGGuider", "inputs": {"model": ["10", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": c}}
                wf["9"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
                wf["10b"] = {"class_type": "BasicScheduler", "inputs": {"model": ["10", 0], "scheduler": "simple", "steps": st, "denoise": 1.0}}
                wf["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
                    "noise": ["7", 0], "guider": ["8", 0], "sampler": ["9", 0], "sigmas": ["10b", 0], "latent_image": ["6", 0],
                }}
                wf["12"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
            else:
                wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": ["2", 0]}}
                wf["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
                wf["11"] = {"class_type": "KSampler", "inputs": {
                    "model": model_ref, "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                    "seed": sd, "steps": st, "cfg": c, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                }}
                wf["12"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
        elif is_zimage:
            # Official Comfy-Org Z-Image Turbo graph (6B S3-DiT BF16, Qwen3-4B lumina2, ae.safetensors, AuraFlow shift=3.0, res_multistep/simple)
            lora_dir = COMFY_DIR / "models" / "loras"
            applied_loras = []
            first_ref_load = None
            wf = {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
                "1s": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "lumina2", "device": "default"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": ["2", 0]}},
                "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            }
            model_ref = ["1s", 0]
            if (lora or "").strip():
                for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
                    lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
                    if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                        lname += ".safetensors"
                    if (lora_dir / lname).is_file():
                        lnode = f"lora_{lidx}"
                        wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                        model_ref = [lnode, 0]
                        applied_loras.append(f"{lname}:{lstrength}")
            if refs:
                ref_name = _upload(refs[0], f"lmr_zimg_ref_{stamp}{Path(refs[0]).suffix or '.png'}")
                first_ref_load = "ref_load_0"
                wf["ref_load_0"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                wf["ref_scale"] = {"class_type": "ImageScale", "inputs": {"image": ["ref_load_0", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
                wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["ref_scale", 0], "vae": ["3", 0]}}
                z_denoise = 0.72
            else:
                wf["6"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": batch}}
                z_denoise = 1.0
            wf["11"] = {"class_type": "KSampler", "inputs": {
                "model": model_ref, "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                "seed": sd, "steps": st, "cfg": c, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": z_denoise,
            }}
            wf["12"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
        elif is_flux3:
            # Official BFL FLUX 3 Image Klein ComfyUI graph (shift=log(alpha), euler/simple)
            flux3_shift = round(math.log(max(2.0, eff_alpha)), 5)
            wf = {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "flux3", "device": "default"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": ["2", 0]}},
                "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
                "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": batch}},
            }
            pos_ref, neg_ref = ["4", 0], ["5", 0]
            first_ref_load = None
            for idx, ref_path in enumerate(refs):
                ref_name = _upload(ref_path, f"lmr_flux3_ref_{stamp}_{idx}{Path(ref_path).suffix or '.png'}")
                lid, sid, eid, pid_n, nid_n = f"ref_load_{idx}", f"ref_scale_{idx}", f"ref_enc_{idx}", f"ref_pos_{idx}", f"ref_neg_{idx}"
                if first_ref_load is None:
                    first_ref_load = lid
                ref_mp = 1.0 if len(refs) <= 1 else 0.65
                wf[lid] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                wf[sid] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [lid, 0], "upscale_method": "lanczos", "megapixels": ref_mp, "resolution_steps": 16}}
                wf[eid] = {"class_type": "VAEEncode", "inputs": {"pixels": [sid, 0], "vae": ["3", 0]}}
                wf[pid_n] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_ref, "latent": [eid, 0]}}
                wf[nid_n] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_ref, "latent": [eid, 0]}}
                pos_ref, neg_ref = [pid_n, 0], [nid_n, 0]

            model_ref = ["1", 0]
            lora_dir = COMFY_DIR / "models" / "loras"
            applied_loras = []
            if (lora or "").strip():
                for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
                    lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
                    if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                        lname += ".safetensors"
                    if (lora_dir / lname).is_file():
                        lnode = f"lora_{lidx}"
                        wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                        model_ref = [lnode, 0]
                        applied_loras.append(f"{lname}:{lstrength}")

            wf["10"] = {"class_type": "ModelSamplingFlux", "inputs": {"model": model_ref, "max_shift": flux3_shift, "base_shift": flux3_shift, "width": w, "height": h}}
            wf["11"] = {"class_type": "KSampler", "inputs": {
                "model": ["10", 0], "positive": pos_ref, "negative": neg_ref, "latent_image": ["6", 0],
                "seed": sd, "steps": st, "cfg": c, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
            }}
            wf["12"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
        else:
            wf = {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "flux2", "device": "default"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"text": effective_prompt, "clip": ["2", 0]}},
                "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
                "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": batch}},
                "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": sd}},
                "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
                "10": {"class_type": "Flux2Scheduler", "inputs": {"steps": st, "width": w, "height": h}},
            }

            pos_ref, neg_ref = ["4", 0], ["5", 0]
            first_ref_load = None
            for idx, ref_path in enumerate(refs):
                ref_name = _upload(ref_path, f"lmr_flux_ref_{stamp}_{idx}{Path(ref_path).suffix or '.png'}")
                lid, sid, eid, pid_n, nid_n = f"ref_load_{idx}", f"ref_scale_{idx}", f"ref_enc_{idx}", f"ref_pos_{idx}", f"ref_neg_{idx}"
                if first_ref_load is None:
                    first_ref_load = lid
                wf[lid] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
                wf[sid] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [lid, 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1}}
                wf[eid] = {"class_type": "VAEEncode", "inputs": {"pixels": [sid, 0], "vae": ["3", 0]}}
                wf[pid_n] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_ref, "latent": [eid, 0]}}
                wf[nid_n] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_ref, "latent": [eid, 0]}}
                pos_ref, neg_ref = [pid_n, 0], [nid_n, 0]

            if refs and ref_method:
                wf["ref_m_pos"] = {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": pos_ref, "reference_latents_method": ref_method}}
                wf["ref_m_neg"] = {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": neg_ref, "reference_latents_method": ref_method}}
                pos_ref, neg_ref = ["ref_m_pos", 0], ["ref_m_neg", 0]

            model_ref = ["1", 0]
            lora_dir = COMFY_DIR / "models" / "loras"
            applied_loras = []
            if (lora or "").strip():
                for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
                    lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
                    if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                        lname += ".safetensors"
                    if (lora_dir / lname).is_file():
                        lnode = f"lora_{lidx}"
                        wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                        model_ref = [lnode, 0]
                        applied_loras.append(f"{lname}:{lstrength}")

            wf["8"] = {"class_type": "CFGGuider", "inputs": {"model": model_ref, "positive": pos_ref, "negative": neg_ref, "cfg": c}}
            wf["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["8", 0], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["6", 0]}}
            wf["12"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}

        rep_prefix = f"lmrunner/flux_{stamp}"
        if use_filter:
            f_inputs = {
                "images": ["12", 0],
                "prompt": str(prompt),
                "expected_text": str(expected_text or ""),
                "min_image_score": 0.55,
                "min_text_score": 0.45,
                "min_ocr_score": 0.88 if has_quoted_text else 0.60,
                "image_weight": 0.35,
                "text_weight": 0.25,
                "ocr_weight": 0.55 if has_quoted_text else 0.25,
                "geometry_weight": 0.15,
                "save_report_prefix": rep_prefix,
            }
            if first_ref_load is not None:
                f_inputs["reference_image"] = [first_ref_load, 0]
            wf["21"] = {"class_type": "LocalAIConsistencyFilter", "inputs": f_inputs}
            wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["21", 0], "filename_prefix": f"{rep_prefix}_best"}}
            wf["22"] = {"class_type": "SaveImage", "inputs": {"images": ["21", 1], "filename_prefix": f"{rep_prefix}_grid"}}
        else:
            wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": rep_prefix}}

        try:
            imgs, secs = _run(wf, timeout=600, job_id=job_id)
        except RuntimeError as e:
            el = str(e).lower()
            is_mem_err = any(k in el for k in ("out of memory", "oom", "hostbuf_file_reader", "alloc_cpu", "memoryerror", "paging file"))
            if is_mem_err:
                if job_id:
                    flux_job_update(job_id, stage="loading", label="Recycling ComfyUI memory & retrying render…", step=0, pct=5)
                _comfy_free()
                try:
                    import creative_tools
                    creative_tools._restart_comfy()
                except Exception:
                    time.sleep(1.5)
                imgs, secs = _run(wf, timeout=600, job_id=job_id)
            else:
                if job_id:
                    flux_job_update(job_id, stage="error", done=True, error=str(e))
                raise
        total_secs += secs
        if not imgs:
            raise RuntimeError("FLUX workflow completed without producing an image")

        best_info = next((i for i in imgs if "_best" in i["filename"]), imgs[0])
        grid_info = next((i for i in imgs if "_grid" in i["filename"]), None)
        best_src = COMFY_DIR / "output" / best_info.get("subfolder", "") / best_info["filename"]
        grid_src = (COMFY_DIR / "output" / grid_info.get("subfolder", "") / grid_info["filename"]) if grid_info else None
        # Auto-detect blank/NaN or stuck ROCm DynamicVRAM framebuffer (identical pixels across distinct prompt/seed)
        try:
            mean_rgb, std_rgb, thumb = _img_thumb_sig(best_src)
            cur_key = (effective_prompt, sd, cur_fam)
            is_blank = (max(mean_rgb) < 3.0 and max(std_rgb) < 2.0)
            is_stuck = (
                _LAST_LOCAL_RENDER_SIG["thumb"] is not None
                and _LAST_LOCAL_RENDER_SIG["key"] != cur_key
                and _thumb_mad(thumb, _LAST_LOCAL_RENDER_SIG["thumb"]) < 1.0
            )
            if is_blank or is_stuck:
                if job_id:
                    flux_job_update(job_id, stage="loading", label="Detected stale/blank GPU buffer — recycling ComfyUI & retrying…", step=0, pct=5)
                try:
                    import creative_tools
                    creative_tools._restart_comfy()
                except Exception:
                    time.sleep(2.0)
                imgs_r, secs_r = _run(wf, timeout=600, job_id=job_id)
                total_secs += secs_r
                if imgs_r:
                    best_info = next((i for i in imgs_r if "_best" in i["filename"]), imgs_r[0])
                    grid_info = next((i for i in imgs_r if "_grid" in i["filename"]), None)
                    best_src = COMFY_DIR / "output" / best_info.get("subfolder", "") / best_info["filename"]
                    grid_src = (COMFY_DIR / "output" / grid_info.get("subfolder", "") / grid_info["filename"]) if grid_info else None
                    _, _, thumb = _img_thumb_sig(best_src)
            _LAST_LOCAL_RENDER_SIG["key"] = cur_key
            _LAST_LOCAL_RENDER_SIG["thumb"] = thumb
        except Exception:
            pass
        rep_path = COMFY_DIR / "output" / f"{rep_prefix}_report.json"
        rep_data = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else None

        score = float((rep_data or {}).get("winner", {}).get("total", 1.0))
        passed = bool((rep_data or {}).get("passed", True))
        if best_overall is None or (passed and not best_overall["passed"]) or (passed == best_overall["passed"] and score > best_overall["score"]):
            best_overall = {"best_src": best_src, "grid_src": grid_src, "rep": rep_data, "seed": sd, "score": score, "passed": passed, "attempts": attempt + 1}
        if passed:
            break

    shutil.copy(best_overall["best_src"], out)
    grid_out = None
    if best_overall["grid_src"] and best_overall["grid_src"].is_file():
        grid_out = out.with_name(out.stem + "_grid.png")
        shutil.copy(best_overall["grid_src"], grid_out)

    v_label = info["variant"] + (" · Turbo" if fast_mode == "turbo" else (" · Fast Draft" if fast_mode == "fast" else ""))
    meta = {
        "variant": v_label, "family": info.get("family", "flux2"),
        "unet": info["unet"], "clip": info["clip"], "vae": info["vae"],
        "width": w, "height": h, "steps": st, "cfg": c, "alpha": round(eff_alpha, 2) if is_flux3 else None,
        "fast": fast_mode, "seed": best_overall["seed"],
        "refs": len(refs), "best_of": batch, "attempts": best_overall["attempts"],
        "loras": applied_loras,
        "upsampled_prompt": upsampled_prompt,
        "upsample_model": upsample_model,
        "upsample_secs": upsample_secs,
        "director_note": director_note,
        "looped_director": {
            "enabled": bool(looped_director),
            "guides_used": list(director_tweaks.get("guides_used") or []),
            "scouted_loras": list(director_tweaks.get("scouted_loras") or []),
            "scout_intent": str(director_tweaks.get("scout_intent") or ""),
        },
        "secs": round(total_secs, 2),
        "grid_path": str(grid_out) if grid_out else None,
        "consistency": best_overall["rep"],
    }
    up_scale = int(upscale or (2 if hires else 0))
    if up_scale in (2, 4):
        if job_id:
            flux_job_update(job_id, stage="upscaling", step=0, max_steps=4 if hires else 1, pct=0,
                            label=("Running Real-ESRGAN 2× + FLUX Hires refine…" if hires else f"Running Real-ESRGAN {up_scale}× upscale…"))
        up_out, up_secs, up_meta = flux_upscale(
            out, out, scale=up_scale, anime=bool(upscale_anime), hires=bool(hires),
            prompt=effective_prompt, seed=best_overall["seed"], lora=lora, model_family=info.get("family"),
            upscaler=upscaler, job_id=job_id,
        )
        total_secs += up_secs
        meta["width"] = up_meta["width"]
        meta["height"] = up_meta["height"]
        meta["upscaled"] = up_meta
        meta["secs"] = round(total_secs, 2)
    _finalize_flux_output(out, meta, prompt, vision_tag=bool(vision_tag), job_id=job_id)
    # Keep fast models (e.g. Z-Image Turbo) hot in RAM when commit headroom is healthy,
    # but if a heavy model (e.g. Krea 2 under a fixed 90 GB pagefile) leaves <5 GB Windows
    # commit free, stop idle ComfyUI directly (avoiding POST /free ROCm VRAM corruption)
    # so Windows never hits 0x800705AF.
    try:
        import creative_tools
        _, _, post_commit_gb = creative_tools._windows_mem_gb()
        if post_commit_gb < 5.0:
            creative_tools._stop_comfy()
    except Exception:
        pass
    return out, total_secs, meta


def _pick_upscaler(anime=False, preferred=""):
    up_dir = COMFY_DIR / "models" / "upscale_models"
    if not up_dir.is_dir():
        return None
    avail = [p.name for p in up_dir.iterdir() if p.is_file() and p.suffix.lower() in (".pth", ".safetensors", ".pt")]
    if not avail:
        return None
    if preferred and str(preferred).strip() in avail:
        return str(preferred).strip()
    prefs = (["RealESRGAN_x4plus_anime_6B.pth", "4x-AnimeSharp.pth", "RealESRGAN_x4plus.pth", "4x-UltraSharp.pth"]
             if anime else ["4x-UltraSharp.pth", "RealESRGAN_x4plus.pth", "RealESRGAN_x4plus_anime_6B.pth"])
    for p in prefs:
        if p in avail:
            return p
    return avail[0]


def flux_upscale(image_path, out_path, scale=2, anime=False, hires=False, prompt="", seed=None, lora="", model_family=None, upscaler="", job_id=None):
    """Fast neural Real-ESRGAN upscale pass (2x supersampled or 4x native) with optional FLUX 3 / FLUX.2 Klein low-denoise
    hires detail refine pass via ComfyUI API. Returns (Path, secs, meta)."""
    import math, random
    from PIL import Image
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    src_meta_info, src_meta_size = _capture_png_metadata(src)
    up_model = _pick_upscaler(anime=anime, preferred=upscaler)
    if not up_model:
        raise RuntimeError("No upscaler model found in ComfyUI/models/upscale_models/")

    im0 = Image.open(src)
    w0, h0 = im0.size
    sc = 4 if int(scale or 2) >= 4 else 2
    if hires:
        sc = 2  # keep hires latent refine crisp & fast (~2K max)
    # Target exact multiple-of-16 dimensions for clean hires VAE encoding
    tw = max(512, int(round((w0 * sc) / 16) * 16))
    th = max(512, int(round((h0 * sc) / 16) * 16))
    if hires and max(tw, th) > 2048:
        ratio = 2048.0 / max(tw, th)
        tw = int(round((tw * ratio) / 16) * 16)
        th = int(round((th * ratio) / 16) * 16)

    stamp = int(time.time() * 1000)
    up_in = _upload(src, f"lmr_up_{stamp}{src.suffix or '.png'}")
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": up_in}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": up_model}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScale", "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "width": tw, "height": th, "crop": "disabled"}},
    }
    final_img = ["4", 0]

    if hires:
        refine_fam = "flux3" if str(model_family or "").lower() in ("krea2", "remote", "remote_sdxl", "illustrious", "5070ti") else model_family
        info = flux_models(family=refine_fam)
        if not info["ready"]:
            raise RuntimeError("FLUX models required for --hires detail refine pass")
        is_flux3 = (info.get("family") == "flux3")
        sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
        p_txt = str(prompt or "").strip() or "ultra detailed crisp high resolution textures, sharp clean edges, natural lighting"
        wf["10"] = {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}}
        wf["11"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "flux3" if is_flux3 else "flux2", "device": "default"}}
        wf["12"] = {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}}
        wf["13"] = {"class_type": "CLIPTextEncode", "inputs": {"text": p_txt, "clip": ["11", 0]}}
        wf["14"] = ({"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}}
                    if is_flux3 else {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["13", 0]}})
        wf["15"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["12", 0]}}
        model_ref = ["10", 0]
        lora_dir = COMFY_DIR / "models" / "loras"
        if (lora or "").strip():
            for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
                lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
                if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                    lname += ".safetensors"
                if (lora_dir / lname).is_file():
                    ln = f"hlora_{lidx}"
                    wf[ln] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                    model_ref = [ln, 0]
        if is_flux3:
            flux3_shift = round(math.log(16.0), 5)
            wf["16"] = {"class_type": "ModelSamplingFlux", "inputs": {"model": model_ref, "max_shift": flux3_shift, "base_shift": flux3_shift, "width": tw, "height": th}}
            # KSampler executes `steps` actual denoise iterations; 4 steps @ denoise=0.32 gives crisp 2K detail in ~65-90s
            wf["21"] = {"class_type": "KSampler", "inputs": {
                "model": ["16", 0], "positive": ["13", 0], "negative": ["14", 0], "latent_image": ["15", 0],
                "seed": sd, "steps": 4, "cfg": info["default_cfg"], "sampler_name": "euler", "scheduler": "simple", "denoise": 0.32,
            }}
        else:
            wf["16"] = {"class_type": "CFGGuider", "inputs": {"model": model_ref, "positive": ["13", 0], "negative": ["14", 0], "cfg": info["default_cfg"]}}
            wf["17"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": sd}}
            wf["18"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
            # 6-step FLUX.2 schedule split at step 4 -> light 2-step high-res detail refine (~0.32 denoise)
            wf["19"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": 6, "width": tw, "height": th}}
            wf["20"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["19", 0], "step": 4}}
            wf["21"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["17", 0], "guider": ["16", 0], "sampler": ["18", 0], "sigmas": ["20", 1], "latent_image": ["15", 0]}}
        wf["22"] = {"class_type": "VAEDecode", "inputs": {"samples": ["21", 0], "vae": ["12", 0]}}
        final_img = ["22", 0]

    wf["30"] = {"class_type": "SaveImage", "inputs": {"images": final_img, "filename_prefix": f"lmrunner/up_{stamp}"}}
    imgs, secs = _run(wf, timeout=600, job_id=job_id, stage_prefix=("Hires 2×" if hires else f"Upscale {sc}×"))
    if not imgs:
        raise RuntimeError("Upscale workflow produced no output")
    src_out = COMFY_DIR / "output" / imgs[0].get("subfolder", "") / imgs[0]["filename"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_out, out)
    up_meta_res = {"scale": sc, "model": up_model, "hires": bool(hires), "width": tw, "height": th, "secs": round(secs, 2)}
    _apply_preserved_png_metadata(out, src_meta_info, src_name=src.name, src_size=src_meta_size, op_meta={"op": "upscale", **up_meta_res})
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Finalizing output…", pct=99)
    return out, secs, up_meta_res


def _local_impact_backbone(wf, prompt_txt, neg_txt):
    """Wire a fast local Z13 backbone (Z-Image Turbo preferred, SDXL Base fallback) into `wf`.
    Returns (family_tag, model_label, model_ref, clip_ref, vae_ref, pos_ref, neg_ref, steps, cfg, sampler, scheduler, cfg_min)."""
    zimg = flux_models(family="zimage")
    if zimg.get("ready"):
        wf["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": zimg["unet"], "weight_dtype": "default"}}
        wf["1s"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}}
        wf["2"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": zimg["clip"], "type": "lumina2", "device": "default"}}
        wf["3v"] = {"class_type": "VAELoader", "inputs": {"vae_name": zimg["vae"]}}
        wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_txt, "clip": ["2", 0]}}
        wf["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
        return ("zimage", "Z-Image Turbo", ["1s", 0], ["2", 0], ["3v", 0], ["4", 0], ["5", 0], 9, 1.0, "res_multistep", "simple", 1.0)
    sdxl_path = COMFY_DIR / "models" / "checkpoints" / "sd_xl_base_1.0.safetensors"
    if sdxl_path.is_file():
        wf["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": sdxl_path.name}}
        wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_txt, "clip": ["1", 1]}}
        wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_txt, "clip": ["1", 1]}}
        return ("sdxl_local", "SDXL Base 1.0", ["1", 0], ["1", 1], ["1", 2], ["4", 0], ["5", 0], 16, 5.5, "euler_ancestral", "normal", 4.0)
    raise RuntimeError("No local Z13 backbone found for Impact Pack (install Z-Image Turbo or sd_xl_base_1.0.safetensors).")


def local_adetailer(
    image_path,
    out_path,
    mode="face+hands",
    prompt="",
    negative="",
    denoise=None,
    seed=None,
    job_id=None,
):
    """Run ComfyUI-Impact-Pack ADetailer locally on the Z13 (8060S) using Z-Image Turbo + YOLO + SAM."""
    global _LAST_FLUX_FAMILY
    import random
    from PIL import Image
    import creative_tools
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    src_meta_info, src_meta_size = _capture_png_metadata(src)
    info = flux_models(family="zimage")
    if not info.get("has_facedetailer"):
        raise RuntimeError("Local Z13 Impact Pack / YOLO detectors are not installed.")
    creative_tools._ensure_comfy()
    if _LAST_FLUX_FAMILY and _LAST_FLUX_FAMILY != "zimage":
        creative_tools._restart_comfy()
    _LAST_FLUX_FAMILY = "zimage"

    im0 = Image.open(src)
    w0, h0 = im0.size
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    stamp = int(time.time() * 1000)
    in_name = _upload(src, f"lmr_zad_in_{stamp}{src.suffix or '.png'}")
    p_txt = str(prompt or "").strip() or "clean detailed face, crisp eyes, natural hands with five fingers, sharp natural texture"
    neg_txt = str(negative or "").strip() or SDXL_DEFAULT_NEGATIVE
    wf = {"3": {"class_type": "LoadImage", "inputs": {"image": in_name}}}
    _, m_lbl, m_ref, c_ref, v_ref, p_ref, n_ref, nsteps, cfg_v, smp, sch, cfg_min = _local_impact_backbone(wf, p_txt, neg_txt)
    final_ref, applied = _attach_facedetailer(
        wf, ["3", 0], m_ref, c_ref, v_ref, p_ref, n_ref,
        mode=mode, detectors=info.get("detectors") or [], sam_models=info.get("sam_models") or [],
        seed=sd, cfg=cfg_v, sampler_name=smp, scheduler_name=sch, denoise=denoise,
        cfg_min=cfg_min, steps_override=nsteps,
    )
    if not applied:
        raise RuntimeError(f"No matching local ADetailer detectors found for mode '{mode}'.")
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": final_ref, "filename_prefix": f"lmrunner/zad_{stamp}"}}
    if job_id:
        flux_job_update(job_id, variant=f"Z13 · ADetailer ({'+'.join(applied)})", width=w0, height=h0,
                        max_steps=nsteps * len(applied), stage="loading", pct=8,
                        label=f"Running Z13 ADetailer ({'+'.join(applied)}) via {m_lbl}…")
    imgs, secs = _run(wf, timeout=360, job_id=job_id, stage_prefix=f"Z13 ADetailer ({'+'.join(applied)})")
    if not imgs:
        raise RuntimeError("Local ADetailer workflow produced no output")
    src_out = COMFY_DIR / "output" / imgs[0].get("subfolder", "") / imgs[0]["filename"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_out, out)
    lad_meta = {
        "mode": "+".join(applied),
        "checkpoint": m_lbl,
        "width": w0,
        "height": h0,
        "seed": sd,
        "secs": round(secs, 2),
        "variant": f"Z13 · ADetailer ({'+'.join(applied)})",
    }
    _apply_preserved_png_metadata(out, src_meta_info, src_name=src.name, src_size=src_meta_size, op_meta={"op": "local_adetailer", "mode": lad_meta["mode"], "checkpoint": m_lbl})
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Finalizing output…", pct=99)
    return out, secs, lad_meta


def local_impact_upscale(
    image_path,
    out_path,
    scale=2.0,
    iterations=2,
    prompt="",
    negative="",
    upscaler="",
    denoise=0.28,
    seed=None,
    job_id=None,
):
    """Run Impact Pack IterativeImageUpscale locally on Z13 (8060S) with Z-Image Turbo + Real-ESRGAN."""
    global _LAST_FLUX_FAMILY
    import random
    from PIL import Image
    import creative_tools
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    src_meta_info, src_meta_size = _capture_png_metadata(src)
    info = flux_models(family="zimage")
    if not info.get("has_impact_upscale"):
        raise RuntimeError("Local Z13 ComfyUI-Impact-Pack is not installed.")
    creative_tools._ensure_comfy()
    if _LAST_FLUX_FAMILY and _LAST_FLUX_FAMILY != "zimage":
        creative_tools._restart_comfy()
    _LAST_FLUX_FAMILY = "zimage"

    im0 = Image.open(src)
    w0, h0 = im0.size
    fac = max(1.2, min(4.0, float(scale or 2.0)))
    iters = max(3 if fac >= 3.0 else 2, min(4, int(iterations or 2)))
    chosen_up = _pick_upscaler(anime=any(k in str(prompt or "").lower() for k in ("anime", "manga", "cel", "toon")), preferred=upscaler)
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    stamp = int(time.time() * 1000)
    in_name = _upload(src, f"lmr_zimpup_{stamp}{src.suffix or '.png'}")
    p_txt = str(prompt or "").strip() or "crisp high-resolution photograph, sharp fine detail, natural textures, clean edges"
    neg_txt = str(negative or "").strip() or SDXL_DEFAULT_NEGATIVE
    wf = {"3": {"class_type": "LoadImage", "inputs": {"image": in_name}}}
    _, m_lbl, m_ref, _c_ref, v_ref, p_ref, n_ref, nsteps, cfg_v, smp, sch, _ = _local_impact_backbone(wf, p_txt, neg_txt)
    wf["6"] = {"class_type": "DenoiseScheduleHookProvider", "inputs": {
        "schedule_for_iteration": "simple", "target_denoise": max(0.14, float(denoise) - 0.10),
    }}
    pks_inp = {
        "scale_method": "lanczos", "model": m_ref, "vae": v_ref,
        "seed": sd, "steps": nsteps, "cfg": cfg_v,
        "sampler_name": smp, "scheduler": sch,
        "positive": p_ref, "negative": n_ref,
        "denoise": float(denoise), "use_tiled_vae": True, "tile_size": 512,
        "pk_hook_opt": ["6", 0],
    }
    if chosen_up:
        wf["7"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": chosen_up}}
        pks_inp["upscale_model_opt"] = ["7", 0]
    wf["8"] = {"class_type": "PixelKSampleUpscalerProvider", "inputs": pks_inp}
    wf["9"] = {"class_type": "IterativeImageUpscale", "inputs": {
        "pixels": ["3", 0], "upscale_factor": fac, "steps": iters, "temp_prefix": "",
        "upscaler": ["8", 0], "vae": v_ref, "step_mode": "geometric", "vae_compression": 8,
    }}
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": f"lmrunner/zimpup_{stamp}"}}
    if job_id:
        flux_job_update(job_id, variant=f"Z13 · Impact {fac:g}× ({iters}-step)", width=int(w0 * fac), height=int(h0 * fac),
                        max_steps=nsteps * iters, stage="upscaling", pct=6,
                        label=f"Running Z13 Impact Iterative {fac:g}× via {m_lbl}…")
    imgs, secs = _run(wf, timeout=420, job_id=job_id, stage_prefix=f"Z13 Impact {fac:g}×")
    if not imgs:
        raise RuntimeError("Local Impact Iterative Upscale produced no output")
    src_out = COMFY_DIR / "output" / imgs[0].get("subfolder", "") / imgs[0]["filename"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_out, out)
    with Image.open(out) as im_out:
        ow, oh = im_out.size
    limp_meta = {
        "scale": fac, "iterations": iters, "model": chosen_up or "latent",
        "checkpoint": m_lbl, "width": ow, "height": oh, "secs": round(secs, 2),
        "variant": f"Z13 · Impact {fac:g}×",
    }
    _apply_preserved_png_metadata(out, src_meta_info, src_name=src.name, src_size=src_meta_size, op_meta={"op": "impact_upscale", "scale": fac, "iterations": iters, "model": chosen_up or "latent", "hires": True, "width": ow, "height": oh})
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Finalizing output…", pct=99)
    return out, secs, limp_meta


def remote_adetailer(
    image_path,
    out_path,
    mode="face+hands",
    prompt="",
    negative="",
    checkpoint="",
    lora="",
    vae="",
    denoise=None,
    seed=None,
    job_id=None,
    target="auto",
):
    """Run on-demand ADetailer (ComfyUI-Impact-Pack FaceDetailer + YOLO + SAM) on the remote RTX 5070 Ti peer
    or local Z13 (8060S). Returns (Path, secs, meta)."""
    tgt = str(target or "auto").strip().lower()
    if tgt == "local":
        return local_adetailer(image_path, out_path, mode=mode, prompt=prompt, negative=negative, denoise=denoise, seed=seed, job_id=job_id)
    import random
    from PIL import Image
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    src_meta_info, src_meta_size = _capture_png_metadata(src)
    rem = remote_comfy_status(force=True, timeout=3.0)
    if not rem.get("online"):
        if tgt == "auto" and flux_models().get("has_facedetailer"):
            return local_adetailer(image_path, out_path, mode=mode, prompt=prompt, negative=negative, denoise=denoise, seed=seed, job_id=job_id)
        raise RuntimeError("Remote 5070 Ti ComfyUI is offline; ADetailer requires the 5070 Ti peer.")
    if not rem.get("has_facedetailer"):
        raise RuntimeError("FaceDetailer / Impact Pack is not available on the remote ComfyUI peer.")
    ckpts = rem.get("checkpoints") or []
    if not ckpts:
        raise RuntimeError("No SDXL/Illustrious checkpoints found on the remote 5070 Ti peer.")

    base_url = rem["url"]
    im0 = Image.open(src)
    w0, h0 = im0.size
    chosen_ckpt = ""
    if str(checkpoint or "").strip():
        cq = str(checkpoint).strip().replace("/", "\\").lower()
        chosen_ckpt = next((x for x in ckpts if x.replace("/", "\\").lower() == cq or Path(x).stem.lower() == Path(cq).stem.lower()), "")
    if not chosen_ckpt:
        low_p = str(prompt or "").lower()
        if any(k in low_p for k in ("photo", "photograph", "realistic", "35mm", "editorial", "film")):
            chosen_ckpt = next((x for x in ckpts if "realism" in x.lower() or "jibmix" in x.lower()), ckpts[0])
        elif any(k in low_p for k in ("anime", "manga", "cel", "illustration")):
            chosen_ckpt = next((x for x in ckpts if "hassaku" in x.lower() or "waiillustrious" in x.lower()), ckpts[0])
        else:
            chosen_ckpt = next((x for x in ckpts if "illustrij" in x.lower() or "hassaku" in x.lower() or "jibmix" in x.lower()), ckpts[0])

    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    stamp = int(time.time() * 1000)
    in_name = _upload(src, f"lmr_ad_in_{stamp}{src.suffix or '.png'}", base_url=base_url)

    p_txt = str(prompt or "").strip() or "masterpiece, best quality, detailed face, clear eyes, natural hands, sharp focus"
    neg_txt = str(negative or "").strip() or SDXL_DEFAULT_NEGATIVE
    rem_embs_ad = rem.get("embeddings") or []
    rem_emb_cat_ad = rem.get("embeddings_catalog") or (remote_embeddings_catalog(base_url, rem_embs_ad) if rem_embs_ad else [])
    if rem_emb_cat_ad:
        p_txt, neg_txt, _ = _apply_textual_inversions(p_txt, neg_txt, rem_emb_cat_ad)
    use_clip_skip_ad = not (chosen_ckpt.replace("/", "\\").lower().startswith("realism\\") and "illustrious" not in chosen_ckpt.lower() and "noob" not in chosen_ckpt.lower())
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": chosen_ckpt}},
        "3": {"class_type": "LoadImage", "inputs": {"image": in_name}},
    }
    if use_clip_skip_ad:
        wf["2"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2}}
        clip_ref = ["2", 0]
    else:
        clip_ref = ["1", 1]
    model_ref, vae_ref = ["1", 0], ["1", 2]
    rem_vaes = rem.get("vaes") or []
    pref_ad_vae = str(vae or "").strip()
    if pref_ad_vae.lower() != "baked":
        ad_vae_hit = (next((v for v in rem_vaes if v.lower() == pref_ad_vae.lower()), "") if pref_ad_vae and pref_ad_vae.lower() != "auto"
                      else next((v for v in rem_vaes if "sharpspectrum" in v.lower()), ""))
        if ad_vae_hit:
            wf["1v"] = {"class_type": "VAELoader", "inputs": {"vae_name": ad_vae_hit}}
            vae_ref = ["1v", 0]
    rem_loras = rem.get("loras") or []
    lora_lookup = {x.replace("/", "\\").lower(): x for x in rem_loras}
    lora_stem_lookup = {Path(x).stem.lower(): x for x in rem_loras}
    for lidx, raw_l in enumerate([x.strip() for x in str(lora or "").split(",") if x.strip()][:3]):
        lname, lstr = _split_lora_spec(raw_l, default=0.75, lo=-10.0, hi=10.0)
        lname = lname.replace("/", "\\")
        hit = lora_lookup.get(lname.lower()) or lora_stem_lookup.get(Path(lname).stem.lower())
        if hit:
            ln = f"ad_lora_{lidx}"
            wf[ln] = {"class_type": "LoraLoader", "inputs": {"model": model_ref, "clip": clip_ref, "lora_name": hit, "strength_model": lstr, "strength_clip": lstr}}
            model_ref, clip_ref = [ln, 0], [ln, 1]

    wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": p_txt, "clip": clip_ref}}
    wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_txt, "clip": clip_ref}}
    final_ref, applied = _attach_facedetailer(
        wf, ["3", 0], model_ref, clip_ref, vae_ref, ["4", 0], ["5", 0],
        mode=mode, detectors=rem.get("detectors") or [], sam_models=rem.get("sam_models") or [],
        seed=sd, cfg=5.5, sampler_name="euler_ancestral", scheduler_name="normal", denoise=denoise,
    )
    if not applied:
        raise RuntimeError(f"No matching ADetailer YOLO detectors found for mode '{mode}'.")
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": final_ref, "filename_prefix": f"lmrunner/ad_{stamp}"}}

    if job_id:
        flux_job_update(job_id, variant=f"5070 Ti · ADetailer ({'+'.join(applied)})", width=w0, height=h0, max_steps=18 * len(applied),
                        stage="loading", pct=8, label=f"Running ADetailer ({'+'.join(applied)}) on 5070 Ti…")
    imgs, secs = _run(wf, timeout=240, job_id=job_id, stage_prefix=f"ADetailer ({'+'.join(applied)})", base_url=base_url)
    if not imgs:
        raise RuntimeError("ADetailer workflow produced no output")
    out = Path(out_path)
    _fetch_output_image(imgs[0], out, base_url=base_url)
    rad_meta = {
        "mode": "+".join(applied),
        "checkpoint": chosen_ckpt,
        "width": w0,
        "height": h0,
        "seed": sd,
        "secs": round(secs, 2),
        "variant": f"5070 Ti · ADetailer ({'+'.join(applied)})",
    }
    _apply_preserved_png_metadata(out, src_meta_info, src_name=src.name, src_size=src_meta_size, op_meta={"op": "remote_adetailer", "mode": rad_meta["mode"], "checkpoint": chosen_ckpt})
    _register_remote_output_link(out, imgs[0], base_url, push_updated_meta=True)
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Finalizing output…", pct=99)
    return out, secs, rad_meta


def remote_impact_upscale(
    image_path,
    out_path,
    scale=2.0,
    iterations=2,
    prompt="",
    negative="",
    checkpoint="",
    lora="",
    vae="",
    upscaler="",
    denoise=0.34,
    seed=None,
    job_id=None,
    target="auto",
):
    """Progressive multi-step Impact Pack IterativeImageUpscale on the remote RTX 5070 Ti
    or local Z13 (8060S). Returns (Path, secs, meta)."""
    tgt = str(target or "auto").strip().lower()
    if tgt == "local":
        return local_impact_upscale(image_path, out_path, scale=scale, iterations=iterations, prompt=prompt, negative=negative, upscaler=upscaler, denoise=min(0.32, float(denoise or 0.28)), seed=seed, job_id=job_id)
    import random
    from PIL import Image
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    src_meta_info, src_meta_size = _capture_png_metadata(src)
    rem = remote_comfy_status(force=True, timeout=3.0)
    if not rem.get("online"):
        if tgt == "auto" and flux_models().get("has_impact_upscale"):
            return local_impact_upscale(image_path, out_path, scale=scale, iterations=iterations, prompt=prompt, negative=negative, upscaler=upscaler, denoise=min(0.32, float(denoise or 0.28)), seed=seed, job_id=job_id)
        raise RuntimeError("Remote 5070 Ti ComfyUI is offline; Impact Iterative Upscale requires the 5070 Ti peer.")
    ckpts = rem.get("checkpoints") or []
    if not ckpts:
        raise RuntimeError("No checkpoints available on remote 5070 Ti peer.")

    base_url = rem["url"]
    im0 = Image.open(src)
    w0, h0 = im0.size
    fac = max(1.2, min(4.0, float(scale or 2.0)))
    iters = max(3 if fac >= 3.0 else 2, min(4, int(iterations or 2)))
    chosen_ckpt = ""
    if str(checkpoint or "").strip():
        cq = str(checkpoint).strip().replace("/", "\\").lower()
        chosen_ckpt = next((x for x in ckpts if x.replace("/", "\\").lower() == cq or Path(x).stem.lower() == Path(cq).stem.lower()), "")
    if not chosen_ckpt:
        low_p = str(prompt or "").lower()
        if any(k in low_p for k in ("photo", "photograph", "realistic", "35mm", "editorial", "film")):
            chosen_ckpt = next((x for x in ckpts if "realism" in x.lower() or "jibmix" in x.lower()), ckpts[0])
        else:
            chosen_ckpt = next((x for x in ckpts if "hassaku" in x.lower() or "illustrij" in x.lower()), ckpts[0])

    rem_ups = rem.get("upscalers") or []
    chosen_up = ""
    if str(upscaler or "").strip() and str(upscaler).strip() in rem_ups:
        chosen_up = str(upscaler).strip()
    else:
        fast_ups = [u for u in rem_ups if not any(s in u.lower() for s in ("dat", "swinir", "yandereneoxl", "8x"))]
        low_p = str(prompt or "").lower()
        want_anime = any(k in low_p for k in ("anime", "manga", "cel", "toon"))
        if want_anime:
            chosen_up = next((u for u in fast_ups if "anime_6b" in u.lower()), "")
        if not chosen_up:
            chosen_up = next((u for u in fast_ups if "ultrasharp" in u.lower() or "realesrgan_x4plus.pth" in u.lower() or "realesrgan_x2plus" in u.lower()), (fast_ups[0] if fast_ups else ""))

    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    stamp = int(time.time() * 1000)
    in_name = _upload(src, f"lmr_impup_{stamp}{src.suffix or '.png'}", base_url=base_url)

    p_txt = str(prompt or "").strip() or "masterpiece, best quality, ultra detailed, crisp sharp textures"
    neg_txt = str(negative or "").strip() or SDXL_DEFAULT_NEGATIVE
    rem_embs_u = rem.get("embeddings") or []
    rem_emb_cat_u = rem.get("embeddings_catalog") or (remote_embeddings_catalog(base_url, rem_embs_u) if rem_embs_u else [])
    if rem_emb_cat_u:
        p_txt, neg_txt, _ = _apply_textual_inversions(p_txt, neg_txt, rem_emb_cat_u)
    use_clip_skip_u = not (chosen_ckpt.replace("/", "\\").lower().startswith("realism\\") and "illustrious" not in chosen_ckpt.lower() and "noob" not in chosen_ckpt.lower())
    clip_ref_u = ["2", 0] if use_clip_skip_u else ["1", 1]
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": chosen_ckpt}},
        "3": {"class_type": "LoadImage", "inputs": {"image": in_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": p_txt, "clip": clip_ref_u}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_txt, "clip": clip_ref_u}},
        "6": {"class_type": "DenoiseScheduleHookProvider", "inputs": {
            "schedule_for_iteration": "simple", "target_denoise": max(0.18, float(denoise) - 0.12),
        }},
    }
    if use_clip_skip_u:
        wf["2"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -2}}
    vae_ref_u = ["1", 2]
    rem_vaes_u = rem.get("vaes") or []
    pref_u_vae = str(vae or "").strip()
    if pref_u_vae.lower() != "baked":
        u_vae_hit = (next((v for v in rem_vaes_u if v.lower() == pref_u_vae.lower()), "") if pref_u_vae and pref_u_vae.lower() != "auto"
                     else next((v for v in rem_vaes_u if "sharpspectrum" in v.lower()), ""))
        if u_vae_hit:
            wf["1v"] = {"class_type": "VAELoader", "inputs": {"vae_name": u_vae_hit}}
            vae_ref_u = ["1v", 0]
    pks_inp = {
        "scale_method": "lanczos", "model": ["1", 0], "vae": vae_ref_u,
        "seed": sd, "steps": 12, "cfg": 5.5,
        "sampler_name": "euler_ancestral", "scheduler": "normal",
        "positive": ["4", 0], "negative": ["5", 0],
        "denoise": float(denoise), "use_tiled_vae": True, "tile_size": 512,
        "pk_hook_opt": ["6", 0],
    }
    if chosen_up:
        wf["7"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": chosen_up}}
        pks_inp["upscale_model_opt"] = ["7", 0]
    wf["8"] = {"class_type": "PixelKSampleUpscalerProvider", "inputs": pks_inp}
    wf["9"] = {"class_type": "IterativeImageUpscale", "inputs": {
        "pixels": ["3", 0], "upscale_factor": fac, "steps": iters, "temp_prefix": "",
        "upscaler": ["8", 0], "vae": vae_ref_u, "step_mode": "geometric", "vae_compression": 8,
    }}
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": f"lmrunner/impup_{stamp}"}}

    if job_id:
        flux_job_update(job_id, variant=f"5070 Ti · Impact {fac:g}× ({iters}-step)", width=int(w0 * fac), height=int(h0 * fac),
                        max_steps=12 * iters, stage="upscaling", pct=6, label=f"Running Impact Iterative {fac:g}× on 5070 Ti…")
    imgs, secs = _run(wf, timeout=300, job_id=job_id, stage_prefix=f"Impact {fac:g}×", base_url=base_url)
    if not imgs:
        raise RuntimeError("Impact Iterative Upscale produced no output")
    out = Path(out_path)
    _fetch_output_image(imgs[0], out, base_url=base_url)
    with Image.open(out) as im_out:
        ow, oh = im_out.size
    rimp_meta = {
        "scale": fac, "iterations": iters, "model": chosen_up or "latent",
        "checkpoint": chosen_ckpt, "width": ow, "height": oh, "secs": round(secs, 2),
        "variant": f"5070 Ti · Impact {fac:g}×",
    }
    _apply_preserved_png_metadata(out, src_meta_info, src_name=src.name, src_size=src_meta_size, op_meta={"op": "impact_upscale", "scale": fac, "iterations": iters, "model": chosen_up or "latent", "hires": True, "width": ow, "height": oh})
    _register_remote_output_link(out, imgs[0], base_url, push_updated_meta=True)
    if job_id:
        flux_job_update(job_id, stage="finalizing", label="Finalizing output…", pct=99)
    return out, secs, rimp_meta


MASCOT_DIR = Path(r"D:\LocalAI\mascot")
CUSTOM_OUTFITS_FILE = MASCOT_DIR / "custom-outfits.json"

LIVE2D_EXPRESSION_PRESETS = {
    "happy": "bright happy open-mouth smile, cheerful curved eyes, gentle rosy blush",
    "surprised": "wide surprised sparkling eyes, raised eyebrows, small open O-shaped mouth",
    "blushing": "shy embarrassed expression, deep pink cheek blush, slightly averted eyes, small timid smile",
    "thinking": "thoughtful curious expression, one slightly raised eyebrow, gentle closed-mouth smirk",
    "sad": "soft worried expression, slightly lowered eyebrows, glistening eyes, small pout",
    "wink": "playful winking expression with one eye closed, upbeat confident smile",
    "angry": "cute determined pout, furrowed eyebrows, puffed cheeks",
    "sleepy": "relaxed drowsy half-closed eyes, soft peaceful smile",
}


def _comfy_free(base_url=None):
    """Ask ComfyUI (local or remote peer) to release cached model weights from VRAM."""
    try:
        _post("/free", {"unload_models": True, "free_memory": True}, base_url=base_url)
    except Exception:
        pass


def live2d_custom_outfits():
    """Load user-generated custom mascot outfits registered in D:\\LocalAI\\mascot\\custom-outfits.json."""
    if not CUSTOM_OUTFITS_FILE.is_file():
        return []
    try:
        data = json.loads(CUSTOM_OUTFITS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def live2d_status():
    """Report Live2D Studio readiness: FLUX.2, See-through models, custom nodes, workflows, and custom outfits."""
    st_dir = COMFY_DIR / "models" / "SeeThrough"
    ld_ok = (st_dir / "seethroughv0.0.2_layerdiff3d" / "model_index.json").is_file()
    dp_ok = (st_dir / "seethroughv0.0.1_marigold" / "model_index.json").is_file()
    nodes_dir = COMFY_DIR / "custom_nodes"
    seethrough_node = (nodes_dir / "ComfyUI-See-through" / "nodes.py").is_file()
    studio_node = (nodes_dir / "LocalAI-Live2DStudio" / "__init__.py").is_file()
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    workflows = sorted(p.name for p in wf_dir.glob("*Live2D*.json")) if wf_dir.is_dir() else []
    finfo = flux_models()
    return {
        "ready": bool(finfo["ready"] and ld_ok and dp_ok and seethrough_node and studio_node),
        "comfy_up": finfo["comfy_up"],
        "flux_ready": finfo["ready"],
        "flux_variant": finfo["variant"],
        "seethrough_ready": bool(ld_ok and dp_ok and seethrough_node),
        "layerdiff_local": ld_ok,
        "marigold_local": dp_ok,
        "studio_node_installed": studio_node,
        "workflows": workflows,
        "custom_outfits": live2d_custom_outfits(),
        "custom_chars": _load_custom_chars_safe(),
    }


def _load_custom_chars_safe():
    try:
        import live2d_autorig
        return live2d_autorig.list_custom_chars()
    except Exception:
        return []


def live2d_auto_design(avoid_names=None, avoid_themes=None, theme_hint=""):
    """Ask the local LM-Runner LLM (127.0.0.1:8080) to autonomously design a brand-new original Live2D anime character
    (name, tagline, personality, accent hex, and detailed visual prompt) with zero human/agent intervention."""
    import random, re
    avoid_n = [str(x) for x in (avoid_names or []) if x]
    avoid_t = [str(x) for x in (avoid_themes or []) if x]
    sys_msg = (
        "You are an anime character concept designer creating original VTuber / Live2D characters. "
        "Return ONLY valid JSON with keys: name (single memorable first name), tagline (1 short sentence describing personality & role), "
        "personality (one of: cheerful, calm, mischievous, curious, elegant), accent (vivid #RRGGBB hex color), "
        "visual_prompt (rich visual description of hair style & color, eye color, outfit, accessories, color palette, cel-shaded 2D anime aesthetic; "
        "must specify a single character facing straight forward in symmetrical standing A-pose, neutral gentle expression, full upper body visible, no props blocking the face). "
        "Make each character strongly distinct in silhouette, hair, clothing genre, and palette."
    )
    usr_msg = "Invent one brand-new original anime Live2D character."
    if theme_hint:
        usr_msg += f" Theme direction: {theme_hint}."
    if avoid_n:
        usr_msg += f" Do NOT reuse these names: {', '.join(avoid_n)}."
    if avoid_t:
        usr_msg += f" Make the concept and palette completely different from: {'; '.join(avoid_t)}."

    # Query running local LLM (Gufo/llama-server on :8080 or Lemonade on :8000)
    for base_url in ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=3) as mr:
                md = json.load(mr)
                mid = (md.get("data") or [{}])[0].get("id") or "local"
            body = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                "temperature": 0.92,
                "max_tokens": 1200,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base_url + "/chat/completions", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as cr:
                msg = json.load(cr)["choices"][0]["message"]
                txt = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            # Strip thinking blocks if any
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                d = json.loads(m.group(0))
                if d.get("name") and d.get("visual_prompt"):
                    name = str(d["name"]).strip()[:32]
                    slug = re.sub(r"[^a-z0-9\-]+", "-", name.lower()).strip("-") or f"char-{random.randint(100,999)}"
                    return {
                        "id": slug,
                        "name": name,
                        "tagline": str(d.get("tagline") or "").strip()[:180],
                        "personality": str(d.get("personality") or "cheerful").strip().lower(),
                        "accent": str(d.get("accent") or "#19e6ff").strip(),
                        "prompt": str(d["visual_prompt"]).strip(),
                        "designed_by": mid,
                    }
        except Exception:
            continue

    # Clean deterministic fallback only if no local LLM is running
    fallbacks = [
        ("Kira", "Cyber-archivist with glowing holographic ribbons", "curious", "#19e6ff",
         "anime girl with twin silver-cyan braided hair, bright electric teal eyes, sleek white-and-obsidian high-collar techwear jacket with glowing cyan circuitry seams, pleated skirt"),
        ("Sora", "Warm-hearted stargazer & celestial clockmaker", "calm", "#f5b041",
         "anime girl with wavy midnight-indigo hair and golden star hairpins, warm amber eyes, cream ruffled blouse under a navy astronomer vest with brass pocket-watch chain"),
        ("Mika", "Playful shrine fox inventor with autumn spirit", "mischievous", "#ff6b6b",
         "anime girl with fluffy crimson-and-white fox ears, chestnut bob hair, emerald eyes, modern crimson-and-ivory haori cardigan with gold tassels over a dark pleated skirt"),
    ]
    used_low = {x.lower() for x in avoid_n}
    pick = next((f for f in fallbacks if f[0].lower() not in used_low), fallbacks[random.randrange(len(fallbacks))])
    return {
        "id": pick[0].lower(), "name": pick[0], "tagline": pick[1],
        "personality": pick[2], "accent": pick[3], "prompt": pick[4], "designed_by": "fallback",
    }


def live2d_create_character(
    prompt="",
    name="",
    tagline="",
    personality="cheerful",
    accent="",
    auto_design=False,
    avoid_names=None,
    avoid_themes=None,
    theme_hint="",
    resolution=896,
    steps=20,
    seed=None,
    lora="",
    out_dir=None,
):
    """Fully autonomous end-to-end Live2D character creation pipeline (ZERO manual input required):
      1. Optional autonomous LLM concept design (when auto_design=True or prompt is empty)
      2. FLUX.2 Klein 4B front-facing neutral A-pose anime illustration generation
      3. ComfyUI-See-through 24+ layer occlusion-inpainted piece generation + Marigold depth ordering + L/R split
      4. Cubism-ready .psd + labelled layer sheet export
      5. Automatic 2D anatomical skeleton, pivot, parallax & spring-physics rigging -> playable LM Chat mascot!
    """
    import re
    import live2d_autorig

    t0 = time.time()
    designed_by = "user"
    existing_chars = live2d_autorig.list_custom_chars()
    av_names = list(avoid_names or []) + [c.get("name", "") for c in existing_chars]
    av_themes = list(avoid_themes or []) + [f"{c.get('name','')}: {c.get('tagline','')}" for c in existing_chars]

    if auto_design or not str(prompt or "").strip():
        concept = live2d_auto_design(avoid_names=av_names, avoid_themes=av_themes, theme_hint=theme_hint)
        prompt = str(prompt or "").strip() or concept["prompt"]
        name = str(name or "").strip() or concept["name"]
        tagline = str(tagline or "").strip() or concept["tagline"]
        personality = str(personality or "").strip() or concept["personality"]
        accent = str(accent or "").strip() or concept["accent"]
        designed_by = concept.get("designed_by", "llm")

    if not str(name or "").strip():
        words = [w for w in re.findall(r"[A-Za-z]+", str(prompt)) if len(w) >= 3][:2]
        name = (" ".join(words).title() if words else f"Character {int(time.time()) % 1000}")

    slug_base = re.sub(r"[^a-z0-9\-]+", "-", name.lower()).strip("-") or f"char-{int(time.time()) % 10000}"
    existing_ids = {c.get("id") for c in existing_chars}
    slug = slug_base
    suffix = 2
    while slug in existing_ids:
        slug = f"{slug_base}-{suffix}"
        suffix += 1

    psd_res = live2d_character_psd(
        prompt=prompt,
        out_dir=out_dir,
        resolution=resolution,
        steps=steps,
        seed=seed,
        lora=lora,
        cubism_naming=True,
    )
    rig_res = live2d_autorig.build_rig(
        char_id=slug,
        name=name,
        manifest_path=psd_res["manifest_path"],
        layers_dir=psd_res["layers_dir"],
        psd_path=psd_res["psd_path"],
        base_path=psd_res["base_path"],
        sheet_path=psd_res["sheet_path"],
        composite_path=psd_res["composite_path"],
        prompt=prompt,
        tagline=tagline,
        personality=personality,
        accent_color=accent,
    )
    return {
        "id": slug,
        "name": name,
        "tagline": tagline,
        "personality": personality,
        "accent": rig_res["entry"]["accent"],
        "designed_by": designed_by,
        "prompt": prompt,
        "piece_count": len(rig_res["rig"]["pieces"]),
        "pieces": [p["name"] for p in rig_res["rig"]["pieces"]],
        "anchors": list(rig_res["rig"]["anchors"].keys()),
        "entry": rig_res["entry"],
        "rig_path": rig_res["rig_path"],
        "skeleton_path": rig_res["skeleton_path"],
        "psd_path": rig_res["psd_path"],
        "base_path": psd_res["base_path"],
        "sheet_path": psd_res["sheet_path"],
        "seed": psd_res["seed"],
        "secs": round(time.time() - t0, 2),
    }


def live2d_character_psd(
    prompt="",
    image=None,
    out_dir=None,
    resolution=1024,
    steps=25,
    seed=None,
    lora="",
    cubism_naming=True,
    group_offload=False,
    prep_bg=True,
):
    """End-to-end Live2D Cubism PSD pipeline:
    1) If prompt is given (and no image), generates a clean front-facing neutral A-pose anime character with FLUX.2 Klein 4B.
    2) Cleans/centers backdrop (LocalAILive2DPrepBackground), decomposes into 24+ occlusion-inpainted RGBA layers with
       ComfyUI-See-through (LayerDiff3D + Marigold anime depth + L/R splitting), and exports a Cubism-ready .psd,
       individual RGBA PNG layers, and a labelled layer contact sheet.
    Returns dict with paths, layer_count, layers, secs, seed."""
    import random
    t0 = time.time()
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**31 - 1)
    stamp = int(time.time() * 1000)
    od = Path(out_dir) if out_dir else (COMFY_DIR / "output" / "live2d" / f"char_{stamp}")
    od.mkdir(parents=True, exist_ok=True)

    base_img = None
    flux_meta = None
    if image:
        base_img = Path(image)
        if not base_img.is_file():
            raise FileNotFoundError(f"Input illustration not found: {image}")
    else:
        p = str(prompt or "").strip()
        if not p:
            raise ValueError("Provide either a character prompt or an input image")
        live2d_prompt = (
            f"2D anime Live2D VTuber character design sheet, {p}, "
            "single character facing straight forward in symmetrical standing A-pose, neutral gentle expression, "
            "clean crisp cel-shaded lineart, full upper body visible, centered, plain pure solid white background, "
            "no text, no watermark, no drop shadow"
        )
        base_img = od / f"base_{stamp}.png"
        _, _, flux_meta = flux_generate(
            live2d_prompt, base_img, width=1024, height=1024, seed=sd, lora=lora,
        )
        # Release FLUX.2 weights before loading See-through SDXL LayerDiff + Marigold
        _comfy_free()

    # Upload base illustration into ComfyUI input and run See-through + Cubism PSD Export
    up_name = _upload(base_img, f"lmr_live2d_{stamp}{base_img.suffix or '.png'}")
    res = max(512, min(1536, int(round(int(resolution) / 64) * 64)))
    st = max(10, min(50, int(steps)))
    export_prefix = f"live2d/char_{stamp}"

    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": up_name}},
        "2": {"class_type": "SeeThrough_LoadLayerDiffModel", "inputs": {
            "model": "seethroughv0.0.2_layerdiff3d",
            "vae_ckpt": "", "unet_ckpt": "", "quant_mode": "none",
            "cache_tag_embeds": True, "group_offload": bool(group_offload), "auto_download": True,
        }},
        "3": {"class_type": "SeeThrough_LoadDepthModel", "inputs": {
            "model": "seethroughv0.0.1_marigold",
            "quant_mode": "none", "cache_tag_embeds": True,
            "group_offload": bool(group_offload), "auto_download": True,
        }},
    }
    img_src = ["1", 0]
    if prep_bg:
        wf["4"] = {"class_type": "LocalAILive2DPrepBackground", "inputs": {
            "image": ["1", 0], "bg_threshold": 26, "pad_ratio": 0.06, "white_bg_output": True,
        }}
        img_src = ["4", 0]

    wf["5"] = {"class_type": "SeeThrough_GenerateLayers", "inputs": {
        "image": img_src, "layerdiff_model": ["2", 0],
        "seed": sd, "resolution": res, "num_inference_steps": st,
    }}
    wf["6"] = {"class_type": "SeeThrough_GenerateDepth", "inputs": {
        "layers": ["5", 0], "depth_model": ["3", 0],
        "seed": sd, "resolution_depth": min(512, res),
    }}
    wf["7"] = {"class_type": "SeeThrough_PostProcess", "inputs": {
        "layers_depth": ["6", 0], "tblr_split": True, "use_lama": False,
    }}
    wf["8"] = {"class_type": "LocalAILive2DExportPSD", "inputs": {
        "parts": ["7", 0], "filename_prefix": export_prefix,
        "cubism_naming": bool(cubism_naming), "save_individual_pngs": True, "grid_cols": 6,
    }}
    wf["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": f"{export_prefix}_sheet_prev"}}
    wf["10"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 1], "filename_prefix": f"{export_prefix}_comp_prev"}}

    _run(wf, timeout=1800)

    # Locate manifest produced by LocalAILive2DExportPSD
    out_root = COMFY_DIR / "output" / "live2d"
    manifests = sorted(out_root.glob(f"char_{stamp}_*_manifest.json"))
    if not manifests:
        raise RuntimeError("Live2D PSD export completed without writing a manifest")
    manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))

    # Copy key deliverables (PSD, layer contact sheet, composite, base art, manifest, individual layers) into out_dir
    psd_dst = od / f"character_{stamp}.psd"
    sheet_dst = od / f"character_{stamp}_layers_sheet.png"
    comp_dst = od / f"character_{stamp}_composite.png"
    base_dst = od / f"character_{stamp}_base.png"
    shutil.copy(manifest["psd_path"], psd_dst)
    shutil.copy(manifest["sheet_path"], sheet_dst)
    shutil.copy(manifest["composite_path"], comp_dst)
    if base_img.resolve() != base_dst.resolve():
        shutil.copy(base_img, base_dst)
    layers_dst = od / f"character_{stamp}_layers"
    if manifest.get("layers_dir") and Path(manifest["layers_dir"]).is_dir():
        shutil.copytree(manifest["layers_dir"], layers_dst, dirs_exist_ok=True)
    manifest_dst = od / f"character_{stamp}_manifest.json"
    manifest_dst.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "psd_path": str(psd_dst),
        "sheet_path": str(sheet_dst),
        "composite_path": str(comp_dst),
        "base_path": str(base_dst),
        "layers_dir": str(layers_dst) if layers_dst.is_dir() else None,
        "manifest_path": str(manifest_dst),
        "layer_count": manifest["layer_count"],
        "layers": [l["name"] for l in manifest["layers"]],
        "width": manifest["width"],
        "height": manifest["height"],
        "seed": sd,
        "flux_meta": flux_meta,
        "secs": round(time.time() - t0, 2),
    }


def live2d_expressions(base_image, expressions=None, out_dir=None, seed=None, lora="", best_of=1):
    """Generate an identity-locked Live2D expression reference sheet from a base character image using FLUX.2 ReferenceLatent."""
    import math, random
    from PIL import Image, ImageDraw, ImageFont

    base = Path(base_image)
    if not base.is_file():
        raise FileNotFoundError(f"Base character image not found: {base_image}")
    exprs = [e.strip() for e in (expressions or ["happy", "surprised", "blushing", "thinking"]) if e and e.strip()][:6]
    if not exprs:
        exprs = ["happy", "surprised", "blushing", "thinking"]

    t0 = time.time()
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**31 - 1)
    stamp = int(time.time() * 1000)
    od = Path(out_dir) if out_dir else base.parent
    od.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, expr in enumerate(exprs):
        desc = LIVE2D_EXPRESSION_PRESETS.get(expr.lower(), expr)
        p = (
            "Keep the EXACT same anime Live2D character, hairstyle, hair color, eye color, clothing, "
            "front-facing symmetrical pose, cel-shaded art style, framing, and solid pure white background. "
            f"Change ONLY the facial expression to: {desc}. No text, no watermark."
        )
        epath = od / f"expr_{stamp}_{idx}_{expr.lower().replace(' ', '_')[:20]}.png"
        saved, secs, meta = flux_generate(
            p, epath, width=1024, height=1024, seed=sd + idx, image=str(base), best_of=int(best_of or 1), lora=lora,
        )
        results.append({"expression": expr, "path": str(saved), "secs": round(secs, 2), "seed": meta["seed"]})

    # Stitch labelled contact sheet (Base + Expressions)
    tiles = [("Base (Neutral)", str(base))] + [(r["expression"].title(), r["path"]) for r in results]
    cols = 3 if len(tiles) >= 5 else 2
    rows = math.ceil(len(tiles) / cols)
    tw, th, hh = 512, 512, 34
    sheet = Image.new("RGB", (cols * tw, rows * (th + hh)), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    for i, (label, fpath) in enumerate(tiles):
        r, c = divmod(i, cols)
        ox, oy = c * tw, r * (th + hh)
        draw.rectangle([ox + 2, oy + 2, ox + tw - 3, oy + hh - 2], fill=(32, 36, 46))
        draw.text((ox + 12, oy + 6), label, fill=(230, 240, 255), font=font)
        im = Image.open(fpath).convert("RGB").resize((tw - 4, th - 4), Image.Resampling.LANCZOS)
        sheet.paste(im, (ox + 2, oy + hh + 2))
    sheet_path = od / f"expressions_{stamp}_sheet.png"
    sheet.save(sheet_path)

    return {
        "sheet_path": str(sheet_path),
        "expressions": results,
        "secs": round(time.time() - t0, 2),
    }


def live2d_mascot_outfit(
    prompt,
    outfit_id,
    label="",
    mascot="haru",
    color="",
    seed=None,
    lora="",
    edge_preserve=0.25,
    include_scarf=True,
    out_dir=None,
):
    """Restyle an existing LM-Runner Live2D mascot's UV texture atlas safely (zero re-rigging!) and register it in LM Chat."""
    import random, re
    from PIL import Image

    info = flux_models(family="flux2")
    if not info["ready"]:
        raise RuntimeError("FLUX.2 Klein models not ready.")

    slug = re.sub(r"[^a-z0-9\-]+", "-", str(outfit_id or "").lower()).strip("-")
    if not slug:
        slug = f"custom-{int(time.time())}"
    mkey = "haru2" if str(mascot or "").lower() in ("haru2", "blouse", "dress") else "haru"
    disp = str(label or "").strip() or slug.replace("-", " ").title()

    if mkey == "haru":
        base_atlas = MASCOT_DIR / "haru-full" / "outfits" / "office" / "texture_01.png"
        base_tex0 = MASCOT_DIR / "haru-full" / "outfits" / "office" / "texture_00.png"
        edit_mask = MASCOT_DIR / "haru-full" / "outfits" / "fabricmask_01.png"
        prot_mask = MASCOT_DIR / "haru-full" / "outfits" / "hairmask_01.png"
        dest_dir = MASCOT_DIR / "haru-full" / "outfits" / slug
        dest_atlas = dest_dir / "texture_01.png"
        full_id = slug
    else:
        base_atlas = MASCOT_DIR / "haru2" / "haru.1024" / "texture_02.png"
        base_tex0 = None
        edit_mask = MASCOT_DIR / "haru2" / "outfits" / "fabricmask_02.png"
        prot_mask = None
        dest_dir = MASCOT_DIR / "haru2" / "outfits" / slug
        dest_atlas = dest_dir / "texture_02.png"
        full_id = f"dress-{slug}" if not slug.startswith("dress-") else slug

    if not base_atlas.is_file():
        raise FileNotFoundError(f"Base mascot texture atlas missing: {base_atlas}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    if base_tex0 and base_tex0.is_file():
        shutil.copy(base_tex0, dest_dir / "texture_00.png")

    t0 = time.time()
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    stamp = int(time.time() * 1000)

    # Flatten base atlas onto pure white for FLUX.2 reference input (avoids dark premultiplied alpha fringes)
    im_rgba = Image.open(base_atlas).convert("RGBA")
    white_bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
    flat_ref = Image.alpha_composite(white_bg, im_rgba).convert("RGB")
    ref_in = COMFY_DIR / "input" / f"lmr_atlas_ref_{stamp}.png"
    flat_ref.save(ref_in)

    style_prompt = (
        "Live2D 2D texture atlas UV sprite sheet, keep EVERY garment piece in the EXACT same position, size, silhouette, "
        "and proportions on a clean solid white background. Do NOT move, merge, or add pieces. "
        f"Restyle all clothing fabric pieces into: {prompt}. Keep clean anime cel-shaded painting style."
    )

    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": style_prompt, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "ref_load": {"class_type": "LoadImage", "inputs": {"image": ref_in.name}},
        "ref_scale": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["ref_load", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1}},
        "ref_enc": {"class_type": "VAEEncode", "inputs": {"pixels": ["ref_scale", 0], "vae": ["3", 0]}},
        "ref_pos": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["ref_enc", 0]}},
        "ref_neg": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["ref_enc", 0]}},
        "ref_mp": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["ref_pos", 0], "reference_latents_method": "index_timestep_zero"}},
        "ref_mn": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["ref_neg", 0], "reference_latents_method": "index_timestep_zero"}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": sd}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "Flux2Scheduler", "inputs": {"steps": info["default_steps"], "width": 1024, "height": 1024}},
    }
    model_ref = ["1", 0]
    lora_dir = COMFY_DIR / "models" / "loras"
    if (lora or "").strip():
        for lidx, raw_l in enumerate(x.strip() for x in str(lora).split(",") if x.strip()):
            lname, lstrength = _split_lora_spec(raw_l, default=0.85, lo=-10.0, hi=10.0)
            if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                lname += ".safetensors"
            if (lora_dir / lname).is_file():
                ln = f"lora_{lidx}"
                wf[ln] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                model_ref = [ln, 0]

    wf["8"] = {"class_type": "CFGGuider", "inputs": {"model": model_ref, "positive": ["ref_mp", 0], "negative": ["ref_mn", 0], "cfg": info["default_cfg"]}}
    wf["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["8", 0], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["6", 0]}}
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}
    wf["13"] = {"class_type": "LocalAILive2DAtlasComposite", "inputs": {
        "base_atlas": ["ref_load", 0],
        "styled_atlas": ["12", 0],
        "base_rgba_path": str(base_atlas),
        "edit_mask_path": str(edit_mask) if (edit_mask and edit_mask.is_file()) else "",
        "protect_mask_path": str(prot_mask) if (prot_mask and prot_mask.is_file()) else "",
        "include_scarf": bool(include_scarf),
        "edge_preserve": float(edge_preserve),
        "save_rgba_path": str(dest_atlas),
    }}
    wf["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 1], "filename_prefix": f"live2d/outfit_{stamp}_cmp"}}

    imgs, _ = _run(wf, timeout=600)
    if not dest_atlas.is_file():
        raise RuntimeError("Atlas composite node did not write output texture")

    # Auto-sample swatch hex color from edited fabric pixels if caller didn't pass one (pure PIL)
    swatch = str(color or "").strip()
    if not re.match(r"^#[0-9a-fA-F]{6}$", swatch):
        out_im = Image.open(dest_atlas).convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR)
        em_im = (Image.open(edit_mask).convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR)
                 if (edit_mask and edit_mask.is_file()) else None)
        rs, gs, bs = [], [], []
        o_px = list(out_im.getdata())
        e_px = list(em_im.getdata()) if em_im else None
        for idx_p, (r, g, b, a) in enumerate(o_px):
            if a <= 200:
                continue
            if e_px is not None and e_px[idx_p][0] <= 128:
                continue
            rs.append(r); gs.append(g); bs.append(b)
        if rs:
            rs.sort(); gs.sort(); bs.sort()
            m = len(rs) // 2
            swatch = f"#{rs[m]:02x}{gs[m]:02x}{bs[m]:02x}"
        else:
            swatch = "#19e6ff"

    # Copy before/after comparison preview into workspace out_dir if requested
    compare_path = None
    if imgs:
        cmp_src = COMFY_DIR / "output" / imgs[0].get("subfolder", "") / imgs[0]["filename"]
        if cmp_src.is_file():
            od = Path(out_dir) if out_dir else dest_dir
            od.mkdir(parents=True, exist_ok=True)
            cmp_dst = od / f"outfit_{slug}_{stamp}_compare.png"
            shutil.copy(cmp_src, cmp_dst)
            compare_path = str(cmp_dst)

    # Register in custom-outfits.json so LM Chat shows it immediately in the Style drawer
    entry = {
        "id": full_id,
        "name": disp,
        "color": swatch,
        "model": mkey,
        "recolor": slug if mkey == "haru2" else None,
        "prompt": str(prompt),
        "created": int(time.time()),
    }
    existing = [x for x in live2d_custom_outfits() if x.get("id") != full_id]
    existing.append(entry)
    CUSTOM_OUTFITS_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    return {
        "outfit": entry,
        "atlas_path": str(dest_atlas),
        "compare_path": compare_path,
        "mascot": mkey,
        "seed": sd,
        "secs": round(time.time() - t0, 2),
    }


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "mesh":
    for swap in (False, True):
        g, p, s = views_to_mesh(sys.argv[2], Path(sys.argv[2]) / f"mesh_{'swapped' if swap else 'plain'}.glb", swap_sides=swap)
        print(f"{g.name}: {g.stat().st_size // 1024} KB in {s:.0f} s; previews {[x.name for x in p]}", flush=True)
    sys.exit(0)

if __name__ == "__main__":
    files, secs = multiview(sys.argv[1], sys.argv[2], seed=int(sys.argv[3]) if len(sys.argv) > 3 else 42)
    print(f"{len(files)} views in {secs:.0f} s:", ", ".join(f.name for f in files))
