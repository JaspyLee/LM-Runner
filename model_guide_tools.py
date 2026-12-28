"""Run-once CivitAI & sidecar metadata research tool for LM-Runner's ComfyUI Director.

Whenever a checkpoint or LoRA is first used (or requested from the UI / Agent tool),
this module:
  1) Reads local Stability Matrix / CivitAI sidecar metadata via comfy_tools.remote_sm_model_info()
  2) Queries the CivitAI API (following redirects seamlessly between civitai.com <-> civitai.red
     and falling back to the sibling host if one returns 403/404/451 or empty results)
  3) Extracts showcase image generation metadata (steps, CFG, sampler, CLIP skip, VAE, and
     exact <lora:name:weight> weights including negative / ±7 slider ranges)
  4) Synthesizes a concise, structured Markdown **Agent Instruction File** via the local LLM
     (with a deterministic metadata fallback if the LLM is offline)
  5) Caches the `.md` guide permanently under Documents\\LM-Runner\\JSON\\model_guides\\<cat>\\
     plus index.json so future renders load it from disk in <1 ms (and respects manual edits).
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
import lm_paths

GUIDES_DIR: Path = lm_paths.JSON_DIR / "model_guides"
INDEX_FILE: Path = GUIDES_DIR / "index.json"

_INDEX_LOCK = threading.Lock()
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}

_ALLOWED_HOSTS = ("civitai.com", "civitai.red")
_LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([+-]?\d*\.?\d+)(?::[^>]+)?>", re.I)
_URL_ID_RE = re.compile(r"https?://(?:www\.)?(civitai\.(?:com|red))/models/(\d+)(?:\?[^#]*?modelVersionId=(\d+))?", re.I)
_META_REFUSAL_RE = re.compile(
    r"^(?:i(?:'m| am)?\s+(?:sorry|unable|cannot|can't)|sorry[,.! ]|as an ai\b|"
    r"i\s+(?:cannot|can't|won't|will not)\s+(?:fulfill|generate|assist|comply|create|expand|write|provide))",
    re.I,
)


def _norm_cat(cat: str) -> str:
    c = str(cat or "").strip().lower()
    if c in ("checkpoint", "checkpoints", "ckpt", "model", "models"):
        return "checkpoints"
    if c in ("lora", "loras", "lycoris"):
        return "loras"
    return c or "loras"


def _norm_id(cat: str, model_id: str) -> str:
    s = str(model_id or "").strip().replace("\\", "/")
    if _norm_cat(cat) == "loras" and s.lower().startswith("lora/"):
        s = s[5:]
    return s.lstrip("/")


def _cache_key(cat: str, model_id: str) -> str:
    nc = _norm_cat(cat)
    nid = _norm_id(nc, model_id).lower()
    return f"{nc}::{nid}"


def _key_lock(ck: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        lk = _KEY_LOCKS.get(ck)
        if lk is None:
            lk = threading.Lock()
            _KEY_LOCKS[ck] = lk
        return lk


def _guide_slug(cat: str, model_id: str) -> str:
    nid = _norm_id(cat, model_id)
    stem = Path(nid).stem
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")[:56] or "model"
    h = hashlib.sha1(_cache_key(cat, model_id).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{safe}__{h}"


def _guide_path(cat: str, model_id: str) -> Path:
    nc = _norm_cat(cat)
    return GUIDES_DIR / nc / f"{_guide_slug(nc, model_id)}.md"


def _load_index() -> dict[str, Any]:
    try:
        if INDEX_FILE.is_file():
            d = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {}


def _save_index(idx: dict[str, Any]) -> None:
    try:
        GUIDES_DIR.mkdir(parents=True, exist_ok=True)
        tmp = INDEX_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(INDEX_FILE)
    except Exception:
        pass


def _strip_html(raw_html: Any) -> str:
    if not raw_html:
        return ""
    s = re.sub(r"<\s*br\s*/?>", "\n", str(raw_html), flags=re.I)
    s = re.sub(r"</\s*(?:p|div|li|h[1-6]|tr)\s*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = _html.unescape(s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _is_civitai_host(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return any(host == h or host.endswith("." + h) for h in _ALLOWED_HOSTS)
    except Exception:
        return False


class _CivitaiRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow 301/302/303/307/308 redirects across civitai.com and civitai.red."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        if not _is_civitai_host(abs_url):
            raise urllib.error.HTTPError(abs_url, code, f"Blocked non-CivitAI redirect: {abs_url}", headers, fp)
        new_req = urllib.request.Request(abs_url, headers={"User-Agent": "LM-Runner/1.0", "Accept": "application/json"})
        return new_req


_CIVITAI_OPENER = urllib.request.build_opener(_CivitaiRedirectHandler)


def _civitai_api_get(path_and_query: str, prefer_red: bool = False, timeout: float = 10.0) -> tuple[dict | None, str, str]:
    """Query CivitAI REST API with automatic civitai.com <-> civitai.red redirect & fallback.
    Returns (json_dict_or_None, final_url, status_note)."""
    p = "/" + str(path_and_query or "").lstrip("/")
    hosts = ("civitai.red", "civitai.com") if prefer_red else ("civitai.com", "civitai.red")
    last_err = ""
    for host in hosts:
        url = f"https://{host}{p}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LM-Runner/1.0", "Accept": "application/json"})
            with _CIVITAI_OPENER.open(req, timeout=timeout) as r:
                final_url = r.geturl() or url
                raw = r.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
                data = json.loads(raw)
                # On search queries, if primary host returned empty items, try sibling host too
                if isinstance(data, dict) and "items" in data and not data.get("items") and host != hosts[-1]:
                    last_err = f"empty on {host}"
                    continue
                if isinstance(data, dict):
                    return data, final_url, "ok"
        except urllib.error.HTTPError as he:
            if he.code in (403, 404, 429, 451, 502, 503):
                last_err = f"HTTP {he.code} on {host}"
                if host != hosts[-1]:
                    continue
                if he.code in (403, 451):
                    return None, url, "blocked_or_offline"
            else:
                last_err = f"HTTP {he.code} on {host}"
        except Exception as e:
            last_err = f"{type(e).__name__} on {host}: {e}"
    return None, "", last_err or "blocked_or_offline"


def _extract_ids_and_hash(sidecar: dict[str, Any]) -> tuple[int | None, int | None, str, bool]:
    """Extract (model_id, version_id, sha256, prefer_red) from sidecar metadata."""
    mid: int | None = None
    vid: int | None = None
    sha256 = ""
    prefer_red = False

    curl = str(sidecar.get("civitai_url") or "")
    m = _URL_ID_RE.search(curl)
    if m:
        if "civitai.red" in m.group(1).lower():
            prefer_red = True
        try:
            mid = int(m.group(2))
        except Exception:
            pass
        if m.group(3):
            try:
                vid = int(m.group(3))
            except Exception:
                pass

    raw_map = sidecar.get("raw") if isinstance(sidecar.get("raw"), dict) else {}
    for _, obj in raw_map.items():
        if not isinstance(obj, dict):
            continue
        if obj.get("nsfw") or obj.get("IsNsfw") or obj.get("Nsfw"):
            prefer_red = True
        m_sub = obj.get("model") if isinstance(obj.get("model"), dict) else {}
        if m_sub.get("nsfw"):
            prefer_red = True
        if mid is None:
            for k in ("ModelId", "modelId", "CivitaiModelId"):
                val = obj.get(k)
                if val is not None and str(val).isdigit():
                    mid = int(val)
                    break
        if vid is None:
            for k in ("VersionId", "modelVersionId", "CivitaiVersionId"):
                val = obj.get(k)
                if val is not None and str(val).isdigit():
                    vid = int(val)
                    break
            if vid is None and m_sub and str(obj.get("id") or "").isdigit():
                vid = int(obj["id"])
        if not sha256:
            for k in ("SHA256", "sha256", "Sha256"):
                val = obj.get(k)
                if isinstance(val, str) and len(val.strip()) == 64:
                    sha256 = val.strip().upper()
                    break
            if not sha256 and isinstance(obj.get("hashes"), dict):
                h_val = obj["hashes"].get("SHA256") or obj["hashes"].get("sha256")
                if isinstance(h_val, str) and len(h_val.strip()) == 64:
                    sha256 = h_val.strip().upper()
            if not sha256 and isinstance(obj.get("files"), list):
                for fi in obj["files"]:
                    if isinstance(fi, dict) and isinstance(fi.get("hashes"), dict):
                        hv = fi["hashes"].get("SHA256") or fi["hashes"].get("sha256")
                        if isinstance(hv, str) and len(hv.strip()) == 64:
                            sha256 = hv.strip().upper()
                            break
    return mid, vid, sha256, prefer_red


def _clean_query_stem(model_id: str) -> str:
    stem = Path(str(model_id).replace("\\", "/")).stem
    stem = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", stem)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\b(?:v\d+(?:\.\d+)?|fp16|fp8|bf16|sdxl|ilxl|ill|pony|noob|lora|ckpt|safetensors|\d{6,})\b", " ", stem, flags=re.I)
    stem = re.sub(r"\s{2,}", " ", stem).strip()
    return stem or Path(str(model_id)).stem


def _lookup_civitai_model(cat: str, model_id: str, sidecar: dict[str, Any]) -> dict[str, Any]:
    """Resolve full CivitAI model + version data, honoring civitai.com <-> civitai.red."""
    nc = _norm_cat(cat)
    mid, vid, sha256, prefer_red = _extract_ids_and_hash(sidecar)
    if not prefer_red:
        low_id = str(model_id).lower()
        if any(k in low_id for k in ("nsfw", "genital", "vulva", "penis", "sex", "nude", "hentai", "erotic", "blowjob", "anal", "pussy", "cum", "breast")):
            prefer_red = True

    model_data: dict[str, Any] | None = None
    ver_data: dict[str, Any] | None = None
    served_host = ""
    status_note = ""

    if vid:
        ver_data, f_url, status_note = _civitai_api_get(f"/api/v1/model-versions/{vid}", prefer_red=prefer_red)
        if f_url and "civitai.red" in f_url.lower():
            served_host = "civitai.red"
        elif f_url:
            served_host = "civitai.com"
        if isinstance(ver_data, dict) and mid is None and str(ver_data.get("modelId") or "").isdigit():
            mid = int(ver_data["modelId"])

    if mid:
        model_data, f_url, st2 = _civitai_api_get(f"/api/v1/models/{mid}", prefer_red=(prefer_red or served_host == "civitai.red"))
        if st2 != "ok" and not status_note:
            status_note = st2
        if f_url and "civitai.red" in f_url.lower():
            served_host = "civitai.red"
        elif f_url and not served_host:
            served_host = "civitai.com"
        if isinstance(model_data, dict) and ver_data is None:
            mvs = model_data.get("modelVersions") or []
            if vid:
                ver_data = next((v for v in mvs if v.get("id") == vid), mvs[0] if mvs else None)
            elif mvs:
                ver_data = mvs[0]
                if str(ver_data.get("id") or "").isdigit():
                    vid = int(ver_data["id"])

    if model_data is None and ver_data is None and sha256:
        ver_data, f_url, status_note = _civitai_api_get(f"/api/v1/model-versions/by-hash/{sha256}", prefer_red=prefer_red)
        if f_url and "civitai.red" in f_url.lower():
            served_host = "civitai.red"
        if isinstance(ver_data, dict) and str(ver_data.get("modelId") or "").isdigit():
            mid = int(ver_data["modelId"])
            if str(ver_data.get("id") or "").isdigit():
                vid = int(ver_data["id"])
            model_data, f2, _ = _civitai_api_get(f"/api/v1/models/{mid}", prefer_red=(prefer_red or served_host == "civitai.red"))
            if f2 and "civitai.red" in f2.lower():
                served_host = "civitai.red"

    if model_data is None and ver_data is None:
        q = _clean_query_stem(model_id)
        ctype = "LORA" if nc == "loras" else "Checkpoint"
        qs = urllib.parse.urlencode({"query": q, "nsfw": "true", "limit": "6", "types": ctype})
        sdata, f_url, status_note = _civitai_api_get(f"/api/v1/models?{qs}", prefer_red=prefer_red)
        if f_url and "civitai.red" in f_url.lower():
            served_host = "civitai.red"
        items = (sdata or {}).get("items") or []
        q_toks = set(re.findall(r"[a-z0-9]{2,}", q.lower()))
        best_item = None
        best_score = -1
        for it in items:
            if not isinstance(it, dict):
                continue
            it_name = str(it.get("name") or "")
            it_toks = set(re.findall(r"[a-z0-9]{2,}", it_name.lower()))
            overlap = len(q_toks & it_toks)
            score = overlap * 10 - abs(len(it_toks) - len(q_toks))
            if score > best_score:
                best_score = score
                best_item = it
        if best_item and best_score >= 0:
            model_data = best_item
            if str(best_item.get("id") or "").isdigit():
                mid = int(best_item["id"])
            mvs = best_item.get("modelVersions") or []
            if mvs:
                ver_data = mvs[0]
                if str(ver_data.get("id") or "").isdigit():
                    vid = int(ver_data["id"])
                # Fetch full version payload to capture showcase image generation metas
                if vid:
                    vfull, vf_url, _ = _civitai_api_get(f"/api/v1/model-versions/{vid}", prefer_red=(prefer_red or bool(best_item.get("nsfw"))))
                    if isinstance(vfull, dict):
                        ver_data = vfull
                        if vf_url and "civitai.red" in vf_url.lower():
                            served_host = "civitai.red"

    is_nsfw = bool(
        (isinstance(model_data, dict) and model_data.get("nsfw"))
        or (isinstance(ver_data, dict) and isinstance(ver_data.get("model"), dict) and ver_data["model"].get("nsfw"))
        or prefer_red
        or served_host == "civitai.red"
    )
    canonical_host = "civitai.red" if is_nsfw else (served_host or "civitai.com")
    canonical_url = ""
    if mid:
        canonical_url = f"https://{canonical_host}/models/{mid}" + (f"?modelVersionId={vid}" if vid else "")
    elif sidecar.get("civitai_url"):
        canonical_url = str(sidecar["civitai_url"])
        if is_nsfw:
            canonical_url = re.sub(r"https?://(?:www\.)?civitai\.com/", "https://civitai.red/", canonical_url, flags=re.I)

    return {
        "model": model_data or {},
        "version": ver_data or {},
        "model_id": mid,
        "version_id": vid,
        "is_nsfw": is_nsfw,
        "canonical_host": canonical_host,
        "canonical_url": canonical_url,
        "status": status_note or ("ok" if (model_data or ver_data) else "not_found"),
    }


def _extract_showcase_stats(cat: str, model_id: str, ver_data: dict[str, Any]) -> dict[str, Any]:
    """Parse up to 6 showcase image metadata blocks from CivitAI for empirical settings & LoRA weights."""
    imgs = (ver_data or {}).get("images") or []
    stem_low = Path(str(model_id).replace("\\", "/")).stem.lower()
    stem_toks = {t for t in re.findall(r"[a-z0-9]{3,}", stem_low) if t not in ("safetensors", "lora", "ckpt", "sdxl", "ill")}

    cfgs: list[float] = []
    steps_list: list[int] = []
    samplers: list[str] = []
    clip_skips: list[int] = []
    vaes: list[str] = []
    lora_weights: list[float] = []
    neg_samples: list[str] = []
    checked = 0

    for im in imgs:
        if checked >= 6:
            break
        if not isinstance(im, dict):
            continue
        meta = im.get("meta")
        if not isinstance(meta, dict) or not meta:
            continue
        checked += 1
        if meta.get("cfgScale") is not None:
            try:
                cfgs.append(float(meta["cfgScale"]))
            except Exception:
                pass
        if meta.get("steps") is not None:
            try:
                steps_list.append(int(round(float(meta["steps"]))))
            except Exception:
                pass
        if meta.get("sampler"):
            samplers.append(str(meta["sampler"]).strip())
        if meta.get("clipSkip") is not None:
            try:
                cs = int(round(float(meta["clipSkip"])))
                clip_skips.append(-abs(cs) if cs != 0 else -2)
            except Exception:
                pass
        if meta.get("vae") or meta.get("vaes"):
            vv = meta.get("vae") or meta.get("vaes")
            if isinstance(vv, list) and vv:
                vaes.append(str(vv[0]).strip())
            elif isinstance(vv, str) and vv.strip():
                vaes.append(vv.strip())
        if meta.get("negativePrompt"):
            ns = str(meta["negativePrompt"]).strip()
            if ns and len(neg_samples) < 2:
                neg_samples.append(ns[:220])

        # Extract LoRA weights matching this model from prompt tags and resource arrays
        if _norm_cat(cat) == "loras":
            prompt_txt = str(meta.get("prompt") or "")
            for lm in _LORA_TAG_RE.finditer(prompt_txt):
                ln, lw = lm.group(1).strip().lower(), lm.group(2).strip()
                ltoks = set(re.findall(r"[a-z0-9]{3,}", ln))
                if ln == stem_low or stem_low in ln or ln in stem_low or (stem_toks and len(stem_toks & ltoks) >= max(1, min(2, len(stem_toks)))):
                    try:
                        lora_weights.append(round(float(lw), 3))
                    except Exception:
                        pass
            for rk in ("resources", "civitaiResources"):
                rlist = meta.get(rk)
                if not isinstance(rlist, list):
                    continue
                for r_it in rlist:
                    if not isinstance(r_it, dict):
                        continue
                    rt = str(r_it.get("type") or "").lower()
                    if rt and "lora" not in rt and "lycoris" not in rt:
                        continue
                    w_val = r_it.get("weight")
                    r_name = str(r_it.get("name") or "").lower()
                    r_vid = r_it.get("modelVersionId")
                    if w_val is None:
                        continue
                    if (
                        (ver_data.get("id") and r_vid == ver_data.get("id"))
                        or (r_name and (r_name in stem_low or stem_low in r_name))
                        or (not r_name and r_vid is None and len(rlist) == 1)
                    ):
                        try:
                            lora_weights.append(round(float(w_val), 3))
                        except Exception:
                            pass

    def _mode(arr):
        if not arr:
            return None
        counts: dict[Any, int] = {}
        for x in arr:
            counts[x] = counts.get(x, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    return {
        "samples": checked,
        "cfg_values": cfgs,
        "cfg_mode": round(sum(cfgs) / len(cfgs), 2) if cfgs else None,
        "steps_values": steps_list,
        "steps_mode": int(round(sum(steps_list) / len(steps_list))) if steps_list else None,
        "sampler_mode": _mode(samplers),
        "clip_skip_mode": _mode(clip_skips),
        "vaes": list(dict.fromkeys(vaes))[:3],
        "lora_weights": lora_weights,
        "neg_samples": neg_samples,
    }


def _synthesize_with_llm(
    cat: str,
    model_id: str,
    raw_info: dict[str, Any],
    stats: dict[str, Any],
    llm_base: str = "http://127.0.0.1:8080/v1",
) -> dict[str, Any] | None:
    """Ask the local LLM once to distill CivitAI + sidecar + showcase metadata into a Director guide JSON."""
    sys_msg = (
        "You create concise, factual agent instruction profiles for a ComfyUI Creative Director.\n"
        "Using ONLY the provided CivitAI API description, sidecar metadata, and showcase generation stats,\n"
        "output ONE compact JSON object (no markdown fences, no commentary) with keys:\n"
        "- title (string)\n"
        "- base_model (string, e.g. 'Illustrious', 'Pony', 'SDXL 1.0', 'NoobAI')\n"
        "- trigger_words (array of strings, exact activation tags — empty if none)\n"
        "- weight_min (number or null; allow negative down to -10 for slider/trait-inversion LoRAs)\n"
        "- weight_recommended (number or null)\n"
        "- weight_max (number or null; allow up to +10 for slider LoRAs)\n"
        "- weight_notes (short string explaining recommended weights / negative slider behavior)\n"
        "- recommended_sampler (string, e.g. 'euler_ancestral', 'dpmpp_2m_sde', or '')\n"
        "- recommended_scheduler (string, e.g. 'normal', 'karras', or '')\n"
        "- recommended_steps (int or null)\n"
        "- recommended_cfg (number or null)\n"
        "- recommended_clip_skip (int or null, -1 or -2)\n"
        "- recommended_vae (string or '')\n"
        "- best_practices (array of 3-6 crisp actionable bullet strings)\n"
        "- pitfalls (array of 1-4 short warnings/things to avoid)\n"
        "- director_brief (single compact line <= 280 chars summarizing triggers, weights, and key settings)\n"
    )
    user_payload = {
        "category": _norm_cat(cat),
        "model_id": model_id,
        "title": raw_info.get("title"),
        "version": raw_info.get("version"),
        "base_model": raw_info.get("base_model"),
        "trained_words": raw_info.get("trained_words") or [],
        "preferred_weight": raw_info.get("preferred_weight"),
        "tags": (raw_info.get("tags") or [])[:12],
        "description": (raw_info.get("description") or "")[:3600],
        "version_description": (raw_info.get("version_description") or "")[:1600],
        "notes": (raw_info.get("notes") or "")[:900],
        "showcase_stats": stats,
    }
    user_msg = json.dumps(user_payload, ensure_ascii=False)
    for base in (llm_base, "http://127.0.0.1:8000/api/v1"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=2.5) as mr:
                mid = ((json.load(mr).get("data") or [{}])[0]).get("id") or "local"
            payload = json.dumps({
                "model": mid,
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                "temperature": 0.2,
                "max_tokens": 900,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=35) as cr:
                txt = (((json.load(cr).get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
            i = txt.find("{")
            if i < 0:
                continue
            obj, _ = json.JSONDecoder().raw_decode(txt[i:])
            if isinstance(obj, dict) and not _META_REFUSAL_RE.match(str(obj.get("director_brief") or "")):
                return obj
        except Exception:
            continue
    return None


def _build_fallback_profile(cat: str, model_id: str, raw_info: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any]:
    nc = _norm_cat(cat)
    lw = stats.get("lora_weights") or []
    pref_w = raw_info.get("preferred_weight")
    w_rec = pref_w if pref_w is not None else (round(sum(lw) / len(lw), 2) if lw else (0.8 if nc == "loras" else None))
    w_min = min(lw) if lw else (-1.0 if nc == "loras" and "slider" in model_id.lower() else (0.4 if nc == "loras" else None))
    w_max = max(lw) if lw else (1.0 if nc == "loras" else None)
    tws = raw_info.get("trained_words") or []
    bp = []
    if tws:
        bp.append("Include trigger words: " + ", ".join(tws[:6]))
    if nc == "loras" and w_rec is not None:
        bp.append(f"Start around LoRA strength {w_rec:g} (observed range: {w_min}..{w_max}).")
    if stats.get("sampler_mode"):
        bp.append(f"Showcase images commonly use sampler `{stats['sampler_mode']}`.")
    if stats.get("steps_mode") and stats.get("cfg_mode"):
        bp.append(f"Showcase average: ~{stats['steps_mode']} steps at CFG {stats['cfg_mode']}.")
    if raw_info.get("description"):
        first_ln = raw_info["description"].splitlines()[0].strip()
        if first_ln:
            bp.append(first_ln[:180])
    if not bp:
        bp.append("Follow base model conventions and inspect generated output to tune weight.")
    parts = [f"{raw_info.get('title') or Path(model_id).stem}"]
    if raw_info.get("base_model"):
        parts.append(f"[{raw_info['base_model']}]")
    if tws:
        parts.append("triggers: " + ", ".join(tws[:4]))
    if nc == "loras" and w_rec is not None:
        parts.append(f"weight ~{w_rec:g} ({w_min}..{w_max})")
    if stats.get("steps_mode"):
        parts.append(f"{stats['steps_mode']}st")
    if stats.get("cfg_mode"):
        parts.append(f"CFG {stats['cfg_mode']}")
    return {
        "title": raw_info.get("title") or Path(model_id).stem,
        "base_model": raw_info.get("base_model") or "",
        "trigger_words": tws[:16],
        "weight_min": w_min,
        "weight_recommended": w_rec,
        "weight_max": w_max,
        "weight_notes": ("Observed in showcase images: " + ", ".join(f"{x:g}" for x in lw)) if lw else "",
        "recommended_sampler": str(stats.get("sampler_mode") or ""),
        "recommended_scheduler": "",
        "recommended_steps": stats.get("steps_mode"),
        "recommended_cfg": stats.get("cfg_mode"),
        "recommended_clip_skip": stats.get("clip_skip_mode"),
        "recommended_vae": (stats.get("vaes") or [""])[0],
        "best_practices": bp,
        "pitfalls": [],
        "director_brief": " · ".join(parts)[:300],
    }


def _render_markdown(cat: str, model_id: str, prof: dict[str, Any], civ: dict[str, Any], stats: dict[str, Any], synthesized_by: str) -> str:
    nc = _norm_cat(cat)
    title = str(prof.get("title") or Path(model_id).stem).strip()
    c_url = str(civ.get("canonical_url") or "")
    host = str(civ.get("canonical_host") or "civitai.com")
    nsfw = bool(civ.get("is_nsfw"))
    tws = [str(w).strip() for w in (prof.get("trigger_words") or []) if str(w).strip()]
    now_iso = time.strftime("%Y-%m-%d %H:%M:%S")

    fm = [
        "---",
        f"model_id: {json.dumps(model_id)}",
        f"category: {nc}",
        f"title: {json.dumps(title)}",
        f"base_model: {json.dumps(str(prof.get('base_model') or ''))}",
        f"nsfw: {'true' if nsfw else 'false'}",
        f"source_host: {host}",
        f"civitai_url: {json.dumps(c_url)}",
        f"updated: {json.dumps(now_iso)}",
        f"synthesized_by: {synthesized_by}",
        "---",
        "",
        f"# {title} — Director Instruction Guide",
        "",
        f"> **Brief:** {str(prof.get('director_brief') or '').strip()}",
        "",
        "## Trigger Words",
    ]
    if tws:
        fm.append(", ".join(f"`{w}`" for w in tws))
    else:
        fm.append("_None listed — prompt naturally._")
    fm.append("")

    if nc == "loras":
        fm.extend([
            "## Recommended Weights",
            f"- **Range:** `{prof.get('weight_min')}` → `{prof.get('weight_max')}` (negative weights supported up to `±10`)",
            f"- **Recommended:** `{prof.get('weight_recommended')}`",
        ])
        if prof.get("weight_notes"):
            fm.append(f"- **Notes:** {prof['weight_notes']}")
        fm.append("")

    fm.append("## Recommended Pipeline Settings")
    settings_rows = [
        ("Sampler", prof.get("recommended_sampler")),
        ("Scheduler", prof.get("recommended_scheduler")),
        ("Steps", prof.get("recommended_steps")),
        ("CFG", prof.get("recommended_cfg")),
        ("CLIP Skip", prof.get("recommended_clip_skip")),
        ("VAE", prof.get("recommended_vae")),
    ]
    added_s = False
    for k, v in settings_rows:
        if v not in (None, "", []):
            fm.append(f"- **{k}:** `{v}`")
            added_s = True
    if not added_s:
        fm.append("- _Use base checkpoint defaults._")
    fm.append("")

    bps = [str(x).strip() for x in (prof.get("best_practices") or []) if str(x).strip()]
    if bps:
        fm.append("## Best Practices")
        for b in bps:
            fm.append(f"- {b}")
        fm.append("")

    pits = [str(x).strip() for x in (prof.get("pitfalls") or []) if str(x).strip()]
    if pits:
        fm.append("## Pitfalls / Avoid")
        for p in pits:
            fm.append(f"- {p}")
        fm.append("")

    if stats.get("samples"):
        fm.extend([
            "## Showcase Evidence",
            f"- Parsed **{stats['samples']}** showcase image meta blocks from `{host}`.",
        ])
        if stats.get("lora_weights"):
            fm.append("- Observed LoRA weights: " + ", ".join(f"`{w:g}`" for w in stats["lora_weights"]))
        if stats.get("steps_values"):
            fm.append("- Observed steps: " + ", ".join(f"`{x}`" for x in stats["steps_values"]))
        if stats.get("cfg_values"):
            fm.append("- Observed CFG: " + ", ".join(f"`{x:g}`" for x in stats["cfg_values"]))
        if stats.get("vaes"):
            fm.append("- Observed VAEs: " + ", ".join(f"`{x}`" for x in stats["vaes"]))
        fm.append("")

    fm.append("## Source")
    if c_url:
        lbl = "CivitAI Red" if "civitai.red" in c_url.lower() else "CivitAI"
        fm.append(f"- {lbl}: [{c_url}]({c_url})")
    fm.append(f"- Local ID: `{model_id}`")
    fm.append(f"- Fetch status: `{civ.get('status') or 'local_only'}`")
    return "\n".join(fm).strip() + "\n"


def _read_entry_with_md(entry: dict[str, Any]) -> dict[str, Any] | None:
    p = Path(str(entry.get("md_path") or ""))
    if not p.is_file():
        return None
    md_txt = p.read_text(encoding="utf-8", errors="replace")
    out = dict(entry)
    out["markdown"] = md_txt
    # Respect manual user edits to the .md file by reflecting its live Brief line if edited
    try:
        mt = p.stat().st_mtime
        if entry.get("md_mtime") and abs(mt - float(entry["md_mtime"])) > 1.0:
            bm = re.search(r"^>\s*\*\*Brief:\*\*\s*(.+)$", md_txt, re.M)
            if bm:
                out["director_brief"] = bm.group(1).strip()[:320]
    except Exception:
        pass
    return out


def has_guide(cat: str, model_id: str) -> bool:
    nc = _norm_cat(cat)
    p = _guide_path(nc, model_id)
    return p.is_file()


def get_cached_guide(cat: str, model_id: str) -> dict[str, Any] | None:
    ck = _cache_key(cat, model_id)
    with _INDEX_LOCK:
        idx = _load_index()
        ent = idx.get(ck)
    if isinstance(ent, dict):
        loaded = _read_entry_with_md(ent)
        if loaded is not None:
            loaded["cached"] = True
            return loaded
    # Fallback if .md exists on disk without index entry
    p = _guide_path(cat, model_id)
    if p.is_file():
        md_txt = p.read_text(encoding="utf-8", errors="replace")
        bm = re.search(r"^>\s*\*\*Brief:\*\*\s*(.+)$", md_txt, re.M)
        return {
            "ok": True,
            "cat": _norm_cat(cat),
            "id": model_id,
            "md_path": str(p),
            "markdown": md_txt,
            "director_brief": bm.group(1).strip()[:320] if bm else Path(model_id).stem,
            "cached": True,
        }
    return None


def get_cached_briefs(cat: str, model_ids: list[str], max_items: int = 10) -> list[str]:
    """Pure disk read (<1 ms): return concise Director brief lines for already-researched models."""
    nc = _norm_cat(cat)
    with _INDEX_LOCK:
        idx = _load_index()
    lines: list[str] = []
    seen = set()
    for mid in (model_ids or []):
        if len(lines) >= max_items:
            break
        ck = _cache_key(nc, mid)
        if ck in seen:
            continue
        ent = idx.get(ck)
        if not isinstance(ent, dict):
            continue
        brief = str(ent.get("director_brief") or "").strip()
        if not brief:
            continue
        seen.add(ck)
        tag = "CKPT" if nc == "checkpoints" else "LoRA"
        lines.append(f"- [{tag}] `{mid}`: {brief}")
    return lines


def list_guides() -> dict[str, Any]:
    with _INDEX_LOCK:
        idx = _load_index()
    items = []
    for ck, ent in sorted(idx.items(), key=lambda kv: str(kv[1].get("updated_at") or ""), reverse=True):
        if isinstance(ent, dict):
            items.append({
                "key": ck,
                "cat": ent.get("cat"),
                "id": ent.get("id"),
                "title": ent.get("title"),
                "base_model": ent.get("base_model"),
                "civitai_url": ent.get("civitai_url"),
                "nsfw": bool(ent.get("nsfw")),
                "director_brief": ent.get("director_brief"),
                "md_path": ent.get("md_path"),
                "updated_at": ent.get("updated_at"),
            })
    return {"ok": True, "count": len(items), "dir": str(GUIDES_DIR), "items": items}


def ensure_model_guide(
    cat: str,
    model_id: str,
    force: bool = False,
    llm_base: str = "http://127.0.0.1:8080/v1",
) -> dict[str, Any]:
    """Run-once research: return cached guide immediately unless force=True; otherwise fetch
    local sidecar + CivitAI (handling civitai.com <-> civitai.red), synthesize Markdown guide,
    and persist to Documents\\LM-Runner\\JSON\\model_guides\\<cat>\\."""
    nc = _norm_cat(cat)
    nid = str(model_id or "").strip()
    if not nid:
        return {"ok": False, "error": "Provide a model_id"}
    if not force:
        cached = get_cached_guide(nc, nid)
        if cached is not None:
            return cached

    ck = _cache_key(nc, nid)
    with _key_lock(ck):
        if not force:
            cached = get_cached_guide(nc, nid)
            if cached is not None:
                return cached

        import comfy_tools
        sidecar: dict[str, Any] = {}
        try:
            sidecar = comfy_tools.remote_sm_model_info(nc, nid) or {}
        except Exception:
            sidecar = {}

        civ = _lookup_civitai_model(nc, nid, sidecar)
        m_obj = civ.get("model") or {}
        v_obj = civ.get("version") or {}
        stats = _extract_showcase_stats(nc, nid, v_obj)

        # Merge sidecar + CivitAI API fields
        tws: list[str] = []
        tw_seen: set[str] = set()
        for src_list in (v_obj.get("trainedWords") or [], sidecar.get("trained_words") or []):
            for raw_w in src_list:
                for part in str(raw_w).split(","):
                    w = part.strip()
                    if w and w.lower() not in tw_seen:
                        tw_seen.add(w.lower())
                        tws.append(w)

        tags: list[str] = []
        t_seen: set[str] = set()
        for src_t in (m_obj.get("tags") or [], sidecar.get("tags") or []):
            for tg in src_t:
                ts = str(tg or "").strip()
                if ts and ts.lower() not in t_seen:
                    t_seen.add(ts.lower())
                    tags.append(ts)

        raw_info = {
            "title": str(m_obj.get("name") or sidecar.get("title") or Path(nid).stem).strip(),
            "version": str(v_obj.get("name") or sidecar.get("version") or "").strip(),
            "base_model": str(v_obj.get("baseModel") or sidecar.get("base_model") or "").strip(),
            "trained_words": tws,
            "preferred_weight": sidecar.get("preferred_weight"),
            "tags": tags,
            "description": _strip_html(m_obj.get("description")) or str(sidecar.get("description") or ""),
            "version_description": _strip_html(v_obj.get("description")),
            "notes": str(sidecar.get("notes") or ""),
        }

        llm_prof = _synthesize_with_llm(nc, nid, raw_info, stats, llm_base=llm_base)
        if llm_prof:
            prof = _build_fallback_profile(nc, nid, raw_info, stats)
            for k, v in llm_prof.items():
                if v not in (None, "", []):
                    prof[k] = v
            synthesized_by = "llm"
        else:
            prof = _build_fallback_profile(nc, nid, raw_info, stats)
            synthesized_by = "metadata_fallback"

        md_text = _render_markdown(nc, nid, prof, civ, stats, synthesized_by)
        md_path = _guide_path(nc, nid)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = md_path.with_suffix(".md.tmp")
        tmp_md.write_text(md_text, encoding="utf-8")
        tmp_md.replace(md_path)

        entry = {
            "ok": True,
            "key": ck,
            "cat": nc,
            "id": nid,
            "title": str(prof.get("title") or raw_info["title"]),
            "base_model": str(prof.get("base_model") or raw_info["base_model"]),
            "trigger_words": prof.get("trigger_words") or tws,
            "weight_min": prof.get("weight_min"),
            "weight_recommended": prof.get("weight_recommended"),
            "weight_max": prof.get("weight_max"),
            "weight_notes": str(prof.get("weight_notes") or ""),
            "recommended_sampler": str(prof.get("recommended_sampler") or ""),
            "recommended_scheduler": str(prof.get("recommended_scheduler") or ""),
            "recommended_steps": prof.get("recommended_steps"),
            "recommended_cfg": prof.get("recommended_cfg"),
            "recommended_clip_skip": prof.get("recommended_clip_skip"),
            "recommended_vae": str(prof.get("recommended_vae") or ""),
            "director_brief": str(prof.get("director_brief") or "").strip()[:320],
            "civitai_url": civ.get("canonical_url") or "",
            "source_host": civ.get("canonical_host") or "civitai.com",
            "nsfw": bool(civ.get("is_nsfw")),
            "status": civ.get("status") or "ok",
            "synthesized_by": synthesized_by,
            "md_path": str(md_path),
            "md_mtime": md_path.stat().st_mtime,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with _INDEX_LOCK:
            idx = _load_index()
            idx[ck] = entry
            _save_index(idx)
        out = dict(entry)
        out["markdown"] = md_text
        out["cached"] = False
        return out


async def research_civitai_model(category: str, model_id: str, refresh: bool = False) -> str:
    """Research a checkpoint or LoRA on CivitAI (respecting civitai.red redirects for NSFW models)
    and create/return its cached Markdown Director instruction guide."""
    import asyncio
    res = await asyncio.to_thread(ensure_model_guide, category, model_id, bool(refresh))
    if not res.get("ok"):
        return f"Failed to research model guide: {res.get('error') or 'unknown error'}"
    hdr = f"[{'CACHED' if res.get('cached') else 'NEW'} GUIDE] {res.get('md_path')}\n"
    return hdr + str(res.get("markdown") or "")


TOOLS = {"research_civitai_model": research_civitai_model}
ALLOWED = {"research_civitai_model": {"category", "model_id", "refresh"}}
