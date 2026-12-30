"""CivitAI ComfyUI Workflow Search, Downloader, Compatibility Auditor & Wiring Family Importer.

Supports how CivitAI shares & manages ComfyUI layouts:
  1) Dedicated `Workflows` model catalog (`GET /api/v1/models?types=Workflows`) across
     `civitai.com` <-> `civitai.red` with automatic redirect & fallback.
  2) Multi-format downloads:
       - Standalone `.json` (UI LiteGraph OR API prompt format, including ComfyUI v1.16+ subgraphs)
       - `.zip` workflow packs containing multiple `.json` (or workflow-in-PNG) files
       - Showcase `.png` / `.webp` images with embedded `workflow` / `prompt` metadata chunks
  3) Live compatibility auditing against the RTX 5070 Ti (or local) ComfyUI `/object_info` node registry.
  4) Automatic semantic extraction into LM-Runner's native Image Wiring Family config schema
     (`wiring_families.py`), while saving the original raw ComfyUI `.json` for 1-click export.
  5) Director & LLM tool wrappers (`TOOLS` / `ALLOWED`) so the Director can search, download,
     audit, and reuse CivitAI workflows on demand.
"""

from __future__ import annotations

import html as _html
import io
import ipaddress
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import wiring_families

_API_HOSTS = ("civitai.com", "civitai.red")
_DL_ALLOWED_SUFFIXES = (
    "civitai.com",
    "civitai.red",
    "backblazeb2.com",
    "r2.cloudflarestorage.com",
    "cloudflarestorage.com",
    "amazonaws.com",
)
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LM-Runner/1.0"
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
MAX_JSON_BYTES = 10 * 1024 * 1024
MAX_ZIP_ENTRIES = 32

_NODE_CACHE_LOCK = threading.Lock()
_NODE_CACHE: dict[str, Any] = {"url": "", "ts": 0.0, "nodes": set()}

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_MODEL_URL_RE = re.compile(
    r"https?://(?:www\.)?(civitai\.(?:com|red))/models/(\d+)(?:[^?#]*)?(?:\?[^#]*?modelVersionId=(\d+))?",
    re.I,
)
_DL_URL_RE = re.compile(
    r"https?://(?:www\.)?(civitai\.(?:com|red))/api/download/models/(\d+)",
    re.I,
)
_IMAGE_URL_RE = re.compile(
    r"https?://(?:www\.)?(civitai\.(?:com|red))/images/(\d+)",
    re.I,
)

_UI_ONLY_NODES = {
    "Note",
    "MarkdownNote",
    "Reroute",
    "PrimitiveNode",
    "SetNode",
    "GetNode",
    "Fast Groups Bypasser (rgthree)",
    "Fast Groups Muter (rgthree)",
    "Fast Actions Button (rgthree)",
    "Label (rgthree)",
    "Bookmark (rgthree)",
    "Note (rgthree)",
    "Group",
    "Subgraph",
    "Display Any (rgthree)",
    "Context (rgthree)",
    "Context Big (rgthree)",
    "ShowText|pysssss",
    "PreviewImage",
    "SaveImage",
    "SaveImageExtended",
}

_KNOWN_SAMPLERS = {
    "euler",
    "euler_ancestral",
    "heun",
    "heunpp2",
    "dpm_2",
    "dpm_2_ancestral",
    "lms",
    "dpm_fast",
    "dpm_adaptive",
    "dpmpp_2s_ancestral",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "ddpm",
    "lcm",
    "uni_pc",
    "uni_pc_bh2",
    "er_sde",
    "res_multistep",
}

_KNOWN_SCHEDULERS = {
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "simple",
    "ddim_uniform",
    "beta",
    "linear_quadratic",
    "kl_optimal",
}

_SORT_MAP = {
    "most downloaded": "Most Downloaded",
    "downloads": "Most Downloaded",
    "highest rated": "Highest Rated",
    "rating": "Highest Rated",
    "newest": "Newest",
    "new": "Newest",
}


def _strip_html(raw: Any, limit: int = 220) -> str:
    if not raw:
        return ""
    s = re.sub(r"<\s*br\s*/?>", " ", str(raw), flags=re.I)
    s = re.sub(r"</\s*(?:p|div|li|h[1-6]|tr)\s*>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = _html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit]


def _host_matches(host: str, suffixes: tuple[str, ...]) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    return any(h == s or h.endswith("." + s) for s in suffixes)


def _is_public_host(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h or h in ("localhost", "localhost.localdomain"):
        return False
    try:
        ip = ipaddress.ip_address(h)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(h, 443, type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except Exception:
        return False


def _validate_url(url: str, suffixes: tuple[str, ...]) -> bool:
    try:
        p = urllib.parse.urlparse(url)
        if p.scheme.lower() != "https":
            return False
        host = p.hostname or ""
        if not _host_matches(host, suffixes):
            return False
        return _is_public_host(host)
    except Exception:
        return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_suffixes: tuple[str, ...], accept: str):
        super().__init__()
        self._suffixes = allowed_suffixes
        self._accept = accept

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        if not _validate_url(abs_url, self._suffixes):
            raise urllib.error.HTTPError(
                abs_url, code, f"Blocked disallowed redirect host: {abs_url}", headers, fp
            )
        return urllib.request.Request(
            abs_url,
            headers={"User-Agent": _USER_AGENT, "Accept": self._accept},
        )


def _http_get_bytes(
    url: str,
    allowed_suffixes: tuple[str, ...],
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    timeout: float = 25.0,
    accept: str = "*/*",
) -> tuple[bytes | None, str, dict[str, str], str]:
    if not _validate_url(url, allowed_suffixes):
        return None, url, {}, f"Disallowed or non-HTTPS URL: {url}"
    opener = urllib.request.build_opener(_SafeRedirectHandler(allowed_suffixes, accept))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": accept})
    try:
        with opener.open(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    return None, final_url, hdrs, f"Download exceeded {max_bytes // (1024 * 1024)} MB limit"
                chunks.append(buf)
            return b"".join(chunks), final_url, hdrs, ""
    except urllib.error.HTTPError as e:
        return None, url, {}, f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return None, url, {}, f"{type(e).__name__}: {e}"


def _civitai_api_get(
    path_and_query: str,
    prefer_red: bool = False,
    timeout: float = 12.0,
) -> tuple[dict[str, Any] | None, str, str, str]:
    """Query CivitAI REST API with automatic civitai.com <-> civitai.red fallback.
    Returns (json_dict_or_None, host_used, final_url, error_note)."""
    p = "/" + str(path_and_query or "").lstrip("/")
    hosts = ("civitai.red", "civitai.com") if prefer_red else ("civitai.com", "civitai.red")
    last_err = ""
    for host in hosts:
        url = f"https://{host}{p}"
        raw, final_url, _, err = _http_get_bytes(
            url, _API_HOSTS, max_bytes=MAX_JSON_BYTES, timeout=timeout, accept="application/json"
        )
        if raw is not None:
            try:
                data = json.loads(raw.decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    used_host = (urllib.parse.urlparse(final_url).hostname or host).lower()
                    if used_host.startswith("www."):
                        used_host = used_host[4:]
                    return data, used_host, final_url, ""
            except Exception as e:
                last_err = f"JSON parse error on {host}: {e}"
                continue
        last_err = f"{host}: {err}"
    return None, "", "", last_err


def _get_live_comfy_nodes(comfy_url: str | None = None, force: bool = False) -> tuple[set[str], str]:
    """Fetch & cache top-level node class_type names from live 5070 Ti (or local) /object_info."""
    urls: list[str] = []
    if comfy_url:
        urls.append(str(comfy_url).rstrip("/"))
    else:
        try:
            import comfy_tools
            rcfg = comfy_tools.remote_comfy_get_config()
            rurl = comfy_tools._norm_comfy_url(rcfg.get("url") or "")
            if rurl:
                urls.append(rurl.rstrip("/"))
        except Exception:
            pass
        urls.append("http://127.0.0.1:8188")

    now = time.time()
    for base in urls:
        with _NODE_CACHE_LOCK:
            if (
                not force
                and _NODE_CACHE["url"] == base
                and _NODE_CACHE["nodes"]
                and (now - float(_NODE_CACHE["ts"])) < 300.0
            ):
                return set(_NODE_CACHE["nodes"]), base
        try:
            req = urllib.request.Request(
                f"{base}/object_info",
                headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and len(data) > 20:
                    nodes = set(data.keys())
                    with _NODE_CACHE_LOCK:
                        _NODE_CACHE.update({"url": base, "ts": now, "nodes": nodes})
                    return set(nodes), base
        except Exception:
            continue
    return set(), ""


def search_civitai_workflows(
    query: str = "",
    base_model: str = "",
    tag: str = "",
    sort: str = "Most Downloaded",
    limit: int = 12,
    prefer_red: bool = False,
) -> dict[str, Any]:
    """Search CivitAI's dedicated `types=Workflows` catalog across civitai.com <-> civitai.red."""
    try:
        lim = max(1, min(30, int(limit or 12)))
    except Exception:
        lim = 12
    sort_norm = _SORT_MAP.get(str(sort or "").strip().lower(), "Most Downloaded")
    params: dict[str, Any] = {
        "types": "Workflows",
        "limit": str(lim),
        "sort": sort_norm,
    }
    q_clean = str(query or "").strip()
    if q_clean:
        params["query"] = q_clean
    bm = str(base_model or "").strip()
    if bm and bm.lower() not in ("all", "any", "*"):
        params["baseModels"] = bm
    tg = str(tag or "").strip()
    if tg:
        params["tag"] = tg

    qs = urllib.parse.urlencode(params)
    hosts = ("civitai.red", "civitai.com") if prefer_red else ("civitai.com", "civitai.red")
    last_err = ""
    best_items: list[dict[str, Any]] = []
    used_host = ""

    for host in hosts:
        url = f"https://{host}/api/v1/models?{qs}"
        raw, final_url, _, err = _http_get_bytes(
            url, _API_HOSTS, max_bytes=MAX_JSON_BYTES, timeout=14.0, accept="application/json"
        )
        if raw is None:
            last_err = f"{host}: {err}"
            continue
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception as e:
            last_err = f"{host}: JSON error: {e}"
            continue
        raw_items = data.get("items") or []
        if not raw_items:
            last_err = f"{host}: 0 results"
            continue
        used_host = (urllib.parse.urlparse(final_url).hostname or host).lower()
        if used_host.startswith("www."):
            used_host = used_host[4:]
        for m in raw_items:
            if not isinstance(m, dict):
                continue
            mid = m.get("id")
            vs = m.get("modelVersions") or []
            v0 = vs[0] if vs and isinstance(vs[0], dict) else {}
            vid = v0.get("id")
            files_out = []
            for f in (v0.get("files") or []):
                if not isinstance(f, dict):
                    continue
                fname = str(f.get("name") or "")
                ext = Path(fname).suffix.lower()
                if ext in (".json", ".zip", ".png", ".webp") or not ext:
                    files_out.append({
                        "name": fname,
                        "type": str(f.get("type") or ""),
                        "size_kb": round(float(f.get("sizeKB") or 0.0), 1),
                        "download_url": str(f.get("downloadUrl") or ""),
                        "ext": ext,
                    })
            if not files_out and vid:
                files_out.append({
                    "name": f"workflow_{vid}.json",
                    "type": "Config",
                    "size_kb": 0.0,
                    "download_url": f"https://{used_host}/api/download/models/{vid}",
                    "ext": ".json",
                })
            preview_url = ""
            for im in (v0.get("images") or []):
                if isinstance(im, dict) and str(im.get("url") or "").startswith("https://"):
                    preview_url = str(im["url"])
                    break
            creator_obj = m.get("creator") if isinstance(m.get("creator"), dict) else {}
            stats_obj = m.get("stats") if isinstance(m.get("stats"), dict) else {}
            tags_list = [str(t) for t in (m.get("tags") or []) if str(t or "").strip()][:8]
            best_items.append({
                "model_id": mid,
                "version_id": vid,
                "version_name": str(v0.get("name") or ""),
                "name": str(m.get("name") or f"Workflow {mid}"),
                "creator": str(creator_obj.get("username") or ""),
                "base_model": str(v0.get("baseModel") or ""),
                "downloads": int(stats_obj.get("downloadCount") or 0),
                "thumbs_up": int(stats_obj.get("thumbsUpCount") or 0),
                "tags": tags_list,
                "description_summary": _strip_html(m.get("description") or v0.get("description") or ""),
                "source_url": f"https://{used_host}/models/{mid}" + (f"?modelVersionId={vid}" if vid else ""),
                "preview_url": preview_url,
                "files": files_out,
            })
        if best_items:
            break

    if not best_items:
        return {"ok": False, "host": used_host, "items": [], "total": 0, "error": last_err or "No workflows found"}
    return {"ok": True, "host": used_host, "items": best_items, "total": len(best_items)}


def _is_comfy_api_graph(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    hits = 0
    for v in obj.values():
        if isinstance(v, dict) and isinstance(v.get("class_type"), str) and isinstance(v.get("inputs"), dict):
            hits += 1
            if hits >= 2:
                return True
    return hits == 1 and len(obj) <= 3


def _is_comfy_ui_graph(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("nodes"), list) and len(obj["nodes"]) > 0


def _extract_workflow_from_image_bytes(blob: bytes) -> tuple[dict[str, Any] | None, str]:
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(blob))
        info = getattr(im, "info", {}) or {}
        for key, fmt in (("workflow", "ui"), ("prompt", "api")):
            raw = info.get(key)
            if not raw:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            obj = json.loads(raw)
            if _is_comfy_ui_graph(obj) or _is_comfy_api_graph(obj):
                return obj, fmt
    except Exception:
        pass
    return None, ""


def _extract_entries_from_blob(blob: bytes, filename: str = "") -> tuple[list[dict[str, Any]], str]:
    """Parse raw downloaded bytes (.zip, .json, .png/.webp) into workflow entries."""
    entries: list[dict[str, Any]] = []
    ext = Path(filename or "").suffix.lower()

    # 1. ZIP archive
    if blob[:2] == b"PK" or ext == ".zip":
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                infos = [
                    zi for zi in zf.infolist()
                    if not zi.is_dir()
                    and not zi.filename.startswith("__MACOSX/")
                    and "/__MACOSX/" not in zi.filename
                    and not Path(zi.filename).name.startswith(".")
                    and ".." not in Path(zi.filename).parts
                    and not zi.filename.startswith(("/", "\\"))
                ]
                json_infos = [zi for zi in infos if zi.filename.lower().endswith(".json")][:MAX_ZIP_ENTRIES]
                for zi in json_infos:
                    if zi.file_size > MAX_JSON_BYTES:
                        continue
                    try:
                        data = json.loads(zf.read(zi).decode("utf-8", errors="replace"))
                        if _is_comfy_ui_graph(data):
                            fmt = "ui"
                        elif _is_comfy_api_graph(data):
                            fmt = "api"
                        else:
                            continue
                        clean_name = Path(zi.filename).name
                        entries.append({
                            "name": clean_name,
                            "stem": Path(clean_name).stem,
                            "workflow": data,
                            "format": fmt,
                        })
                    except Exception:
                        continue
                # Fallback: check embedded PNG/WebP workflows inside the ZIP
                if not entries:
                    img_infos = [
                        zi for zi in infos
                        if Path(zi.filename).suffix.lower() in (".png", ".webp")
                        and zi.file_size <= MAX_DOWNLOAD_BYTES
                    ][:12]
                    for zi in img_infos:
                        wf, fmt = _extract_workflow_from_image_bytes(zf.read(zi))
                        if wf:
                            clean_name = Path(zi.filename).name
                            entries.append({
                                "name": Path(clean_name).stem + ".json",
                                "stem": Path(clean_name).stem,
                                "workflow": wf,
                                "format": fmt,
                            })
            if entries:
                return entries, ""
            return [], "ZIP archive contained no valid ComfyUI .json or workflow-embedded PNG files."
        except zipfile.BadZipFile:
            return [], "Downloaded file is not a valid ZIP archive."

    # 2. Direct PNG / WebP image
    if blob[:8] == b"\x89PNG\r\n\x1a\n" or (blob[:4] == b"RIFF" and blob[8:12] == b"WEBP") or ext in (".png", ".webp"):
        wf, fmt = _extract_workflow_from_image_bytes(blob)
        if wf:
            nm = Path(filename).stem + ".json" if filename else "image_workflow.json"
            return [{"name": nm, "stem": Path(nm).stem, "workflow": wf, "format": fmt}], ""
        return [], "Image file does not contain embedded ComfyUI 'workflow' or 'prompt' metadata."

    # 3. Direct JSON
    try:
        data = json.loads(blob.decode("utf-8", errors="replace"))
        if _is_comfy_ui_graph(data):
            fmt = "ui"
        elif _is_comfy_api_graph(data):
            fmt = "api"
        else:
            return [], "JSON file is not a recognized ComfyUI UI LiteGraph or API prompt workflow."
        nm = Path(filename).name if filename else "workflow.json"
        if not nm.lower().endswith(".json"):
            nm = Path(nm).stem + ".json"
        return [{"name": nm, "stem": Path(nm).stem, "workflow": data, "format": fmt}], ""
    except Exception as e:
        return [], f"Could not parse workflow file as JSON, ZIP, or workflow PNG: {e}"


def _pick_primary_filename(hdrs: dict[str, str], fallback: str = "") -> str:
    cd = hdrs.get("content-disposition") or ""
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, re.I)
    if m:
        return urllib.parse.unquote(m.group(1)).strip()
    return fallback


def fetch_civitai_workflow_bundle(
    source: str = "",
    raw_json: Any = None,
    version_id: int | None = None,
    prefer_red: bool = False,
) -> dict[str, Any]:
    """Download & unpack a CivitAI ComfyUI workflow (model ID, model URL, download URL, image URL, or raw JSON)."""
    if raw_json is not None and raw_json != "":
        try:
            obj = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            if _is_comfy_ui_graph(obj):
                fmt = "ui"
            elif _is_comfy_api_graph(obj):
                fmt = "api"
            else:
                return {"ok": False, "error": "Provided JSON is not a valid ComfyUI UI or API workflow."}
            return {
                "ok": True,
                "meta": {
                    "source": "json_import",
                    "source_url": "",
                    "model_id": None,
                    "version_id": None,
                    "name": str((obj.get("extra") or {}).get("name") or "Imported Workflow") if isinstance(obj, dict) else "Imported Workflow",
                    "base_model": "",
                    "tags": ["json-import"],
                    "description_summary": "Direct ComfyUI JSON workflow import.",
                },
                "entries": [{"name": "workflow.json", "stem": "workflow", "workflow": obj, "format": fmt}],
            }
        except Exception as e:
            return {"ok": False, "error": f"Invalid raw JSON: {e}"}

    src = str(source or "").strip()
    if not src:
        return {"ok": False, "error": "Provide a CivitAI URL, model ID, or raw workflow JSON."}

    # Case A: bare numeric model ID
    model_id: int | None = None
    vid: int | None = int(version_id) if version_id else None
    pref_red = bool(prefer_red)

    if re.fullmatch(r"\d+", src):
        model_id = int(src)
    else:
        mm = _MODEL_URL_RE.match(src)
        dm = _DL_URL_RE.match(src)
        im = _IMAGE_URL_RE.match(src)
        if mm:
            pref_red = pref_red or mm.group(1).lower().endswith(".red")
            model_id = int(mm.group(2))
            if mm.group(3) and not vid:
                vid = int(mm.group(3))
        elif dm:
            pref_red = pref_red or dm.group(1).lower().endswith(".red")
            vid = int(dm.group(2))
        elif im:
            pref_red = pref_red or im.group(1).lower().endswith(".red")
            img_id = im.group(2)
            data, used_host, _, err = _civitai_api_get(f"/api/v1/images?imageId={img_id}", prefer_red=pref_red)
            if not data or not (data.get("items") or []):
                return {"ok": False, "error": f"Could not resolve CivitAI image {img_id}: {err}"}
            item = data["items"][0]
            img_url = str(item.get("url") or "")
            meta_obj = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            if isinstance(meta_obj.get("comfy"), dict):
                cobj = meta_obj["comfy"]
                entries = [{"name": f"image_{img_id}.json", "stem": f"image_{img_id}", "workflow": cobj, "format": "api" if _is_comfy_api_graph(cobj) else "ui"}]
                return {
                    "ok": True,
                    "meta": {
                        "source": "civitai",
                        "source_url": f"https://{used_host}/images/{img_id}",
                        "model_id": None,
                        "version_id": None,
                        "name": f"CivitAI Image #{img_id}",
                        "base_model": str(item.get("baseModel") or ""),
                        "tags": ["civitai", "image-workflow"],
                        "description_summary": _strip_html(meta_obj.get("prompt") or ""),
                    },
                    "entries": entries,
                }
            if not img_url:
                return {"ok": False, "error": f"CivitAI image #{img_id} has no downloadable URL or Comfy metadata."}
            blob, final_u, hdrs, dl_err = _http_get_bytes(img_url, _DL_ALLOWED_SUFFIXES)
            if blob is None:
                return {"ok": False, "error": f"Failed to download image #{img_id}: {dl_err}"}
            entries, perr = _extract_entries_from_blob(blob, _pick_primary_filename(hdrs, f"image_{img_id}.png"))
            if not entries:
                return {"ok": False, "error": perr}
            return {
                "ok": True,
                "meta": {
                    "source": "civitai",
                    "source_url": f"https://{used_host}/images/{img_id}",
                    "model_id": None,
                    "version_id": None,
                    "name": f"CivitAI Image #{img_id}",
                    "base_model": str(item.get("baseModel") or ""),
                    "tags": ["civitai", "image-workflow"],
                    "description_summary": _strip_html(meta_obj.get("prompt") or ""),
                },
                "entries": entries,
            }
        elif src.startswith("https://"):
            blob, final_u, hdrs, dl_err = _http_get_bytes(src, _DL_ALLOWED_SUFFIXES)
            if blob is None:
                return {"ok": False, "error": f"Direct download failed: {dl_err}"}
            fname = _pick_primary_filename(hdrs, Path(urllib.parse.urlparse(final_u).path).name or "workflow.json")
            entries, perr = _extract_entries_from_blob(blob, fname)
            if not entries:
                return {"ok": False, "error": perr}
            return {
                "ok": True,
                "meta": {
                    "source": "civitai" if _host_matches(urllib.parse.urlparse(src).hostname or "", _API_HOSTS) else "json_import",
                    "source_url": src,
                    "model_id": None,
                    "version_id": None,
                    "name": Path(fname).stem,
                    "base_model": "",
                    "tags": ["imported"],
                    "description_summary": f"Imported from {src[:120]}",
                },
                "entries": entries,
            }
        else:
            return {"ok": False, "error": f"Unrecognized workflow source: {src}"}

    # Resolve model metadata if we have model_id or version_id
    used_host = "civitai.red" if pref_red else "civitai.com"
    model_name = f"CivitAI Workflow {model_id or vid}"
    base_model = ""
    tags: list[str] = ["civitai"]
    desc_summary = ""
    dl_url = ""
    dl_fname = ""

    if model_id:
        mdata, h_used, _, err = _civitai_api_get(f"/api/v1/models/{model_id}", prefer_red=pref_red)
        if not mdata:
            return {"ok": False, "error": f"Failed to fetch CivitAI model {model_id}: {err}"}
        used_host = h_used or used_host
        model_name = str(mdata.get("name") or model_name)
        desc_summary = _strip_html(mdata.get("description") or "")
        for t in (mdata.get("tags") or [])[:6]:
            if str(t or "").strip():
                tags.append(str(t).strip().lower())
        vs = mdata.get("modelVersions") or []
        v_pick = None
        if vid:
            v_pick = next((v for v in vs if isinstance(v, dict) and int(v.get("id") or 0) == vid), None)
        if v_pick is None and vs:
            v_pick = vs[0]
        if isinstance(v_pick, dict):
            vid = int(v_pick.get("id") or 0) or vid
            base_model = str(v_pick.get("baseModel") or "")
            if not desc_summary:
                desc_summary = _strip_html(v_pick.get("description") or "")
            files = v_pick.get("files") or []
            f_pick = next(
                (f for f in files if isinstance(f, dict) and Path(str(f.get("name") or "")).suffix.lower() in (".json", ".zip")),
                files[0] if files else None,
            )
            if isinstance(f_pick, dict):
                dl_url = str(f_pick.get("downloadUrl") or "")
                dl_fname = str(f_pick.get("name") or "")
    elif vid:
        vdata, h_used, _, _ = _civitai_api_get(f"/api/v1/model-versions/{vid}", prefer_red=pref_red)
        if isinstance(vdata, dict):
            used_host = h_used or used_host
            model_id = vdata.get("modelId")
            mobj = vdata.get("model") if isinstance(vdata.get("model"), dict) else {}
            model_name = str(mobj.get("name") or vdata.get("name") or model_name)
            base_model = str(vdata.get("baseModel") or "")
            desc_summary = _strip_html(vdata.get("description") or "")
            files = vdata.get("files") or []
            f_pick = next(
                (f for f in files if isinstance(f, dict) and Path(str(f.get("name") or "")).suffix.lower() in (".json", ".zip")),
                files[0] if files else None,
            )
            if isinstance(f_pick, dict):
                dl_url = str(f_pick.get("downloadUrl") or "")
                dl_fname = str(f_pick.get("name") or "")

    if not dl_url and vid:
        dl_url = f"https://{used_host}/api/download/models/{vid}"
    if not dl_url:
        return {"ok": False, "error": f"No downloadable workflow file found for CivitAI ID {model_id or vid}."}

    blob, final_u, hdrs, dl_err = _http_get_bytes(dl_url, _DL_ALLOWED_SUFFIXES)
    # Fallback to sibling host if download failed on primary host
    if blob is None:
        alt_host = "civitai.com" if used_host.endswith(".red") else "civitai.red"
        alt_url = re.sub(r"^https://(?:www\.)?civitai\.(?:com|red)", f"https://{alt_host}", dl_url, flags=re.I)
        if alt_url != dl_url:
            blob, final_u, hdrs, dl_err2 = _http_get_bytes(alt_url, _DL_ALLOWED_SUFFIXES)
            if blob is not None:
                used_host = alt_host
                dl_err = ""
            else:
                dl_err = f"{dl_err} | fallback {alt_host}: {dl_err2}"
    if blob is None:
        return {"ok": False, "error": f"Failed to download workflow file: {dl_err}"}

    fname = _pick_primary_filename(hdrs, dl_fname or "workflow.json")
    entries, perr = _extract_entries_from_blob(blob, fname)
    if not entries:
        return {"ok": False, "error": perr}

    source_url = f"https://{used_host}/models/{model_id}" + (f"?modelVersionId={vid}" if vid else "") if model_id else dl_url
    return {
        "ok": True,
        "meta": {
            "source": "civitai",
            "source_url": source_url,
            "model_id": model_id,
            "version_id": vid,
            "name": model_name,
            "base_model": base_model,
            "tags": list(dict.fromkeys(tags))[:12],
            "description_summary": desc_summary,
            "archive_name": fname,
        },
        "entries": entries,
    }


def _collect_nodes_from_ui(wf_json: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect all LiteGraph nodes including inner nodes from ComfyUI v1.16+ `definitions.subgraphs`."""
    all_nodes: list[dict[str, Any]] = []
    subgraph_ids: set[str] = set()
    defs = wf_json.get("definitions")
    if isinstance(defs, dict):
        sgs = defs.get("subgraphs")
        if isinstance(sgs, list):
            for sg in sgs:
                if not isinstance(sg, dict):
                    continue
                sg_id = str(sg.get("id") or "").strip().lower()
                if sg_id:
                    subgraph_ids.add(sg_id)
                for nd in (sg.get("nodes") or []):
                    if isinstance(nd, dict):
                        all_nodes.append(nd)
    for nd in (wf_json.get("nodes") or []):
        if isinstance(nd, dict):
            all_nodes.append(nd)
    return all_nodes, subgraph_ids


def _as_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    try:
        return float(str(val).strip())
    except Exception:
        return None


def _as_int(val: Any) -> int | None:
    fv = _as_float(val)
    return int(round(fv)) if fv is not None else None


def _infer_family(base_model: str, exec_types: set[str], ckpts: list[str]) -> str:
    bm = f"{base_model} {' '.join(ckpts)}".lower()
    if "anima" in bm:
        return "remote_anima"
    if "krea" in bm or "flux" in bm:
        return "remote_krea2"
    return "remote_sdxl"


def analyze_comfy_workflow(
    wf_json: dict[str, Any],
    live_nodes: set[str] | None = None,
    base_model: str = "",
) -> dict[str, Any]:
    """Analyze a ComfyUI UI LiteGraph OR API prompt workflow JSON.
    Returns {format, config, node_audit, hints}."""
    nodes_norm: list[dict[str, Any]] = []
    subgraph_ids: set[str] = set()

    if _is_comfy_ui_graph(wf_json):
        fmt = "ui"
        raw_nodes, subgraph_ids = _collect_nodes_from_ui(wf_json)
        for nd in raw_nodes:
            ctype = str(nd.get("type") or "").strip()
            if not ctype:
                continue
            wv = nd.get("widgets_values")
            widgets = list(wv) if isinstance(wv, list) else []
            nodes_norm.append({
                "class_type": ctype,
                "title": str(nd.get("title") or ""),
                "mode": nd.get("mode", 0),
                "widgets": widgets,
                "inputs": {},
            })
    elif _is_comfy_api_graph(wf_json):
        fmt = "api"
        for nd in wf_json.values():
            if not isinstance(nd, dict) or not nd.get("class_type"):
                continue
            meta = nd.get("_meta") if isinstance(nd.get("_meta"), dict) else {}
            nodes_norm.append({
                "class_type": str(nd["class_type"]).strip(),
                "title": str(meta.get("title") or ""),
                "mode": 0,
                "widgets": [],
                "inputs": nd.get("inputs") if isinstance(nd.get("inputs"), dict) else {},
            })
    else:
        return {"format": "unknown", "config": {}, "node_audit": {}, "hints": {}}

    # Deduplicate executable node types (skip UI-only & subgraph UUID wrappers)
    exec_types_set: set[str] = set()
    for nd in nodes_norm:
        ct = nd["class_type"]
        if ct in _UI_ONLY_NODES or ct.lower() in subgraph_ids or _UUID_RE.match(ct):
            continue
        exec_types_set.add(ct)
    exec_types = sorted(exec_types_set)

    # Compatibility audit against live ComfyUI /object_info
    if live_nodes:
        installed = [t for t in exec_types if t in live_nodes]
        missing = [t for t in exec_types if t not in live_nodes]
        compat_pct = int(round(100.0 * len(installed) / len(exec_types))) if exec_types else 100
        runnable = len(missing) == 0
    else:
        installed = []
        missing = []
        compat_pct = None
        runnable = None

    node_audit = {
        "format": fmt,
        "total_nodes": len(nodes_norm),
        "executable_types": exec_types,
        "executable_count": len(exec_types),
        "installed_count": len(installed) if live_nodes else None,
        "missing_nodes": missing[:60],
        "missing_count": len(missing) if live_nodes else None,
        "compatibility_pct": compat_pct,
        "runnable_natively": runnable,
        "subgraphs_expanded": len(subgraph_ids),
    }

    # Extract semantic pipeline config for LM-Runner's Wiring Family schema
    cfg: dict[str, Any] = {}
    ckpts: list[str] = []
    loras: list[str] = []
    pos_texts: list[str] = []
    neg_texts: list[str] = []
    detectors: list[str] = []
    cn_names: list[str] = []

    def _active(nd: dict[str, Any]) -> bool:
        # LiteGraph mode 2=never, 4=bypassed
        return nd.get("mode", 0) not in (2, 4)

    for nd in nodes_norm:
        ct = nd["class_type"]
        ct_low = ct.lower()
        wv = nd["widgets"]
        inp = nd["inputs"]
        title_low = nd["title"].lower()
        is_on = _active(nd)

        if ct in ("CheckpointLoaderSimple", "CheckpointLoader", "UNETLoader", "DualCLIPLoader"):
            nm = inp.get("ckpt_name") or inp.get("unet_name") or (wv[0] if wv and isinstance(wv[0], str) else "")
            if nm and nm not in ckpts:
                ckpts.append(str(nm))

        elif ct in ("LoraLoader", "LoraLoaderModelOnly") and is_on:
            nm = inp.get("lora_name") or (wv[0] if wv and isinstance(wv[0], str) else "")
            if nm and nm not in loras:
                loras.append(str(nm))

        elif ct == "VAELoader" and is_on:
            nm = inp.get("vae_name") or (wv[0] if wv and isinstance(wv[0], str) else "")
            if nm and not cfg.get("vae") and "taesd" not in str(nm).lower():
                cfg["vae"] = Path(str(nm)).name

        elif ct == "CLIPSetLastLayer" and is_on:
            val = _as_int(inp.get("stop_at_clip_layer") if "stop_at_clip_layer" in inp else (wv[0] if wv else None))
            if val in (-1, -2):
                cfg["clipSkip"] = val
            elif val is not None and val < -2:
                cfg["clipSkip"] = -2

        elif ct in ("KSampler", "KSamplerAdvanced") and is_on:
            if fmt == "api":
                st = _as_int(inp.get("steps"))
                cg = _as_float(inp.get("cfg"))
                smp = str(inp.get("sampler_name") or "").lower()
                sch = str(inp.get("scheduler") or "").lower()
            elif ct == "KSampler" and len(wv) >= 6:
                # [seed, control_after_gen, steps, cfg, sampler_name, scheduler, denoise]
                st = _as_int(wv[2])
                cg = _as_float(wv[3])
                smp = str(wv[4] or "").lower()
                sch = str(wv[5] or "").lower()
            elif ct == "KSamplerAdvanced" and len(wv) >= 8:
                # [add_noise, noise_seed, control, steps, cfg, sampler_name, scheduler, start, end, return_leftover]
                st = _as_int(wv[3])
                cg = _as_float(wv[4])
                smp = str(wv[5] or "").lower()
                sch = str(wv[6] or "").lower()
            else:
                st, cg, smp, sch = None, None, "", ""
            if st and 8 <= st <= 60 and "steps" not in cfg:
                cfg["steps"] = st
            if cg and 1.0 <= cg <= 12.0 and "cfgScale" not in cfg:
                cfg["cfgScale"] = round(cg, 1)
            if smp in _KNOWN_SAMPLERS and "sampler" not in cfg:
                cfg["sampler"] = smp
            if sch in _KNOWN_SCHEDULERS and "scheduler" not in cfg:
                cfg["scheduler"] = sch

        elif ct == "KSamplerSelect" and is_on and "sampler" not in cfg:
            smp = str(inp.get("sampler_name") or (wv[0] if wv else "")).lower()
            if smp in _KNOWN_SAMPLERS:
                cfg["sampler"] = smp

        elif ct in ("BasicScheduler", "KarrasScheduler", "AlignYourStepsScheduler") and is_on:
            if ct == "BasicScheduler":
                sch = str(inp.get("scheduler") or (wv[0] if wv else "")).lower()
                st = _as_int(inp.get("steps") if "steps" in inp else (wv[1] if len(wv) > 1 else None))
                if sch in _KNOWN_SCHEDULERS and "scheduler" not in cfg:
                    cfg["scheduler"] = sch
                if st and 8 <= st <= 60 and "steps" not in cfg:
                    cfg["steps"] = st
            elif ct == "KarrasScheduler" and "scheduler" not in cfg:
                cfg["scheduler"] = "karras"

        elif ct == "CFGGuider" and is_on and "cfgScale" not in cfg:
            cg = _as_float(inp.get("cfg") if "cfg" in inp else (wv[0] if wv else None))
            if cg and 1.0 <= cg <= 12.0:
                cfg["cfgScale"] = round(cg, 1)

        elif ct == "CLIPTextEncode" and is_on:
            txt = str(inp.get("text") or (wv[0] if wv and isinstance(wv[0], str) else "")).strip()
            if txt and len(txt) >= 4:
                if "neg" in title_low or any(k in txt.lower() for k in ("worst quality", "bad anatomy", "lowres", "bad hands")):
                    if txt not in neg_texts:
                        neg_texts.append(txt[:300])
                elif txt not in pos_texts:
                    pos_texts.append(txt[:300])

        elif ct == "UltralyticsDetectorProvider" and is_on:
            nm = str(inp.get("model_name") or (wv[0] if wv else "")).lower()
            if nm:
                detectors.append(nm)

        elif ct in ("ControlNetLoader", "DiffControlNetLoader", "T2IAdapterLoader") and is_on:
            nm = str(inp.get("control_net_name") or (wv[0] if wv else "")).lower()
            if nm:
                cn_names.append(nm)

        elif is_on:
            # Guidance / Attention / Latent / Manipulation patchers
            if "mahiro" in ct_low:
                cfg["guidanceMode"] = "mahiro"
            elif ct == "APG" or "adaptiveprojectedguidance" in ct_low:
                cfg.setdefault("guidanceMode", "apg")
            elif "cfgzerostar" in ct_low:
                cfg.setdefault("guidanceMode", "cfg_zero_star")
            elif ct_low == "tcfg":
                cfg.setdefault("guidanceMode", "tcfg")
            elif "perpneg" in ct_low:
                cfg.setdefault("guidanceMode", "perp_neg")
            elif "normalizedattentionguidance" in ct_low or ct_low == "nag":
                cfg.setdefault("guidanceMode", "nag")

            if ct == "PerturbedAttentionGuidance":
                sc = _as_float(inp.get("scale") if "scale" in inp else (wv[0] if wv else None))
                cfg["pagScale"] = round(max(1.0, min(3.0, sc if sc is not None else 2.0)), 1)
            elif ct == "SelfAttentionGuidance":
                sc = _as_float(inp.get("scale") if "scale" in inp else (wv[0] if wv else None))
                cfg["sagScale"] = round(max(0.2, min(1.0, sc if sc is not None else 0.5)), 2)
            elif ct == "RescaleCFG":
                sc = _as_float(inp.get("multiplier") if "multiplier" in inp else (wv[0] if wv else None))
                cfg["rescaleCfg"] = round(max(0.2, min(0.9, sc if sc is not None else 0.7)), 2)
            elif ct in ("FreeU_V2", "FreeU"):
                cfg["freeu"] = True
            elif ct == "HyperTile":
                cfg["hypertile"] = True
            elif ct == "LatentOperationTonemapReinhard":
                cfg["latentOp"] = "tonemap"
            elif ct == "LatentOperationSharpen":
                cfg.setdefault("latentOp", "sharpen")
            elif ct in ("SeamlessTile", "CircularVAEDecode"):
                cfg["seamlessTile"] = "both"
            elif ct == "DifferentialDiffusion":
                cfg["diffDiff"] = True
            elif ct == "ImagePadForOutpaint":
                cfg["editMode"] = "outpaint"
            elif ct == "InpaintModelConditioning":
                cfg.setdefault("editMode", "img2img")
            elif ct == "ImageSharpen":
                sc = _as_float(inp.get("alpha") if "alpha" in inp else (wv[2] if len(wv) > 2 else None))
                cfg["sharpen"] = round(max(0.15, min(0.5, sc if sc is not None else 0.2)), 2)

    # ControlNet kind inference
    if cn_names:
        joined = " ".join(cn_names)
        if "openpose" in joined or "pose" in joined:
            cfg["controlnet"] = "openpose"
        elif "depth" in joined:
            cfg["controlnet"] = "depth"
        elif "lineart" in joined:
            cfg["controlnet"] = "lineart"
        elif "sketch" in joined or "scribble" in joined:
            cfg["controlnet"] = "sketch"
        else:
            cfg["controlnet"] = "canny"

    # ADetailer inference
    if any(t in exec_types_set for t in ("FaceDetailer", "FaceDetailerPipe", "DetailerForEach", "DetailerForEachPipe")):
        joined_d = " ".join(detectors)
        has_f = "face" in joined_d
        has_h = "hand" in joined_d
        has_p = "person" in joined_d or "body" in joined_d
        if has_f and has_h:
            cfg["adetailer"] = "face+hands"
        elif has_p:
            cfg["adetailer"] = "person+face"
        else:
            cfg["adetailer"] = "face"

    cfg["family"] = _infer_family(base_model, exec_types_set, ckpts)
    cfg.setdefault("guidanceMode", "standard")
    cfg.setdefault("latentOp", "none")
    cfg.setdefault("seamlessTile", "none")
    cfg.setdefault("adetailer", "none")
    cfg.setdefault("freeu", False)
    cfg.setdefault("hypertile", False)
    cfg.setdefault("pagScale", 0.0)
    cfg.setdefault("sagScale", 0.0)
    cfg.setdefault("rescaleCfg", 0.0)

    hints = {
        "checkpoints": ckpts[:8],
        "loras": loras[:12],
        "positive_template": pos_texts[0] if pos_texts else "",
        "negative_template": neg_texts[0] if neg_texts else "",
    }
    return {
        "format": fmt,
        "config": cfg,
        "node_audit": node_audit,
        "hints": hints,
    }


def _choose_default_entry(entries: list[dict[str, Any]], live_nodes: set[str], base_model: str = "") -> dict[str, Any]:
    """Pick the best default workflow from a multi-file ZIP pack."""
    if len(entries) == 1:
        return entries[0]
    bm = str(base_model or "").lower()

    def _rank(ent: dict[str, Any]) -> tuple[int, int, int]:
        nm = str(ent.get("name") or "").lower()
        name_score = 0
        if "standard" in nm or "main" in nm or "default" in nm:
            name_score += 4
        if "basic" in nm or "txt2img" in nm or "simple" in nm:
            name_score += 3
        if "detailer" in nm:
            name_score += 1
        if any(bad in nm for bad in ("gemma", "video", "wan", "ltx", "hunyuan")) and "video" not in bm:
            name_score -= 6
        if "flux" in nm and "flux" not in bm and "krea" not in bm:
            name_score -= 3
        audit = analyze_comfy_workflow(ent["workflow"], live_nodes=live_nodes, base_model=base_model)["node_audit"]
        compat = audit.get("compatibility_pct") if audit.get("compatibility_pct") is not None else 50
        # Prefer manageable graphs over giant 200-node mega-graphs on ties
        size_bonus = 1 if (audit.get("executable_count") or 0) <= 60 else 0
        return (name_score, int(compat), size_bonus)

    return max(entries, key=_rank)


def import_civitai_workflow(
    source: str = "",
    raw_json: Any = None,
    entry_name: str = "",
    import_all: bool = False,
    family_name: str = "",
    subfamily_name: str = "",
    tags: Any = None,
    locked: bool = True,
    director_selectable: bool = True,
    prefer_red: bool = False,
) -> dict[str, Any]:
    """Download, analyze, audit against live 5070 Ti `/object_info`, and import into Wiring Families."""
    bundle = fetch_civitai_workflow_bundle(source=source, raw_json=raw_json, prefer_red=prefer_red)
    if not bundle.get("ok"):
        return {"ok": False, "status": 400, "error": bundle.get("error") or "Workflow fetch failed"}

    meta = bundle["meta"]
    entries = bundle["entries"]
    live_nodes, live_url = _get_live_comfy_nodes()
    base_model = str(meta.get("base_model") or "")
    pack_names = [e["name"] for e in entries]

    selected_entries: list[dict[str, Any]]
    if entry_name:
        target = entry_name.strip().lower()
        hit = next((e for e in entries if e["name"].lower() == target or e["stem"].lower() == target), None)
        if not hit:
            hit = next((e for e in entries if target in e["name"].lower()), None)
        selected_entries = [hit] if hit else [_choose_default_entry(entries, live_nodes, base_model)]
    elif import_all:
        selected_entries = entries[:6]
    else:
        selected_entries = [_choose_default_entry(entries, live_nodes, base_model)]

    eff_family = str(family_name or meta.get("name") or "CivitAI Workflows").strip()[:48]
    user_tags = []
    if isinstance(tags, str):
        user_tags = [x.strip() for x in re.split(r"[,;\n]+", tags) if x.strip()]
    elif isinstance(tags, (list, tuple)):
        user_tags = [str(x).strip() for x in tags if str(x or "").strip()]
    base_tags = list(dict.fromkeys(
        user_tags
        + list(meta.get("tags") or [])
        + ([base_model.lower().replace(" ", "-")] if base_model else [])
        + ["civitai"]
    ))[:14]

    imported: list[dict[str, Any]] = []
    for ent in selected_entries:
        analysis = analyze_comfy_workflow(ent["workflow"], live_nodes=live_nodes, base_model=base_model)
        cfg = analysis["config"]
        audit = analysis["node_audit"]
        audit["audited_against"] = live_url or ""
        hints = dict(analysis["hints"] or {})
        hints["pack_entries"] = pack_names
        hints["selected_entry"] = ent["name"]

        eff_sub = (
            str(subfamily_name).strip()[:48]
            if (subfamily_name and len(selected_entries) == 1)
            else str(ent["stem"] or "Imported").replace("_", " ").strip()[:48]
        )
        fam_id = wiring_families._make_id(eff_family, eff_sub)
        raw_fname = wiring_families.save_raw_workflow(fam_id, ent["workflow"])

        compat_txt = (
            f"5070 Ti compat: {audit['compatibility_pct']}% ({len(audit.get('missing_nodes') or [])} missing)"
            if audit.get("compatibility_pct") is not None
            else "offline audit"
        )
        desc = str(meta.get("description_summary") or "").strip()
        full_desc = f"{desc[:240]} [{compat_txt}]".strip() if desc else f"Imported from CivitAI ({ent['name']}). {compat_txt}"

        saved = wiring_families.save_family(
            {
                "id": fam_id,
                "family": eff_family,
                "subfamily": eff_sub,
                "tags": base_tags,
                "description": full_desc[:380],
                "director_selectable": bool(director_selectable),
                "locked": bool(locked),
                "config": cfg,
                "source": str(meta.get("source") or "civitai"),
                "source_url": str(meta.get("source_url") or ""),
                "civitai_model_id": meta.get("model_id"),
                "civitai_version_id": meta.get("version_id"),
                "raw_workflow_file": raw_fname,
                "node_audit": audit,
                "hints": hints,
            },
            force_overwrite=True,
        )
        if saved.get("ok") and saved.get("item"):
            imported.append(saved["item"])

    if not imported:
        return {"ok": False, "status": 500, "error": "Failed to save imported wiring family."}

    primary = imported[0]
    return {
        "ok": True,
        "status": 200,
        "imported": imported,
        "primary": primary,
        "audit": primary.get("node_audit") or {},
        "pack_entries": pack_names,
        "source_url": str(meta.get("source_url") or ""),
    }


def director_resolve_workflow(
    query: str = "",
    url_or_id: str = "",
    base_model: str = "Illustrious",
) -> dict[str, Any]:
    """Resolve a CivitAI workflow for the LLM Director, checking saved Wiring Families cache first."""
    target_src = str(url_or_id or "").strip()
    q_clean = str(query or "").strip()

    # Check cached Wiring Families first (<1 ms)
    existing = (wiring_families.list_families().get("items") or [])
    if target_src:
        mm = _MODEL_URL_RE.match(target_src)
        mid_match = int(mm.group(2)) if mm else (int(target_src) if re.fullmatch(r"\d+", target_src) else None)
        for it in existing:
            if mid_match and it.get("civitai_model_id") == mid_match:
                return {"ok": True, "cached": True, "family": it, "audit": it.get("node_audit") or {}}
            if it.get("source_url") and target_src.lower().startswith(str(it["source_url"]).lower().split("?")[0]):
                return {"ok": True, "cached": True, "family": it, "audit": it.get("node_audit") or {}}
        res = import_civitai_workflow(source=target_src, locked=True, director_selectable=True)
        if not res.get("ok"):
            return res
        return {"ok": True, "cached": False, "family": res["primary"], "audit": res.get("audit") or {}}

    if q_clean:
        q_toks = [t for t in re.findall(r"[a-z0-9]{3,}", q_clean.lower())]
        for it in existing:
            if str(it.get("source") or "").lower() != "civitai":
                continue
            hay = f"{it.get('family','')} {it.get('subfamily','')} {' '.join(it.get('tags') or [])}".lower()
            if q_toks and all(t in hay for t in q_toks):
                return {"ok": True, "cached": True, "family": it, "audit": it.get("node_audit") or {}}
        sr = search_civitai_workflows(query=q_clean, base_model=base_model, sort="Most Downloaded", limit=5)
        if not sr.get("ok") or not sr.get("items"):
            sr = search_civitai_workflows(query=q_clean, base_model="", sort="Most Downloaded", limit=5)
        if not sr.get("ok") or not sr.get("items"):
            return {"ok": False, "error": sr.get("error") or f"No CivitAI workflows found for '{q_clean}'."}
        pick = sr["items"][0]
        res = import_civitai_workflow(source=str(pick["model_id"]), locked=True, director_selectable=True)
        if not res.get("ok"):
            return res
        return {"ok": True, "cached": False, "family": res["primary"], "audit": res.get("audit") or {}}

    return {"ok": False, "error": "Provide url_or_id or query."}


# ---------------------------------------------------------------------------
# LLM / Agent Tool Wrappers (registered into gufo-search-bridge.py TOOLS)
# ---------------------------------------------------------------------------

async def _tool_search_civitai_workflows(
    query: str = "",
    base_model: str = "Illustrious",
    sort: str = "Most Downloaded",
    limit: int = 8,
) -> str:
    import asyncio
    res = await asyncio.to_thread(search_civitai_workflows, query=query, base_model=base_model, sort=sort, limit=limit)
    if not res.get("ok"):
        return f"CivitAI workflow search failed: {res.get('error') or 'no results'}"
    lines = [f"Found {res['total']} CivitAI ComfyUI workflow(s) via {res.get('host', 'civitai.com')}:"]
    for it in res["items"]:
        fdesc = ", ".join(f"{f['name']} ({f['size_kb']} KB)" for f in (it.get("files") or [])[:2])
        lines.append(
            f"- ID `{it['model_id']}` — **{it['name']}** | base: {it.get('base_model') or '?'} "
            f"| {it.get('downloads', 0):,} downloads | files: {fdesc or 'n/a'} | {it.get('source_url')}"
        )
        if it.get("description_summary"):
            lines.append(f"  {it['description_summary'][:160]}")
    lines.append("\nUse `download_civitai_workflow(source='<ID or URL>')` to download, audit against the 5070 Ti, and save as a reusable Wiring Family.")
    return "\n".join(lines)


async def _tool_download_civitai_workflow(
    source: str = "",
    entry_name: str = "",
    import_all: bool = False,
    family_name: str = "",
    subfamily_name: str = "",
) -> str:
    import asyncio
    res = await asyncio.to_thread(
        import_civitai_workflow,
        source=source,
        entry_name=entry_name,
        import_all=bool(import_all),
        family_name=family_name,
        subfamily_name=subfamily_name,
        locked=True,
        director_selectable=True,
    )
    if not res.get("ok"):
        return f"Failed to import CivitAI workflow: {res.get('error') or 'unknown error'}"
    primary = res["primary"]
    audit = res.get("audit") or {}
    cfg = primary.get("config") or {}
    compat = (
        f"{audit['compatibility_pct']}% compatible ({audit.get('installed_count')}/{audit.get('executable_count')} nodes installed)"
        if audit.get("compatibility_pct") is not None
        else "offline (no live ComfyUI /object_info)"
    )
    missing = audit.get("missing_nodes") or []
    lines = [
        f"Imported {len(res['imported'])} Wiring Family preset(s) from {res.get('source_url') or source}:",
        f"- `wiring_family_id`: `{primary['id']}` ({primary['family']} / {primary['subfamily']})",
        f"- Format: {str(audit.get('format') or '?').upper()} | 5070 Ti Audit: {compat}",
        f"- Mapped LM-Runner pipeline: {primary.get('summary') or json.dumps(cfg)}",
    ]
    if missing:
        lines.append(f"- Missing custom nodes ({len(missing)}): {', '.join(missing[:12])}" + ("…" if len(missing) > 12 else ""))
    if len(res.get("pack_entries") or []) > 1:
        lines.append(f"- Other workflows in pack: {', '.join(res['pack_entries'][:8])}")
    return "\n".join(lines)


TOOLS = {
    "search_civitai_workflows": _tool_search_civitai_workflows,
    "download_civitai_workflow": _tool_download_civitai_workflow,
}

ALLOWED = {
    "search_civitai_workflows": {"query", "base_model", "sort", "limit"},
    "download_civitai_workflow": {"source", "entry_name", "import_all", "family_name", "subfamily_name"},
}
