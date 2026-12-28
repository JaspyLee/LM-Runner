"""LM-Runner Two-Way Sync Companion Node for Remote RTX 5070 Ti ComfyUI.

Install on the 5070 Ti PC:
  Copy this `lm_runner_sync` folder into `<ComfyUI>/custom_nodes/lm_runner_sync/`
  and restart ComfyUI.

Adds two strictly-contained endpoints onto ComfyUI's existing aiohttp server
(operating exclusively inside Stability Matrix's Images folder — the same root
served at /sm-images/):
  - POST /lm-sync/delete  {"paths": ["Text2Img/lmrunner/foo.png", ...]}
  - POST /lm-sync/upload  {"path": "Text2Img/lmrunner/foo.png", "data_b64": "..."}
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from aiohttp import web
import folder_paths
from server import PromptServer


def _resolve_sm_images_root() -> Path:
    """Locate Stability Matrix's Images root (parent of ComfyUI's output folder when linked, or env override)."""
    env_dir = os.environ.get("LM_SYNC_IMAGES_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    out_dir = Path(folder_paths.get_output_directory()).resolve()
    # Stability Matrix maps ComfyUI output -> <SM>/Images/Text2Img
    if out_dir.name.lower() == "text2img" and out_dir.parent.name.lower() == "images":
        return out_dir.parent.resolve()
    # Fallback: check sibling Images dir up the Stability Matrix tree
    for p in out_dir.parents:
        cand = p / "Images"
        if cand.is_dir() and (cand / "Text2Img").is_dir():
            return cand.resolve()
    return out_dir


def _safe_target(root: Path, rel: str) -> Path:
    clean = str(rel or "").replace("\\", "/").strip().lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise ValueError("Invalid relative path")
    target = (root / clean).resolve()
    if target == root or root not in target.parents:
        raise ValueError("Path escapes Images root")
    return target


routes = PromptServer.instance.routes


@routes.post("/lm-sync/delete")
async def lm_sync_delete(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
    paths = body.get("paths") or []
    if not isinstance(paths, list):
        return web.json_response({"ok": False, "error": "paths must be a list"}, status=400)
    root = _resolve_sm_images_root()
    deleted, errors = [], []
    for rel in paths[:200]:
        try:
            target = _safe_target(root, rel)
            if target.is_dir():
                errors.append(f"Refused dir: {rel}")
                continue
            if target.is_file():
                target.unlink()
                deleted.append(str(rel))
        except Exception as e:
            errors.append(f"{rel}: {e}")
    return web.json_response({"ok": True, "root": str(root), "deleted": deleted, "errors": errors})


@routes.post("/lm-sync/upload")
async def lm_sync_upload(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
    rel = str(body.get("path") or "").strip()
    b64 = str(body.get("data_b64") or "").strip()
    if not rel or not b64:
        return web.json_response({"ok": False, "error": "Provide path and data_b64"}, status=400)
    root = _resolve_sm_images_root()
    try:
        target = _safe_target(root, rel)
        raw = base64.b64decode(b64)
        if len(raw) > 35 * 1024 * 1024:
            return web.json_response({"ok": False, "error": "File too large"}, status=413)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return web.json_response({"ok": True, "path": rel, "bytes": len(raw)})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
