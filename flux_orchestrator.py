"""FLUX.2 Klein Visual Reasoning & Orchestration Layer for ComfyUI + LM-Runner.

Translates conversational user requests into explicit masks, spatial coordinates,
and chained reference latents driven by parameterized JSON workflow templates:
  1. Visual Grounding & Inspection: Florence-2 (caption + phrase grounding [x1,y1,x2,y2])
     + SAM 2 clean segmentation masks + optional native VLM vision check.
  2. Spatial Logic & Layout Control: KJNodes CreateShapeMask + GrowMaskWithBlur +
     ConditioningSetMask + ConditioningCombine (localized prompts with #HEX codes)
     + optional Depth/Canny geometry lock.
  3. Surgical Editing & Reference Consistency: Flux2KleinMultiReferenceLatent /
     Y7 Multi-Ref (image1 canvas + locked image2..4 refs) + non-destructive
     SetLatentNoiseMask + Flux2KleinMaskRefController + IdentityFeatureTransferFinal (HARD_LOCK)
     with dynamic denoise (0.45-0.60 tweaks, 0.75-0.85 full object replacements).
  4. Execution & Self-Correction Loop: Parameterized JSON workflow templates,
     branching turn history stack (turn_0.png, turn_1.png, ...), untouched-region
     pixel integrity verification, and automatic revert + parameter-adjusted retry.

Pure Pillow + stdlib (zero numpy) so mcp-venv runs it directly alongside the bridge.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import random
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

import comfy_tools

COMFY = comfy_tools.COMFY
COMFY_DIR = comfy_tools.COMFY_DIR
LOCALAI_DIR = Path(r"D:\LocalAI")
WORKSPACE = Path(r"D:\LocalAI\agent-workspace")
STUDIO_ROOT = WORKSPACE / "studio"
TEMPLATE_DIR = LOCALAI_DIR / "workflows" / "orchestrator"
WORKFLOW_DIRS = [
    LOCALAI_DIR / "workflows",
    COMFY_DIR / "user" / "default" / "workflows",
]

ORCHESTRATOR_SYSTEM_PROMPT = """You are the visual reasoning and orchestration layer controlling FLUX.2 Klein in ComfyUI.
Because FLUX.2 Klein's text encoder cannot perceive images directly, translate the user's conversational request into explicit masks, spatial coordinates, localized prompts (with exact #HEX color codes when relevant), and chained reference latents rather than passing a raw text prompt alone.

Rules:
1. Choose the right parameterized template:
   - "layout": New image generation from scratch OR multi-subject/crowded scene requiring explicit spatial layout.
     - IMPORTANT: `global_prompt` MUST describe the COMPLETE scene including EVERY subject, its position (left/right/center), and its exact color/material!
     - Put ONLY localized foreground subjects (1-3 distinct non-overlapping objects) in `regions` with normalized [x1, y1, x2, y2] boxes (0.0 to 1.0) and localized prompts (with exact #HEX colors). Do NOT add full-frame "background" or "tabletop" regions that cover the whole image.
   - "masked_edit": Surgical edit on an existing active canvas (changing color/material, replacing an object, inserting a new object, editing background or clothing). Never ask the user to draw a mask.
     - Set `edit_mode` = "edit_existing" when modifying/recoloring/replacing an object already present in the scene, and set `target_phrase` to ONLY that existing object (e.g. "red mug", "jacket", "lamp").
     - Set `edit_mode` = "insert_object" when ADDING a brand-new object/animal/person that does NOT yet exist on the canvas. Set `target_phrase` to the supporting surface (e.g. "grass meadow", "tabletop") AND set `insert_bbox` to the exact compact normalized [x1, y1, x2, y2] box (15%-35% width/height) where the new object should appear!
     - Set `edit_severity` = "color_material" (denoise 0.55) for color, lighting, texture, or material tweaks.
     - Set `edit_severity` = "object_replace" (denoise 0.80) for full object replacement, removal, or new object insertion.
     - Set `hard_lock` = true ONLY when locked character/subject refs (Figure 2-4) are attached OR when editing around an established person/character whose face/identity must stay identical. Set `hard_lock` = false for landscape/still-life object insertions with no character to lock.
     - Keep `geometry_lock` = "none" unless strict structural depth/edge transfer is explicitly needed.
   - "multiref": Composing or transferring subjects/props/logos across the active canvas (image 1) and locked references (image 2-4). Refer to images positionally in plain English ("the character in Figure 1", "the logo from Figure 2"). Set `hard_lock` = true to prevent identity drift.
2. For `verify_keywords`, output 2-4 simple single visual nouns/colors that a captioner will see (e.g. ["blue", "mug", "lamp"], NEVER hex codes).
3. Output ONLY valid JSON matching this compact schema (no markdown fences, no prose):
{
  "template": "layout" | "masked_edit" | "multiref",
  "reasoning": "1-sentence orchestration rationale",
  "global_prompt": "detailed FLUX.2 prompt describing the desired result",
  "edit_mode": "edit_existing" | "insert_object",
  "target_phrase": "short grounding phrase for Florence-2 -> SAM2 (required for masked_edit, else empty)",
  "insert_bbox": [0.40, 0.35, 0.72, 0.72],
  "fallback_bbox": [0.15, 0.15, 0.85, 0.85],
  "edit_severity": "color_material" | "object_replace" | "compose",
  "denoise": 0.55,
  "feather": 12,
  "expand_mask": 8,
  "hard_lock": true,
  "geometry_lock": "none" | "depth" | "canny",
  "regions": [
    {"label": "subject", "prompt": "localized prompt with #HEX", "bbox": [0.1, 0.1, 0.5, 0.9], "shape": "square", "strength": 1.0}
  ],
  "verify_keywords": ["keyword1", "keyword2"]
}"""


def _comfy_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        COMFY + path,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"ComfyUI HTTP {e.code} on {path}: {body}") from e


def _comfy_run_full(wf: dict, timeout: int = 600) -> tuple[dict, float]:
    """Dispatch a ComfyUI API workflow and return full outputs dict + elapsed seconds."""
    if not comfy_tools.up():
        raise RuntimeError("ComfyUI is offline at 127.0.0.1:8188")
    pid = _comfy_post("/prompt", {"prompt": wf, "client_id": "lmrunner-orch"})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=30) as resp:
            h = json.load(resp)
        if pid in h and h[pid].get("status", {}).get("completed") is not None:
            st = h[pid]["status"]
            if st.get("status_str") != "success":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                detail = msgs[0][1].get("exception_message", "")[:400] if msgs else str(st)[:400]
                node_t = msgs[0][1].get("node_type", "") if msgs else ""
                raise RuntimeError(f"ComfyUI execution error ({node_t}): {detail}")
            return h[pid].get("outputs", {}), round(time.time() - t0, 2)
        time.sleep(0.45)
    raise TimeoutError(f"ComfyUI job {pid} timed out after {timeout}s")


def _fit_working_size(w: int, h: int, max_mp: float = 1.15) -> tuple[int, int]:
    """Scale (w, h) proportionally to fit within max_mp megapixels, snapped to multiples of 16."""
    w, h = max(64, int(w)), max(64, int(h))
    px = w * h
    limit = int(max_mp * 1_000_000)
    if px > limit:
        scale = math.sqrt(limit / px)
        w, h = int(round(w * scale)), int(round(h * scale))
    tw = max(512, min(1536, (w // 16) * 16))
    th = max(512, min(1536, (h // 16) * 16))
    return tw, th


def _stage_input(src_path: Path, prefix: str = "orch", target_size: tuple[int, int] | None = None, is_mask: bool = False) -> str:
    """Copy (or proportionally resize) a workspace image into ComfyUI/input and return its filename."""
    inp_dir = COMFY_DIR / "input"
    inp_dir.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix.lower() if src_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
    name = f"{prefix}_{int(time.time() * 1000)}_{random.randint(100, 999)}{'.png' if target_size else ext}"
    dst = inp_dir / name
    if target_size:
        with Image.open(src_path) as im:
            if im.size != target_size:
                resamp = Image.Resampling.BILINEAR if is_mask else Image.Resampling.LANCZOS
                im = (im.convert("L") if is_mask else im.convert("RGB")).resize(target_size, resamp)
                im.save(dst)
                return name
    shutil.copy2(src_path, dst)
    return name


def _composite_highres_edit(orig_canvas: Path, edited_work: Path, mask_path: Path, out_path: Path, feather_px: int = 16) -> tuple[int, int]:
    """Composite a working-resolution masked edit back onto a high-res (>1.35 MP) original canvas,
    upscaling the edited patch with Real-ESRGAN 2x when scale >= 1.45 so sharpness matches seamlessly
    while keeping 100% of untouched pixels bit-exact at original full resolution."""
    with Image.open(orig_canvas) as o_im, Image.open(edited_work) as e_im, Image.open(mask_path) as m_im:
        orig = o_im.convert("RGB")
        ow, oh = orig.size
        ew, eh = e_im.size
        if ow <= ew + 32 and oh <= eh + 32:
            shutil.copy2(edited_work, out_path)
            return ew, eh
        scale_needed = max(ow / max(1, ew), oh / max(1, eh))
        hi_edit = None
        if scale_needed >= 1.45:
            try:
                tmp_up = out_path.with_name(out_path.stem + "_esrgan_tmp.png")
                up_p, _, _ = comfy_tools.flux_upscale(edited_work, tmp_up, scale=2, anime=False, hires=False)
                with Image.open(up_p) as uim:
                    hi_edit = uim.convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
                try:
                    tmp_up.unlink()
                except OSError:
                    pass
            except Exception:
                hi_edit = None
        if hi_edit is None:
            hi_edit = e_im.convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
        # Smooth feathered mask in full-res space so the seam is invisible
        m = m_im.convert("L").resize((ow, oh), Image.Resampling.BILINEAR)
        if feather_px > 0:
            m = m.filter(ImageFilter.GaussianBlur(radius=max(4, int(feather_px * scale_needed * 0.6))))
        comp = Image.composite(hi_edit, orig, m)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comp.save(out_path)
        return ow, oh


def _copy_comfy_image(img_meta: dict, dst_path: Path) -> Path:
    src = COMFY_DIR / "output" / img_meta.get("subfolder", "") / img_meta["filename"]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_path)
    return dst_path


def _extract_show_text(outputs: dict, node_id: str) -> str:
    """Extract text returned by Y7Nodes_ShowAnything from ComfyUI history outputs."""
    out = outputs.get(str(node_id)) or {}
    txt = out.get("text")
    if isinstance(txt, list):
        return "\n".join(str(x) for x in txt if x is not None).strip()
    return str(txt or "").strip()


def _parse_florence_json(raw_text: str) -> dict:
    """Parse Florence-2 `data` JSON (bboxes & labels) returned via ShowAnything."""
    if not raw_text:
        return {"bboxes": [], "labels": []}
    s = raw_text.strip()
    # Try direct JSON or Python literal dict/list
    for candidate in (s, s.replace("'", '"')):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, list) and obj:
                obj = obj[0]
            if isinstance(obj, dict):
                return {
                    "bboxes": obj.get("bboxes") or obj.get("quad_boxes") or [],
                    "labels": obj.get("labels") or [],
                }
        except Exception:
            pass
    # Regex fallback for [[x1, y1, x2, y2], ...]
    boxes = []
    for m in re.finditer(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", s):
        boxes.append([float(m.group(i)) for i in range(1, 5)])
    return {"bboxes": boxes, "labels": []}


def _flux_stack() -> dict:
    fm = comfy_tools.flux_models(family="flux2")
    if not fm.get("ready"):
        raise RuntimeError("FLUX.2 Klein stack not ready: " + ", ".join(fm.get("missing") or []))
    return fm


# ============================================================================
# Parameterized JSON Workflow Templates (Saved to disk & populated at dispatch)
# ============================================================================

def build_template_inspect() -> dict:
    return {
        "_meta": {
            "name": "LM-Runner FLUX.2 Visual Grounding & Inspection",
            "template_id": "inspect",
            "description": "Florence-2 detailed caption + phrase grounding [x1,y1,x2,y2] -> SAM 2 clean segmentation mask.",
        },
        "1": {"class_type": "LoadImage", "inputs": {"image": "{{CANVAS_IMAGE}}"}},
        "2": {"class_type": "DownloadAndLoadFlorence2Model", "inputs": {"model": "microsoft/Florence-2-base-ft", "precision": "bf16", "attention": "sdpa"}},
        "3": {
            "class_type": "Florence2Run",
            "inputs": {
                "image": ["1", 0], "florence2_model": ["2", 0],
                "text_input": "", "task": "more_detailed_caption", "fill_mask": False,
                "keep_model_loaded": True, "max_new_tokens": 256, "num_beams": 3, "do_sample": False, "seed": 42,
            },
        },
        "4": {"class_type": "Y7Nodes_ShowAnything", "inputs": {"anything": ["3", 2]}},
        "5": {
            "class_type": "Florence2Run",
            "inputs": {
                "image": ["1", 0], "florence2_model": ["2", 0],
                "text_input": "{{TARGET_PHRASE}}", "task": "caption_to_phrase_grounding", "fill_mask": True,
                "keep_model_loaded": False, "max_new_tokens": 256, "num_beams": 3, "do_sample": False, "seed": 42,
            },
        },
        "6": {"class_type": "Y7Nodes_ShowAnything", "inputs": {"anything": ["5", 3]}},
        "7": {"class_type": "Florence2toCoordinates", "inputs": {"data": ["5", 3], "index": "{{BOX_INDEX}}", "batch": False}},
        "8": {"class_type": "DownloadAndLoadSAM2Model", "inputs": {"model": "sam2_hiera_base_plus.safetensors", "segmentor": "single_image", "device": "cuda", "precision": "bf16"}},
        "9": {"class_type": "Sam2Segmentation", "inputs": {"sam2_model": ["8", 0], "image": ["1", 0], "bboxes": ["7", 1], "keep_model_loaded": False}},
        "10": {"class_type": "GrowMaskWithBlur", "inputs": {"mask": ["9", 0], "expand": 8, "incremental_expandrate": 0.0, "tapered_corners": True, "flip_input": False, "blur_radius": 8.0, "lerp_alpha": 1.0, "decay_factor": 1.0, "fill_holes": True}},
        "11": {"class_type": "MaskToImage", "inputs": {"mask": ["10", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "{{MASK_PREFIX}}"}},
    }


def build_template_layout(fm: dict | None = None) -> dict:
    fm = fm or _flux_stack()
    return {
        "_meta": {
            "name": "LM-Runner FLUX.2 Orchestrator - Layout Generation",
            "template_id": "layout",
            "description": "Spatial layout generation using KJNodes CreateShapeMask + ConditioningSetMask + ConditioningCombine on FLUX.2 Klein.",
        },
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": fm["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": fm["clip"], "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": fm["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{GLOBAL_PROMPT}}", "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "Flux2Scheduler", "inputs": {"steps": fm["default_steps"], "width": 1024, "height": 1024}},
        "10": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": fm["default_cfg"]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "{{OUT_PREFIX}}"}},
    }


def build_template_masked_edit(fm: dict | None = None) -> dict:
    fm = fm or _flux_stack()
    return {
        "_meta": {
            "name": "LM-Runner FLUX.2 Orchestrator - Masked Surgical Edit",
            "template_id": "masked_edit",
            "description": "Non-destructive SetLatentNoiseMask + Flux2KleinMaskRefController + IdentityFeatureTransferFinal (HARD_LOCK) with dynamic denoise.",
        },
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": fm["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": fm["clip"], "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": fm["vae"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "{{CANVAS_IMAGE}}"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "{{MASK_IMAGE}}"}},
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["7", 0], "mask": ["6", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{GLOBAL_PROMPT}}", "clip": ["2", 0]}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "11": {"class_type": "Flux2KleinMultiReferenceLatent", "inputs": {"conditioning": ["9", 0], "latent_1": ["7", 0]}},
        "12": {"class_type": "Flux2KleinMultiReferenceLatent", "inputs": {"conditioning": ["10", 0], "latent_1": ["7", 0]}},
        "13": {
            "class_type": "Flux2KleinMaskRefController",
            "inputs": {
                "conditioning": ["11", 0], "mask": ["6", 0],
                "strength": 0.85, "invert_mask": True, "feather": 2, "reference_index": 0, "debug": False,
            },
        },
        "14": {
            "class_type": "IdentityFeatureTransferFinal",
            "inputs": {
                "model": ["1", 0], "preset": "HARD_LOCK", "enabled": True,
                "reference_index": 0, "reference_indices": "all",
                "similarity_floor": 0.04, "softmax_temperature": 0.025, "mask_threshold": 1.0,
                "double_blocks": "0:0.15,1:0.20,2:0.25,3:0.30,4:0.30,5:0.25,6:0.20,7:0.15",
                "single_blocks": "0:0.10,1:0.10,2:0.10,3:0.10",
                "debug": False, "mask_behavior": "focus_only",
            },
        },
        "15": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "16": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "17": {"class_type": "Flux2Scheduler", "inputs": {"steps": 10, "width": 1024, "height": 1024}},
        "18": {"class_type": "SplitSigmas", "inputs": {"sigmas": ["17", 0], "step": 2}},
        "19": {"class_type": "CFGGuider", "inputs": {"model": ["14", 0], "positive": ["13", 0], "negative": ["12", 0], "cfg": fm["default_cfg"]}},
        "20": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["15", 0], "guider": ["19", 0], "sampler": ["16", 0], "sigmas": ["18", 1], "latent_image": ["8", 0]}},
        "21": {"class_type": "VAEDecode", "inputs": {"samples": ["20", 0], "vae": ["3", 0]}},
        "22": {"class_type": "SaveImage", "inputs": {"images": ["21", 0], "filename_prefix": "{{OUT_PREFIX}}"}},
    }


def build_template_multiref(fm: dict | None = None) -> dict:
    fm = fm or _flux_stack()
    return {
        "_meta": {
            "name": "LM-Runner FLUX.2 Orchestrator - Multi-Ref Composition",
            "template_id": "multiref",
            "description": "Chains active canvas (image 1) + up to 3 locked reference latents (image 2-4) with IdentityFeatureTransferFinal (HARD_LOCK).",
        },
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": fm["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": fm["clip"], "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": fm["vae"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "{{CANVAS_IMAGE}}"}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{GLOBAL_PROMPT}}", "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "8": {"class_type": "Flux2KleinMultiReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent_1": ["5", 0]}},
        "9": {"class_type": "Flux2KleinMultiReferenceLatent", "inputs": {"conditioning": ["7", 0], "latent_1": ["5", 0]}},
        "10": {
            "class_type": "IdentityFeatureTransferFinal",
            "inputs": {
                "model": ["1", 0], "preset": "HARD_LOCK", "enabled": True,
                "reference_index": 0, "reference_indices": "all",
                "similarity_floor": 0.04, "softmax_temperature": 0.025, "mask_threshold": 1.0,
                "double_blocks": "0:0.15,1:0.20,2:0.25,3:0.30,4:0.30,5:0.25,6:0.20,7:0.15",
                "single_blocks": "0:0.10,1:0.10,2:0.10,3:0.10",
                "debug": False, "mask_behavior": "focus_only",
            },
        },
        "11": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "Flux2Scheduler", "inputs": {"steps": fm["default_steps"], "width": 1024, "height": 1024}},
        "15": {"class_type": "CFGGuider", "inputs": {"model": ["10", 0], "positive": ["8", 0], "negative": ["9", 0], "cfg": fm["default_cfg"]}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["12", 0], "guider": ["15", 0], "sampler": ["13", 0], "sigmas": ["14", 0], "latent_image": ["11", 0]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["3", 0]}},
        "18": {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": "{{OUT_PREFIX}}"}},
    }


def ensure_templates() -> list[str]:
    """Write parameterized JSON workflow templates to disk if not present (or refresh)."""
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    fm = _flux_stack()
    specs = {
        "LM-Runner_FLUX2_Orchestrator_Inspect.json": build_template_inspect(),
        "LM-Runner_FLUX2_Orchestrator_Layout.json": build_template_layout(fm),
        "LM-Runner_FLUX2_Orchestrator_MaskedEdit.json": build_template_masked_edit(fm),
        "LM-Runner_FLUX2_Orchestrator_MultiRef.json": build_template_multiref(fm),
    }
    written = []
    for fname, data in specs.items():
        text = json.dumps(data, indent=2) + "\n"
        (TEMPLATE_DIR / fname).write_text(text, encoding="utf-8")
        for wd in WORKFLOW_DIRS:
            wd.mkdir(parents=True, exist_ok=True)
            (wd / fname).write_text(text, encoding="utf-8")
        written.append(fname)
    return written


def _load_template(fname: str) -> dict:
    p = TEMPLATE_DIR / fname
    if not p.is_file():
        ensure_templates()
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("_meta", None)
    return data


# ============================================================================
# Pillar 1: Visual Grounding & Inspection (Florence-2 + SAM 2 + Optional VLM)
# ============================================================================

def inspect_and_ground(
    image_path: Path,
    target_phrase: str = "",
    out_mask_path: Path | None = None,
    out_overlay_path: Path | None = None,
    expand_mask: int = 8,
    feather: int = 10,
    fallback_bbox: list[float] | None = None,
    edit_mode: str = "edit_existing",
    insert_bbox: list[float] | None = None,
) -> dict:
    """Inspect canvas with Florence-2 (`more_detailed_caption`) and optionally generate a
    clean pixel mask via Florence-2 (`caption_to_phrase_grounding`) -> SAM 2 (`Sam2Segmentation`).
    In `insert_object` mode, intersects wide surface masks with `insert_bbox` so untouched regions stay clean.
    """
    image_path = Path(image_path)
    with Image.open(image_path) as im:
        W, H = im.size
    # Grounding & Florence-2 run much faster at <=1.15 MP and map cleanly back to (W, H)
    gw, gh = _fit_working_size(W, H, max_mp=1.15)
    staged = _stage_input(image_path, "insp", target_size=(gw, gh) if (gw != W or gh != H) else None)
    stamp = int(time.time() * 1000)

    # Caption-only inspection if no target_phrase requested
    if not target_phrase.strip():
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": staged}},
            "2": {"class_type": "DownloadAndLoadFlorence2Model", "inputs": {"model": "microsoft/Florence-2-base-ft", "precision": "bf16", "attention": "sdpa"}},
            "3": {
                "class_type": "Florence2Run",
                "inputs": {
                    "image": ["1", 0], "florence2_model": ["2", 0],
                    "text_input": "", "task": "more_detailed_caption", "fill_mask": False,
                    "keep_model_loaded": True, "max_new_tokens": 256, "num_beams": 3, "do_sample": False, "seed": 42,
                },
            },
            "4": {"class_type": "Y7Nodes_ShowAnything", "inputs": {"anything": ["3", 2]}},
            "5": {
                "class_type": "Florence2Run",
                "inputs": {
                    "image": ["1", 0], "florence2_model": ["2", 0],
                    "text_input": "", "task": "dense_region_caption", "fill_mask": False,
                    "keep_model_loaded": False, "max_new_tokens": 256, "num_beams": 3, "do_sample": False, "seed": 42,
                },
            },
            "6": {"class_type": "Y7Nodes_ShowAnything", "inputs": {"anything": ["5", 3]}},
        }
        outputs, secs = _comfy_run_full(wf, timeout=240)
        caption = _extract_show_text(outputs, "4")
        parsed = _parse_florence_json(_extract_show_text(outputs, "6"))
        return {
            "ok": True,
            "width": W, "height": H,
            "caption": caption,
            "regions": [
                {"label": lbl, "bbox": box}
                for lbl, box in zip(parsed["labels"][:12], parsed["bboxes"][:12])
            ],
            "secs": secs,
        }

    # Fast path for insert_object: a standing inserted subject rises above the ground horizon and
    # needs comfortable breathing room around its full silhouette (head/antlers/limbs/shadow) so
    # SetLatentNoiseMask never clips extremities at the box border.
    if edit_mode == "insert_object" and out_mask_path:
        ibox = insert_bbox if (insert_bbox and len(insert_bbox) == 4) else (fallback_bbox if (fallback_bbox and len(fallback_bbox) == 4) else [0.30, 0.28, 0.74, 0.76])
        ix1, iy1, ix2, iy2 = _norm_or_px_box(ibox, W, H)
        cx, cy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
        bw = max(int(W * 0.38), int((ix2 - ix1) * 1.45))
        bh = max(int(H * 0.40), int((iy2 - iy1) * 1.38))
        bw = min(int(W * 0.62), bw)
        bh = min(int(H * 0.65), bh)
        ix1, ix2 = max(0, cx - bw // 2), min(W, cx + bw // 2)
        iy1, iy2 = max(0, cy - bh // 2), min(H, cy + bh // 2)
        sx = W / max(1, gw)
        loc = Image.new("L", (W, H), 0)
        ImageDraw.Draw(loc).rounded_rectangle([ix1, iy1, ix2, iy2], radius=max(32, min(ix2 - ix1, iy2 - iy1) // 4), fill=255)
        loc = loc.filter(ImageFilter.GaussianBlur(radius=max(12, int(feather * sx))))
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        loc.save(out_mask_path)
        if out_overlay_path:
            _make_mask_overlay(image_path, out_mask_path, out_overlay_path, [[ix1, iy1, ix2, iy2]])
        return {
            "ok": True,
            "width": W, "height": H,
            "caption": "",
            "target_phrase": target_phrase,
            "bboxes": [[ix1, iy1, ix2, iy2]],
            "labels": [],
            "mask_coverage": round(ImageStat.Stat(loc).mean[0] / 255.0, 4),
            "mask_source": "insert_bbox_shape",
            "secs": 0.1,
        }

    # Ground target phrase -> SAM 2 mask!
    wf = _load_template("LM-Runner_FLUX2_Orchestrator_Inspect.json")
    wf["1"]["inputs"]["image"] = staged
    wf["5"]["inputs"]["text_input"] = target_phrase.strip()
    wf["7"]["inputs"]["index"] = "0"
    wf["10"]["inputs"]["expand"] = int(max(0, min(64, expand_mask)))
    wf["10"]["inputs"]["blur_radius"] = float(max(0.0, min(64.0, feather)))
    wf["12"]["inputs"]["filename_prefix"] = f"lmrunner/orch_mask_{stamp}"

    caption = ""
    parsed = {"bboxes": [], "labels": []}
    mask_source = "florence2+sam2"
    secs = 0.0
    try:
        outputs, secs = _comfy_run_full(wf, timeout=240)
        caption = _extract_show_text(outputs, "4")
        parsed = _parse_florence_json(_extract_show_text(outputs, "6"))
        mask_imgs = (outputs.get("12") or {}).get("images") or []
        if mask_imgs and out_mask_path:
            _copy_comfy_image(mask_imgs[0], out_mask_path)
    except Exception as e:
        # If Florence-2 found zero bboxes for the phrase, fall back cleanly to shape mask
        mask_source = f"fallback_shape ({str(e)[:80]})"

    # Verify non-empty and properly scoped mask; scale bboxes back to (W, H) if grounded at (gw, gh)
    sx, sy = W / max(1, gw), H / max(1, gh)
    bboxes = []
    for b in (parsed.get("bboxes") or []):
        if len(b) >= 4:
            bboxes.append([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
    mask_coverage = 0.0
    bbox_too_wide = False
    if bboxes and len(bboxes[0]) >= 4:
        bx1, by1, bx2, by2 = _norm_or_px_box(bboxes[0], W, H)
        b_area = ((bx2 - bx1) * (by2 - by1)) / max(1, W * H)
        if b_area > 0.88:
            bbox_too_wide = True
    if out_mask_path and out_mask_path.is_file():
        with Image.open(out_mask_path) as m_im:
            mg = m_im.convert("L")
            if mg.size != (W, H):
                mg = mg.resize((W, H), Image.Resampling.BILINEAR)
                mg.save(out_mask_path)
            mask_coverage = ImageStat.Stat(mg).mean[0] / 255.0

    # In insert_object mode, a standing subject (animal/person/object) sits on the surface AND
    # rises above the horizon/surface line, so intersecting with a flat ground SAM 2 mask would clip
    # its upper silhouette (head/antlers/top). Use a cleanly feathered rounded insert_bbox directly!
    if out_mask_path and edit_mode == "insert_object":
        ibox = insert_bbox if (insert_bbox and len(insert_bbox) == 4) else (fallback_bbox if (fallback_bbox and len(fallback_bbox) == 4) else [0.32, 0.30, 0.72, 0.76])
        ix1, iy1, ix2, iy2 = _norm_or_px_box(ibox, W, H)
        # Keep insert_bbox compact (not full-frame) with comfortable headroom
        if ((ix2 - ix1) * (iy2 - iy1)) / max(1, W * H) > 0.48:
            cx, cy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
            hw, hh = int(W * 0.22), int(H * 0.25)
            ix1, iy1, ix2, iy2 = max(0, cx - hw), max(0, cy - hh), min(W, cx + hw), min(H, cy + hh)
        loc = Image.new("L", (W, H), 0)
        ImageDraw.Draw(loc).rounded_rectangle([ix1, iy1, ix2, iy2], radius=max(24, min(ix2 - ix1, iy2 - iy1) // 4), fill=255)
        loc = loc.filter(ImageFilter.GaussianBlur(radius=max(10, int(feather * sx))))
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        loc.save(out_mask_path)
        mask_coverage = ImageStat.Stat(loc).mean[0] / 255.0
        mask_source = "insert_bbox_shape"
        bboxes = [[ix1, iy1, ix2, iy2]]
    elif out_mask_path and (not out_mask_path.is_file() or mask_coverage < 0.002 or (bbox_too_wide and mask_coverage > 0.62)):
        box = fallback_bbox if (fallback_bbox and len(fallback_bbox) == 4) else [0.15, 0.15, 0.85, 0.85]
        x1, y1, x2, y2 = _norm_or_px_box(box, W, H)
        mg = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mg).rectangle([x1, y1, x2, y2], fill=255)
        if feather > 0:
            mg = mg.filter(ImageFilter.GaussianBlur(radius=max(2, int(feather * sx))))
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        mg.save(out_mask_path)
        mask_coverage = ImageStat.Stat(mg).mean[0] / 255.0
        mask_source = "fallback_shape_mask"
        bboxes = [[x1, y1, x2, y2]]

    if out_mask_path and out_mask_path.is_file() and out_overlay_path:
        _make_mask_overlay(image_path, out_mask_path, out_overlay_path, bboxes)

    return {
        "ok": True,
        "width": W, "height": H,
        "caption": caption,
        "target_phrase": target_phrase,
        "bboxes": bboxes,
        "labels": parsed.get("labels") or [],
        "mask_coverage": round(mask_coverage, 4),
        "mask_source": mask_source,
        "secs": secs,
    }


def _norm_or_px_box(box: list[float], W: int, H: int) -> tuple[int, int, int, int]:
    """Convert normalized [0..1] OR pixel [x1,y1,x2,y2] bbox to clamped pixel coordinates."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    if max(x1, y1, x2, y2) <= 1.05:
        x1, x2 = x1 * W, x2 * W
        y1, y2 = y1 * H, y2 * H
    ix1 = max(0, min(W - 8, int(round(min(x1, x2)))))
    iy1 = max(0, min(H - 8, int(round(min(y1, y2)))))
    ix2 = max(ix1 + 8, min(W, int(round(max(x1, x2)))))
    iy2 = max(iy1 + 8, min(H, int(round(max(y1, y2)))))
    return ix1, iy1, ix2, iy2


def _make_mask_overlay(canvas_path: Path, mask_path: Path, out_path: Path, bboxes: list | None = None) -> None:
    """Create a crisp cyan/magenta visual mask overlay image for user & inspection review."""
    with Image.open(canvas_path) as base_im, Image.open(mask_path) as mask_im:
        base = base_im.convert("RGBA")
        m = mask_im.convert("L").resize(base.size, Image.Resampling.BILINEAR)
        tint = Image.new("RGBA", base.size, (25, 230, 255, 0))
        # Alpha = 42% inside masked region
        alpha = m.point(lambda v: int(v * 0.44))
        tint.putalpha(alpha)
        comp = Image.alpha_composite(base, tint)
        draw = ImageDraw.Draw(comp)
        for box in (bboxes or [])[:4]:
            if len(box) >= 4:
                x1, y1, x2, y2 = _norm_or_px_box(box, base.width, base.height)
                draw.rectangle([x1, y1, x2, y2], outline=(255, 70, 210, 230), width=3)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comp.convert("RGB").save(out_path)


def _measure_untouched_drift(before_path: Path, after_path: Path, mask_path: Path) -> float:
    """Pure-PIL pixel-MAE outside the dilated mask (0.0 = untouched, 1.0 = totally changed)."""
    with Image.open(before_path) as b_im, Image.open(after_path) as a_im, Image.open(mask_path) as m_im:
        b = b_im.convert("RGB")
        a = a_im.convert("RGB").resize(b.size, Image.Resampling.BILINEAR)
        # Dilate mask slightly to forgive edge feathering
        m = m_im.convert("L").resize(b.size, Image.Resampling.BILINEAR).filter(ImageFilter.MaxFilter(15))
        inv = m.point(lambda v: 255 if v < 32 else 0)
        diff = ImageChops.difference(b, a).convert("L")
        stat = ImageStat.Stat(diff, mask=inv)
        if not stat.count or stat.count[0] < 100:
            return 0.0
        return round(stat.mean[0] / 255.0, 4)


# ============================================================================
# LLM Visual Planner & Post-Render Verifier (Qwen4 + Auto-VLM if image-capable)
# ============================================================================

def _llm_info(llm_base: str = "http://127.0.0.1:8080/v1") -> tuple[str, bool]:
    """Return (served_model_id, supports_image_input)."""
    try:
        with urllib.request.urlopen(llm_base.rstrip("/") + "/models", timeout=5) as resp:
            data = json.load(resp).get("data") or []
        if data:
            m = data[0]
            mods = ((m.get("architecture") or {}).get("input_modalities")) or []
            return m.get("id") or "qwen4-35b-heretic", ("image" in mods)
    except Exception:
        pass
    return "qwen4-35b-heretic", False


def _image_to_data_url(path: Path, max_side: int = 768) -> str:
    import io
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_obj(raw: str) -> dict:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    idx = s.find("{")
    if idx < 0:
        raise ValueError("No JSON object in LLM response")
    obj, _ = json.JSONDecoder().raw_decode(s[idx:])
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


def plan_turn_with_llm(
    user_request: str,
    canvas_path: Path | None,
    inspection: dict | None,
    locked_refs: list[dict],
    width: int,
    height: int,
    force_template: str = "",
    llm_base: str = "http://127.0.0.1:8080/v1",
) -> dict:
    """Use the local LLM (with native vision if available + Florence-2 scene graph) to
    translate a conversational user request into an explicit orchestration plan."""
    model_id, has_vision = _llm_info(llm_base)

    ctx_lines = [
        f"User request: {user_request}",
        f"Target canvas size: {width}x{height}",
        f"Active canvas exists: {'yes' if canvas_path else 'no (generating turn_0 from scratch)'}",
    ]
    if force_template:
        ctx_lines.append(f"Preferred template override: {force_template}")
    if inspection:
        ctx_lines.append(f"Florence-2 visual inspection of active canvas: {inspection.get('caption') or 'N/A'}")
        regs = inspection.get("regions") or []
        if regs:
            ctx_lines.append("Detected objects/regions (pixel bboxes): " + json.dumps(regs[:10]))
    if locked_refs:
        ctx_lines.append("Locked reference images chained as Figure 2..4: " + ", ".join(
            f"Figure {i+2}: {r.get('label') or r.get('rel')}" for i, r in enumerate(locked_refs[:3])
        ))
    user_text = "\n".join(ctx_lines)

    if has_vision and canvas_path and canvas_path.is_file():
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": _image_to_data_url(canvas_path)}},
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = user_text

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.25,
        "max_tokens": 1200,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        req = urllib.request.Request(
            llm_base.rstrip("/") + "/chat/completions",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            j = json.load(resp)
        raw = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        plan = _extract_json_obj(raw)
    except Exception as e:
        # Deterministic fallback if LLM is busy/offline
        tpl = force_template or ("masked_edit" if canvas_path else "layout")
        plan = {
            "template": tpl,
            "reasoning": f"Fallback heuristic plan ({str(e)[:80]})",
            "global_prompt": user_request,
            "target_phrase": user_request if tpl == "masked_edit" else "",
            "fallback_bbox": [0.15, 0.15, 0.85, 0.85],
            "edit_severity": "object_replace",
            "denoise": 0.78 if tpl == "masked_edit" else 1.0,
            "feather": 12,
            "expand_mask": 8,
            "hard_lock": bool(canvas_path or locked_refs),
            "geometry_lock": "none",
            "regions": [],
            "verify_keywords": [],
        }

    # Normalize & guard fields
    tpl = (force_template or plan.get("template") or ("masked_edit" if canvas_path else "layout")).strip().lower()
    if tpl not in ("layout", "masked_edit", "multiref"):
        tpl = "masked_edit" if canvas_path else "layout"
    if not canvas_path and tpl == "masked_edit":
        tpl = "multiref" if locked_refs else "layout"
    plan["template"] = tpl
    plan["global_prompt"] = (plan.get("global_prompt") or user_request).strip()
    plan["target_phrase"] = str(plan.get("target_phrase") or "").strip()
    sev = str(plan.get("edit_severity") or "object_replace").lower()
    plan["edit_severity"] = sev
    raw_den = plan.get("denoise")
    if tpl == "masked_edit":
        if sev == "color_material":
            plan["denoise"] = max(0.45, min(0.65, float(raw_den if raw_den is not None else 0.55)))
        else:
            plan["denoise"] = max(0.65, min(0.92, float(raw_den if raw_den is not None else 0.80)))
    else:
        plan["denoise"] = 1.0
    plan["feather"] = int(max(0, min(48, int(plan.get("feather") if plan.get("feather") is not None else 12))))
    plan["expand_mask"] = int(max(0, min(48, int(plan.get("expand_mask") if plan.get("expand_mask") is not None else 8))))
    emode = str(plan.get("edit_mode") or "").lower()
    if emode not in ("edit_existing", "insert_object"):
        emode = "insert_object" if re.search(r"\b(add|insert|place|put|spawn|introduce)\b", user_request, re.I) else "edit_existing"
    plan["edit_mode"] = emode
    if not (isinstance(plan.get("insert_bbox"), list) and len(plan["insert_bbox"]) == 4):
        plan["insert_bbox"] = plan.get("fallback_bbox") if (isinstance(plan.get("fallback_bbox"), list) and len(plan["fallback_bbox"]) == 4) else [0.35, 0.35, 0.72, 0.75]
    # Smart HARD_LOCK default: engage for locked character/subject refs or portrait/character edits,
    # NOT for inserting a new object into an empty landscape with no locked refs (where it slows sampling and fights the new object).
    default_lock = bool(locked_refs) or (tpl == "multiref")
    if tpl == "masked_edit" and emode == "insert_object" and not locked_refs:
        plan["hard_lock"] = False
    else:
        plan["hard_lock"] = bool(plan.get("hard_lock", default_lock))
    plan["geometry_lock"] = str(plan.get("geometry_lock") or "none").lower()
    plan["regions"] = plan.get("regions") if isinstance(plan.get("regions"), list) else []
    plan["verify_keywords"] = [str(k).lower() for k in (plan.get("verify_keywords") or []) if k]
    plan["planner_model"] = model_id
    plan["planner_vision"] = has_vision
    return plan


# ============================================================================
# Template Dispatchers (Layout, Masked Edit, Multi-Ref)
# ============================================================================

def _attach_locked_refs(wf: dict, pos_multi_id: str, neg_multi_id: str, ref_paths: list[Path], vae_node: str, start_idx: int = 2) -> list[str]:
    """Attach up to 3 locked reference images (latent_2..4) into Flux2KleinMultiReferenceLatent,
    capped at ~0.95 MP each so extra references never cause quadratic attention blowup."""
    attached = []
    for offset, rp in enumerate(ref_paths[:3]):
        slot = start_idx + offset
        if slot > 4:
            break
        with Image.open(rp) as rim:
            rw, rh = _fit_working_size(rim.width, rim.height, max_mp=0.95)
            need_rz = (rw != rim.width or rh != rim.height)
        staged = _stage_input(rp, f"ref{slot}", target_size=(rw, rh) if need_rz else None)
        lid = f"ref_load_{slot}"
        eid = f"ref_enc_{slot}"
        wf[lid] = {"class_type": "LoadImage", "inputs": {"image": staged}}
        wf[eid] = {"class_type": "VAEEncode", "inputs": {"pixels": [lid, 0], "vae": [vae_node, 0]}}
        wf[pos_multi_id]["inputs"][f"latent_{slot}"] = [eid, 0]
        wf[neg_multi_id]["inputs"][f"latent_{slot}"] = [eid, 0]
        attached.append(rp.name)
    return attached


def _attach_geometry_lock(wf: dict, pos_cond_ref: list, neg_cond_ref: list, canvas_node: str, vae_node: str, mode: str) -> tuple[list, list]:
    """Extract Canny or Marigold Depth from canvas_node and chain as structural ReferenceLatent."""
    if mode not in ("canny", "depth"):
        return pos_cond_ref, neg_cond_ref
    if mode == "canny":
        wf["geo_prep"] = {"class_type": "Canny", "inputs": {"image": [canvas_node, 0], "low_threshold": 0.2, "high_threshold": 0.5}}
        geo_img = ["geo_prep", 0]
    else:
        wf["geo_dm"] = {"class_type": "SeeThrough_LoadDepthModel", "inputs": {"model_id": "seethroughv0.0.1_marigold", "precision": "bf16"}}
        wf["geo_prep"] = {"class_type": "SeeThrough_GenerateDepth", "inputs": {"depth_model": ["geo_dm", 0], "image": [canvas_node, 0], "denoise_steps": 4, "ensemble_size": 1}}
        geo_img = ["geo_prep", 0]
    wf["geo_enc"] = {"class_type": "VAEEncode", "inputs": {"pixels": geo_img, "vae": [vae_node, 0]}}
    wf["geo_pos"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_cond_ref, "latent": ["geo_enc", 0]}}
    wf["geo_neg"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_cond_ref, "latent": ["geo_enc", 0]}}
    return ["geo_pos", 0], ["geo_neg", 0]


def dispatch_layout(
    plan: dict,
    out_path: Path,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    steps: int | None = None,
    locked_refs: list[Path] | None = None,
) -> dict:
    """Populate & dispatch LM-Runner_FLUX2_Orchestrator_Layout.json with KJNodes CreateShapeMask
    and localized ConditioningSetMask + ConditioningCombine."""
    fm = _flux_stack()
    width = max(512, min(1536, (int(width) // 16) * 16))
    height = max(512, min(1536, (int(height) // 16) * 16))
    steps = int(steps or fm["default_steps"])
    seed = int(seed if seed is not None else random.randint(1, 2**31 - 1))
    stamp = int(time.time() * 1000)

    wf = _load_template("LM-Runner_FLUX2_Orchestrator_Layout.json")
    wf["1"]["inputs"]["unet_name"] = fm["unet"]
    wf["2"]["inputs"]["clip_name"] = fm["clip"]
    wf["3"]["inputs"]["vae_name"] = fm["vae"]
    wf["4"]["inputs"]["text"] = plan["global_prompt"]
    wf["6"]["inputs"].update({"width": width, "height": height})
    wf["7"]["inputs"]["noise_seed"] = seed
    wf["9"]["inputs"].update({"steps": steps, "width": width, "height": height})
    wf["10"]["inputs"]["cfg"] = float(fm["default_cfg"])
    wf["13"]["inputs"]["filename_prefix"] = f"lmrunner/orch_layout_{stamp}"

    pos_ref = ["4", 0]
    neg_ref = ["5", 0]

    # Regional spatial conditioning via CreateShapeMask + GrowMaskWithBlur + ConditioningSetMask + ConditioningCombine
    # Skip full-frame background/tabletop regions (>68% area) so they don't dilute localized foreground subjects.
    regions = []
    for r in (plan.get("regions") or []):
        if not (isinstance(r, dict) and r.get("prompt") and len(r.get("bbox") or []) >= 4):
            continue
        x1, y1, x2, y2 = _norm_or_px_box(r["bbox"], width, height)
        area_frac = ((x2 - x1) * (y2 - y1)) / max(1, width * height)
        if area_frac > 0.68:
            continue
        regions.append(r)
    if regions:
        steps = max(steps, 6)
        wf["9"]["inputs"]["steps"] = steps
    applied_regions = 0
    for idx, reg in enumerate(regions[:3]):
        x1, y1, x2, y2 = _norm_or_px_box(reg["bbox"], width, height)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        sw = max(48, x2 - x1)
        sh = max(48, y2 - y1)
        shape = str(reg.get("shape") or "square").lower()
        if shape not in ("square", "circle", "triangle"):
            shape = "square"
        strength = float(max(0.25, min(1.2, float(reg.get("strength", 0.85)))))
        m_id = f"reg_mask_{idx}"
        b_id = f"reg_blur_{idx}"
        t_id = f"reg_txt_{idx}"
        c_id = f"reg_cset_{idx}"
        cmb_id = f"reg_cmb_{idx}"
        wf[m_id] = {
            "class_type": "CreateShapeMask",
            "inputs": {
                "shape": shape, "frames": 1,
                "location_x": cx, "location_y": cy, "grow": 0,
                "frame_width": width, "frame_height": height,
                "shape_width": sw, "shape_height": sh,
            },
        }
        wf[b_id] = {
            "class_type": "GrowMaskWithBlur",
            "inputs": {
                "mask": [m_id, 0], "expand": 4, "incremental_expandrate": 0.0,
                "tapered_corners": True, "flip_input": False, "blur_radius": 14.0,
                "lerp_alpha": 1.0, "decay_factor": 1.0, "fill_holes": False,
            },
        }
        wf[t_id] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(reg["prompt"]), "clip": ["2", 0]}}
        wf[c_id] = {
            "class_type": "ConditioningSetMask",
            "inputs": {"conditioning": [t_id, 0], "mask": [b_id, 0], "strength": strength, "set_cond_area": "default"},
        }
        wf[cmb_id] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": [c_id, 0]}}
        pos_ref = [cmb_id, 0]
        applied_regions += 1

    # Optional locked reference images even during layout generation
    if locked_refs:
        for idx, rp in enumerate(locked_refs[:3]):
            staged = _stage_input(rp, f"lref{idx}")
            lid, eid = f"lref_l_{idx}", f"lref_e_{idx}"
            pid, nid = f"lref_p_{idx}", f"lref_n_{idx}"
            wf[lid] = {"class_type": "LoadImage", "inputs": {"image": staged}}
            wf[eid] = {"class_type": "VAEEncode", "inputs": {"pixels": [lid, 0], "vae": ["3", 0]}}
            wf[pid] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_ref, "latent": [eid, 0]}}
            wf[nid] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_ref, "latent": [eid, 0]}}
            pos_ref, neg_ref = [pid, 0], [nid, 0]

    wf["10"]["inputs"]["positive"] = pos_ref
    wf["10"]["inputs"]["negative"] = neg_ref

    outputs, secs = _comfy_run_full(wf, timeout=600)
    imgs = (outputs.get("13") or {}).get("images") or []
    if not imgs:
        raise RuntimeError("Layout template returned no image")
    _copy_comfy_image(imgs[0], out_path)
    with Image.open(out_path) as im:
        rw, rh = im.size
    return {"path": str(out_path), "width": rw, "height": rh, "seed": seed, "steps": steps, "secs": secs, "regions_applied": applied_regions}


def dispatch_masked_edit(
    plan: dict,
    canvas_path: Path,
    mask_path: Path,
    out_path: Path,
    seed: int | None = None,
    locked_refs: list[Path] | None = None,
    denoise_override: float | None = None,
    ref_mask_strength: float = 0.85,
) -> dict:
    """Populate & dispatch LM-Runner_FLUX2_Orchestrator_MaskedEdit.json with non-destructive
    SetLatentNoiseMask, Flux2KleinMaskRefController, IdentityFeatureTransferFinal (HARD_LOCK),
    and dynamic denoise."""
    fm = _flux_stack()
    with Image.open(canvas_path) as cim:
        orig_w, orig_h = cim.size
    # Normalize oversized inputs (>1.15 MP, e.g. 2496x1760) to FLUX.2's native working grid (1248x880)
    # so VAEEncode + ReferenceLatent + Flux2Scheduler stay 100% aligned & 16x faster, then
    # composite the feathered edited patch cleanly back onto the full-res original canvas!
    work_w, work_h = _fit_working_size(orig_w, orig_h, max_mp=1.15)
    resized = (work_w != orig_w or work_h != orig_h)

    denoise = float(denoise_override if denoise_override is not None else plan.get("denoise", 0.75))
    denoise = max(0.35, min(1.0, denoise))
    total_steps = 6
    if denoise >= 0.74:
        split_step = 0
    elif denoise >= 0.50:
        split_step = 1
    else:
        split_step = 2
    seed = int(seed if seed is not None else random.randint(1, 2**31 - 1))
    stamp = int(time.time() * 1000)

    wf = _load_template("LM-Runner_FLUX2_Orchestrator_MaskedEdit.json")
    wf["1"]["inputs"]["unet_name"] = fm["unet"]
    wf["2"]["inputs"]["clip_name"] = fm["clip"]
    wf["3"]["inputs"]["vae_name"] = fm["vae"]
    wf["4"]["inputs"]["image"] = _stage_input(canvas_path, "canvas", target_size=(work_w, work_h) if resized else None)
    wf["5"]["inputs"]["image"] = _stage_input(mask_path, "mask", target_size=(work_w, work_h), is_mask=True)
    wf["9"]["inputs"]["text"] = plan["global_prompt"]
    wf["13"]["inputs"]["strength"] = float(max(0.0, min(1.0, ref_mask_strength)))
    wf["13"]["inputs"]["feather"] = max(1, int(plan.get("feather", 12) // 6))
    wf["14"]["inputs"]["enabled"] = bool(plan.get("hard_lock", False))
    wf["14"]["inputs"]["preset"] = "HARD_LOCK"
    wf["15"]["inputs"]["noise_seed"] = seed
    wf["17"]["inputs"].update({"steps": total_steps, "width": work_w, "height": work_h})
    wf["19"]["inputs"]["cfg"] = float(fm["default_cfg"])
    wf["22"]["inputs"]["filename_prefix"] = f"lmrunner/orch_edit_{stamp}"

    # Attach locked reference images (image 2..4)
    if locked_refs:
        _attach_locked_refs(wf, "11", "12", locked_refs, "3", start_idx=2)

    # Optional geometry lock (Canny / Depth)
    geo = plan.get("geometry_lock", "none")
    if geo in ("canny", "depth"):
        pos_g, neg_g = _attach_geometry_lock(wf, wf["19"]["inputs"]["positive"], wf["19"]["inputs"]["negative"], "4", "3", geo)
        wf["19"]["inputs"]["positive"] = pos_g
        wf["19"]["inputs"]["negative"] = neg_g

    if split_step <= 0:
        wf.pop("18", None)
        wf["20"]["inputs"]["sigmas"] = ["17", 0]
    else:
        wf["18"]["inputs"]["step"] = split_step
        wf["20"]["inputs"]["sigmas"] = ["18", 1]

    outputs, secs = _comfy_run_full(wf, timeout=600)
    imgs = (outputs.get("22") or {}).get("images") or []
    if not imgs:
        raise RuntimeError("MaskedEdit template returned no image")
    if resized:
        work_out = out_path.with_name(out_path.stem + "_work.png")
        _copy_comfy_image(imgs[0], work_out)
        rw, rh = _composite_highres_edit(canvas_path, work_out, mask_path, out_path, feather_px=int(plan.get("feather", 12)))
        try:
            work_out.unlink()
        except OSError:
            pass
    else:
        _copy_comfy_image(imgs[0], out_path)
        with Image.open(out_path) as im:
            rw, rh = im.size
    return {
        "path": str(out_path), "width": rw, "height": rh, "work_size": f"{work_w}x{work_h}",
        "seed": seed, "steps": total_steps - split_step, "denoise": round(denoise, 2), "secs": secs,
    }


def dispatch_multiref(
    plan: dict,
    canvas_path: Path | None,
    locked_refs: list[Path],
    out_path: Path,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    steps: int | None = None,
) -> dict:
    """Populate & dispatch LM-Runner_FLUX2_Orchestrator_MultiRef.json chaining active canvas (image 1)
    + up to 3 locked references (image 2-4) with IdentityFeatureTransferFinal (HARD_LOCK)."""
    fm = _flux_stack()
    all_refs = ([canvas_path] if canvas_path else []) + list(locked_refs)
    if not all_refs:
        return dispatch_layout(plan, out_path, width=width, height=height, seed=seed, steps=steps)
    primary = all_refs[0]
    extras = all_refs[1:4]
    if canvas_path and canvas_path.is_file():
        with Image.open(canvas_path) as cim:
            width, height = cim.size
    work_w, work_h = _fit_working_size(width, height, max_mp=1.15)
    steps = int(steps or max(4, fm["default_steps"]))
    seed = int(seed if seed is not None else random.randint(1, 2**31 - 1))
    stamp = int(time.time() * 1000)

    wf = _load_template("LM-Runner_FLUX2_Orchestrator_MultiRef.json")
    wf["1"]["inputs"]["unet_name"] = fm["unet"]
    wf["2"]["inputs"]["clip_name"] = fm["clip"]
    wf["3"]["inputs"]["vae_name"] = fm["vae"]
    with Image.open(primary) as pim:
        pw, ph = _fit_working_size(pim.width, pim.height, max_mp=1.15)
        p_rz = (pw != pim.width or ph != pim.height)
    wf["4"]["inputs"]["image"] = _stage_input(primary, "mref1", target_size=(pw, ph) if p_rz else None)
    wf["6"]["inputs"]["text"] = plan["global_prompt"]
    wf["10"]["inputs"]["enabled"] = bool(plan.get("hard_lock", True))
    wf["10"]["inputs"]["preset"] = "HARD_LOCK"
    wf["11"]["inputs"].update({"width": work_w, "height": work_h})
    wf["12"]["inputs"]["noise_seed"] = seed
    wf["14"]["inputs"].update({"steps": steps, "width": work_w, "height": work_h})
    wf["15"]["inputs"]["cfg"] = float(fm["default_cfg"])
    wf["18"]["inputs"]["filename_prefix"] = f"lmrunner/orch_mref_{stamp}"

    if extras:
        _attach_locked_refs(wf, "8", "9", extras, "3", start_idx=2)

    geo = plan.get("geometry_lock", "none")
    if geo in ("canny", "depth"):
        pos_g, neg_g = _attach_geometry_lock(wf, wf["15"]["inputs"]["positive"], wf["15"]["inputs"]["negative"], "4", "3", geo)
        wf["15"]["inputs"]["positive"] = pos_g
        wf["15"]["inputs"]["negative"] = neg_g

    outputs, secs = _comfy_run_full(wf, timeout=600)
    imgs = (outputs.get("18") or {}).get("images") or []
    if not imgs:
        raise RuntimeError("MultiRef template returned no image")
    _copy_comfy_image(imgs[0], out_path)
    with Image.open(out_path) as im:
        rw, rh = im.size
    return {"path": str(out_path), "width": rw, "height": rh, "seed": seed, "steps": steps, "secs": secs, "ref_count": len(all_refs)}


# ============================================================================
# Pillar 4: Branching History Stack & Self-Correction Loop
# ============================================================================

def _session_dir(session_id: str) -> Path:
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id or "default"))[:48] or "default"
    d = STUDIO_ROOT / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ws_rel(p: Path | None) -> str | None:
    if not p or not p.exists():
        return None
    try:
        return p.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except Exception:
        return None


def load_session(session_id: str) -> dict:
    sd = _session_dir(session_id)
    sf = sd / "session.json"
    if sf.is_file():
        try:
            return json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "session_id": sd.name,
        "created_at": int(time.time()),
        "active_turn": None,
        "locked_refs": [],
        "turns": [],
    }


def save_session(data: dict) -> None:
    sd = _session_dir(data["session_id"])
    data["updated_at"] = int(time.time())
    (sd / "session.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def list_sessions() -> list[dict]:
    if not STUDIO_ROOT.is_dir():
        return []
    out = []
    for d in sorted(STUDIO_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir() and (d / "session.json").is_file():
            s = load_session(d.name)
            out.append({
                "session_id": s["session_id"],
                "active_turn": s.get("active_turn"),
                "turn_count": len(s.get("turns") or []),
                "locked_refs": s.get("locked_refs") or [],
                "updated_at": s.get("updated_at") or s.get("created_at"),
            })
    return out[:25]


def set_session_refs(session_id: str, ref_rels: list[str]) -> dict:
    sess = load_session(session_id)
    clean = []
    for r in ref_rels[:3]:
        p = (WORKSPACE / r).resolve()
        if p.is_file() and (p == WORKSPACE.resolve() or WORKSPACE.resolve() in p.parents):
            clean.append({"rel": p.relative_to(WORKSPACE.resolve()).as_posix(), "label": p.name})
    sess["locked_refs"] = clean
    save_session(sess)
    return sess


def revert_session(session_id: str, turn_id: int) -> dict:
    sess = load_session(session_id)
    tid = int(turn_id)
    if not any(t["turn"] == tid for t in sess.get("turns") or []):
        raise ValueError(f"Turn {tid} not found in session {session_id}")
    sess["active_turn"] = tid
    save_session(sess)
    return sess


def orchestrate_turn(
    user_request: str,
    session_id: str = "",
    canvas_rel: str = "",
    locked_ref_rels: list[str] | None = None,
    width: int = 1024,
    height: int = 1024,
    force_template: str = "",
    hard_lock: bool | None = None,
    geometry_lock: str = "",
    max_retries: int = 2,
    seed: int | None = None,
) -> dict:
    """Execute one full visual reasoning + grounding + template dispatch + post-verify/auto-retry turn."""
    ensure_templates()
    if not session_id:
        session_id = f"studio_{int(time.time())}"
    sess = load_session(session_id)
    sd = _session_dir(session_id)

    # Update locked references (image2..4) if explicitly provided
    if locked_ref_rels is not None:
        set_session_refs(session_id, locked_ref_rels)
        sess = load_session(session_id)

    # Resolve active canvas (explicit upload/path OR current active_turn in history stack)
    parent_turn = sess.get("active_turn")
    canvas_path: Path | None = None
    if canvas_rel:
        cand = (WORKSPACE / canvas_rel).resolve()
        if cand.is_file():
            # Seed turn_0 if starting from an external image with empty session
            if not sess["turns"]:
                t0_dst = sd / "turn_0.png"
                shutil.copy2(cand, t0_dst)
                with Image.open(t0_dst) as im:
                    tw, th = im.size
                sess["turns"].append({
                    "turn": 0, "parent_turn": None, "user_request": "(initial canvas)",
                    "template": "seed", "image_rel": _ws_rel(t0_dst),
                    "width": tw, "height": th, "created_at": int(time.time()),
                })
                sess["active_turn"] = 0
                parent_turn = 0
                save_session(sess)
                canvas_path = t0_dst
            else:
                canvas_path = cand
    elif parent_turn is not None:
        prev = next((t for t in sess["turns"] if t["turn"] == parent_turn), None)
        if prev and prev.get("image_rel"):
            cand = (WORKSPACE / prev["image_rel"]).resolve()
            if cand.is_file():
                canvas_path = cand

    locked_paths = []
    for r in (sess.get("locked_refs") or [])[:3]:
        rp = (WORKSPACE / r["rel"]).resolve()
        if rp.is_file():
            locked_paths.append(rp)

    next_turn_num = (max((t["turn"] for t in sess["turns"]), default=-1) + 1)
    t_start = time.time()

    # Step 1: Pre-turn Visual Inspection (Florence-2 eyes)
    pre_inspect = None
    if canvas_path and canvas_path.is_file():
        pre_inspect = inspect_and_ground(canvas_path, target_phrase="")
        width = pre_inspect["width"]
        height = pre_inspect["height"]

    # Step 2: Visual Reasoning & Orchestration Plan via LLM
    plan = plan_turn_with_llm(
        user_request=user_request,
        canvas_path=canvas_path,
        inspection=pre_inspect,
        locked_refs=sess.get("locked_refs") or [],
        width=width,
        height=height,
        force_template=force_template,
    )
    if hard_lock is not None:
        plan["hard_lock"] = bool(hard_lock)
    if geometry_lock:
        plan["geometry_lock"] = geometry_lock.lower()

    # Step 3: Auto-Masking + Execution + Post-Render Visual Verification & Auto-Retry Loop
    attempts = []
    final_path = sd / f"turn_{next_turn_num}.png"
    mask_path = sd / f"mask_turn_{next_turn_num}.png"
    overlay_path = sd / f"overlay_turn_{next_turn_num}.png"
    ground_info = None
    best_attempt = None

    max_tries = max(1, min(3, int(max_retries) + 1))
    cur_feather = int(plan.get("feather", 12))
    cur_expand = int(plan.get("expand_mask", 8))
    cur_denoise = float(plan.get("denoise", 0.78))
    cur_ref_strength = 0.85

    for attempt_idx in range(max_tries):
        cand_path = sd / f"_attempt_{next_turn_num}_{attempt_idx}.png"
        cur_seed = seed if (attempt_idx == 0 and seed is not None) else random.randint(1, 2**31 - 1)
        plan["feather"] = cur_feather
        plan["expand_mask"] = cur_expand
        plan["denoise"] = cur_denoise

        if plan["template"] == "masked_edit" and canvas_path:
            # Generate or regenerate mask via Florence-2 -> SAM 2
            phrase = plan.get("target_phrase") or user_request
            ground_info = inspect_and_ground(
                canvas_path,
                target_phrase=phrase,
                out_mask_path=mask_path,
                out_overlay_path=overlay_path,
                expand_mask=cur_expand,
                feather=cur_feather,
                fallback_bbox=plan.get("fallback_bbox"),
                edit_mode=plan.get("edit_mode", "edit_existing"),
                insert_bbox=plan.get("insert_bbox"),
            )
            run_res = dispatch_masked_edit(
                plan=plan,
                canvas_path=canvas_path,
                mask_path=mask_path,
                out_path=cand_path,
                seed=cur_seed,
                locked_refs=locked_paths,
                denoise_override=cur_denoise,
                ref_mask_strength=cur_ref_strength,
            )
        elif plan["template"] == "multiref":
            run_res = dispatch_multiref(
                plan=plan,
                canvas_path=canvas_path,
                locked_refs=locked_paths,
                out_path=cand_path,
                width=width, height=height, seed=cur_seed,
            )
        else:
            run_res = dispatch_layout(
                plan=plan,
                out_path=cand_path,
                width=width, height=height, seed=cur_seed,
                locked_refs=locked_paths,
            )

        # Post-render visual check (untouched-area integrity + Florence-2 re-inspection)
        untouched_drift = None
        if plan["template"] == "masked_edit" and canvas_path and mask_path.is_file():
            untouched_drift = _measure_untouched_drift(canvas_path, cand_path, mask_path)
        post_inspect = inspect_and_ground(cand_path, target_phrase="")
        post_cap = (post_inspect.get("caption") or "").lower()

        kws_raw = plan.get("verify_keywords") or []
        stop = {"the", "a", "an", "on", "in", "of", "to", "with", "and", "or", "is", "are", "left", "right", "matte", "glossy", "warm", "clean", "studio", "ceramic", "minimalist"}
        kws = []
        for k in kws_raw:
            for tok in re.findall(r"[a-z]{3,}", str(k).lower()):
                if tok not in stop and tok not in kws:
                    kws.append(tok)
        kws = kws[:6]
        kw_hits = [k for k in kws if k in post_cap]
        kw_ratio = (len(kw_hits) / len(kws)) if kws else 1.0

        drift_ok = (untouched_drift is None) or (untouched_drift <= 0.14)
        passed = drift_ok and (kw_ratio >= 0.34 or not kws)
        score = (1.0 - (untouched_drift or 0.0) * 2.5) + kw_ratio * 2.0

        att = {
            "attempt": attempt_idx + 1,
            "seed": run_res["seed"],
            "denoise": run_res.get("denoise", plan["denoise"]),
            "feather": cur_feather,
            "expand_mask": cur_expand,
            "untouched_drift": untouched_drift,
            "kw_hits": kw_hits,
            "kw_total": len(kws),
            "post_caption": post_inspect.get("caption") or "",
            "passed": passed,
            "score": round(score, 3),
            "secs": run_res["secs"],
            "cand_path": cand_path,
            "run_res": run_res,
        }
        attempts.append(att)
        if best_attempt is None or att["score"] > best_attempt["score"]:
            best_attempt = att
        if passed:
            break

        # Auto-retry adjustments before reverting & re-running
        if not drift_ok:
            cur_feather = max(4, cur_feather - 4)
            cur_expand = max(2, cur_expand - 3)
            cur_ref_strength = min(0.95, cur_ref_strength + 0.05)
        else:
            cur_denoise = min(0.90, cur_denoise + 0.08)
            cur_feather = min(24, cur_feather + 4)

    # Commit winning turn_N.png & clean up temp attempt files
    shutil.copy2(best_attempt["cand_path"], final_path)
    for att in attempts:
        try:
            if att["cand_path"].exists():
                att["cand_path"].unlink()
        except OSError:
            pass

    win_res = best_attempt["run_res"]
    turn_record = {
        "turn": next_turn_num,
        "parent_turn": parent_turn,
        "user_request": user_request,
        "template": plan["template"],
        "reasoning": plan.get("reasoning") or "",
        "global_prompt": plan["global_prompt"],
        "target_phrase": plan.get("target_phrase") or "",
        "regions": plan.get("regions") or [],
        "hard_lock": plan["hard_lock"],
        "geometry_lock": plan["geometry_lock"],
        "denoise": best_attempt["denoise"],
        "feather": best_attempt["feather"],
        "seed": win_res["seed"],
        "steps": win_res["steps"],
        "width": win_res["width"],
        "height": win_res["height"],
        "image_rel": _ws_rel(final_path),
        "mask_rel": _ws_rel(mask_path) if (plan["template"] == "masked_edit" and mask_path.is_file()) else None,
        "overlay_rel": _ws_rel(overlay_path) if (plan["template"] == "masked_edit" and overlay_path.is_file()) else None,
        "grounding": ground_info,
        "pre_caption": (pre_inspect or {}).get("caption") or "",
        "post_caption": best_attempt["post_caption"],
        "untouched_drift": best_attempt["untouched_drift"],
        "verified": best_attempt["passed"],
        "attempts": [
            {k: v for k, v in a.items() if k not in ("cand_path", "run_res")}
            for a in attempts
        ],
        "secs": round(time.time() - t_start, 2),
        "created_at": int(time.time()),
    }
    sess["turns"].append(turn_record)
    sess["active_turn"] = next_turn_num
    save_session(sess)

    return {
        "ok": True,
        "session_id": sess["session_id"],
        "turn": turn_record,
        "session": sess,
        "templates": ensure_templates(),
    }


def status() -> dict:
    fm = comfy_tools.flux_models(family="flux2")
    tpls = sorted(p.name for p in TEMPLATE_DIR.glob("*.json")) if TEMPLATE_DIR.is_dir() else []
    model_id, has_vision = _llm_info()
    return {
        "ready": bool(fm.get("ready")),
        "flux_variant": fm.get("variant"),
        "comfy_up": fm.get("comfy_up"),
        "planner_model": model_id,
        "planner_vision": has_vision,
        "grounding": "Florence-2-base-ft + SAM 2 (hiera_base_plus)",
        "enhancer": "Flux2KleinMaskRefController + IdentityFeatureTransferFinal (HARD_LOCK)",
        "templates": tpls,
        "sessions": list_sessions(),
    }


if __name__ == "__main__":
    print("Templates written:", ensure_templates())
    print("Status:", json.dumps(status(), indent=2))
