"""ComfyUI Advanced Pipeline & Capability Engine for LM-Runner.

Dynamically discovers installed ComfyUI node classes and ControlNet/T2I-Adapter
models via `/object_info`, builds disciplined toolset instructions for the LLM
Director, sanitizes Director JSON pipeline plans, and wires verified ComfyUI
graphs covering:

  - Guidance & Attention Patchers:
      FreeU_V2, PerturbedAttentionGuidance (PAG), SelfAttentionGuidance (SAG),
      RescaleCFG, Mahiro, APG, CFGZeroStar, TCFG, PerpNeg, NAGuidance, HyperTile
  - Latent & Tiling Operations:
      LatentApplyOperationCFG (Tonemap Reinhard / Sharpen),
      SeamlessTiling + SeamlessTilingVAE
  - Conditioning Composition:
      ConditioningSetAreaPercentage (multi-zone regional layout),
      ConditioningSetTimestepRange (early→late prompt scheduling),
      ConditioningAverage (prompt/concept blending)
  - Reference Image Manipulation & Control:
      img2img (with optional DifferentialDiffusion),
      Outpainting (ImagePadForOutpaint + DifferentialDiffusion + VAEEncodeForInpaint),
      Semantic Inpainting (Ultralytics + SAMDetectorCombined + GrowMask +
        ImpactGaussianBlurMask + optional InvertMask for background swap),
      ControlNet / T2I-Adapter (canny, lineart, sketch, depth, openpose;
        supports both img2img and pure empty-latent structure guidance)
  - Post-Processing FX:
      ImageSharpen
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

_CAPS_LOCK = threading.Lock()
_CAPS_CACHE: dict[str, dict[str, Any]] = {}
_CAPS_TTL = 120.0

_TRACKED_NODES = (
    # Guidance & attention patchers
    "FreeU_V2",
    "PerturbedAttentionGuidance",
    "SelfAttentionGuidance",
    "RescaleCFG",
    "Mahiro",
    "APG",
    "CFGZeroStar",
    "TCFG",
    "PerpNeg",
    "PerpNegGuider",
    "NAGuidance",
    "HyperTile",
    # Latent & seamless tiling
    "LatentApplyOperationCFG",
    "LatentOperationTonemapReinhard",
    "LatentOperationSharpen",
    "SeamlessTiling",
    "SeamlessTilingVAE",
    # Conditioning composition
    "ConditioningSetAreaPercentage",
    "ConditioningSetTimestepRange",
    "ConditioningAverage",
    "ConditioningCombine",
    "ConditioningConcat",
    # Masking, inpaint, outpaint, differential diffusion
    "DifferentialDiffusion",
    "ImagePadForOutpaint",
    "VAEEncodeForInpaint",
    "SetLatentNoiseMask",
    "InpaintModelConditioning",
    "GrowMask",
    "FeatherMask",
    "InvertMask",
    "ImpactGaussianBlurMask",
    # Semantic detectors (Impact Pack)
    "UltralyticsDetectorProvider",
    "SAMLoader",
    "BboxDetectorSEGS",
    "SAMDetectorCombined",
    # ControlNet / preprocessors
    "ControlNetLoader",
    "ControlNetApplyAdvanced",
    "Canny",
    # Style / Reference
    "StyleModelLoader",
    "StyleModelApply",
    "CLIPVisionLoader",
    "CLIPVisionEncode",
    "ReferenceLatent",
    "Krea2StyleReferenceNode",
    # Post-processing & upscale
    "ImageSharpen",
    "ImageBlend",
    "ImageCompositeMasked",
    "IterativeLatentUpscale",
    "IterativeImageUpscale",
    "SEGSUpscaler",
)

_REGION_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "left": (0.0, 0.0, 0.52, 1.0),
    "right": (0.48, 0.0, 0.52, 1.0),
    "center": (0.20, 0.0, 0.60, 1.0),
    "top": (0.0, 0.0, 1.0, 0.52),
    "bottom": (0.0, 0.48, 1.0, 0.52),
    "top_left": (0.0, 0.0, 0.52, 0.52),
    "top_right": (0.48, 0.0, 0.52, 0.52),
    "bottom_left": (0.0, 0.48, 0.52, 0.52),
    "bottom_right": (0.48, 0.48, 0.52, 0.52),
    "background": (0.0, 0.0, 1.0, 1.0),
}

_CN_ALIASES = {
    "canny": ("canny",),
    "lineart": ("lineart", "line_art"),
    "sketch": ("sketch", "scribble"),
    "depth": ("depth-zoe", "depth-midas", "depth"),
    "openpose": ("openpose", "pose"),
}


def _extract_combo(oi: dict[str, Any], node: str, field: str) -> list[str]:
    info = oi.get(node)
    if not isinstance(info, dict):
        return []
    req = (info.get("input") or {}).get("required") or {}
    val = req.get(field)
    if isinstance(val, list) and val and isinstance(val[0], list):
        return [str(x) for x in val[0] if x is not None]
    return []


def get_capabilities(base_url: str, force: bool = False, timeout: float = 8.0) -> dict[str, Any]:
    """Fetch & cache live ComfyUI node capabilities and ControlNet/style model catalogs."""
    url = str(base_url or "").rstrip("/")
    if not url:
        return {"ok": False, "base_url": "", "nodes": {}, "controlnets": [], "style_models": [], "clip_visions": [], "detectors": [], "sams": []}
    now = time.time()
    if not force:
        with _CAPS_LOCK:
            cached = _CAPS_CACHE.get(url)
            if cached and (now - cached["_ts"]) < _CAPS_TTL:
                return dict(cached["data"])
    try:
        req = urllib.request.Request(url + "/object_info", headers={"User-Agent": "LM-Runner/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            oi = json.loads(r.read().decode("utf-8", errors="replace"))
        if not isinstance(oi, dict):
            raise RuntimeError("Invalid /object_info payload")
        nodes = {n: (n in oi) for n in _TRACKED_NODES}
        controlnets = _extract_combo(oi, "ControlNetLoader", "control_net_name")
        style_models = _extract_combo(oi, "StyleModelLoader", "style_model_name")
        clip_visions = _extract_combo(oi, "CLIPVisionLoader", "clip_name")
        detectors = _extract_combo(oi, "UltralyticsDetectorProvider", "model_name")
        sams = _extract_combo(oi, "SAMLoader", "model_name")
        data = {
            "ok": True,
            "base_url": url,
            "total_nodes": len(oi),
            "nodes": nodes,
            "controlnets": controlnets,
            "style_models": style_models,
            "clip_visions": clip_visions,
            "detectors": detectors,
            "sams": sams,
            "available_controlnet_kinds": [
                k for k in _CN_ALIASES if resolve_controlnet_model(k, controlnets, arch="sdxl")
            ],
            "groups": {
                "guidance": [n for n in ("FreeU_V2", "PerturbedAttentionGuidance", "SelfAttentionGuidance", "RescaleCFG", "Mahiro", "APG", "CFGZeroStar", "TCFG", "PerpNeg", "NAGuidance", "HyperTile") if nodes.get(n)],
                "latent_tile": [n for n in ("LatentApplyOperationCFG", "LatentOperationTonemapReinhard", "LatentOperationSharpen", "SeamlessTiling", "SeamlessTilingVAE") if nodes.get(n)],
                "conditioning": [n for n in ("ConditioningSetAreaPercentage", "ConditioningSetTimestepRange", "ConditioningAverage", "ConditioningCombine") if nodes.get(n)],
                "inpaint_outpaint": [n for n in ("DifferentialDiffusion", "ImagePadForOutpaint", "VAEEncodeForInpaint", "SetLatentNoiseMask", "GrowMask", "ImpactGaussianBlurMask", "InvertMask", "UltralyticsDetectorProvider", "SAMLoader", "BboxDetectorSEGS", "SAMDetectorCombined") if nodes.get(n)],
                "controlnet": [n for n in ("ControlNetLoader", "ControlNetApplyAdvanced", "Canny") if nodes.get(n)],
                "style_ref": [n for n in ("StyleModelLoader", "StyleModelApply", "CLIPVisionLoader", "CLIPVisionEncode", "ReferenceLatent", "Krea2StyleReferenceNode") if nodes.get(n)],
                "post_fx": [n for n in ("ImageSharpen", "ImageBlend", "ImageCompositeMasked") if nodes.get(n)],
            },
        }
        with _CAPS_LOCK:
            _CAPS_CACHE[url] = {"_ts": now, "data": data}
        return dict(data)
    except Exception as e:
        return {
            "ok": False,
            "base_url": url,
            "error": f"{type(e).__name__}: {e}",
            "nodes": {},
            "controlnets": [],
            "style_models": [],
            "clip_visions": [],
            "detectors": [],
            "sams": [],
            "available_controlnet_kinds": [],
            "groups": {},
        }


def resolve_controlnet_model(kind: str, controlnets: list[str] | None, arch: str = "sdxl") -> str:
    """Resolve a semantic ControlNet/T2I-Adapter kind against live installed models."""
    k = str(kind or "").strip().lower()
    if not k or k in ("none", "off", "false"):
        return ""
    pool = list(controlnets or [])
    if not pool:
        return ""
    # Exact filename match first
    for c in pool:
        if c.lower() == k or Path(c).stem.lower() == k:
            return c
    needles = _CN_ALIASES.get(k, (k,))
    is_sdxl = (arch in ("sdxl", "illustrious", "remote_sdxl"))
    # Prefer SDXL T2I-Adapters / SDXL ControlNets on SDXL/Illustrious
    if is_sdxl:
        for nd in needles:
            for c in pool:
                cl = c.lower()
                if nd in cl and ("sdxl" in cl or "xl" in cl):
                    return c
    # Fallback: generic non-SD15 match (skip sd15 when running SDXL)
    for nd in needles:
        for c in pool:
            cl = c.lower()
            if nd in cl and (not is_sdxl or ("sd15" not in cl and "v11" not in cl)):
                return c
    return ""


def _has(caps: dict[str, Any] | None, node: str) -> bool:
    return bool(caps and (caps.get("nodes") or {}).get(node))


def build_director_toolset_prompt(
    caps: dict[str, Any] | None,
    arch: str = "sdxl",
    has_ref: bool = False,
    has_facedetailer: bool = False,
) -> str:
    """Build concise, architecture-aware advanced ComfyUI wiring instructions for the Director."""
    is_sdxl = (arch in ("sdxl", "illustrious", "remote_sdxl"))
    nodes = (caps or {}).get("nodes") or {}
    lines = ["\nADVANCED COMFYUI PIPELINE CONTROLS (optional JSON keys; use conservatively ONLY when they genuinely improve the shot):"]

    g_opts = ["standard"]
    if nodes.get("Mahiro"):
        g_opts.append("mahiro (sharper prompt/concept adherence)")
    if nodes.get("APG"):
        g_opts.append("apg (prevents CFG oversaturation/burn on vivid colors or Realism)")
    if nodes.get("CFGZeroStar"):
        g_opts.append("cfg_zero_star (cleaner high-CFG anatomy/composition)")
    if nodes.get("TCFG"):
        g_opts.append("tcfg (tangential CFG stability)")
    if is_sdxl and nodes.get("PerpNeg"):
        g_opts.append("perp_neg (orthogonal negative guidance; fixes multi-head/concept bleed)")
    if (not is_sdxl) and nodes.get("NAGuidance"):
        g_opts.append("nag (normalized attention negative guidance for DiT/Turbo)")
    if len(g_opts) > 1:
        lines.append("- `guidance_mode`: one of " + ", ".join(g_opts) + " (default \"standard\").")
    if is_sdxl and nodes.get("SelfAttentionGuidance"):
        lines.append("- `sag_scale`: 0.0 (default) or 0.2..0.75 (Self-Attention Guidance for crisp structural detail without raising CFG).")
    if nodes.get("HyperTile"):
        lines.append("- `hypertile`: boolean (default false; speed/detail boost for large canvases >1152px).")
    if nodes.get("LatentApplyOperationCFG"):
        lops = ["none"]
        if nodes.get("LatentOperationTonemapReinhard"):
            lops.append("tonemap (prevents clipped highlights/neon burn)")
        if nodes.get("LatentOperationSharpen"):
            lops.append("sharpen (subtle latent micro-detail boost)")
        if len(lops) > 1:
            lines.append("- `latent_op`: " + " | ".join(lops) + ".")
    if nodes.get("SeamlessTiling"):
        lines.append("- `seamless_tile`: \"none\" (default) | \"both\" | \"x\" | \"y\" (ONLY when user asks for tileable/seamless texture or pattern).")

    if nodes.get("ConditioningSetAreaPercentage") and nodes.get("ConditioningCombine"):
        lines.append(
            "- `area_regions`: OPTIONAL array of 2–4 dicts `[{\"side\":\"left\"|\"right\"|\"top\"|\"bottom\"|\"center\"|\"top_left\"|\"top_right\"|\"bottom_left\"|\"bottom_right\", \"prompt\":\"...\", \"strength\":0.85}]` "
            "(or explicit `x,y,w,h` in 0.0..1.0). Use for multi-subject / foreground-vs-background scenes so characters/colors don't bleed!"
        )
    if nodes.get("ConditioningSetTimestepRange") and nodes.get("ConditioningCombine"):
        lines.append(
            "- `prompt_schedule`: OPTIONAL `{\"early_prompt\":\"...\",\"late_prompt\":\"...\",\"switch_at\":0.45}` "
            "(great for locking pose/silhouette/composition early, then injecting fine texture/expression/lighting details late)."
        )
    if nodes.get("ConditioningAverage"):
        lines.append("- `blend_prompt` + `blend_ratio` (0.2..0.8): OPTIONAL secondary style/mood prompt smoothly averaged into conditioning.")

    if has_ref:
        emodes = ["img2img"]
        if nodes.get("ImagePadForOutpaint") and nodes.get("VAEEncodeForInpaint"):
            emodes.append("outpaint")
        if has_facedetailer and nodes.get("UltralyticsDetectorProvider") and nodes.get("SAMDetectorCombined") and nodes.get("SetLatentNoiseMask"):
            emodes.extend(["inpaint_subject", "inpaint_background", "inpaint_face", "inpaint_hands"])
        lines.append("- `edit_mode`: " + " | ".join(emodes) + " (default \"img2img\"). Use \"outpaint\" to expand canvas borders; \"inpaint_background\" to replace background while keeping subject intact; \"inpaint_subject\"/\"inpaint_face\"/\"inpaint_hands\" for targeted edits.")
        if "outpaint" in emodes:
            lines.append("- `outpaint`: `{\"left\":0..512,\"top\":0..512,\"right\":0..512,\"bottom\":0..512,\"feathering\":64}` when `edit_mode=\"outpaint\"`.")
        if nodes.get("DifferentialDiffusion"):
            lines.append("- `differential_diffusion`: boolean (smooth feathered transitions during inpaint/outpaint/img2img).")
        cn_kinds = list((caps or {}).get("available_controlnet_kinds") or [])
        if is_sdxl and cn_kinds:
            lines.append(
                f"- `controlnet`: \"none\" | " + " | ".join(f"\"{k}\"" for k in cn_kinds)
                + " (with optional `cn_strength` 0.3..0.95, `cn_start` 0.0..0.4, `cn_end` 0.5..1.0, `cn_pure` true for empty-latent structure guidance)."
            )

    if nodes.get("ImageSharpen"):
        lines.append("- `sharpen`: 0.0 (default) or 0.1..0.6 (subtle final post-render crispness).")
    return "\n".join(lines)


def _clamp_f(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        n = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _snap16(val: Any, lo: int = 0, hi: int = 512) -> int:
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        return 0
    n = max(lo, min(hi, n))
    return (n // 16) * 16


def parse_director_pipeline_tweaks(
    obj: dict[str, Any],
    caps: dict[str, Any] | None,
    arch: str = "sdxl",
    has_ref: bool = False,
) -> dict[str, Any]:
    """Strictly sanitize and validate advanced pipeline keys returned by the LLM Director."""
    if not isinstance(obj, dict):
        return {}
    is_sdxl = (arch in ("sdxl", "illustrious", "remote_sdxl"))
    nodes = (caps or {}).get("nodes") or {}
    out: dict[str, Any] = {}

    gm = str(obj.get("guidance_mode") or "standard").strip().lower()
    valid_gm = {"standard"}
    if nodes.get("Mahiro"):
        valid_gm.add("mahiro")
    if nodes.get("APG"):
        valid_gm.add("apg")
    if nodes.get("CFGZeroStar"):
        valid_gm.add("cfg_zero_star")
    if nodes.get("TCFG"):
        valid_gm.add("tcfg")
    if is_sdxl and nodes.get("PerpNeg"):
        valid_gm.add("perp_neg")
    if (not is_sdxl) and nodes.get("NAGuidance"):
        valid_gm.add("nag")
    if gm in valid_gm and gm != "standard":
        out["guidance_mode"] = gm

    if is_sdxl and nodes.get("SelfAttentionGuidance") and obj.get("sag_scale") is not None:
        sag = _clamp_f(obj.get("sag_scale"), 0.0, 1.0, 0.0)
        if sag >= 0.2:
            out["sag_scale"] = round(sag, 2)

    if nodes.get("HyperTile") and isinstance(obj.get("hypertile"), bool) and obj["hypertile"]:
        out["hypertile"] = True

    lop = str(obj.get("latent_op") or "none").strip().lower()
    if lop == "tonemap" and nodes.get("LatentApplyOperationCFG") and nodes.get("LatentOperationTonemapReinhard"):
        out["latent_op"] = "tonemap"
    elif lop == "sharpen" and nodes.get("LatentApplyOperationCFG") and nodes.get("LatentOperationSharpen"):
        out["latent_op"] = "sharpen"

    st = str(obj.get("seamless_tile") or "none").strip().lower()
    if st in ("both", "x", "y") and nodes.get("SeamlessTiling"):
        out["seamless_tile"] = st

    # Conditioning composition: area_regions
    if nodes.get("ConditioningSetAreaPercentage") and nodes.get("ConditioningCombine") and isinstance(obj.get("area_regions"), list):
        clean_ar = []
        for r in obj["area_regions"][:4]:
            if not isinstance(r, dict):
                continue
            p_txt = str(r.get("prompt") or "").strip()
            if not p_txt:
                continue
            side = str(r.get("side") or "").strip().lower().replace(" ", "_").replace("-", "_")
            if side in _REGION_PRESETS:
                x, y, w_p, h_p = _REGION_PRESETS[side]
            else:
                x = _clamp_f(r.get("x"), 0.0, 0.9, 0.0)
                y = _clamp_f(r.get("y"), 0.0, 0.9, 0.0)
                w_p = _clamp_f(r.get("w", r.get("width")), 0.1, 1.0, 0.5)
                h_p = _clamp_f(r.get("h", r.get("height")), 0.1, 1.0, 1.0)
                if x + w_p > 1.0:
                    w_p = round(1.0 - x, 3)
                if y + h_p > 1.0:
                    h_p = round(1.0 - y, 3)
            strength = round(_clamp_f(r.get("strength"), 0.5, 1.5, 0.9), 2)
            clean_ar.append({"side": side or "custom", "x": round(x, 3), "y": round(y, 3), "w": round(w_p, 3), "h": round(h_p, 3), "strength": strength, "prompt": p_txt[:600]})
        if len(clean_ar) >= 2:
            out["area_regions"] = clean_ar

    # Prompt scheduling
    if nodes.get("ConditioningSetTimestepRange") and nodes.get("ConditioningCombine") and isinstance(obj.get("prompt_schedule"), dict):
        ps = obj["prompt_schedule"]
        ep = str(ps.get("early_prompt") or "").strip()[:700]
        lp = str(ps.get("late_prompt") or "").strip()[:700]
        sw = round(_clamp_f(ps.get("switch_at"), 0.15, 0.85, 0.45), 2)
        if ep and lp:
            out["prompt_schedule"] = {"early_prompt": ep, "late_prompt": lp, "switch_at": sw}

    # Conditioning prompt blend
    if nodes.get("ConditioningAverage"):
        bp = str(obj.get("blend_prompt") or "").strip()[:600]
        if bp:
            out["blend_prompt"] = bp
            out["blend_ratio"] = round(_clamp_f(obj.get("blend_ratio"), 0.15, 0.85, 0.35), 2)

    # Reference image manipulation & ControlNet / T2I-Adapter
    if has_ref:
        em = str(obj.get("edit_mode") or "img2img").strip().lower()
        valid_em = {"img2img"}
        if nodes.get("ImagePadForOutpaint") and nodes.get("VAEEncodeForInpaint"):
            valid_em.add("outpaint")
        if nodes.get("UltralyticsDetectorProvider") and nodes.get("SAMDetectorCombined") and nodes.get("SetLatentNoiseMask"):
            valid_em.update({"inpaint_subject", "inpaint_background", "inpaint_face", "inpaint_hands"})
        if em in valid_em and em != "img2img":
            out["edit_mode"] = em

        if out.get("edit_mode") == "outpaint" and isinstance(obj.get("outpaint"), dict):
            op = obj["outpaint"]
            l_px = _snap16(op.get("left"), 0, 512)
            t_px = _snap16(op.get("top"), 0, 512)
            r_px = _snap16(op.get("right"), 0, 512)
            b_px = _snap16(op.get("bottom"), 0, 512)
            feat = int(round(_clamp_f(op.get("feathering"), 0, 256, 64)))
            if (l_px + t_px + r_px + b_px) > 0:
                out["outpaint"] = {"left": l_px, "top": t_px, "right": r_px, "bottom": b_px, "feathering": feat}
            else:
                out["outpaint"] = {"left": 192, "top": 0, "right": 192, "bottom": 0, "feathering": feat}

        if nodes.get("DifferentialDiffusion") and isinstance(obj.get("differential_diffusion"), bool) and obj["differential_diffusion"]:
            out["differential_diffusion"] = True

        if is_sdxl and obj.get("controlnet"):
            cn_raw = str(obj.get("controlnet") or "").strip().lower()
            if cn_raw not in ("", "none", "off", "false"):
                cn_hit = resolve_controlnet_model(cn_raw, (caps or {}).get("controlnets"), arch="sdxl")
                if cn_hit:
                    out["controlnet"] = cn_raw
                    out["cn_strength"] = round(_clamp_f(obj.get("cn_strength"), 0.25, 1.0, 0.65), 2)
                    out["cn_start"] = round(_clamp_f(obj.get("cn_start"), 0.0, 0.5, 0.0), 2)
                    out["cn_end"] = round(_clamp_f(obj.get("cn_end"), 0.4, 1.0, 0.85), 2)
                    if isinstance(obj.get("cn_pure"), bool) and obj["cn_pure"]:
                        out["cn_pure"] = True

    if nodes.get("ImageSharpen") and obj.get("sharpen") is not None:
        sh = _clamp_f(obj.get("sharpen"), 0.0, 0.8, 0.0)
        if sh >= 0.1:
            out["sharpen"] = round(sh, 2)

    return out


def apply_model_patchers(
    wf: dict[str, Any],
    model_ref: list[Any],
    vae_ref: list[Any],
    clip_ref: list[Any] | None,
    plan: dict[str, Any],
    caps: dict[str, Any] | None,
    arch: str = "sdxl",
    is_realism: bool = False,
) -> tuple[list[Any], list[Any], list[str], list[str]]:
    """Attach advanced guidance, attention, latent-op, and seamless-tiling patchers to `wf`.

    Returns `(model_ref, vae_ref, labels, patcher_node_ids)`.
    """
    is_sdxl = (arch in ("sdxl", "illustrious", "remote_sdxl"))
    labels: list[str] = []
    node_ids: list[str] = []

    def _add(nid: str, class_type: str, inputs: dict[str, Any]) -> list[Any]:
        wf[nid] = {"class_type": class_type, "inputs": inputs}
        node_ids.append(nid)
        return [nid, 0]

    # FreeU v2 (safe SDXL weights; skip on Realism checkpoints)
    if is_sdxl and (not is_realism) and plan.get("freeu") and _has(caps, "FreeU_V2"):
        model_ref = _add("m_freeu", "FreeU_V2", {"model": model_ref, "b1": 1.1, "b2": 1.2, "s1": 0.9, "s2": 0.2})
        labels.append("FreeU")

    # PAG (skip on Realism checkpoints)
    pag_scale = float(plan.get("pag_scale") or 0.0)
    if is_sdxl and (not is_realism) and pag_scale >= 1.0 and _has(caps, "PerturbedAttentionGuidance"):
        model_ref = _add("m_pag", "PerturbedAttentionGuidance", {"model": model_ref, "scale": min(2.5, pag_scale)})
        labels.append(f"PAG={min(2.5, pag_scale):g}")

    # SAG (skip on Realism checkpoints)
    sag_scale = float(plan.get("sag_scale") or 0.0)
    if is_sdxl and (not is_realism) and sag_scale >= 0.2 and _has(caps, "SelfAttentionGuidance"):
        model_ref = _add("m_sag", "SelfAttentionGuidance", {"model": model_ref, "scale": min(1.0, sag_scale), "blur_sigma": 2.0})
        labels.append(f"SAG={min(1.0, sag_scale):g}")

    # RescaleCFG (skip on Realism checkpoints)
    rescale_cfg = float(plan.get("rescale_cfg") or 0.0)
    if is_sdxl and (not is_realism) and rescale_cfg > 0 and _has(caps, "RescaleCFG"):
        model_ref = _add("m_rcfg", "RescaleCFG", {"model": model_ref, "multiplier": min(0.9, rescale_cfg)})
        labels.append(f"RescaleCFG={min(0.9, rescale_cfg):g}")

    # Guidance mode patcher (safe across Anime, 2.5D, Realism, DiT where installed)
    gm = str(plan.get("guidance_mode") or "standard").strip().lower()
    if gm == "mahiro" and _has(caps, "Mahiro"):
        model_ref = _add("m_mahiro", "Mahiro", {"model": model_ref})
        labels.append("Mahiro")
    elif gm == "apg" and _has(caps, "APG"):
        model_ref = _add("m_apg", "APG", {"model": model_ref, "eta": 1.0, "norm_threshold": 15.0, "momentum": 0.0})
        labels.append("APG")
    elif gm == "cfg_zero_star" and _has(caps, "CFGZeroStar"):
        model_ref = _add("m_cfg0", "CFGZeroStar", {"model": model_ref})
        labels.append("CFGZero*")
    elif gm == "tcfg" and _has(caps, "TCFG"):
        model_ref = _add("m_tcfg", "TCFG", {"model": model_ref})
        labels.append("TCFG")
    elif gm == "perp_neg" and is_sdxl and clip_ref is not None and _has(caps, "PerpNeg"):
        empty_ref = _add("m_pn_empty", "CLIPTextEncode", {"text": "", "clip": clip_ref})
        model_ref = _add("m_perpneg", "PerpNeg", {"model": model_ref, "empty_conditioning": empty_ref, "neg_scale": 1.0})
        labels.append("PerpNeg")
    elif gm == "nag" and (not is_sdxl) and _has(caps, "NAGuidance"):
        model_ref = _add("m_nag", "NAGuidance", {"model": model_ref, "nag_scale": 4.0, "nag_alpha": 0.25, "nag_tau": 2.5})
        labels.append("NAG")

    # HyperTile
    if plan.get("hypertile") and _has(caps, "HyperTile"):
        model_ref = _add("m_htile", "HyperTile", {"model": model_ref, "tile_size": 256, "swap_size": 2, "max_depth": 0, "scale_depth": False})
        labels.append("HyperTile")

    # Latent CFG Operation (Tonemap Reinhard / Sharpen)
    lop = str(plan.get("latent_op") or "none").strip().lower()
    if lop == "tonemap" and _has(caps, "LatentApplyOperationCFG") and _has(caps, "LatentOperationTonemapReinhard"):
        op_ref = _add("m_lop_tm", "LatentOperationTonemapReinhard", {"multiplier": 1.0})
        model_ref = _add("m_lop_apply", "LatentApplyOperationCFG", {"model": model_ref, "operation": op_ref, "start_percent": 0.0, "end_percent": 1.0})
        labels.append("TonemapCFG")
    elif lop == "sharpen" and (not is_realism) and _has(caps, "LatentApplyOperationCFG") and _has(caps, "LatentOperationSharpen"):
        op_ref = _add("m_lop_sh", "LatentOperationSharpen", {"sharpen_radius": 9, "sigma": 1.0, "alpha": 0.1})
        model_ref = _add("m_lop_apply", "LatentApplyOperationCFG", {"model": model_ref, "operation": op_ref, "start_percent": 0.3, "end_percent": 1.0})
        labels.append("LatentSharpen")

    # Seamless Tiling (both UNet & VAE)
    st = str(plan.get("seamless_tile") or "none").strip().lower()
    if st in ("both", "x", "y") and _has(caps, "SeamlessTiling"):
        tx = st in ("both", "x")
        ty = st in ("both", "y")
        model_ref = _add("m_tile", "SeamlessTiling", {"model": model_ref, "tile_x": tx, "tile_y": ty})
        if _has(caps, "SeamlessTilingVAE"):
            vae_ref = _add("v_tile", "SeamlessTilingVAE", {"vae": vae_ref, "tile_x": tx, "tile_y": ty})
        labels.append(f"Seamless({st})")

    return model_ref, vae_ref, labels, node_ids


def apply_conditioning_ops(
    wf: dict[str, Any],
    clip_ref: list[Any],
    pos_ref: list[Any],
    neg_ref: list[Any],
    plan: dict[str, Any],
    caps: dict[str, Any] | None,
) -> tuple[list[Any], list[Any], list[str]]:
    """Apply prompt blending, timestep scheduling, and area-percentage regional layouts."""
    labels: list[str] = []

    # 1. Prompt / concept averaging
    bp = str(plan.get("blend_prompt") or "").strip()
    if bp and _has(caps, "ConditioningAverage"):
        br = round(_clamp_f(plan.get("blend_ratio"), 0.15, 0.85, 0.35), 2)
        wf["c_blend_txt"] = {"class_type": "CLIPTextEncode", "inputs": {"text": bp, "clip": clip_ref}}
        wf["c_blend_avg"] = {
            "class_type": "ConditioningAverage",
            "inputs": {"conditioning_to": ["c_blend_txt", 0], "conditioning_from": pos_ref, "conditioning_to_strength": br},
        }
        pos_ref = ["c_blend_avg", 0]
        labels.append(f"CondBlend={br:g}")

    # 2. Early → Late prompt timestep scheduling
    ps = plan.get("prompt_schedule")
    if isinstance(ps, dict) and ps.get("early_prompt") and ps.get("late_prompt") and _has(caps, "ConditioningSetTimestepRange") and _has(caps, "ConditioningCombine"):
        sw = round(_clamp_f(ps.get("switch_at"), 0.15, 0.85, 0.45), 2)
        wf["c_sch_e_txt"] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(ps["early_prompt"]), "clip": clip_ref}}
        wf["c_sch_e"] = {"class_type": "ConditioningSetTimestepRange", "inputs": {"conditioning": ["c_sch_e_txt", 0], "start": 0.0, "end": sw}}
        wf["c_sch_l_txt"] = {"class_type": "CLIPTextEncode", "inputs": {"text": str(ps["late_prompt"]), "clip": clip_ref}}
        wf["c_sch_l"] = {"class_type": "ConditioningSetTimestepRange", "inputs": {"conditioning": ["c_sch_l_txt", 0], "start": sw, "end": 1.0}}
        wf["c_sch_comb"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": ["c_sch_e", 0], "conditioning_2": ["c_sch_l", 0]}}
        wf["c_sch_all"] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": pos_ref, "conditioning_2": ["c_sch_comb", 0]}}
        pos_ref = ["c_sch_all", 0]
        labels.append(f"PromptSched@{sw:g}")

    # 3. Multi-zone Area Percentage Regional Layout
    ar = plan.get("area_regions")
    if isinstance(ar, list) and len(ar) >= 2 and _has(caps, "ConditioningSetAreaPercentage") and _has(caps, "ConditioningCombine"):
        acc_ref = pos_ref
        added_cnt = 0
        for i, reg in enumerate(ar[:4]):
            rp = str(reg.get("prompt") or "").strip()
            if not rp:
                continue
            tid = f"c_ar_t_{i}"
            aid = f"c_ar_a_{i}"
            cid = f"c_ar_c_{i}"
            wf[tid] = {"class_type": "CLIPTextEncode", "inputs": {"text": rp, "clip": clip_ref}}
            wf[aid] = {
                "class_type": "ConditioningSetAreaPercentage",
                "inputs": {
                    "conditioning": [tid, 0],
                    "width": round(_clamp_f(reg.get("w"), 0.1, 1.0, 0.5), 3),
                    "height": round(_clamp_f(reg.get("h"), 0.1, 1.0, 1.0), 3),
                    "x": round(_clamp_f(reg.get("x"), 0.0, 0.9, 0.0), 3),
                    "y": round(_clamp_f(reg.get("y"), 0.0, 0.9, 0.0), 3),
                    "strength": round(_clamp_f(reg.get("strength"), 0.5, 1.5, 0.9), 2),
                },
            }
            wf[cid] = {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": acc_ref, "conditioning_2": [aid, 0]}}
            acc_ref = [cid, 0]
            added_cnt += 1
        if added_cnt >= 2:
            pos_ref = acc_ref
            labels.append(f"AreaRegions({added_cnt})")

    return pos_ref, neg_ref, labels


def _pick_detector_for_mode(edit_mode: str, detectors: list[str]) -> str:
    pool = list(detectors or [])
    if not pool:
        return ""
    if edit_mode == "inpaint_face":
        keys = ("face_yolov8", "face_yolo", "face")
    elif edit_mode == "inpaint_hands":
        keys = ("hand_yolov8", "hand_yolo", "hand")
    else:
        keys = ("person_yolov8", "person_yolo", "person", "full_body", "face_yolov8", "face")
    for k in keys:
        for d in pool:
            if k in d.lower():
                return d
    return pool[0]


def wire_ref_manipulation(
    wf: dict[str, Any],
    ref_name: str,
    model_ref: list[Any],
    vae_ref: list[Any],
    pos_ref: list[Any],
    neg_ref: list[Any],
    w: int,
    h: int,
    plan: dict[str, Any],
    caps: dict[str, Any] | None,
    arch: str = "sdxl",
    detectors: list[str] | None = None,
    sam_models: list[str] | None = None,
    controlnets: list[str] | None = None,
    default_denoise: float = 0.65,
) -> dict[str, Any]:
    """Wire reference image editing: img2img, outpainting, semantic inpainting, or ControlNet."""
    labels: list[str] = []
    extra_nodes: list[str] = []
    edit_mode = str(plan.get("edit_mode") or "img2img").strip().lower()
    is_sdxl = (arch in ("sdxl", "illustrious", "remote_sdxl"))

    wf["6a"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
    wf["6b"] = {"class_type": "ImageScale", "inputs": {"image": ["6a", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
    img_ref = ["6b", 0]

    out_w, out_h = w, h
    denoise_v = float(plan.get("denoise") or default_denoise)
    applied_cn = ""

    # 1. Outpainting (expand borders seamlessly)
    if edit_mode == "outpaint" and _has(caps, "ImagePadForOutpaint") and _has(caps, "VAEEncodeForInpaint"):
        op = plan.get("outpaint") or {"left": 192, "top": 0, "right": 192, "bottom": 0, "feathering": 64}
        l_px, t_px, r_px, b_px = int(op.get("left", 192)), int(op.get("top", 0)), int(op.get("right", 192)), int(op.get("bottom", 0))
        feat = int(op.get("feathering", 64))
        wf["op_pad"] = {
            "class_type": "ImagePadForOutpaint",
            "inputs": {"image": img_ref, "left": l_px, "top": t_px, "right": r_px, "bottom": b_px, "feathering": feat},
        }
        wf["6"] = {
            "class_type": "VAEEncodeForInpaint",
            "inputs": {"pixels": ["op_pad", 0], "vae": vae_ref, "mask": ["op_pad", 1], "grow_mask_by": 8},
        }
        if _has(caps, "DifferentialDiffusion"):
            wf["m_diff"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model_ref, "strength": 1.0}}
            model_ref = ["m_diff", 0]
            extra_nodes.append("m_diff")
        out_w = int(round((w + l_px + r_px) / 16) * 16)
        out_h = int(round((h + t_px + b_px) / 16) * 16)
        denoise_v = 1.0
        labels.append(f"Outpaint(+{l_px}/{t_px}/{r_px}/{b_px})")

    # 2. Semantic Inpainting (subject / background swap / face / hands via Ultralytics + SAM)
    elif (
        edit_mode in ("inpaint_subject", "inpaint_background", "inpaint_face", "inpaint_hands")
        and _has(caps, "UltralyticsDetectorProvider")
        and _has(caps, "SAMLoader")
        and _has(caps, "BboxDetectorSEGS")
        and _has(caps, "SAMDetectorCombined")
        and _has(caps, "SetLatentNoiseMask")
        and (detectors or (caps or {}).get("detectors"))
        and (sam_models or (caps or {}).get("sams"))
    ):
        det_pool = list(detectors or (caps or {}).get("detectors") or [])
        sam_pool = list(sam_models or (caps or {}).get("sams") or [])
        chosen_det = _pick_detector_for_mode(edit_mode, det_pool)
        chosen_sam = sam_pool[0]
        wf["inp_det"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": chosen_det}}
        wf["inp_sam"] = {"class_type": "SAMLoader", "inputs": {"model_name": chosen_sam, "device_mode": "AUTO"}}
        wf["inp_segs"] = {
            "class_type": "BboxDetectorSEGS",
            "inputs": {
                "bbox_detector": ["inp_det", 0], "image": img_ref,
                "threshold": 0.40, "dilation": 10, "crop_factor": 2.0, "drop_size": 10, "labels": "all",
            },
        }
        wf["inp_mask"] = {
            "class_type": "SAMDetectorCombined",
            "inputs": {
                "sam_model": ["inp_sam", 0], "segs": ["inp_segs", 0], "image": img_ref,
                "detection_hint": "center-1", "dilation": 0, "threshold": 0.90,
                "bbox_expansion": 8, "mask_hint_threshold": 0.70, "mask_hint_use_negative": "False",
            },
        }
        mask_ref = ["inp_mask", 0]
        if _has(caps, "GrowMask"):
            wf["inp_grow"] = {"class_type": "GrowMask", "inputs": {"mask": mask_ref, "expand": 12, "tapered_corners": True}}
            mask_ref = ["inp_grow", 0]
        if _has(caps, "ImpactGaussianBlurMask"):
            wf["inp_blur"] = {"class_type": "ImpactGaussianBlurMask", "inputs": {"mask": mask_ref, "kernel_size": 16, "sigma": 8.0}}
            mask_ref = ["inp_blur", 0]
        if edit_mode == "inpaint_background" and _has(caps, "InvertMask"):
            wf["inp_inv"] = {"class_type": "InvertMask", "inputs": {"mask": mask_ref}}
            mask_ref = ["inp_inv", 0]
        if _has(caps, "DifferentialDiffusion"):
            wf["m_diff"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model_ref, "strength": 1.0}}
            model_ref = ["m_diff", 0]
            extra_nodes.append("m_diff")
        wf["inp_enc"] = {"class_type": "VAEEncode", "inputs": {"pixels": img_ref, "vae": vae_ref}}
        wf["6"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["inp_enc", 0], "mask": mask_ref}}
        denoise_v = float(plan.get("denoise") or (0.85 if edit_mode == "inpaint_background" else 0.72))
        labels.append(f"Inpaint({edit_mode.replace('inpaint_', '')})")

    # 3. ControlNet Pure (empty latent driven purely by ControlNet structure) vs standard img2img
    else:
        cn_kind = str(plan.get("controlnet") or "").strip().lower()
        cn_pool = list(controlnets or (caps or {}).get("controlnets") or [])
        cn_model = resolve_controlnet_model(cn_kind, cn_pool, arch=arch) if (is_sdxl and cn_kind and cn_kind != "none") else ""
        if plan.get("cn_pure") and cn_model and _has(caps, "ControlNetLoader") and _has(caps, "ControlNetApplyAdvanced"):
            wf["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
            denoise_v = 1.0
        else:
            wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": img_ref, "vae": vae_ref}}
            if plan.get("differential_diffusion") and _has(caps, "DifferentialDiffusion"):
                wf["m_diff"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model_ref, "strength": 1.0}}
                model_ref = ["m_diff", 0]
                extra_nodes.append("m_diff")
                labels.append("DiffDiff")

        if cn_model and _has(caps, "ControlNetLoader") and _has(caps, "ControlNetApplyAdvanced"):
            cn_strength = float(plan.get("cn_strength") or 0.65)
            cn_start = float(plan.get("cn_start") or 0.0)
            cn_end = float(plan.get("cn_end") or 0.85)
            wf["cn_load"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": cn_model}}
            cn_img_ref = img_ref
            if "canny" in cn_kind and _has(caps, "Canny"):
                wf["cn_prep"] = {"class_type": "Canny", "inputs": {"image": img_ref, "low_threshold": 0.35, "high_threshold": 0.75}}
                cn_img_ref = ["cn_prep", 0]
            wf["cn_apply"] = {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": pos_ref, "negative": neg_ref, "control_net": ["cn_load", 0],
                    "image": cn_img_ref, "strength": cn_strength, "start_percent": cn_start, "end_percent": cn_end,
                    "vae": vae_ref,
                },
            }
            pos_ref, neg_ref = ["cn_apply", 0], ["cn_apply", 1]
            applied_cn = cn_model
            labels.append(f"CN:{cn_kind}={cn_strength:g}" + ("(pure)" if plan.get("cn_pure") else ""))

    return {
        "model_ref": model_ref,
        "pos_ref": pos_ref,
        "neg_ref": neg_ref,
        "latent_ref": ["6", 0],
        "denoise": denoise_v,
        "width": out_w,
        "height": out_h,
        "controlnet": applied_cn,
        "labels": labels,
        "extra_node_ids": extra_nodes,
    }


def apply_post_fx(
    wf: dict[str, Any],
    img_ref: list[Any],
    plan: dict[str, Any],
    caps: dict[str, Any] | None,
) -> tuple[list[Any], list[str]]:
    """Apply optional post-render pixel FX (e.g. subtle sharpening)."""
    labels: list[str] = []
    sh = float(plan.get("sharpen") or 0.0)
    if sh >= 0.1 and _has(caps, "ImageSharpen"):
        wf["fx_sharp"] = {"class_type": "ImageSharpen", "inputs": {"image": img_ref, "sharpen_radius": 1, "sigma": 0.8, "alpha": min(0.8, sh)}}
        img_ref = ["fx_sharp", 0]
        labels.append(f"Sharpen={min(0.8, sh):g}")
    return img_ref, labels
