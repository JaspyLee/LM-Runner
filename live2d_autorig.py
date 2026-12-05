"""
Autonomous Live2D-Style 2D Character Auto-Rigger for LM-Runner.

Takes the occlusion-inpainted, depth-sorted RGBA pieces produced by ComfyUI-See-through +
LocalAILive2DExportPSD and automatically computes:
  - Anatomical pivot anchors (body root, neck/head joint, crown hair-physics pivot,
    left/right eye centers & sclera bounds, brows, mouth, ears, shoulders, tail/wings)
  - Hierarchical bone assignments & 2.5D head-turn parallax coefficients from depth_median
  - Spring-damper secondary physics parameters for hair, accessories, sleeves, tail, wings
  - A playable `rig.json` package in D:\\LocalAI\\mascot\\generated\\<slug>\\
  - A visual skeleton diagnostic image (`rig_skeleton.png`)
  - Automatic registration in D:\\LocalAI\\mascot\\custom-chars.json for LM Chat
"""
from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

MASCOT_DIR = Path(r"D:\LocalAI\mascot")
GENERATED_DIR = MASCOT_DIR / "generated"
CUSTOM_CHARS_FILE = MASCOT_DIR / "custom-chars.json"


# Semantic role classification for each Cubism/See-through layer name
def _classify_role(name: str, tag: str) -> str:
    n = f"{name} {tag}".lower()
    # Check specific compound words FIRST so "*wear" never falsely matches "ear"!
    if "hair_back" in n or "back hair" in n or "hairb" in n:
        return "hair_back"
    if "hair_front" in n or "front hair" in n or "hairf" in n:
        return "hair_front"
    if "headwear" in n:
        return "headwear"
    if "eyewear" in n:
        return "eyewear"
    if "ear_accessory" in n or "earwear" in n:
        return "ear_accessory"
    if "neckwear" in n:
        return "neckwear"
    if "arm_hand" in n or "handwear" in n:
        return "arm_l" if ("_l" in n or "-l" in n) else ("arm_r" if ("_r" in n or "-r" in n) else "arms")
    if "cloth_top" in n or "topwear" in n:
        return "cloth_top"
    if "cloth_bottom" in n or "bottomwear" in n:
        return "cloth_bottom"
    if "legwear" in n:
        return "legwear"
    if "footwear" in n:
        return "footwear"
    if "iris" in n or "irides" in n:
        return "eye_iris_l" if ("_l" in n or "-l" in n) else ("eye_iris_r" if ("_r" in n or "-r" in n) else "eye_iris")
    if "sclera" in n or "eyewhite" in n:
        return "eye_sclera_l" if ("_l" in n or "-l" in n) else ("eye_sclera_r" if ("_r" in n or "-r" in n) else "eye_sclera")
    if "lash" in n:
        return "eye_lash_l" if ("_l" in n or "-l" in n) else ("eye_lash_r" if ("_r" in n or "-r" in n) else "eye_lash")
    if "brow" in n:
        return "brow_l" if ("_l" in n or "-l" in n) else ("brow_r" if ("_r" in n or "-r" in n) else "brow")
    if "eye" in n:
        return "eye_l" if ("_l" in n or "-l" in n or "eyel" in n) else ("eye_r" if ("_r" in n or "-r" in n or "eyer" in n) else "eyes")
    if "mouth" in n:
        return "mouth"
    if "nose" in n:
        return "nose"
    if "face" in n:
        return "face"
    if "hair" in n:
        return "hair_front"
    if "head" in n:
        return "head_base"
    if re.search(r"\b(ear_l|ear_r|ears|earl|earr|ears-l|ears-r)\b", n):
        return "ear_l" if ("_l" in n or "-l" in n or "earl" in n) else ("ear_r" if ("_r" in n or "-r" in n or "earr" in n) else "ears")
    if "neck" in n:
        return "neck"
    if "tail" in n:
        return "tail"
    if "wing" in n:
        return "wings"
    return "props"


# Which hierarchical bone owns each semantic role, plus 2.5D parallax & physics config
ROLE_RIG_SPEC: dict[str, dict[str, Any]] = {
    "hair_back":     {"bone": "hair_back", "px": -0.75, "py": -0.45, "rot": 0.95, "physics": "hair_back"},
    "wings":         {"bone": "wings",     "px": -0.60, "py": -0.25, "rot": 0.40, "physics": "wings"},
    "tail":          {"bone": "tail",      "px": -0.50, "py": -0.20, "rot": 0.35, "physics": "tail"},
    "cloth_bottom":  {"bone": "body",      "px": -0.10, "py":  0.00, "rot": 0.15, "physics": None},
    "legwear":       {"bone": "body",      "px": -0.10, "py":  0.00, "rot": 0.10, "physics": None},
    "footwear":      {"bone": "body",      "px": -0.10, "py":  0.00, "rot": 0.05, "physics": None},
    "cloth_top":     {"bone": "body",      "px":  0.10, "py":  0.05, "rot": 0.25, "physics": None},
    "arm_l":         {"bone": "arm_l",     "px":  0.12, "py":  0.06, "rot": 0.30, "physics": "arm_l"},
    "arm_r":         {"bone": "arm_r",     "px":  0.12, "py":  0.06, "rot": 0.30, "physics": "arm_r"},
    "arms":          {"bone": "body",      "px":  0.12, "py":  0.06, "rot": 0.25, "physics": None},
    "neck":          {"bone": "neck",      "px":  0.16, "py":  0.10, "rot": 0.35, "physics": None},
    "neckwear":      {"bone": "body",      "px":  0.24, "py":  0.12, "rot": 0.45, "physics": "neckwear"},
    "ear_l":         {"bone": "head",      "px": -0.42, "py": -0.12, "rot": 0.90, "physics": None},
    "ear_r":         {"bone": "head",      "px": -0.42, "py": -0.12, "rot": 0.90, "physics": None},
    "ears":          {"bone": "head",      "px": -0.40, "py": -0.12, "rot": 0.90, "physics": None},
    "ear_accessory": {"bone": "head",      "px": -0.35, "py": -0.10, "rot": 0.95, "physics": "accessory"},
    "head_base":     {"bone": "head",      "px":  0.18, "py":  0.12, "rot": 1.00, "physics": None},
    "face":          {"bone": "head",      "px":  0.30, "py":  0.22, "rot": 1.00, "physics": None},
    "eye_sclera_l":  {"bone": "eye_l",     "px":  0.65, "py":  0.48, "rot": 1.00, "physics": None},
    "eye_sclera_r":  {"bone": "eye_r",     "px":  0.65, "py":  0.48, "rot": 1.00, "physics": None},
    "eye_sclera":    {"bone": "head",      "px":  0.65, "py":  0.48, "rot": 1.00, "physics": None},
    "eye_iris_l":    {"bone": "iris_l",    "px":  0.72, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_iris_r":    {"bone": "iris_r",    "px":  0.72, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_iris":      {"bone": "iris_both", "px":  0.72, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_lash_l":    {"bone": "eye_l",     "px":  0.74, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_lash_r":    {"bone": "eye_r",     "px":  0.74, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_lash":      {"bone": "head",      "px":  0.74, "py":  0.54, "rot": 1.00, "physics": None},
    "eye_l":         {"bone": "eye_l",     "px":  0.68, "py":  0.50, "rot": 1.00, "physics": None},
    "eye_r":         {"bone": "eye_r",     "px":  0.68, "py":  0.50, "rot": 1.00, "physics": None},
    "eyes":          {"bone": "head",      "px":  0.68, "py":  0.50, "rot": 1.00, "physics": None},
    "nose":          {"bone": "head",      "px":  0.88, "py":  0.64, "rot": 1.00, "physics": None},
    "mouth":         {"bone": "mouth",     "px":  0.78, "py":  0.58, "rot": 1.00, "physics": None},
    "brow_l":        {"bone": "brow_l",    "px":  0.78, "py":  0.58, "rot": 1.00, "physics": None},
    "brow_r":        {"bone": "brow_r",    "px":  0.78, "py":  0.58, "rot": 1.00, "physics": None},
    "brow":          {"bone": "head",      "px":  0.78, "py":  0.58, "rot": 1.00, "physics": None},
    "eyewear":       {"bone": "head",      "px":  0.92, "py":  0.68, "rot": 1.00, "physics": None},
    "hair_front":    {"bone": "hair_front","px":  0.88, "py":  0.64, "rot": 1.00, "physics": "hair_front"},
    "headwear":      {"bone": "head",      "px":  0.60, "py":  0.46, "rot": 1.00, "physics": "accessory"},
    "props":         {"bone": "body",      "px":  0.25, "py":  0.15, "rot": 0.30, "physics": "accessory"},
}


def _base_aligned_ref(base_img_path: Path, canvas_w: int, canvas_h: int) -> tuple[Image.Image | None, Image.Image | None]:
    """Compute both a binary foreground mask and aligned RGB reference from base.png (matched to PrepBackground's
    tight crop + 6% padding) so we can reject hallucinated ghost wings/tails and flat-grey headwear artifacts."""
    if not base_img_path.is_file():
        return None, None
    try:
        im = Image.open(base_img_path).convert("RGB")
        small = im.resize((256, 256), Image.Resampling.BILINEAR)
        px = small.tobytes()
        fg = bytearray(256 * 256)
        for i in range(256 * 256):
            r, g, b = px[i * 3], px[i * 3 + 1], px[i * 3 + 2]
            if min(r, g, b) < 236 or max(r, g, b) - min(r, g, b) > 14:
                fg[i] = 255
        m_small = Image.frombytes("L", (256, 256), bytes(fg))
        bb = m_small.getbbox()
        if bb:
            bx0, by0, bx1, by1 = bb
            bw, bh = bx1 - bx0, by1 - by0
            side = max(32, int(round(max(bw, bh) * 1.12)))
            ox, oy = (side - bw) // 2, (side - bh) // 2
            sq_m = Image.new("L", (side, side), 0)
            sq_m.paste(m_small.crop(bb), (ox, oy))
            sq_rgb = Image.new("RGB", (side, side), (255, 255, 255))
            sq_rgb.paste(small.crop(bb), (ox, oy))
            return (
                sq_m.resize((canvas_w, canvas_h), Image.Resampling.BILINEAR),
                sq_rgb.resize((canvas_w, canvas_h), Image.Resampling.BILINEAR),
            )
        return (
            m_small.resize((canvas_w, canvas_h), Image.Resampling.BILINEAR),
            small.resize((canvas_w, canvas_h), Image.Resampling.BILINEAR),
        )
    except Exception:
        return None, None


def _clean_and_crop_piece(
    src_png: Path,
    dst_png: Path,
    xyxy: list[int],
    role: str,
    base_fg: Image.Image | None = None,
    base_rgb: Image.Image | None = None,
) -> dict[str, Any] | None:
    """Two-stage robust alpha cleanup (pure PIL):
    1) Locate solid artwork core (alpha >= 80, or >= 36 for tiny features) so stray faint haze near canvas borders
       never inflates piece bounding boxes or shifts bone pivots.
    2) Reject optional hallucinated layers (wings/tail/props/eyewear/headwear) that sit outside base.png's silhouette
       or paint a flat-grey placeholder mask that disagrees with base.png's colors.
    3) Tight-crop with +6px anti-alias pad, zero outside haze, save to dst_png, and return exact canvas metrics."""
    im = Image.open(src_png).convert("RGBA")
    w, h = im.size
    is_tiny = role in ("nose", "mouth", "brow_l", "brow_r", "eye_lash_l", "eye_lash_r", "eye_iris_l", "eye_iris_r")
    core_th = 36 if role in ("nose", "mouth") else (64 if is_tiny else 96)
    keep_th = 16 if role in ("nose", "mouth") else 24
    min_px = 4 if role in ("nose", "mouth") else (16 if is_tiny else 90)

    r_ch, g_ch, b_ch, a_ch = im.split()
    # Zero out 4px outer canvas border dust on full-frame layers (See-through occasionally leaves a stray corner pixel at (w-1, h-1))
    if w >= 256 and h >= 256:
        adraw = ImageDraw.Draw(a_ch)
        adraw.rectangle([0, 0, w - 1, 3], fill=0)
        adraw.rectangle([0, h - 4, w - 1, h - 1], fill=0)
        adraw.rectangle([0, 0, 3, h - 1], fill=0)
        adraw.rectangle([w - 4, 0, w - 1, h - 1], fill=0)
    a_core = a_ch.point(lambda v: 255 if v >= core_th else 0)
    core_bb = a_core.getbbox()
    if not core_bb:
        return None

    lx0 = max(0, core_bb[0] - 6)
    ly0 = max(0, core_bb[1] - 6)
    lx1 = min(w, core_bb[2] + 6)
    ly1 = min(h, core_bb[3] + 6)

    a_clean = a_ch.point(lambda v: v if v >= keep_th else 0)
    a_crop = a_clean.crop((lx0, ly0, lx1, ly1))
    rgb_crop = im.convert("RGB").crop((lx0, ly0, lx1, ly1))
    cw0, ch0 = a_crop.size
    ab = a_crop.tobytes()
    pb = rgb_crop.tobytes()

    ox, oy = int(xyxy[0]), int(xyxy[1])
    is_opt_acc = role in ("wings", "tail", "props", "eyewear", "ear_accessory", "headwear")
    fg_bytes = None
    ref_bytes = None
    if is_opt_acc and base_fg is not None:
        fx0, fy0 = max(0, ox + lx0), max(0, oy + ly0)
        fx1, fy1 = min(base_fg.width, ox + lx1), min(base_fg.height, oy + ly1)
        if fx1 > fx0 and fy1 > fy0:
            fg_bytes = base_fg.crop((fx0, fy0, fx1, fy1)).resize((cw0, ch0), Image.Resampling.NEAREST).tobytes()
            if base_rgb is not None:
                ref_bytes = base_rgb.crop((fx0, fy0, fx1, fy1)).resize((cw0, ch0), Image.Resampling.BILINEAR).tobytes()

    area = 0
    fg_hits = 0
    color_diff_sum = 0.0
    sat_sum = 0.0
    sx = 0
    sy = 0
    step = 2 if (cw0 * ch0 > 65536) else 1
    for yy in range(0, ch0, step):
        row = ab[yy * cw0 : (yy + 1) * cw0]
        fg_row = fg_bytes[yy * cw0 : (yy + 1) * cw0] if fg_bytes is not None else None
        for xx in range(0, cw0, step):
            if row[xx] >= core_th:
                wt = step * step
                area += wt
                sx += (lx0 + xx) * wt
                sy += (ly0 + yy) * wt
                if fg_row is not None and fg_row[xx] > 128:
                    fg_hits += wt
                if ref_bytes is not None:
                    i3 = (yy * cw0 + xx) * 3
                    pr, pg, pb_v = pb[i3], pb[i3 + 1], pb[i3 + 2]
                    rr, rg, rb = ref_bytes[i3], ref_bytes[i3 + 1], ref_bytes[i3 + 2]
                    color_diff_sum += (abs(pr - rr) + abs(pg - rg) + abs(pb_v - rb)) * (wt / 3.0)
                    sat_sum += (max(pr, pg, pb_v) - min(pr, pg, pb_v)) * wt
    if area < min_px:
        return None
    if is_opt_acc and fg_bytes is not None:
        if (fg_hits / max(1, area)) < 0.22:
            return None
        if ref_bytes is not None:
            mean_diff = color_diff_sum / max(1, area)
            mean_sat = sat_sum / max(1, area)
            # Reject See-through's flat-grey hallucinated headwear/accessory silhouette masks (e.g. grey helmet over hair)
            if mean_diff > 58.0 and mean_sat < 22.0:
                return None

    im_clean = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_clean))
    cropped = im_clean.crop((lx0, ly0, lx1, ly1))
    cropped.save(dst_png)

    return {
        "x": ox + lx0, "y": oy + ly0, "w": int(lx1 - lx0), "h": int(ly1 - ly0),
        "cx": (sx / max(1, area)) + ox, "cy": (sy / max(1, area)) + oy,
        "bbox": [ox + core_bb[0], oy + core_bb[1], ox + core_bb[2], oy + core_bb[3]],
        "area": int(area),
    }


def _sample_accent_color(base_img_path: Path) -> str:
    """Pick a vivid representative accent color from the generated character illustration (pure PIL)."""
    try:
        im = Image.open(base_img_path).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        rs, gs, bs = [], [], []
        for r, g, b in im.getdata():
            mx = max(r, g, b)
            mn = min(r, g, b)
            sat = (mx - mn) / mx if mx > 0 else 0.0
            if sat > 0.30 and 64 < mx < 245:
                rs.append(r); gs.append(g); bs.append(b)
        if rs:
            rs.sort(); gs.sort(); bs.sort()
            m = len(rs) // 2
            return f"#{rs[m]:02x}{gs[m]:02x}{bs[m]:02x}"
    except Exception:
        pass
    return "#19e6ff"


def _draw_skeleton_preview(
    pieces_dir: Path,
    rig: dict[str, Any],
    out_path: Path,
) -> None:
    """Render an annotated skeleton + bone + pivot diagnostic overlay directly from the cleaned rigged pieces."""
    w, h = int(rig["canvas"]["width"]), int(rig["canvas"]["height"])
    bg = Image.new("RGBA", (w, h), (22, 26, 36, 255))
    # Subtle grid
    gdraw = ImageDraw.Draw(bg)
    for x in range(0, w, 64):
        gdraw.line([(x, 0), (x, h)], fill=(30, 36, 50, 255), width=1)
    for y in range(0, h, 64):
        gdraw.line([(0, y), (w, y)], fill=(30, 36, 50, 255), width=1)

    comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for p in rig.get("pieces") or []:
        fp = pieces_dir / Path(p["file"]).name
        if fp.is_file():
            pim = Image.open(fp).convert("RGBA")
            comp.alpha_composite(pim, (int(p["x"]), int(p["y"])))
    r_c, g_c, b_c, a_c = comp.split()
    fg_rgb = ImageEnhance.Brightness(Image.merge("RGB", (r_c, g_c, b_c))).enhance(0.88)
    bg = Image.alpha_composite(bg, Image.merge("RGBA", (*fg_rgb.split(), a_c)))

    draw = ImageDraw.Draw(bg)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_sm = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = font_sm = ImageFont.load_default()

    anchors = rig["anchors"]
    body = anchors["body"]
    neck = anchors["neck"]
    head = anchors["head"]
    crown = anchors["crown"]

    # Draw bone hierarchy links
    bone_links = [
        ("body", "neck", (60, 230, 255, 255), 5),
        ("neck", "head", (60, 230, 255, 255), 4),
        ("head", "crown", (175, 130, 255, 255), 3),
        ("head", "eye_l", (110, 255, 160, 255), 2),
        ("head", "eye_r", (110, 255, 160, 255), 2),
        ("head", "mouth", (255, 175, 90, 255), 2),
        ("neck", "arm_l", (255, 210, 90, 255), 3),
        ("neck", "arm_r", (255, 210, 90, 255), 3),
        ("arm_l", "elbow_l", (255, 190, 60, 255), 3),
        ("elbow_l", "wrist_l", (255, 145, 70, 255), 3),
        ("arm_r", "elbow_r", (255, 190, 60, 255), 3),
        ("elbow_r", "wrist_r", (255, 145, 70, 255), 3),
        ("body", "tail", (255, 120, 200, 255), 2),
        ("neck", "wings", (255, 120, 200, 255), 2),
    ]
    for a_key, b_key, col, width in bone_links:
        if a_key in anchors and b_key in anchors and anchors[a_key] and anchors[b_key]:
            ax, ay = anchors[a_key]["x"], anchors[a_key]["y"]
            bx, by = anchors[b_key]["x"], anchors[b_key]["y"]
            draw.line([(ax, ay), (bx, by)], fill=col, width=width)

    # Draw eye tracking boxes if detected
    for ek in ("eye_l", "eye_r"):
        e = anchors.get(ek)
        if e and e.get("w") and e.get("h"):
            rx, ry = max(14, e["w"] * 0.55), max(10, e["h"] * 0.55)
            draw.ellipse([e["x"] - rx, e["y"] - ry, e["x"] + rx, e["y"] + ry], outline=(110, 255, 160, 220), width=2)

    # Draw joint circles + labels
    joint_colors = {
        "body": (60, 230, 255, 255),
        "neck": (60, 230, 255, 255),
        "head": (255, 255, 255, 255),
        "crown": (190, 140, 255, 255),
        "eye_l": (110, 255, 160, 255),
        "eye_r": (110, 255, 160, 255),
        "mouth": (255, 175, 90, 255),
        "arm_l": (255, 210, 90, 255),
        "arm_r": (255, 210, 90, 255),
        "elbow_l": (255, 165, 65, 255),
        "elbow_r": (255, 165, 65, 255),
        "wrist_l": (255, 125, 95, 255),
        "wrist_r": (255, 125, 95, 255),
        "tail": (255, 120, 200, 255),
        "wings": (255, 120, 200, 255),
    }
    for key, col in joint_colors.items():
        pt = anchors.get(key)
        if not pt:
            continue
        x, y = pt["x"], pt["y"]
        r = 8 if key in ("body", "neck", "head") else 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(12, 16, 24, 255), width=2)
        draw.text((x + r + 5, y - 8), key.upper(), fill=col, font=font_sm)

    # Top HUD bar
    draw.rectangle([0, 0, w, 40], fill=(12, 16, 24, 220))
    draw.text(
        (14, 10),
        f"AUTO-RIG: {rig['name']}  |  {len(rig['pieces'])} pieces  |  Bones: Body -> Neck -> Head / Eyes / Mouth / Hair Physics",
        fill=(225, 242, 255, 255),
        font=font,
    )
    bg.convert("RGB").save(out_path)


def _carve_collar_opening(
    pieces_dst: Path,
    neck_piece: dict[str, Any],
    top_piece: dict[str, Any],
    base_rgb: Image.Image | None,
) -> None:
    """Fix See-through neck/collar z-overlap automatically using base.png as ground truth:
    See-through fills the hollow back-interior of open collars on Cloth_Top (hiding the neck on open shirts/blouses),
    while closed turtlenecks (like Kira's jacket) genuinely sit IN FRONT of the neck.
    In the overlap between Neck and Cloth_Top, wherever base.png visually matches Neck skin much closer than
    Cloth_Top fabric, carve a cleanly feathered neckline opening in Cloth_Top so Neck sits naturally BEHIND the
    front collar rim and BEHIND Face_Skin."""
    if base_rgb is None:
        return
    neck_path = pieces_dst / Path(neck_piece["file"]).name
    top_path = pieces_dst / Path(top_piece["file"]).name
    if not (neck_path.is_file() and top_path.is_file()):
        return

    nx0, ny0, nw, nh = neck_piece["x"], neck_piece["y"], neck_piece["w"], neck_piece["h"]
    tx0, ty0, tw, th = top_piece["x"], top_piece["y"], top_piece["w"], top_piece["h"]
    ix0, iy0 = max(nx0, tx0), max(ny0, ty0)
    ix1, iy1 = min(nx0 + nw, tx0 + tw), min(ny0 + nh, ty0 + th)
    if ix1 <= ix0 or iy1 <= iy0:
        return

    neck_im = Image.open(neck_path).convert("RGBA")
    top_im = Image.open(top_path).convert("RGBA")
    ow, oh = ix1 - ix0, iy1 - iy0
    n_crop = neck_im.crop((ix0 - nx0, iy0 - ny0, ix1 - nx0, iy1 - ny0)).tobytes()
    t_crop = top_im.crop((ix0 - tx0, iy0 - ty0, ix1 - tx0, iy1 - ty0)).tobytes()
    b_crop = base_rgb.crop((ix0, iy0, ix1, iy1)).tobytes()

    # Estimate typical neck skin color from opaque neck pixels in the upper half of Neck
    nb_all = neck_im.tobytes()
    sr, sg, sb, sc = 0, 0, 0, 0
    for yy in range(0, max(1, nh // 2)):
        for xx in range(0, nw, 2):
            i4 = (yy * nw + xx) * 4
            if nb_all[i4 + 3] > 180:
                sr += nb_all[i4]; sg += nb_all[i4 + 1]; sb += nb_all[i4 + 2]; sc += 1
    if sc < 10:
        return
    skin_r, skin_g, skin_b = sr / sc, sg / sc, sb / sc

    # Build a binary carve mask on the overlap region where base.png shows neck skin (NOT clothing)
    carve = bytearray(ow * oh)
    carved_px = 0
    for yy in range(oh):
        for xx in range(ow):
            idx = yy * ow + xx
            i4 = idx * 4
            na = n_crop[i4 + 3]
            ta = t_crop[i4 + 3]
            if na < 40 or ta < 20:
                continue
            i3 = idx * 3
            br, bg, bb = b_crop[i3], b_crop[i3 + 1], b_crop[i3 + 2]
            nr, ng, nb = n_crop[i4], n_crop[i4 + 1], n_crop[i4 + 2]
            tr, tg, tb = t_crop[i4], t_crop[i4 + 1], t_crop[i4 + 2]
            # Distance of base.png pixel to Neck pixel (and skin tone) vs to Cloth_Top pixel
            d_neck = (abs(br - nr) + abs(bg - ng) + abs(bb - nb)) / 3.0
            d_skin = (abs(br - skin_r) + abs(bg - skin_g) + abs(bb - skin_b)) / 3.0
            d_top = (abs(br - tr) + abs(bg - tg) + abs(bb - tb)) / 3.0
            # Carve strictly where base.png clearly matches Neck skin much closer than Cloth_Top fabric
            # (avoids ever touching cream/ivory blouses or closed collars that already match Cloth_Top!)
            if min(d_neck, d_skin) < 38.0 and (d_neck + 10.0 < d_top):
                carve[idx] = 255
                carved_px += 1

    if carved_px < 12:
        return

    # Slight 1px blur on carve mask for clean anti-aliased neckline rim
    from PIL import ImageFilter
    cm_im = Image.frombytes("L", (ow, oh), bytes(carve)).filter(ImageFilter.GaussianBlur(radius=1.0))
    cm_bytes = cm_im.tobytes()

    r_ch, g_ch, b_ch, a_ch = top_im.split()
    a_arr = bytearray(a_ch.tobytes())
    ox_t, oy_t = ix0 - tx0, iy0 - ty0
    for yy in range(oh):
        for xx in range(ow):
            c_val = cm_bytes[yy * ow + xx]
            if c_val > 0:
                ti = (oy_t + yy) * tw + (ox_t + xx)
                a_arr[ti] = int(a_arr[ti] * (255 - c_val) // 255)
    a_new = Image.frombytes("L", (tw, th), bytes(a_arr))
    Image.merge("RGBA", (r_ch, g_ch, b_ch, a_new)).save(top_path)


def _extract_arm_chain(arm_png: Path, arm_piece: dict[str, Any], side: str, body_x: float) -> dict[str, Any]:
    """Extract an anatomical 3-bone arm spine (Shoulder -> Elbow -> Wrist -> Hand) directly from the arm RGBA alpha mask
    using pure PIL so Rig2D can drive smooth, pinch-free PIXI.SimpleMesh skeletal skinning."""
    im = Image.open(arm_png).convert("RGBA")
    w, h = im.size
    ab = im.split()[3].tobytes()
    ox, oy = int(arm_piece["x"]), int(arm_piece["y"])

    row_stats: dict[int, tuple[float, int, int, int]] = {}
    for yy in range(h):
        row = ab[yy * w : (yy + 1) * w]
        xmin, xmax, sx, cnt = w, -1, 0, 0
        for xx in range(w):
            if row[xx] > 90:
                if xx < xmin:
                    xmin = xx
                if xx > xmax:
                    xmax = xx
                sx += xx
                cnt += 1
        if cnt >= 4:
            row_stats[yy] = (sx / cnt, xmin, xmax, xmax - xmin + 1)

    if len(row_stats) < 16:
        ax0, ay0, ax1, ay1 = arm_piece["bbox"]
        ah = max(40, ay1 - ay0)
        cx = (ax0 + ax1) * 0.5
        sx = ax0 + (ax1 - ax0) * (0.25 if abs(ax0 - body_x) < abs(ax1 - body_x) else 0.75)
        return {
            "side": side,
            "shoulder": {"x": round(sx, 1), "y": round(ay0 + ah * 0.12, 1)},
            "elbow":    {"x": round(cx, 1), "y": round(ay0 + ah * 0.48, 1)},
            "wrist":    {"x": round(cx, 1), "y": round(ay0 + ah * 0.78, 1)},
            "hand":     {"x": round(cx, 1), "y": round(ay1 - ah * 0.06, 1)},
        }

    ys = sorted(row_stats.keys())
    y_top, y_bot = ys[0], ys[-1]
    span = max(24, y_bot - y_top)

    def _avg_center(y_target: int, half_win: int = 5) -> float:
        vals = [row_stats[y][0] for y in range(y_target - half_win, y_target + half_win + 1) if y in row_stats]
        return (sum(vals) / len(vals)) if vals else (w * 0.5)

    # Shoulder: ~11% down from top cap, nudged slightly inward toward torso for natural socket pivot
    sh_y = y_top + int(span * 0.11)
    sh_cx = _avg_center(sh_y, 6)
    inward = -1.0 if (ox + sh_cx) > body_x else 1.0
    sh_x = sh_cx + inward * min(18.0, w * 0.12)

    # Elbow: anatomical bend point ~46% down (refined gently by narrowest sleeve crease in 40%..54%)
    el_lo, el_hi = y_top + int(span * 0.40), y_top + int(span * 0.54)
    el_cands = [(y, row_stats[y][3]) for y in range(el_lo, el_hi + 1) if y in row_stats]
    el_y = min(el_cands, key=lambda t: t[1])[0] if el_cands else (y_top + int(span * 0.46))
    el_x = _avg_center(el_y, 6)

    # Wrist: narrowest cuff/wrist pinch in 70%..85% (right above where palm/fingers widen)
    wr_lo, wr_hi = y_top + int(span * 0.70), y_top + int(span * 0.85)
    wr_cands = [(y, row_stats[y][3]) for y in range(wr_lo, wr_hi + 1) if y in row_stats]
    wr_y = min(wr_cands, key=lambda t: t[1])[0] if wr_cands else (y_top + int(span * 0.78))
    wr_x = _avg_center(wr_y, 5)

    # Hand tip: ~94% down
    hd_y = y_top + int(span * 0.94)
    hd_x = _avg_center(hd_y, 5)

    return {
        "side": side,
        "shoulder": {"x": round(ox + sh_x, 1), "y": round(oy + sh_y, 1)},
        "elbow":    {"x": round(ox + el_x, 1), "y": round(oy + el_y, 1)},
        "wrist":    {"x": round(ox + wr_x, 1), "y": round(oy + wr_y, 1)},
        "hand":     {"x": round(ox + hd_x, 1), "y": round(oy + hd_y, 1)},
    }


def list_custom_chars() -> list[dict[str, Any]]:
    if not CUSTOM_CHARS_FILE.is_file():
        return []
    try:
        data = json.loads(CUSTOM_CHARS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def register_custom_char(entry: dict[str, Any]) -> list[dict[str, Any]]:
    cur = [c for c in list_custom_chars() if c.get("id") != entry.get("id")]
    cur.append(entry)
    CUSTOM_CHARS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_CHARS_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return cur


def build_rig(
    char_id: str,
    name: str,
    manifest_path: str | Path,
    layers_dir: str | Path,
    psd_path: str | Path,
    base_path: str | Path,
    sheet_path: str | Path,
    composite_path: str | Path,
    prompt: str = "",
    tagline: str = "",
    personality: str = "cheerful",
    accent_color: str = "",
) -> dict[str, Any]:
    """Auto-rig a See-through decomposed character into a playable LM-Runner mascot package."""
    slug = re.sub(r"[^a-z0-9\-]+", "-", str(char_id or name or "char").lower()).strip("-") or f"char-{int(time.time())}"
    dest = GENERATED_DIR / slug
    pieces_dst = dest / "pieces"
    pieces_dst.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    canvas_w = int(manifest.get("width") or 1024)
    canvas_h = int(manifest.get("height") or 1024)

    # Copy deliverables into mascot/generated/<slug>/
    psd_out = dest / "character.psd"
    base_out = dest / "base.png"
    sheet_out = dest / "layers_sheet.png"
    comp_out = dest / "composite.png"
    if Path(psd_path).is_file():
        shutil.copy(psd_path, psd_out)
    if Path(base_path).is_file():
        shutil.copy(base_path, base_out)
    if Path(sheet_path).is_file():
        shutil.copy(sheet_path, sheet_out)
    if Path(composite_path).is_file():
        shutil.copy(composite_path, comp_out)

    # Copy individual piece PNGs & analyze every piece's true visual bounds/centroid
    # Manifest layers are front-to-back; reverse to store back-to-front draw order (z = 0 is farthest back)
    raw_layers = list(reversed(manifest.get("layers") or []))
    src_layers_dir = Path(layers_dir)
    base_fg, base_rgb = _base_aligned_ref(base_out, canvas_w, canvas_h)
    pieces = []
    by_role: dict[str, list[dict[str, Any]]] = {}

    for z_idx, lrec in enumerate(raw_layers):
        rel_png = lrec.get("png")
        if not rel_png:
            continue
        png_name = Path(rel_png).name
        src_png = src_layers_dir / png_name
        if not src_png.is_file():
            continue
        dst_png = pieces_dst / png_name
        xyxy = [int(v) for v in lrec.get("xyxy", [0, 0, canvas_w, canvas_h])]
        role = _classify_role(lrec.get("name", ""), lrec.get("tag", ""))
        metrics = _clean_and_crop_piece(src_png, dst_png, xyxy, role, base_fg=base_fg, base_rgb=base_rgb)
        if metrics is None:
            continue
        spec = ROLE_RIG_SPEC.get(role, ROLE_RIG_SPEC["props"])
        piece = {
            "id": re.sub(r"[^A-Za-z0-9_\-]+", "_", str(lrec.get("name") or f"piece_{z_idx}")),
            "name": lrec.get("name") or f"Piece_{z_idx}",
            "tag": lrec.get("tag") or "",
            "role": role,
            "file": f"pieces/{png_name}",
            "z": z_idx,
            "depth": float(lrec.get("depth_median", 0.5)),
            "x": metrics["x"],
            "y": metrics["y"],
            "w": metrics["w"],
            "h": metrics["h"],
            "cx": round(metrics["cx"], 1),
            "cy": round(metrics["cy"], 1),
            "bbox": metrics["bbox"],
            "area": metrics["area"],
            "bone": spec["bone"],
            "px": spec["px"],
            "py": spec["py"],
            "rot": spec["rot"],
            "physics": spec["physics"],
        }
        pieces.append(piece)
        by_role.setdefault(role, []).append(piece)

    if not pieces:
        raise RuntimeError("Auto-rig failed: no visible RGBA pieces found")

    # Compute overall character bounding box from major structural pieces (ignoring tiny specks like nose/mouth)
    major_pieces = [p for p in pieces if p["area"] >= 300 and p["role"] not in ("nose", "mouth")] or pieces
    all_x0 = min(p["bbox"][0] for p in major_pieces)
    all_y0 = min(p["bbox"][1] for p in major_pieces)
    all_x1 = max(p["bbox"][2] for p in major_pieces)
    all_y1 = max(p["bbox"][3] for p in major_pieces)
    fig_w = max(1, all_x1 - all_x0)
    fig_h = max(1, all_y1 - all_y0)
    fig_cx = (all_x0 + all_x1) * 0.5

    def _first(*roles):
        for r in roles:
            if by_role.get(r):
                return max(by_role[r], key=lambda p: p["area"])
        return None

    face_p = _first("face", "head_base")
    head_p = _first("head_base", "face")
    neck_p = _first("neck")
    top_p = _first("cloth_top", "cloth_bottom")

    # Automatically carve open-collar necklines on Cloth_Top using base.png ground truth so Neck sits cleanly
    # behind the front collar rim (while preserving closed turtlenecks/jackets in front of Neck!)
    if neck_p and top_p:
        _carve_collar_opening(pieces_dst, neck_p, top_p, base_rgb)

    # Head center & bounds (use face_skin tight core; sanity-guard height <= 38% of figure height)
    if face_p and (face_p["bbox"][3] - face_p["bbox"][1]) <= fig_h * 0.42:
        hx0, hy0, hx1, hy1 = face_p["bbox"]
        head_cx = (hx0 + hx1) * 0.5
        head_cy = (hy0 + hy1) * 0.5
        head_w = max(40, hx1 - hx0)
        head_h = max(40, hy1 - hy0)
    else:
        head_cx = fig_cx
        head_cy = all_y0 + fig_h * 0.22
        head_w = fig_w * 0.34
        head_h = fig_h * 0.22
        hx0, hy0, hx1, hy1 = head_cx - head_w * 0.5, head_cy - head_h * 0.5, head_cx + head_w * 0.5, head_cy + head_h * 0.5

    # Neck / head rotation pivot: ALWAYS anchored cleanly just below chin (clamped to anatomical range)
    if neck_p and (hy1 - head_h * 0.10) <= neck_p["cy"] <= (hy1 + head_h * 0.55):
        neck_x = neck_p["cx"]
        neck_y = neck_p["bbox"][1] + (neck_p["bbox"][3] - neck_p["bbox"][1]) * 0.45
    else:
        neck_x = head_cx
        neck_y = hy1 + head_h * 0.08

    # Body root pivot: bottom-center of torso/character
    body_x = top_p["cx"] if top_p else fig_cx
    body_y = min(canvas_h - 8, all_y1)

    # Crown pivot for secondary hair pendulum physics
    crown_x = head_cx
    crown_y = max(all_y0 + 10, hy0 - head_h * 0.12)

    # Eyes: prioritize tight iris/sclera pieces (ignoring any stray wide lash/dust boxes)
    def _eye_anchor(side: str):
        # Prefer iris first, then sclera, then lash
        for r in (f"eye_iris_{side}", f"eye_sclera_{side}", f"eye_lash_{side}", f"eye_{side}"):
            cands = by_role.get(r, [])
            if cands:
                p = max(cands, key=lambda item: item["area"])
                bw = p["bbox"][2] - p["bbox"][0]
                bh = p["bbox"][3] - p["bbox"][1]
                # Reject bogus full-width spans (> 60% of head width)
                if bw <= head_w * 0.60 and bh <= head_h * 0.55 and (hy0 - head_h * 0.15) <= p["cy"] <= (hy1 + head_h * 0.10):
                    return {"x": round(p["cx"], 1), "y": round(p["cy"], 1),
                            "w": round(max(16, bw), 1), "h": round(max(12, bh), 1), "detected": True}
        dx = 0.24 * head_w if side == "l" else -0.24 * head_w
        return {"x": round(head_cx + dx, 1), "y": round(hy0 + head_h * 0.52, 1),
                "w": round(head_w * 0.24, 1), "h": round(head_h * 0.16, 1), "detected": False}

    eye_l = _eye_anchor("l")
    eye_r = _eye_anchor("r")

    # Mouth anchor: strictly validated inside lower half of face
    mouth_p = _first("mouth")
    if (
        mouth_p
        and (hx0 - 10) <= mouth_p["cx"] <= (hx1 + 10)
        and (hy0 + head_h * 0.55) <= mouth_p["cy"] <= (hy1 + head_h * 0.08)
        and (mouth_p["bbox"][2] - mouth_p["bbox"][0]) <= head_w * 0.55
    ):
        mx0, my0, mx1, my1 = mouth_p["bbox"]
        mouth = {"x": round(mouth_p["cx"], 1), "y": round(mouth_p["cy"], 1),
                 "w": round(max(16, mx1 - mx0), 1), "h": round(max(8, my1 - my0), 1), "detected": True}
    else:
        mouth = {"x": round(head_cx, 1), "y": round(hy0 + head_h * 0.78, 1),
                 "w": round(head_w * 0.22, 1), "h": round(head_h * 0.08, 1), "detected": False}

    # Optional shoulder / arm / tail / wing pivots
    anchors: dict[str, Any] = {
        "body": {"x": round(body_x, 1), "y": round(body_y, 1)},
        "neck": {"x": round(neck_x, 1), "y": round(neck_y, 1)},
        "head": {"x": round(head_cx, 1), "y": round(head_cy, 1), "w": round(head_w, 1), "h": round(head_h, 1)},
        "crown": {"x": round(crown_x, 1), "y": round(crown_y, 1)},
        "eye_l": eye_l,
        "eye_r": eye_r,
        "mouth": mouth,
    }
    for side in ("l", "r"):
        ap = _first(f"arm_{side}")
        if ap:
            arm_png = pieces_dst / Path(ap["file"]).name
            chain = _extract_arm_chain(arm_png, ap, side, body_x)
            ap["arm_chain"] = chain
            anchors[f"arm_{side}"] = chain["shoulder"]
            anchors[f"elbow_{side}"] = chain["elbow"]
            anchors[f"wrist_{side}"] = chain["wrist"]
    for opt in ("tail", "wings"):
        op = _first(opt)
        if op:
            anchors[opt] = {"x": round(body_x, 1), "y": round(op["cy"], 1)}

    # Ensure deterministic anatomical Live2D draw order:
    # Hair_Back / Wings / Tail < Cloth_Bottom / Legwear / Arms < Neck < Cloth_Top < Neckwear < Ears < Face_Skin < Eyes < Nose/Mouth < Brows < Hair_Front < Headwear
    face_z = next((p["z"] for p in pieces if p["role"] == "face"), 10)
    role_order = {
        "hair_back": -80,
        "wings": -75,
        "tail": -70,
        "legwear": -42,
        "footwear": -41,
        "cloth_bottom": -38,
        "arm_l": -34, "arm_r": -34, "arms": -34,
        "neck": -26,
        "cloth_top": -20,
        "neckwear": -14,
        "props": -12,
        "ear_l": -4, "ear_r": -4, "ears": -4,
        "ear_accessory": -2,
        "head_base": -1,
        "face": 0,
        "eye_sclera_l": 10, "eye_sclera_r": 10, "eye_sclera": 10,
        "eye_iris_l": 14, "eye_iris_r": 14, "eye_iris": 14,
        "eye_lash_l": 18, "eye_lash_r": 18, "eye_lash": 18,
        "eye_l": 15, "eye_r": 15, "eyes": 15,
        "nose": 20,
        "mouth": 20,
        "brow_l": 24, "brow_r": 24, "brow": 24,
        "eyewear": 28,
        "hair_front": 32,
        "headwear": 36,
    }
    for p in pieces:
        p["z_sort"] = face_z + role_order.get(p["role"], -10) + p["z"] * 0.01
    pieces.sort(key=lambda p: p["z_sort"])
    for i, p in enumerate(pieces):
        p["z"] = i
        p.pop("z_sort", None)

    accent = accent_color if re.match(r"^#[0-9a-fA-F]{6}$", str(accent_color or "")) else _sample_accent_color(base_out)
    eye_dist = max(24.0, abs(eye_l["x"] - eye_r["x"]))
    eye_mid_x = (eye_l["x"] + eye_r["x"]) * 0.5
    eye_mid_y = (eye_l["y"] + eye_r["y"]) * 0.5

    rig = {
        "version": 1,
        "id": slug,
        "name": name,
        "tagline": tagline,
        "prompt": prompt,
        "personality": personality or "cheerful",
        "accent": accent,
        "created": int(time.time()),
        "canvas": {"width": canvas_w, "height": canvas_h},
        "bounds": {"x0": all_x0, "y0": all_y0, "x1": all_x1, "y1": all_y1},
        "framing": {
            "eye_mid_x": round(eye_mid_x, 1),
            "eye_mid_y": round(eye_mid_y, 1),
            "eye_dist": round(eye_dist, 1),
        },
        "anchors": anchors,
        "physics": {
            "hair_front": {"stiffness": 115.0, "damping": 9.5, "sway_x": 14.0, "sway_rot": 0.085},
            "hair_back":  {"stiffness": 85.0,  "damping": 8.0, "sway_x": 22.0, "sway_rot": 0.11},
            "neckwear":   {"stiffness": 130.0, "damping": 11.0, "sway_x": 9.0, "sway_rot": 0.06},
            "accessory":  {"stiffness": 145.0, "damping": 10.5, "sway_x": 10.0, "sway_rot": 0.075},
            "arm_l":      {"stiffness": 95.0,  "damping": 10.0, "sway_x": 5.0,  "sway_rot": 0.045},
            "arm_r":      {"stiffness": 95.0,  "damping": 10.0, "sway_x": 5.0,  "sway_rot": 0.045},
            "tail":       {"stiffness": 70.0,  "damping": 6.5,  "sway_x": 18.0, "sway_rot": 0.16},
            "wings":      {"stiffness": 80.0,  "damping": 7.5,  "sway_x": 14.0, "sway_rot": 0.10},
        },
        "files": {
            "psd": f"generated/{slug}/character.psd",
            "base": f"generated/{slug}/base.png",
            "sheet": f"generated/{slug}/layers_sheet.png",
            "composite": f"generated/{slug}/composite.png",
            "skeleton": f"generated/{slug}/rig_skeleton.png",
        },
        "pieces": pieces,
    }

    rig_json_path = dest / "rig.json"
    rig_json_path.write_text(json.dumps(rig, indent=2), encoding="utf-8")

    skel_path = dest / "rig_skeleton.png"
    _draw_skeleton_preview(pieces_dst, rig, skel_path)

    char_entry = {
        "id": slug,
        "name": name,
        "tagline": tagline,
        "rig": f"generated/{slug}/rig.json",
        "psd": f"generated/{slug}/character.psd",
        "base": f"generated/{slug}/base.png",
        "sheet": f"generated/{slug}/layers_sheet.png",
        "skeleton": f"generated/{slug}/rig_skeleton.png",
        "accent": accent,
        "personality": personality or "cheerful",
        "piece_count": len(pieces),
        "created": rig["created"],
    }
    register_custom_char(char_entry)
    return {
        "rig": rig,
        "entry": char_entry,
        "rig_path": str(rig_json_path),
        "skeleton_path": str(skel_path),
        "psd_path": str(psd_out),
        "dest_dir": str(dest),
    }
