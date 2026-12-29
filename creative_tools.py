"""3D-asset tools for LM-Runner's Agent mode (registered by gufo-search-bridge.py), all inside the agent workspace:
    generate_views(prompt, folder, seed, image)   6 consistent views of one object (ComfyUI, MV-Adapter on SDXL)
    views_to_mesh(folder, name, seed)              those views -> untextured .glb mesh (ComfyUI, Hunyuan3D-2mv)
    blender_run(folder, script)                    a guarded Blender Python script on files in that folder
    view_image(path)                               attach a picture so a vision model can look at it
ComfyUI is started on demand (and needs the GPU memory of one SDXL model, ~14 GB)."""
import asyncio, os, subprocess, threading, time
from pathlib import Path

import blender_tools
import comfy_tools
import lm_paths

resolve = None      # set by the bridge
COMFY_PY = Path(r"D:\LocalAI\ComfyUI_windows_portable\python_embeded\python.exe")
_comfy = None
_comfy_lock = threading.Lock()


def _windows_mem_gb():
    """Return (sys_ram_gb, phys_free_gb, commit_free_gb) via GlobalMemoryStatusEx (0 ms, no subprocess)."""
    import ctypes
    class _MEMSTAT(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    ms = _MEMSTAT(); ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return (
        ms.ullTotalPhys / (1024 ** 3),
        ms.ullAvailPhys / (1024 ** 3),
        ms.ullAvailPageFile / (1024 ** 3),
    )


_ROCM_TOTAL_VRAM_GB = None


def _rocm_total_vram_gb():
    """Probe ROCm's real visible total VRAM (e.g. 118.31 GB on Strix Halo 96/32 split) once and cache it."""
    global _ROCM_TOTAL_VRAM_GB
    if _ROCM_TOTAL_VRAM_GB is not None:
        return _ROCM_TOTAL_VRAM_GB
    try:
        out = subprocess.run(
            [str(COMFY_PY), "-c", "import torch; print(torch.cuda.mem_get_info()[1])"],
            capture_output=True, text=True, timeout=15, creationflags=0x08000000,
        ).stdout.strip().splitlines()
        for ln in reversed(out):
            s = ln.strip()
            if s.isdigit():
                gb = int(s) / (1024 ** 3)
                if gb > 8.0:
                    _ROCM_TOTAL_VRAM_GB = gb
                    return gb
    except Exception:
        pass
    return None


def _ded_free_vram_gb():
    """Return (ded_free_gb, ded_pool_gb, ded_used_gb, phys_free_gb, commit_free_gb) for Windows AMD Strix Halo."""
    sys_ram_gb, phys_free_gb, commit_free_gb = _windows_mem_gb()
    total_unified_gb = 128.0 if sys_ram_gb < 120.0 else sys_ram_gb
    ded_pool_gb = max(16.0, total_unified_gb - sys_ram_gb)
    ded_used_gb = 0.0
    try:
        out = subprocess.run(
            ["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"],
            capture_output=True, text=True, timeout=6, creationflags=0x08000000,
        ).stdout
        rows = [l for l in out.splitlines() if l.startswith('"') and "/" in l[:12]]
        vals = [float(v.strip('"')) for v in rows[-1].split(",")[1:] if v.strip('"').replace(".", "", 1).isdigit()] if rows else []
        ded_used_gb = (max(vals) / (1024 ** 3)) if vals else 0.0
    except Exception:
        pass
    ded_free_gb = max(0.0, ded_pool_gb - ded_used_gb - 1.5)
    return ded_free_gb, ded_pool_gb, ded_used_gb, phys_free_gb, commit_free_gb


def _is_tight_dedicated_vram():
    """True when the LLM occupies almost all of the dedicated GPU pool (e.g. flash-next using ~87 GB of 96 GB)."""
    try:
        ded_free_gb, _, ded_used_gb, _, _ = _ded_free_vram_gb()
        return ded_used_gb >= 8.0 and ded_free_gb < 12.0
    except Exception:
        return False


def _compute_rocm_reserve_vram_gb():
    """On Windows AMD Strix Halo (8060S), ROCm hipMemGetInfo ignores Vulkan allocations
    (such as Gufo's loaded LLM) and reports ~118 GB free even when 87+ GB is in use.
    Measure actual Windows Dedicated GPU Usage, Free Physical RAM, and Free Commit so
    ComfyUI packs unified LPDDR5X safely while ALWAYS preserving >=5.5 GB Windows commit
    headroom (preventing 0x800705AF / hostbuf_file_reader_read OOMs)."""
    try:
        ded_free_gb, ded_pool_gb, ded_used_gb, phys_free_gb, commit_free_gb = _ded_free_vram_gb()
        sys_ram_gb = 128.0 - ded_pool_gb
        total_unified_gb = 128.0 if sys_ram_gb < 120.0 else sys_ram_gb
        if ded_used_gb >= 8.0 or commit_free_gb < 24.0:
            # Keep >=5 GB free physical RAM and >=5.5 GB free Windows commit so OS & aimdo hostbuf never starve
            ram_packable_gb = max(0.0, phys_free_gb - 5.0)
            commit_budget_gb = max(6.0, commit_free_gb - 5.5)
            if ded_free_gb < 12.0:
                # Tight dedicated GPU pool (e.g. flash-next loaded): stay inside real dedicated free VRAM
                # so comfy-aimdo doesn't blow past WDDM dedicated pool + Windows commit into hipErrorOutOfMemory.
                active_budget_gb = max(5.5, min(max(5.5, ded_free_gb), commit_budget_gb))
            else:
                phys_budget_gb = ded_free_gb + ram_packable_gb
                floor_gb = 12.0 if commit_free_gb >= 16.0 else 6.0
                active_budget_gb = max(floor_gb, min(phys_budget_gb, commit_budget_gb))
            real_rocm_gb = _rocm_total_vram_gb()
            rocm_visible_gb = real_rocm_gb if real_rocm_gb else min(118.3, max(ded_pool_gb, total_unified_gb - 9.7))
            return round(max(4.0, rocm_visible_gb - active_budget_gb), 1)
    except Exception:
        pass
    return None


def _stop_comfy():
    """Terminate local ComfyUI on :8188 so Windows immediately reclaims all comfy-aimdo + ROCm commit pages."""
    global _comfy
    with _comfy_lock:
        stopped_any = False
        if _comfy is not None and _comfy.poll() is None:
            try:
                _comfy.terminate()
                _comfy.wait(timeout=5)
                stopped_any = True
            except Exception:
                try:
                    _comfy.kill()
                    stopped_any = True
                except Exception:
                    pass
            _comfy = None
        # Also stop any ComfyUI python.exe still listening on :8188 spawned by a prior bridge session
        if comfy_tools.up():
            try:
                out = subprocess.run(
                    ["netstat", "-ano", "-p", "TCP"],
                    capture_output=True, text=True, timeout=5, creationflags=0x08000000,
                ).stdout
                pids = set()
                for ln in out.splitlines():
                    if "127.0.0.1:8188" in ln and "LISTENING" in ln:
                        parts = ln.split()
                        if parts and parts[-1].isdigit():
                            pids.add(int(parts[-1]))
                for pid in pids:
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=5, creationflags=0x08000000)
                    stopped_any = True
            except Exception:
                pass
        if stopped_any:
            # Give Windows WDDM/ROCm time to reclaim VRAM & commit pages before recalculating --reserve-vram
            time.sleep(2.0)


def _restart_comfy():
    """Cleanly recycle local ComfyUI to flush stale comfy-aimdo host buffers and recalculate --reserve-vram."""
    _stop_comfy()
    _ensure_comfy()


def _ensure_comfy():
    global _comfy
    with _comfy_lock:
        if comfy_tools.up():
            return
        if _comfy is None or _comfy.poll() is not None:
            lm_paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            # Radeon 8060S (gfx1151 / RDNA 3.5) ROCm 7.2+: AOTriton Flash/Efficient attention
            # is ~10x faster than math fallback (16 ms vs 163 ms per DiT attention pass).
            env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [str(COMFY_PY), "-s", "ComfyUI\\main.py", "--windows-standalone-build",
                   "--use-pytorch-cross-attention", "--bf16-unet",
                   "--enable-dynamic-vram", "--fast-disk",
                   "--disable-auto-launch", "--preview-method", "auto",
                   "--listen", "127.0.0.1", "--port", "8188"]
            res_gb = _compute_rocm_reserve_vram_gb()
            if res_gb is not None:
                cmd.extend(["--reserve-vram", str(res_gb)])
            with open(lm_paths.LOGS_DIR / "comfyui.log", "ab") as log:
                _comfy = subprocess.Popen(cmd, cwd=str(COMFY_PY.parent.parent),
                                          env=env, stdout=log, stderr=log, creationflags=0x08000000)
        for _ in range(120):
            if comfy_tools.up():
                return
            time.sleep(2)
        raise RuntimeError("ComfyUI did not start (see logs\\comfyui.log)")


async def generate_views(prompt: str, folder: str, seed: int = 42, image: str = "") -> str:
    out = resolve(folder)
    img = resolve(image) if image else None
    if img is not None and not img.is_file():
        return f"No such image: {image}"
    def work():
        _ensure_comfy()
        return comfy_tools.multiview(prompt, out, seed=int(seed), image=str(img) if img else None)
    files, secs = await asyncio.to_thread(work)
    rel = [f.relative_to(resolve('.')).as_posix() for f in files]
    return (f"Generated {len(files)} views in {secs:.0f} s: {', '.join(rel)} (front, front_right 45, right 90, back 180, left 270, "
            "front_left 315 degrees). Look at one with view_image before building the mesh.")


async def views_to_mesh(folder: str, name: str = "model.glb", seed: int = 42, quality: str = "standard") -> str:
    d = resolve(folder)
    missing = [v for v in ("front", "left", "back", "right") if not (d / f"{v}.png").is_file()]
    if missing:
        return f"Missing views in {folder}: {', '.join(missing)} (run generate_views first)."
    if not name.lower().endswith(".glb"):
        name += ".glb"
    def work():
        _ensure_comfy()
        return comfy_tools.views_to_mesh(d, d / name, seed=int(seed), octree=384 if str(quality).lower() == "high" else 256)
    glb, prevs, secs = await asyncio.to_thread(work)
    return (f"Built {folder}/{name} ({glb.stat().st_size // 1024} KB, untextured, very dense: decimate it in Blender) in {secs:.0f} s. "
            f"Clay preview: {', '.join(folder + '/' + p.name for p in prevs)}. In Blender: import_glb('{name}').")


async def blender_run(folder: str, script: str) -> str:
    return await asyncio.to_thread(blender_tools.run_script, script, folder, resolve, 600)


async def view_image(path: str) -> str:
    """One image, or several (comma-separated paths): several become one labelled contact sheet, so they can be
    compared side by side at a legible size."""
    paths = [x.strip() for x in str(path).split(",") if x.strip()]
    files = []
    for x in paths:
        p = resolve(x)
        if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            return f"No such image: {x}"
        files.append(p)
    if len(files) == 1:
        return f"IMAGE_ATTACHMENT:{files[0]}"      # the agent loop replaces this with the picture itself
    from PIL import Image, ImageDraw, ImageFont
    cols = 3 if len(files) > 4 else 2
    rows = -(-len(files) // cols)
    tile = 512
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 34)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB"); im.thumbnail((tile, tile))
        x, y = (k % cols) * tile, (k // cols) * (tile + 34)
        sheet.paste(im, (x + (tile - im.width) // 2, y + 34))
        draw.text((x + 8, y + 6), f.name, fill="black", font=font)
    out = files[0].parent / f"_sheet_{int(time.time())}.png"
    sheet.save(out)
    return f"IMAGE_ATTACHMENT:{out}"


async def segment_parts(folder: str, parts: str, object_name: str = "") -> str:
    """Find the named parts (comma-separated, e.g. 'lid, handle, spout') in the 6 views with the ComfyUI part segmenter."""
    d = resolve(folder)
    if not (d / "front.png").is_file():
        return f"No views in {folder} (run generate_views first)."
    names = [p.strip() for p in str(parts).split(",") if p.strip()]
    def work():
        _ensure_comfy()
        return comfy_tools.segment_parts(d, names, object_name=object_name)
    found, sheet, secs = await asyncio.to_thread(work)
    rel = sheet.relative_to(resolve('.')).as_posix()
    lines = "; ".join(f"{v}: {', '.join(f) or 'none'}" for v, f in found.items())
    return (f"Segmented {len(found)} views in {secs:.0f} s. Found - {lines}. Label maps saved as <view>_labels.png; overlay sheet {rel} "
            f"(grey = rest of the object, then in order: red, blue, yellow, green, purple = {', '.join(names)}). Check it with view_image, "
            "then in Blender: project_views_labels(obj, '.') and split_parts(obj).")


async def generate_image(
    prompt: str,
    path: str = "",
    width: int = 1024,
    height: int = 1024,
    steps: int = 0,
    seed: int = -1,
    image: str = "",
    best_of: int = 1,
    expected_text: str = "",
    strict: bool = False,
    lora: str = "",
    engine: str = "auto",
    checkpoint: str = "",
) -> str:
    """Generate or edit an image using Auto Director routing (Remote RTX 5070 Ti Illustrious/SDXL with 300+ LoRAs when online, local Krea 2 Turbo, or local FLUX 3 Image Klein)."""
    rel_target = str(path or "").strip() or f"flux/flux_{int(time.time())}.png"
    if not rel_target.lower().endswith(".png"):
        rel_target += ".png"
    out = resolve(rel_target)
    ref = resolve(image) if image else None
    if ref is not None and not ref.is_file():
        return f"No such reference image: {image}"
    fam = str(engine or "auto").strip().lower() or "auto"
    def work():
        if fam not in ("auto", "auto_best", "remote", "remote_sdxl", "illustrious", "5070ti"):
            _ensure_comfy()
        return comfy_tools.flux_generate(
            prompt, out, width=int(width), height=int(height),
            steps=int(steps) if steps else None,
            seed=int(seed) if int(seed) >= 0 else None,
            image=str(ref) if ref else None,
            best_of=int(best_of or 1),
            expected_text=str(expected_text or ""),
            strict=bool(strict),
            lora=str(lora or ""),
            model_family=fam,
            checkpoint=str(checkpoint or ""),
        )
    saved, secs, meta = await asyncio.to_thread(work)
    rel = saved.relative_to(resolve('.')).as_posix()
    cons_note = ""
    if meta.get("consistency") and meta["consistency"].get("winner"):
        w_rec = meta["consistency"]["winner"]
        cons_note = (f" | Consistency: total={w_rec['total']:.2f} (img={w_rec['image_score']:.2f}, "
                     f"txt={w_rec['text_score']:.2f}, ocr={w_rec['ocr_score']:.2f}, geo={w_rec['geometry_score']:.2f}, "
                     f"passed={w_rec['passed']})")
    return (f"Generated {rel} with {meta['variant']} ({meta['width']}x{meta['height']}, {meta['steps']} steps, "
            f"seed {meta['seed']}) in {secs:.1f} s{cons_note}. [FLUX_IMAGE:{rel}]")


async def generate_live2d_psd(
    prompt: str = "",
    image: str = "",
    folder: str = "",
    resolution: int = 1024,
    steps: int = 25,
    seed: int = -1,
    lora: str = "",
) -> str:
    """Generate (from prompt) or decompose (from an existing illustration) a Live2D Cubism-ready 24+ layer .psd using FLUX.2 Klein + ComfyUI-See-through."""
    rel_dir = str(folder or "").strip() or f"live2d/char_{int(time.time())}"
    od = resolve(rel_dir)
    img_path = resolve(image) if str(image or "").strip() else None
    if img_path is not None and not img_path.is_file():
        return f"No such illustration: {image}"
    def work():
        _ensure_comfy()
        return comfy_tools.live2d_character_psd(
            prompt=str(prompt or ""),
            image=str(img_path) if img_path else None,
            out_dir=od,
            resolution=int(resolution or 1024),
            steps=int(steps or 25),
            seed=int(seed) if int(seed) >= 0 else None,
            lora=str(lora or ""),
        )
    res = await asyncio.to_thread(work)
    root = resolve(".")
    psd_rel = Path(res["psd_path"]).relative_to(root).as_posix()
    sheet_rel = Path(res["sheet_path"]).relative_to(root).as_posix()
    return (f"Built Live2D Cubism PSD {psd_rel} with {res['layer_count']} depth-sorted RGBA layers "
            f"({', '.join(res['layers'][:10])}{'...' if len(res['layers']) > 10 else ''}) in {res['secs']:.1f} s. "
            f"Layer sheet: {sheet_rel}. [FLUX_IMAGE:{sheet_rel}]")


async def generate_live2d_expressions(
    image: str,
    expressions: str = "happy, surprised, blushing, thinking",
    folder: str = "",
    seed: int = -1,
    lora: str = "",
) -> str:
    """Generate an identity-locked Live2D expression reference sheet from a base character illustration."""
    base = resolve(image)
    if not base.is_file():
        return f"No such base character image: {image}"
    od = resolve(folder) if str(folder or "").strip() else base.parent
    expr_list = [e.strip() for e in str(expressions or "").split(",") if e.strip()]
    def work():
        _ensure_comfy()
        return comfy_tools.live2d_expressions(
            str(base), expressions=expr_list, out_dir=od,
            seed=int(seed) if int(seed) >= 0 else None, lora=str(lora or ""),
        )
    res = await asyncio.to_thread(work)
    rel = Path(res["sheet_path"]).relative_to(resolve(".")).as_posix()
    return f"Generated {len(res['expressions'])} matched Live2D expressions in {res['secs']:.1f} s -> {rel}. [FLUX_IMAGE:{rel}]"


async def restyle_mascot_outfit(
    prompt: str,
    name: str,
    mascot: str = "haru",
    color: str = "",
    seed: int = -1,
    lora: str = "",
) -> str:
    """Restyle Haru's Live2D UV texture atlas safely (zero re-rigging) and add it to LM Chat's Style pane."""
    od = resolve("live2d/outfits")
    def work():
        _ensure_comfy()
        return comfy_tools.live2d_mascot_outfit(
            prompt=str(prompt), outfit_id=str(name), label=str(name),
            mascot=str(mascot or "haru"), color=str(color or ""),
            seed=int(seed) if int(seed) >= 0 else None, lora=str(lora or ""), out_dir=od,
        )
    res = await asyncio.to_thread(work)
    cmp_rel = Path(res["compare_path"]).relative_to(resolve(".")).as_posix() if res.get("compare_path") else ""
    tag = f" [FLUX_IMAGE:{cmp_rel}]" if cmp_rel else ""
    o = res["outfit"]
    return (f"Created Live2D mascot outfit '{o['name']}' (id={o['id']}, mascot={o['model']}, swatch={o['color']}) "
            f"in {res['secs']:.1f} s and installed into LM Chat.{tag}")


async def create_rigged_live2d_character(
    prompt: str = "",
    name: str = "",
    tagline: str = "",
    auto_design: bool = False,
    resolution: int = 896,
    steps: int = 20,
    seed: int = -1,
    lora: str = "",
) -> str:
    """Autonomous end-to-end Live2D character creation: designs concept (if auto_design or empty prompt), generates art + 24+ RGBA pieces via See-through, exports Cubism .psd, auto-rigs skeleton/eye/mouth/hair physics, and installs into LM Chat."""
    od = resolve(f"live2d/rigged_{int(time.time())}")
    def work():
        _ensure_comfy()
        return comfy_tools.live2d_create_character(
            prompt=str(prompt or ""),
            name=str(name or ""),
            tagline=str(tagline or ""),
            auto_design=bool(auto_design or not str(prompt or "").strip()),
            resolution=int(resolution or 896),
            steps=int(steps or 20),
            seed=int(seed) if int(seed) >= 0 else None,
            lora=str(lora or ""),
            out_dir=od,
        )
    res = await asyncio.to_thread(work)
    sheet_rel = Path(res["sheet_path"]).relative_to(resolve(".")).as_posix()
    return (f"Created & auto-rigged Live2D character '{res['name']}' (id={res['id']}, {res['piece_count']} RGBA pieces, "
            f"bones={', '.join(res['anchors'])}) in {res['secs']:.1f} s. Installed into LM Chat & Review Studio "
            f"(/mascot/review.html). Cubism PSD: /mascot/{res['entry']['psd']}. [FLUX_IMAGE:{sheet_rel}]")


async def animate_mascot(
    pose: str = "",
    name: str = "",
    duration: float = 2.6,
    fx: str = "sparkles",
    fx_color: str = "#19e6ff",
    keyframes_json: str = "",
    save: bool = False,
) -> str:
    """Trigger a dramatic hero pose (hero_landing, power_up, victory, salute, dramatic_reveal, float_magic, spin_flourish, bow, battle_ready, shy_fidget)
    OR perform a unique custom keyframe animation on the active LM Chat mascot."""
    import json
    if pose and not keyframes_json:
        p = str(pose).strip().lower().replace(" ", "_").replace("-", "_")
        return f"Triggered mascot hero pose '{p}'. [POSE:{p}]"
    kfs = []
    if keyframes_json:
        try:
            parsed = json.loads(keyframes_json) if isinstance(keyframes_json, str) else keyframes_json
            kfs = parsed if isinstance(parsed, list) else (parsed.get("keyframes") or [])
        except Exception as e:
            return f"Invalid keyframes_json: {e}"
    anim = {
        "name": str(name or "Unique Animation")[:48],
        "duration": max(0.8, min(7.5, float(duration or 2.6))),
        "fx": str(fx or "sparkles").lower(),
        "fxColor": str(fx_color or "#19e6ff"),
        "keyframes": kfs or [
            {"t": 0.0, "y": 0, "rot": 0},
            {"t": 0.35, "y": -55, "rot": -12, "scale": 1.08, "armL": -1.2, "armR": 1.4, "smile": 0.9, "wind": 2.2},
            {"t": 0.72, "y": -25, "rot": 10, "scale": 1.04, "armL": -0.6, "armR": 1.2, "wink": 0.85, "wind": 1.2},
            {"t": 1.0, "y": 0, "rot": 0, "scale": 1.0, "armL": 0, "armR": 0},
        ],
    }
    if save:
        cfile = Path(r"D:\LocalAI\mascot\custom-animations.json")
        try:
            cur = json.loads(cfile.read_text(encoding="utf-8")) if cfile.is_file() else []
            if not isinstance(cur, list):
                cur = []
            cur = [x for x in cur if x.get("name") != anim["name"]]
            cur.append(anim)
            cfile.write_text(json.dumps(cur[-30:], indent=2), encoding="utf-8")
        except Exception:
            pass
    return f"Performed unique mascot animation '{anim['name']}' ({anim['duration']}s, fx={anim['fx']}). [ANIM:{json.dumps(anim, separators=(',', ':'))}]"


TOOLS = {"generate_image": generate_image, "create_rigged_live2d_character": create_rigged_live2d_character,
         "generate_live2d_psd": generate_live2d_psd, "animate_mascot": animate_mascot,
         "generate_live2d_expressions": generate_live2d_expressions, "restyle_mascot_outfit": restyle_mascot_outfit,
         "generate_views": generate_views, "views_to_mesh": views_to_mesh,
         "blender_run": blender_run, "view_image": view_image, "segment_parts": segment_parts}
ALLOWED = {"generate_image": {"prompt", "path", "width", "height", "steps", "seed", "image", "best_of", "expected_text", "strict", "lora", "engine", "checkpoint"},
           "create_rigged_live2d_character": {"prompt", "name", "tagline", "auto_design", "resolution", "steps", "seed", "lora"},
           "animate_mascot": {"pose", "name", "duration", "fx", "fx_color", "keyframes_json", "save"},
           "generate_live2d_psd": {"prompt", "image", "folder", "resolution", "steps", "seed", "lora"},
           "generate_live2d_expressions": {"image", "expressions", "folder", "seed", "lora"},
           "restyle_mascot_outfit": {"prompt", "name", "mascot", "color", "seed", "lora"},
           "generate_views": {"prompt", "folder", "seed", "image"}, "views_to_mesh": {"folder", "name", "seed", "quality"},
           "blender_run": {"folder", "script"}, "view_image": {"path"}, "segment_parts": {"folder", "parts", "object_name"}}

BLENDER_HELP = ("Blender scripts run headless, starting from an EMPTY scene each time (load your work with open_blend). Only bpy, bmesh, "
                "mathutils, math and random may be imported; files only through these helpers (names relative to the folder): "
                "clear_scene(), open_blend(name), save_blend(name), import_glb(name) -> list of objects, "
                "clean_mesh(obj, faces=60000) (tested cleanup for generated meshes: smooth away faceting, decimate, smooth shading, stand on "
                "the ground at the origin; use it right after import_glb), export_glb(name, selected_only=False), "
                "export_glb(name, vertex_colors=True) to keep project_views_texture colours in the .glb, "
                "load_image(name), mesh_stats(obj), render_views(prefix, target=None, views=('front','right','back','left','top'), size=768, "
                "engine='EEVEE' (materials/colours) or 'CLAY' (grey, cavity shading and outlines: best for judging shape)) -> png names, "
                "each framed tightly on the object (other views: front_right, front_left, back_right, back_left, bottom), project_views_texture(obj, views_folder='.') (colours the mesh from the "
                "generated views). Parts: after segment_parts, project_views_labels(obj, '.') labels every vertex with its part (and a "
                "'PartColor' colour attribute to check), then split_parts(obj) -> {'body': obj, 'lid': obj, 'handle': obj, ...} as separate "
                "objects; mesh_report([objs]) prints every number you need in one call (size, bounds, open edge loops with their "
                "centres and sizes, width at 12 heights): use it instead of writing your own measuring scripts, once, then act. "
                "The cut edges are OPEN, so close each part (bmesh.ops.holes_fill(bm, edges=bm.edges, sides=0) then a SOLIDIFY "
                "modifier for thin shells). Holes and pins: a hole is a BOOLEAN modifier (operation 'DIFFERENCE') with a cylinder from "
                "bpy.ops.mesh.primitive_cylinder_add(radius=, depth=, location=, rotation=) as the cutter (apply it with "
                "bpy.ops.object.modifier_apply, then delete the cutter); a pin is a slightly thinner cylinder left in that hole. "
                "No bpy.ops.wm/render/import/export/image operators, no .filepath, no os/open/eval. "
                "Blender tips: Z is up (height = Z) after import_glb. Stay in OBJECT mode: in EDIT mode the mesh's vertices, polygons and "
                "color attributes read as EMPTY, so never switch modes to set colours or materials. Easy flat colours: make one material per "
                "part (mat = bpy.data.materials.new('Red'); mat.diffuse_color = (r, g, b, 1)), append them to obj.data.materials, then set "
                "each polygon's material_index from its centre (obj.matrix_world @ poly.center) height or position; EEVEE and glTF use "
                "diffuse_color only if the material has no node tree, so for EEVEE set the Principled BSDF 'Base Color' input too.")
