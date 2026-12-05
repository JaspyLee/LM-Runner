"""ComfyUI helpers for LM-Runner: run fixed, known-good workflows through a local ComfyUI (127.0.0.1:8188) and save the
results into the agent workspace. Only these workflows are exposed; the agent picks parameters, never raw graphs.
    multiview(prompt, out_dir, seed, steps, image=None)  6 views of one object (MV-Adapter on SDXL): front, front-right,
                                                         right, back, left, front-left (azimuth 0, 45, 90, 180, 270, 315)
Usable from the bridge (agent tools) and from the command line:  python comfy_tools.py "<prompt>" <out_dir>"""
import json, shutil, sys, time, urllib.request
from pathlib import Path

COMFY = "http://127.0.0.1:8188"
COMFY_DIR = Path(r"D:\LocalAI\ComfyUI_windows_portable\ComfyUI")
VIEW_NAMES = ["front", "front_right", "right", "back", "left", "front_left"]
NEGATIVE = "watermark, text, ugly, deformed, noisy, blurry, low contrast, cropped, multiple objects, shadow, background clutter"


def up():
    try:
        urllib.request.urlopen(COMFY + "/system_stats", timeout=3)
        return True
    except Exception:
        return False


def _post(path, obj):
    req = urllib.request.Request(COMFY + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def _run(wf, timeout=1800):
    pid = _post("/prompt", {"prompt": wf, "client_id": "lmrunner"})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.load(urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=30))
        if pid in h and h[pid].get("status", {}).get("completed") is not None:
            st = h[pid]["status"]
            if st.get("status_str") != "success":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                raise RuntimeError("ComfyUI error: " + (msgs[0][1].get("exception_message", "")[:300] if msgs else str(st)[:300]))
            return [i for n in h[pid]["outputs"].values() for i in n.get("images", [])], time.time() - t0
        time.sleep(0.5)
    raise TimeoutError("ComfyUI did not finish in time")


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


def _upload(path, name):
    shutil.copy(path, COMFY_DIR / "input" / name)
    return name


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
    ("FLUX.2 Klein 9B FP8", "flux-2-klein-9b-fp8.safetensors", "qwen_3_8b_fp8mixed.safetensors", 4, 1.0),
    ("FLUX.2 Klein 9B", "flux-2-klein-9b.safetensors", "qwen_3_8b.safetensors", 4, 1.0),
    ("FLUX.2 Klein 4B", "flux-2-klein-4b.safetensors", "qwen_3_4b.safetensors", 4, 1.0),
    ("FLUX.2 Klein 4B Base", "flux-2-klein-base-4b.safetensors", "qwen_3_4b.safetensors", 20, 5.0),
]


def flux_models():
    """Detect installed FLUX.2 Klein stack in ComfyUI/models (prefers 9B if present, else 4B)."""
    dm = COMFY_DIR / "models" / "diffusion_models"
    te = COMFY_DIR / "models" / "text_encoders"
    vd = COMFY_DIR / "models" / "vae"
    vae = next((n for n in ("flux2-vae.safetensors", "full_encoder_small_decoder.safetensors") if (vd / n).is_file()), None)
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    workflows = sorted(p.name for p in wf_dir.glob("*FLUX*.json")) if wf_dir.is_dir() else []
    lora_dir = COMFY_DIR / "models" / "loras"
    loras = sorted(p.name for p in lora_dir.glob("*.safetensors")) if lora_dir.is_dir() else []
    for label, unet, clip, def_steps, def_cfg in FLUX_PRESETS:
        if (dm / unet).is_file() and (te / clip).is_file() and vae:
            return {
                "ready": True, "variant": label, "unet": unet, "clip": clip, "vae": vae,
                "default_steps": def_steps, "default_cfg": def_cfg,
                "comfy_up": up(), "comfy_url": COMFY, "workflows": workflows, "loras": loras, "missing": [],
            }
    missing = []
    if not any((dm / u).is_file() for _, u, _, _, _ in FLUX_PRESETS):
        missing.append("diffusion_models/flux-2-klein-4b.safetensors")
    if not any((te / c).is_file() for _, _, c, _, _ in FLUX_PRESETS):
        missing.append("text_encoders/qwen_3_4b.safetensors")
    if not vae:
        missing.append("vae/flux2-vae.safetensors")
    return {
        "ready": False, "variant": "", "unet": None, "clip": None, "vae": vae,
        "default_steps": 4, "default_cfg": 1.0,
        "comfy_up": up(), "comfy_url": COMFY, "workflows": workflows, "missing": missing,
    }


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
):
    """Run FLUX.2 Klein Text-to-Image or Reference Image Edit via ComfyUI API, with optional LocalAIConsistencyFilter
    Best-of-N ranking, OCR label verification, reference lock, and strict auto-reroll.
    Returns (Path, seconds, meta_dict)."""
    import random
    info = flux_models()
    if not info["ready"]:
        raise RuntimeError("FLUX.2 Klein models not ready. Missing: " + ", ".join(info["missing"]))
    w = max(512, min(1536, int(round(int(width) / 16) * 16)))
    h = max(512, min(1536, int(round(int(height) / 16) * 16)))
    st = max(1, min(50, int(steps if steps is not None else info["default_steps"])))
    c = float(cfg if cfg is not None else info["default_cfg"])
    batch = max(1, min(4, int(best_of or 1)))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    refs = []
    if image:
        refs.append(image)
    for im in (images or []):
        if im:
            refs.append(im)
    refs = refs[:4]
    use_filter = (batch > 1) or bool((expected_text or "").strip()) or bool(strict) or ('"' in str(prompt))

    attempts = (1 + max(0, int(max_retries))) if strict else 1
    base_seed = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**48 - 1)
    best_overall = None
    total_secs = 0.0

    for attempt in range(attempts):
        sd = base_seed if attempt == 0 else random.randint(1, 2**48 - 1)
        stamp = int(time.time() * 1000)
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": info["unet"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": info["clip"], "type": "flux2", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": info["vae"]}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": str(prompt), "clip": ["2", 0]}},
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
                parts = raw_l.rsplit(":", 1)
                lname = parts[0].strip()
                lstrength = float(parts[1]) if (len(parts) == 2 and parts[1].replace(".", "", 1).replace("-", "", 1).isdigit()) else 0.85
                if not lname.lower().endswith(".safetensors") and (lora_dir / (lname + ".safetensors")).is_file():
                    lname += ".safetensors"
                if (lora_dir / lname).is_file():
                    lnode = f"lora_{lidx}"
                    wf[lnode] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": lname, "strength_model": lstrength}}
                    model_ref = [lnode, 0]
                    applied_loras.append(f"{lname}:{lstrength}")

        wf["8"] = {"class_type": "CFGGuider", "inputs": {"model": model_ref, "positive": pos_ref, "negative": neg_ref, "cfg": c}}
        wf["11"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["8", 0], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["6", 0]}}
        wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}

        rep_prefix = f"lmrunner/flux_{stamp}"
        if use_filter:
            f_inputs = {
                "images": ["12", 0],
                "prompt": str(prompt),
                "expected_text": str(expected_text or ""),
                "min_image_score": 0.55,
                "min_text_score": 0.45,
                "min_ocr_score": 0.60,
                "image_weight": 0.35,
                "text_weight": 0.25,
                "ocr_weight": 0.25,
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

        imgs, secs = _run(wf, timeout=600)
        total_secs += secs
        if not imgs:
            raise RuntimeError("FLUX workflow completed without producing an image")

        best_info = next((i for i in imgs if "_best" in i["filename"]), imgs[0])
        grid_info = next((i for i in imgs if "_grid" in i["filename"]), None)
        best_src = COMFY_DIR / "output" / best_info.get("subfolder", "") / best_info["filename"]
        grid_src = (COMFY_DIR / "output" / grid_info.get("subfolder", "") / grid_info["filename"]) if grid_info else None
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

    meta = {
        "variant": info["variant"], "unet": info["unet"], "clip": info["clip"], "vae": info["vae"],
        "width": w, "height": h, "steps": st, "cfg": c, "seed": best_overall["seed"],
        "refs": len(refs), "best_of": batch, "attempts": best_overall["attempts"],
        "loras": applied_loras,
        "secs": round(total_secs, 2),
        "grid_path": str(grid_out) if grid_out else None,
        "consistency": best_overall["rep"],
    }
    return out, total_secs, meta


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "mesh":
    for swap in (False, True):
        g, p, s = views_to_mesh(sys.argv[2], Path(sys.argv[2]) / f"mesh_{'swapped' if swap else 'plain'}.glb", swap_sides=swap)
        print(f"{g.name}: {g.stat().st_size // 1024} KB in {s:.0f} s; previews {[x.name for x in p]}", flush=True)
    sys.exit(0)

if __name__ == "__main__":
    files, secs = multiview(sys.argv[1], sys.argv[2], seed=int(sys.argv[3]) if len(sys.argv) > 3 else 42)
    print(f"{len(files)} views in {secs:.0f} s:", ", ".join(f.name for f in files))
