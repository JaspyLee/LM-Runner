"""Blender for LM-Runner's agent: run model-written Blender Python, guarded, on files inside one project folder.

Blender's Python can do anything a program can, so a script must pass a static check before it runs:
  - imports only from bpy, bmesh, mathutils, math, random (and "from X import Y" of those)
  - no names that reach the system (os, sys, subprocess, open, eval, exec, getattr, __import__, ...)
  - no dunder attributes (x.__globals__ and similar escapes)
  - no file, script, preference or add-on operators (bpy.ops.wm/script/preferences/extensions/file/render/import_scene/
    export_scene/image save...), no bpy.utils / bpy.app handlers, no setting filepath-like attributes
Files are reached only through the helpers below, which accept paths inside the project folder only:
  clear_scene(), open_blend(name), save_blend(name), import_glb(name), export_glb(name, selected_only=False),
  load_image(name), render_views(prefix, target=None, views=(...), size=512, engine="EEVEE"),
  project_views_texture(obj, views_folder, names=(...)), mesh_stats(obj)
Blender runs headless with factory settings and auto-run off, with a time limit; every script is kept in
<project>/scripts/ for review. This is a strong guard, not a sandbox: LM Chat asks the user before each run.
"""
import ast, json, os, re, subprocess, time
from pathlib import Path

BLENDER = next((p for p in (Path(r"D:\Blender\blender.exe"),                                    # the user's own install
                             Path(r"D:\LocalAI\tools\blender-5.3.0-windows-x64\blender.exe")) if p.exists()),
               Path(r"D:\Blender\blender.exe"))
ALLOWED_MODULES = {"bpy", "bmesh", "mathutils", "math", "random"}
BANNED_NAMES = {"os", "sys", "subprocess", "shutil", "socket", "pathlib", "importlib", "builtins", "ctypes", "open", "eval", "exec",
                "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint",
                "memoryview", "exit", "quit", "help", "_p", "_PROJECT", "_os", "np"}
BANNED_OPS = ("wm", "script", "preferences", "extensions", "file", "render", "import_scene", "export_scene", "import_mesh",
              "export_mesh", "wm_", "sequencer", "text", "screen", "workspace", "buttons", "ed", "image", "font", "sound",
              "clip", "cachefile", "import_curve", "import_image", "export_anim", "geometry", "asset", "outliner", "console")
BANNED_ATTRS = {"filepath", "filepath_raw", "directory", "filename", "texts", "libraries", "handlers", "timers", "driver_namespace",
                "as_module", "utils", "app_template", "user_scripts", "script_directory", "save", "save_render", "pack", "unpack"}


def check_script(code: str) -> str:
    """'' when the script may run, else the reason it may not."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error on line {e.lineno}: {e.msg}"
    parents = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parents[ch] = p
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_MODULES]
            if bad:
                return f"line {node.lineno}: import of {', '.join(bad)} is not allowed (only {', '.join(sorted(ALLOWED_MODULES))})"
            for a in node.names:
                if a.name.startswith(("bpy.ops", "bpy.utils", "bpy.app")):
                    return f"line {node.lineno}: importing {a.name} directly is not allowed"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.split(".")[0] not in ALLOWED_MODULES or node.level:
                return f"line {node.lineno}: import from {node.module} is not allowed"
            if mod.startswith(("bpy.ops", "bpy.utils", "bpy.app")) or (mod == "bpy" and any(a.name in ("ops", "utils", "app") for a in node.names)):
                return f"line {node.lineno}: importing ops/utils/app from bpy is not allowed"
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"line {node.lineno}: dunder names ({node.id}) are not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"line {node.lineno}: '{node.id}' is not allowed in agent scripts (use the provided helpers for files)"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"line {node.lineno}: dunder attributes ({node.attr}) are not allowed"
            if node.attr in BANNED_ATTRS:
                return f"line {node.lineno}: '.{node.attr}' is not allowed (use the helpers: save_blend, export_glb, load_image, render_views)"
            if node.attr == "ops":
                if not (isinstance(node.value, ast.Name) and node.value.id == "bpy"):
                    return f"line {node.lineno}: '.ops' may only be accessed directly on bpy"
                parent = parents.get(node)
                if not (isinstance(parent, ast.Attribute) and parent.value is node):
                    return f"line {node.lineno}: aliasing bpy.ops is not allowed; call bpy.ops.<category>.<op> directly"
            chain = []
            n = node
            while isinstance(n, ast.Attribute):
                chain.append(n.attr); n = n.value
            if isinstance(n, ast.Name):
                chain.append(n.id)
            chain.reverse()
            if len(chain) >= 3 and chain[0] == "bpy" and chain[1] == "ops" and chain[2] in BANNED_OPS:
                return f"line {node.lineno}: bpy.ops.{chain[2]} is not allowed (file/script/render operators; use the helpers)"
            if len(chain) >= 2 and chain[0] == "bpy" and chain[1] in ("utils", "app") and not (len(chain) >= 3 and chain[2] == "version"):
                return f"line {node.lineno}: bpy.{chain[1]} is not allowed"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"^[a-zA-Z]:[\\/]|^\\\\|^/", node.value):
            return f"line {node.lineno}: absolute paths are not allowed; give file names relative to the project folder"
    return ""


PRELUDE = r'''
import bpy, bmesh, math, mathutils, random, os as _os
_PROJECT = _os.path.realpath(__PROJECT_JSON__)

def _p(name):
    p = _os.path.realpath(_os.path.join(_PROJECT, str(name)))
    if p != _PROJECT and not p.startswith(_PROJECT + _os.sep):
        raise ValueError("path outside the project folder: " + str(name))
    _os.makedirs(_os.path.dirname(p), exist_ok=True)
    return p

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def _blend(name):
    name = str(name)
    return name if name.lower().endswith(".blend") else name + ".blend"

def open_blend(name):
    p = _p(_blend(name))
    if not _os.path.exists(p) and _os.path.exists(_p(name)):
        p = _p(name)      # an older save without the extension
    bpy.ops.wm.open_mainfile(filepath=p)

def save_blend(name):
    bpy.ops.wm.save_as_mainfile(filepath=_p(_blend(name)), check_existing=False)
    print("saved", _blend(name))

def import_glb(name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=_p(name))
    objs = [o for o in bpy.data.objects if o not in before]
    print("imported", name, [o.name for o in objs])
    return objs

def export_glb(name, selected_only=False, vertex_colors=False):
    """vertex_colors=True also writes colour attributes (needed for project_views_texture colours; glTF leaves them out by default)."""
    kw = dict(filepath=_p(name), use_selection=selected_only, export_format="GLB")
    if vertex_colors:
        for extra in (dict(export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True), dict(export_colors=True)):
            try:
                bpy.ops.export_scene.gltf(**kw, **extra); print("exported", name, "with vertex colours"); return
            except TypeError:
                continue
    bpy.ops.export_scene.gltf(**kw)
    print("exported", name)

def load_image(name):
    return bpy.data.images.load(_p(name), check_existing=True)

def mesh_stats(obj):
    me = obj.data
    bb = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    mn = [min(v[i] for v in bb) for i in range(3)]; mx = [max(v[i] for v in bb) for i in range(3)]
    s = {"name": obj.name, "vertices": len(me.vertices), "faces": len(me.polygons), "materials": [m.name for m in me.materials if m],
         "size": [round(mx[i] - mn[i], 3) for i in range(3)], "min": [round(v, 3) for v in mn], "max": [round(v, 3) for v in mx],
         "uv_layers": [u.name for u in me.uv_layers], "color_attributes": [c.name for c in me.color_attributes]}
    print("STATS", s)
    return s

def clean_mesh(obj, faces=60000, smooth=12):
    """Tested cleanup for generated meshes: a plain smooth (removes the faceting the generator leaves), decimate to
    about `faces` faces, smooth shading, then centre it and stand it on the ground (lowest point at Z = 0)."""
    bpy.context.view_layer.objects.active = obj
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    if smooth:
        m = obj.modifiers.new("lmr_smooth", "SMOOTH"); m.factor = 0.8; m.iterations = int(smooth)
        bpy.ops.object.modifier_apply(modifier=m.name)
    if len(obj.data.polygons) > faces:
        m = obj.modifiers.new("lmr_dec", "DECIMATE"); m.ratio = faces / len(obj.data.polygons)
        bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.ops.object.shade_smooth()
    bpy.context.view_layer.update()
    bb = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    obj.location.x -= (min(v.x for v in bb) + max(v.x for v in bb)) / 2
    obj.location.y -= (min(v.y for v in bb) + max(v.y for v in bb)) / 2
    obj.location.z -= min(v.z for v in bb)
    bpy.context.view_layer.update()      # so matrix_world (and the stats below) see the new position
    return mesh_stats(obj)

def _bounds(objs):
    pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
    mn = mathutils.Vector([min(p[i] for p in pts) for i in range(3)]); mx = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    return (mn + mx) / 2, (mx - mn).length

def render_views(prefix, target=None, views=("front", "right", "back", "left", "top"), size=768, engine="EEVEE"):
    """Renders <prefix>_<view>.png around the target object(s) (default: all meshes), each framed tightly on the object.
    Front looks along +Y (Blender's -Y side faces the camera), as glTF imports place the model's front.
    engine: EEVEE (materials and textures), CLAY (grey with cavity shading and outlines: best for judging shape) or WORKBENCH."""
    sc = bpy.context.scene
    objs = [target] if target is not None else [o for o in sc.objects if o.type == "MESH"]
    center, diag = _bounds(objs)
    pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
    mode = engine.upper()
    eng = {"EEVEE": "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE",
           "WORKBENCH": "BLENDER_WORKBENCH", "CLAY": "BLENDER_WORKBENCH"}.get(mode, "BLENDER_WORKBENCH")
    sc.render.engine = eng
    if mode == "CLAY":      # shape-reading preset: neutral clay, cavity (crevices dark, ridges light), outline
        sh = sc.display.shading
        sh.light = "STUDIO"; sh.color_type = "SINGLE"; sh.single_color = (0.75, 0.75, 0.75)
        sh.show_cavity = True; sh.cavity_type = "BOTH"; sh.cavity_ridge_factor = 1.2; sh.cavity_valley_factor = 1.4
        sh.show_object_outline = True; sh.show_specular_highlight = True
    sc.render.resolution_x = sc.render.resolution_y = int(size)
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"      # faithful colours (the default AgX desaturates)
    sc.view_settings.look = "None"
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.6, 0.6, 0.63, 1); bg.inputs[1].default_value = 0.6
    if mode == "WORKBENCH":
        sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "MATERIAL"
    if eng.startswith("BLENDER_EEVEE"):
        try:
            sc.eevee.taa_render_samples = 32
        except Exception:
            pass
    cam_data = bpy.data.cameras.new("lmr_cam"); cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("lmr_cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
    sun = bpy.data.objects.new("lmr_sun", bpy.data.lights.new("lmr_sun", "SUN")); sc.collection.objects.link(sun)
    sun.data.energy = 2.0
    fill = bpy.data.objects.new("lmr_fill", bpy.data.lights.new("lmr_fill", "SUN")); sc.collection.objects.link(fill)
    fill.data.energy = 0.7      # a soft second light, so the side away from the key light keeps its detail
    dirs = {"front": (0, -1, 0), "back": (0, 1, 0), "right": (1, 0, 0), "left": (-1, 0, 0), "top": (0, -0.01, 1),
            "front_right": (0.707, -0.707, 0), "front_left": (-0.707, -0.707, 0), "back_right": (0.707, 0.707, 0),
            "back_left": (-0.707, 0.707, 0), "bottom": (0, 0.01, -1)}
    out = []
    for v in views:
        d = mathutils.Vector(dirs[v]).normalized()
        rot = (-d).to_track_quat("-Z", "Y")
        right, up = rot @ mathutils.Vector((1, 0, 0)), rot @ mathutils.Vector((0, 1, 0))
        us = [p.dot(right) for p in pts]; vs = [p.dot(up) for p in pts]      # the object's outline seen from this side
        mid = right * ((min(us) + max(us)) / 2) + up * ((min(vs) + max(vs)) / 2)
        cam_data.ortho_scale = max(max(us) - min(us), max(vs) - min(vs)) * 1.08
        cam.location = mid + d * (d.dot(center) + diag * 2)
        cam.rotation_euler = rot.to_euler()
        cam_data.clip_end = diag * 6
        sun.rotation_euler = (-(d + mathutils.Vector((0.3, 0, 0.6)))).to_track_quat("-Z", "Y").to_euler()
        fill.rotation_euler = (-(d + mathutils.Vector((-0.6, 0, -0.2)))).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = _p(f"{prefix}_{v}.png")
        bpy.ops.render.render(write_still=True)
        out.append(f"{prefix}_{v}.png")
    bpy.data.objects.remove(cam); bpy.data.objects.remove(sun); bpy.data.objects.remove(fill)
    print("rendered", out)
    return out

def project_views_texture(obj, views_folder, names=("front", "right", "back", "left", "front_right", "front_left"), attr="ViewColor"):
    """Texturing option 'projection': colour every vertex from the generated view that faces it most directly
    (orthographic views at azimuth front 0, right 90, back 180, left 270, front_right 45, front_left 315 degrees),
    fitting each view's silhouette to the mesh's projected bounds. Writes a colour attribute and a material that uses it."""
    import numpy as np
    me = obj.data
    az = {"front": 0, "front_right": 45, "right": 90, "back": 180, "left": 270, "front_left": 315}
    mw = obj.matrix_world
    nm = mw.to_3x3().inverted().transposed()
    co = np.array([tuple(mw @ v.co) for v in me.vertices]); nrm = np.array([tuple((nm @ v.normal).normalized()) for v in me.vertices])
    best = np.full(len(co), -2.0); cols = np.ones((len(co), 4))
    for n in names:
        a = math.radians(az[n])
        view_dir = np.array([math.sin(a), -math.cos(a), 0.0])            # direction from object towards that camera
        right = np.array([math.cos(a), math.sin(a), 0.0]); up = np.array([0.0, 0.0, 1.0])
        img = bpy.data.images.load(_p(f"{views_folder}/{n}.png"), check_existing=True)
        w, h = img.size; px = np.array(img.pixels[:]).reshape(h, w, 4)
        lum = px[..., :3].mean(axis=2)
        bg = np.median(np.concatenate([px[0, :, :3], px[-1, :, :3], px[:, 0, :3], px[:, -1, :3]]), axis=0)
        mask = np.abs(px[..., :3] - bg).max(axis=2) > 0.06
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        u = co @ right; v = co @ up
        su = (u - u.min()) / max(1e-6, u.max() - u.min()); sv = (v - v.min()) / max(1e-6, v.max() - v.min())
        ix = np.clip((xs.min() + su * (xs.max() - xs.min())).astype(int), 0, w - 1)
        iy = np.clip((ys.min() + sv * (ys.max() - ys.min())).astype(int), 0, h - 1)
        facing = nrm @ view_dir
        take = facing > best
        cols[take] = px[iy[take], ix[take]]
        best[take] = facing[take]
    rgb = cols[:, :3]      # image pixels are sRGB-encoded; colour attributes are linear
    cols[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if attr in me.color_attributes:
        me.color_attributes.remove(me.color_attributes[attr])
    ca = me.color_attributes.new(attr, "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", cols.astype(np.float32).ravel())
    mat = bpy.data.materials.new("Projected_" + obj.name); mat.use_nodes = True
    nt = mat.node_tree; bsdf = nt.nodes.get("Principled BSDF")
    cn = nt.nodes.new("ShaderNodeVertexColor"); cn.layer_name = attr
    nt.links.new(cn.outputs["Color"], bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value = 0.6
    me.materials.clear(); me.materials.append(mat)
    print("projected", len(names), "views onto", len(co), "vertices")
    return mat

def project_views_labels(obj, views_folder, names=("front", "right", "back", "left", "front_right", "front_left"), attr="PartLabel", smooth=4):
    """Part labels from the segmenter (<view>_labels.png/.json in views_folder) onto the mesh: every vertex collects votes
    from the views that see it (facing the camera and not hidden behind other geometry), then labels are smoothed over
    neighbours. Writes an INT point attribute and a 'PartColor' colour attribute; returns {part name: vertex count}."""
    import numpy as np, json as _json
    from mathutils.bvhtree import BVHTree
    me = obj.data; mw = obj.matrix_world; inv = mw.inverted(); inv3 = mw.to_3x3().inverted()
    bpy.context.view_layer.update()
    az = {"front": 0, "front_right": 45, "right": 90, "back": 180, "left": 270, "front_left": 315}
    ids = None
    co = np.array([tuple(mw @ v.co) for v in me.vertices]); nm = mw.to_3x3().inverted().transposed()
    nrm = np.array([tuple((nm @ v.normal).normalized()) for v in me.vertices])
    size = float(np.ptp(co, axis=0).max())
    bvh = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    votes = None
    for n in names:
        jp = _p(f"{views_folder}/{n}_labels.json")
        if not _os.path.exists(jp):
            continue
        meta = _json.load(open(jp))
        if ids is None:
            ids = meta["ids"]; votes = np.zeros((len(co), max(ids.values()) + 1))
        img = bpy.data.images.load(_p(f"{views_folder}/{n}_labels.png"), check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size; px = np.array(img.pixels[:]).reshape(h, w, 4)
        lab = np.rint(px[..., 0] * 255).astype(int)
        ys, xs = np.nonzero(lab > 0)
        if len(xs) == 0:
            continue
        a = math.radians(az[n])
        view_dir = np.array([math.sin(a), -math.cos(a), 0.0]); right = np.array([math.cos(a), math.sin(a), 0.0]); up = np.array([0.0, 0.0, 1.0])
        u = co @ right; v = co @ up
        su = (u - u.min()) / max(1e-6, u.max() - u.min()); sv = (v - v.min()) / max(1e-6, v.max() - v.min())
        ix = np.clip((xs.min() + su * (xs.max() - xs.min())).astype(int), 0, w - 1)
        iy = np.clip((ys.min() + sv * (ys.max() - ys.min())).astype(int), 0, h - 1)
        facing = nrm @ view_dir
        ldir = (inv3 @ mathutils.Vector(view_dir)).normalized()
        for i in np.nonzero(facing > 0.15)[0]:
            o = inv @ mathutils.Vector(co[i] + nrm[i] * size * 0.002)
            hit = bvh.ray_cast(o, ldir, size * 3)
            if hit[0] is not None:
                continue      # something is in front of this vertex in this view
            l = lab[iy[i], ix[i]]
            votes[i, l] += facing[i] * (0.7 if l == 0 else 1.0)      # background votes: geometry no view shows as object (a filled gap)
    if votes is None:
        raise ValueError("no <view>_labels.json in " + str(views_folder) + " - run segment_parts first")
    names_by_id = {v: k for k, v in ids.items()}
    # neighbour smoothing: votes spread along edges, which also fills vertices no view could see
    ev = np.zeros(len(me.edges) * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    cur = np.zeros_like(votes); has = votes.sum(1) > 0
    cur[has, votes[has].argmax(1)] = 1.0
    for _ in range(max(1, int(smooth)) * 3):
        acc = cur.copy()
        np.add.at(acc, ev[:, 0], cur[ev[:, 1]]); np.add.at(acc, ev[:, 1], cur[ev[:, 0]])
        nxt = np.zeros_like(cur); got = acc.sum(1) > 0
        nxt[got, acc[got].argmax(1)] = 1.0
        cur = nxt
    label = np.where(cur.sum(1) > 0, cur.argmax(1), ids.get("body", 1))      # 0 = background: split_parts deletes it
    if attr in me.attributes:
        me.attributes.remove(me.attributes[attr])
    me.attributes.new(attr, "INT", "POINT").data.foreach_set("value", label.astype(np.int32))
    pal = np.array([[.1, .1, .1], [.6, .6, .6], [.8, .05, .05], [.05, .35, .8], [.95, .6, .02], [.2, .65, .1], [.6, .1, .7], [1, .3, .05]])
    cols = np.ones((len(co), 4)); cols[:, :3] = pal[np.clip(label, 0, len(pal) - 1)]
    if "PartColor" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["PartColor"])
    me.color_attributes.new("PartColor", "FLOAT_COLOR", "POINT").data.foreach_set("color", cols.astype(np.float32).ravel())
    obj["part_names"] = _json.dumps({str(k): v for k, v in names_by_id.items()})
    counts = {names_by_id.get(int(k), str(k)): int((label == k).sum()) for k in np.unique(label)}
    print("part labels:", counts)
    return counts

def mesh_report(objs=None, slices=12):
    """One call for the numbers usually needed before modelling on a generated mesh: per object its size and
    bounds, its open edge loops (holes left by cuts: count, centre, size), and its width at evenly spaced heights."""
    objs = objs or [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.context.view_layer.update()
    for o in objs:
        mw = o.matrix_world; vs = [mw @ v.co for v in o.data.vertices]
        if not vs:
            print("==", o.name, "is empty"); continue
        mn = [min(v[i] for v in vs) for i in range(3)]; mx = [max(v[i] for v in vs) for i in range(3)]
        print("== %s: %d verts, %d faces, min %s max %s" % (o.name, len(vs), len(o.data.polygons), [round(x, 3) for x in mn], [round(x, 3) for x in mx]))
        bm = bmesh.new(); bm.from_mesh(o.data)
        bnd = [e for e in bm.edges if e.is_boundary]; seen, loops = set(), []
        for e in bnd:
            if e in seen: continue
            comp, stack = [], [e]; seen.add(e)
            while stack:
                g = stack.pop(); comp.append(g)
                for v in g.verts:
                    for h in v.link_edges:
                        if h.is_boundary and h not in seen:
                            seen.add(h); stack.append(h)
            loops.append(comp)
        print("   open edge loops: %d%s" % (len(loops), "" if loops else " (closed)"))
        for comp in sorted(loops, key=len, reverse=True)[:6]:
            ps = [mw @ v.co for g in comp for v in g.verts]
            c = sum(ps, mathutils.Vector()) / len(ps)
            print("     %d edges, centre %s, size %s" % (len(comp), [round(x, 3) for x in c], [round(max(p[i] for p in ps) - min(p[i] for p in ps), 3) for i in range(3)]))
        bm.free()
        for k in range(slices):
            z = mn[2] + (mx[2] - mn[2]) * (k + 0.5) / slices
            band = [v for v in vs if abs(v.z - z) < (mx[2] - mn[2]) / slices / 2]
            if band:
                print("   z %.3f: x %.3f..%.3f  y %.3f..%.3f" % (z, min(v.x for v in band), max(v.x for v in band), min(v.y for v in band), max(v.y for v in band)))

def split_parts(obj, attr="PartLabel", min_faces=50):
    """Split a labelled mesh (project_views_labels) into one object per part, named '<part>' (body, lid, handle...).
    Each face goes to the part most of its corners belong to. The cut edges are left OPEN: close them yourself
    (e.g. bmesh.ops.holes_fill or edge-loop fill + solidify). Returns {part name: object}."""
    import json as _json
    names_by_id = {int(k): v for k, v in _json.loads(obj.get("part_names", "{}")).items()}
    vlab = [d.value for d in obj.data.attributes[attr].data]
    flab = []
    for p in obj.data.polygons:
        c = {}
        for vi in p.vertices:
            c[vlab[vi]] = c.get(vlab[vi], 0) + 1
        flab.append(max(c, key=c.get))
    out = {}
    if 0 in flab:
        print("removed", flab.count(0), "faces that every view shows as background (e.g. a sheet filling a handle gap)")
    for lid in sorted(set(flab)):
        if lid == 0 or flab.count(lid) < min_faces:
            continue
        name = names_by_id.get(lid, f"part{lid}")
        ob = obj.copy(); ob.data = obj.data.copy(); ob.name = name; ob.data.name = name
        bpy.context.collection.objects.link(ob)
        bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if flab[f.index] != lid], context="FACES")
        bm.to_mesh(ob.data); bm.free(); ob.data.update()
        out[name] = ob
    bpy.data.objects.remove(obj, do_unlink=True)
    print("parts:", {k: len(v.data.polygons) for k, v in out.items()})
    return out

bpy.ops.wm.read_factory_settings(use_empty=True)      # start empty: no default cube, light or camera hiding the model

# ---- agent script ----
'''


def run_script(code: str, project: str, resolve, timeout: int = 300) -> str:
    """Check and run one agent script in Blender, inside the project folder; returns a short report."""
    reason = check_script(code)
    if reason:
        return "Refused (nothing was run): " + reason
    proj = resolve(project)
    proj.mkdir(parents=True, exist_ok=True)
    sd = proj / "scripts"; sd.mkdir(exist_ok=True)
    n = len(list(sd.glob("*.py"))) + 1
    agent_file = sd / f"{n:03d}.py"
    agent_file.write_text(code, encoding="utf-8")
    full = sd / f"{n:03d}.run.py"
    full.write_text(PRELUDE.replace("__PROJECT_JSON__", json.dumps(str(proj))) + "\n" + code + "\n", encoding="utf-8")
    t0 = time.time()
    try:
        r = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "3",
                            "--python", str(full)], cwd=str(proj), capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace", creationflags=0x08000000)
    except subprocess.TimeoutExpired:
        return f"Blender script {agent_file.name} did not finish in {timeout} s and was stopped."
    finally:
        full.unlink(missing_ok=True)
    out = r.stdout + "\n" + r.stderr
    keep = [l for l in out.splitlines() if l.strip() and not re.match(r"^(Blender \d|Read prefs|Warning: |Fra:|Time:|Saved: |\s+Time:|found bundled python|Color management)", l)]
    err = [l for l in keep if re.search(r"Error|Traceback|Exception", l)]
    status = "ran OK" if r.returncode == 0 else f"FAILED (exit {r.returncode})"
    tail = "\n".join(keep[-40:])
    return f"Blender script {agent_file.name} {status} in {time.time() - t0:.0f} s.\n{tail[-3500:]}" + (f"\nErrors: {' | '.join(err[-3:])[:600]}" if err and r.returncode else "")
