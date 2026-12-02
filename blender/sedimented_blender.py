"""Blender-side tooling for The Sedimented.

Run headless:
  blender -b -P sedimented_blender.py -- <command> [args]

Commands:
  import   build a Blender scene from model/sedimented_model.json + atlas, save blender/sedimented.blend
  render   open blender/sedimented.blend and render preview_<view>.png into blender/renders/

The scene uses Blender's Y-up convention mapping: model +Y (up) -> Blender +Z, model +Z (forward) -> Blender -Y.
"""
import bpy, bmesh, json, os, sys, math
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "model", "sedimented_model.json")
ATLAS = os.path.join(ROOT, "model", "sedimented_atlas.png")
BLEND = os.path.join(HERE, "sedimented.blend")
RENDERS = os.path.join(HERE, "renders")

def to_blender(v):            # model (x, y up, z fwd) -> blender (x, -z, y)
    return (v[0], -v[2], v[1])

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def cmd_import():
    clear_scene()
    with open(MODEL) as f: m = json.load(f)
    nv = len(m["v"]) // 3
    verts = [to_blender((m["v"][i*3], m["v"][i*3+1], m["v"][i*3+2])) for i in range(nv)]
    faces = [(m["tri"][i], m["tri"][i+1], m["tri"][i+2]) for i in range(0, len(m["tri"]), 3)]
    mesh = bpy.data.meshes.new("Sedimented")
    mesh.from_pydata(verts, [], faces)
    mesh.validate(clean_customdata=False)
    # uvs
    uv = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            uv.data[li].uv = (m["uv"][vi*2], m["uv"][vi*2+1])
    mesh.update()
    obj = bpy.data.objects.new("Sedimented", mesh)
    bpy.context.collection.objects.link(obj)
    # material with the atlas
    mat = bpy.data.materials.new("SedimentedAtlas"); mat.use_nodes = True
    nodes = mat.node_tree.nodes; links = mat.node_tree.links
    bsdf = nodes["Principled BSDF"]; bsdf.inputs["Roughness"].default_value = 0.85
    tex = nodes.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(ATLAS)
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)
    # armature from the bone list (positions only, as in the game prefab)
    arm_data = bpy.data.armatures.new("SedimentedRig"); arm = bpy.data.objects.new("SedimentedRig", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = []
    for b in m["bones"]:
        eb = arm_data.edit_bones.new(b["name"])
        head = Vector(to_blender(b["pos"]))
        eb.head = head; eb.tail = head + Vector((0, 0, 0.08))
        ebones.append(eb)
    for i, b in enumerate(m["bones"]):
        if b["parent"] >= 0: ebones[i].parent = ebones[b["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    # vertex groups from the skin weights
    for b in m["bones"]: obj.vertex_groups.new(name=b["name"])
    names = [b["name"] for b in m["bones"]]
    for i in range(nv):
        for k in range(4):
            w = m["bw"][i*4+k]
            if w > 0: obj.vertex_groups[names[m["bi"][i*4+k]]].add([i], w, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE"); mod.object = arm
    obj.parent = arm
    # smooth shading
    for p in mesh.polygons: p.use_smooth = True
    os.makedirs(HERE, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    print(f"imported {nv} verts, {len(faces)} faces, {len(names)} bones -> {BLEND}")

BODY2 = os.path.join(ROOT, "model", "body_v2.json")
BLEND2 = os.path.join(HERE, "sedimented_v2.blend")

def mesh_from(name, d, with_colours=True):
    nv = len(d["v"]) // 3
    verts = [to_blender((d["v"][i*3], d["v"][i*3+1], d["v"][i*3+2])) for i in range(nv)]
    faces = [(d["tri"][i], d["tri"][i+1], d["tri"][i+2]) for i in range(0, len(d["tri"]), 3)]
    mesh = bpy.data.meshes.new(name); mesh.from_pydata(verts, [], faces); mesh.validate(clean_customdata=False)
    if with_colours and "vc" in d:
        col = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        for i in range(nv): col.data[i].color = (d["vc"][i*3], d["vc"][i*3+1], d["vc"][i*3+2], 1.0)
    for p in mesh.polygons: p.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new(name, mesh); bpy.context.collection.objects.link(obj)
    return obj, nv

def vertex_colour_material(name):
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    nodes = mat.node_tree.nodes; links = mat.node_tree.links
    bsdf = nodes["Principled BSDF"]; bsdf.inputs["Roughness"].default_value = 0.85
    attr = nodes.new("ShaderNodeVertexColor"); attr.layer_name = "Col"
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    return mat

def add_rig_and_weights(obj, bones, bi, bw, nv, arm=None):
    names = [b["name"] for b in bones]
    if arm is None:
        arm_data = bpy.data.armatures.new("SedimentedRig"); arm = bpy.data.objects.new("SedimentedRig", arm_data)
        bpy.context.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        ebones = []
        for b in bones:
            eb = arm_data.edit_bones.new(b["name"]); head = Vector(to_blender(b["pos"])); eb.head = head; eb.tail = head + Vector((0, 0, 0.06)); ebones.append(eb)
        for i, b in enumerate(bones):
            if b["parent"] >= 0: ebones[i].parent = ebones[b["parent"]]
        bpy.ops.object.mode_set(mode="OBJECT")
    for n in names: obj.vertex_groups.new(name=n)
    for i in range(nv):
        for k in range(4):
            w = bw[i*4+k]
            if w > 0: obj.vertex_groups[names[bi[i*4+k]]].add([i], w, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE"); mod.object = arm; obj.parent = arm
    return arm

def cmd_import2(target_tris=20000):
    clear_scene()
    with open(BODY2) as f: m = json.load(f)
    body, nv = mesh_from("Body", m["body"])
    body.data.materials.append(vertex_colour_material("BodyPreview"))
    arm = add_rig_and_weights(body, m["bones"], m["body"]["bi"], m["body"]["bw"], nv)
    # even out the marching-cubes triangles, then bring the count down
    bpy.context.view_layer.objects.active = body
    src_tris = len(body.data.polygons)
    dec = body.modifiers.new("Decimate", "DECIMATE"); dec.ratio = max(0.01, target_tris / src_tris); dec.use_collapse_triangulate = True
    bpy.ops.object.modifier_move_to_index(modifier="Decimate", index=0)
    bpy.ops.object.modifier_apply(modifier="Decimate")
    sm = body.modifiers.new("Smooth", "SMOOTH"); sm.factor = 0.5; sm.iterations = 2
    bpy.ops.object.modifier_move_to_index(modifier="Smooth", index=0)
    bpy.ops.object.modifier_apply(modifier="Smooth")
    parts, pnv = mesh_from("Parts", m["parts"])
    parts.data.materials.append(vertex_colour_material("PartsPreview"))
    add_rig_and_weights(parts, m["bones"], m["parts"]["bi"], m["parts"]["bw"], pnv, arm)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND2)
    print(f"body: {src_tris} -> {len(body.data.polygons)} tris; parts {len(parts.data.polygons)} tris; {len(m['bones'])} bones -> {BLEND2}")

def setup_render(scene):
    scene.render.engine = "BLENDER_EEVEE" if hasattr(bpy.types, "SceneEEVEE") else "BLENDER_WORKBENCH"
    try: scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception: pass
    scene.render.resolution_x = 1024; scene.render.resolution_y = 1024
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("World") if not scene.world else scene.world
    scene.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.82, 0.82, 0.85, 1); bg.inputs[1].default_value = 0.6
    # key + fill
    for name, loc, energy in (("Key", (3, -4, 5), 1200), ("Fill", (-4, -2, 3), 400)):
        ld = bpy.data.lights.new(name, "POINT"); ld.energy = energy; ld.shadow_soft_size = 1.0
        lo = bpy.data.objects.new(name, ld); lo.location = loc; scene.collection.objects.link(lo)

def cmd_render(views=("front", "threequarter", "left", "back"), prefix="preview", blend=None):
    bpy.ops.wm.open_mainfile(filepath=blend or BLEND)
    scene = bpy.context.scene
    setup_render(scene)
    cam_data = bpy.data.cameras.new("Cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 3.4
    cam = bpy.data.objects.new("Cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
    os.makedirs(RENDERS, exist_ok=True)
    centre = Vector((0, 0, 1.45))
    yaws = {"front": 0, "threequarter": 35, "left": 90, "back": 180, "right": -90}
    for v in views:
        yaw = math.radians(yaws[v])
        # the model faces -Y in Blender; the front camera sits at -Y looking +Y
        d = Vector((math.sin(yaw), -math.cos(yaw), 0)) * 10
        cam.location = centre + d
        cam.rotation_euler = (math.radians(90), 0, yaw)      # level camera looking at the centre
        scene.render.filepath = os.path.join(RENDERS, f"{prefix}_{v}.png")
        bpy.ops.render.render(write_still=True)
    print("rendered:", ", ".join(views))

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cmd = args[0] if args else "import"
    if cmd == "import": cmd_import()
    elif cmd == "render": cmd_render()
    elif cmd == "all": cmd_import(); cmd_render()
    elif cmd == "import2": cmd_import2(int(args[1]) if len(args) > 1 else 20000)
    elif cmd == "render2": cmd_render(prefix="v2", blend=BLEND2)
    elif cmd == "all2": cmd_import2(int(args[1]) if len(args) > 1 else 20000); cmd_render(prefix="v2", blend=BLEND2)
    else: print("unknown command", cmd)
