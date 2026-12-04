"""Export the built model (model/sedimented_model_v2.json + atlas + normal map) as standard .glb files.

    python tools/export_glb.py                 # model/sedimented.glb      : one skinned mesh with the rig
    python tools/export_glb.py --view          # model/sedimented_view.glb : one unskinned mesh per part, for viewers
    python tools/export_glb.py [out.glb] [--view] [--tex 2048]

Right-handed, +Y up, she faces +Z: x is mirrored from Unity's left-handed build space and the winding reversed.
The skinned file carries the rig as a glTF skin (bind pose = the bones' rest positions, no rotation). The view
file has no skin (viewers refuse vertex edits on skinned meshes) and a node per generator part, named as the
generator names it, so a part can be picked, moved and reported on. Both use the atlas as the base colour and
normal_v2.png as the normal map. No extra libraries: the GLB is written by hand (JSON chunk + BIN chunk)."""
import io, json, os, struct, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIRROR = np.array([-1, 1, 1], np.float32)        # build space (Unity, left-handed) <-> glTF (right-handed)

def load_model(root=ROOT):
    """The model JSON in glTF space: dict of arrays plus per-vertex part names and the bones (world rest positions)."""
    m = json.load(open(os.path.join(root, "model", "sedimented_model_v2.json")))
    V = np.asarray(m["v"], np.float32).reshape(-1, 3) * MIRROR
    N = np.asarray(m["n"], np.float32).reshape(-1, 3) * MIRROR
    UV = np.asarray(m["uv"], np.float32).reshape(-1, 2); UV[:, 1] = 1 - UV[:, 1]               # glTF's v runs downward
    TRI = np.asarray(m["tri"], np.uint32).reshape(-1, 3)[:, [0, 2, 1]]                          # winding for the mirror
    BI = np.asarray(m["bi"], np.uint16).reshape(-1, 4); BW = np.asarray(m["bw"], np.float32).reshape(-1, 4)
    BW = BW / np.maximum(BW.sum(1, keepdims=True), 1e-6)
    nrm = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(nrm > 1e-6, N / np.maximum(nrm, 1e-6), [0, 1, 0]).astype(np.float32)
    part = m.get("part") or [s.capitalize() for s in m["section"]]                             # older JSON: the coarse sections
    bones = [{"name": b["name"], "parent": b["parent"], "pos": np.array(b["pos"], np.float32) * MIRROR} for b in m["bones"]]
    return {"V": V, "N": N, "UV": UV, "TRI": TRI, "BI": BI, "BW": BW, "part": np.asarray(part), "bones": bones, "rects": m["rects"], "height": m["height"]}

def split_parts(m):
    """[(name, original vertex indices, local triangles)] in first-appearance order: the view file's nodes."""
    part = m["part"]; TRI = m["TRI"]; owner = part[TRI[:, 0]]                                  # a triangle belongs to its first corner's part
    names = []; seen = set()
    for p in part:
        if p not in seen: seen.add(p); names.append(p)
    out = []
    for name in names:
        tris = TRI[owner == name]
        if not len(tris): continue
        idx = np.unique(tris); remap = np.full(len(part), -1, np.int64); remap[idx] = np.arange(len(idx))
        out.append((name, idx, remap[tris].astype(np.uint32)))
    return out

def png_bytes(path, tex):
    im = Image.open(path).convert("RGB")
    if im.size[0] > tex: im = im.resize((tex, tex), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG", optimize=True); return b.getvalue()

def write_glb(out, m, view=False, tex=2048, root=ROOT):
    blobs, views, accessors = [], [], []
    def bview(data, target=None):
        off = sum(len(b) for b in blobs); blobs.append(data); pad = (-len(data)) % 4
        if pad: blobs.append(b"\0" * pad)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target: bv["target"] = target
        views.append(bv); return len(views) - 1
    def accessor(arr, ctype, atype, target, minmax=False):
        a = {"bufferView": bview(np.ascontiguousarray(arr).tobytes(), target), "componentType": ctype, "count": len(arr), "type": atype}
        if minmax: a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        accessors.append(a); return len(accessors) - 1
    FLOAT, USHORT, UINT = 5126, 5123, 5125
    def primitive(V, N, UV, TRI, BI=None, BW=None):
        attrs = {"POSITION": accessor(V, FLOAT, "VEC3", 34962, True), "NORMAL": accessor(N, FLOAT, "VEC3", 34962), "TEXCOORD_0": accessor(UV, FLOAT, "VEC2", 34962)}
        if BI is not None: attrs["JOINTS_0"] = accessor(BI, USHORT, "VEC4", 34962); attrs["WEIGHTS_0"] = accessor(BW, FLOAT, "VEC4", 34962)
        return {"attributes": attrs, "indices": accessor(TRI.reshape(-1), UINT, "SCALAR", 34963), "material": 0}

    nodes, meshes, skins, scene_nodes = [], [], [], []
    if view:
        for name, idx, tris in split_parts(m):
            meshes.append({"name": name, "primitives": [primitive(m["V"][idx], m["N"][idx], m["UV"][idx], tris)]})
            nodes.append({"name": name, "mesh": len(meshes) - 1}); scene_nodes.append(len(nodes) - 1)
    else:
        bones = m["bones"]; world = [b["pos"] for b in bones]
        for i, b in enumerate(bones):
            t = world[i] - (world[b["parent"]] if b["parent"] >= 0 else 0)
            nodes.append({"name": b["name"], "translation": t.tolist(), "children": []})
        for i, b in enumerate(bones):
            if b["parent"] >= 0: nodes[b["parent"]]["children"].append(i)
        for n in nodes:
            if not n["children"]: del n["children"]
        ibm = np.zeros((len(bones), 4, 4), np.float32)
        for i, w in enumerate(world): ibm[i] = np.eye(4); ibm[i][3, :3] = -w                 # column-major: translation in the last row
        roots = [i for i, b in enumerate(bones) if b["parent"] < 0]
        skins.append({"name": "SedimentedRig", "joints": list(range(len(bones))), "inverseBindMatrices": accessor(ibm.reshape(len(bones), 16), FLOAT, "MAT4", None), "skeleton": roots[0]})
        meshes.append({"name": "Sedimented", "primitives": [primitive(m["V"], m["N"], m["UV"], m["TRI"], m["BI"], m["BW"])]})
        nodes.append({"name": "Sedimented", "mesh": 0, "skin": 0}); scene_nodes = roots + [len(nodes) - 1]
    img_atlas = bview(png_bytes(os.path.join(root, "model", "sedimented_atlas_v2.png"), tex))
    img_normal = bview(png_bytes(os.path.join(root, "model", "normal_v2.png"), tex))
    gltf = {
        "asset": {"version": "2.0", "generator": "Sedimented tools/export_glb.py"},
        "scene": 0, "scenes": [{"name": "Sedimented", "nodes": scene_nodes}], "nodes": nodes, "meshes": meshes,
        "materials": [{"name": "Sedimented", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.75}, "normalTexture": {"index": 1}}],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"name": "atlas", "mimeType": "image/png", "bufferView": img_atlas}, {"name": "normal", "mimeType": "image/png", "bufferView": img_normal}],
        "bufferViews": views, "accessors": accessors,
    }
    if skins: gltf["skins"] = skins
    bin_chunk = b"".join(blobs); gltf["buffers"] = [{"byteLength": len(bin_chunk)}]
    js = json.dumps(gltf, separators=(",", ":")).encode(); js += b" " * ((-len(js)) % 4)
    with open(out, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_chunk)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(bin_chunk), 0x004E4942)); fh.write(bin_chunk)
    return len(meshes)

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    view = "--view" in sys.argv
    tex = int(sys.argv[sys.argv.index("--tex") + 1]) if "--tex" in sys.argv else 2048
    out = args[0] if args else os.path.join(ROOT, "model", "sedimented_view.glb" if view else "sedimented.glb")
    m = load_model(); n = write_glb(out, m, view, tex)
    print(f"wrote {out}: {len(m['V'])} verts, {len(m['TRI'])} tris, {n} mesh(es), {len(m['bones'])} bones, {os.path.getsize(out) / 1e6:.1f} MB")
