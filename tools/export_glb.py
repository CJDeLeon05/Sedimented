"""Export the built model (model/sedimented_model_v2.json + atlas + normal map) as a standard .glb.

    python tools/export_glb.py [out.glb] [--tex 2048]

Right-handed, +Y up, she faces +Z: x is mirrored from Unity's left-handed build space and the winding reversed.
Carries the rig as a glTF skin (bind pose = the bones' rest positions, no rotation), the atlas as the base colour
and normal_v2.png as the normal map. No extra libraries: the GLB is written by hand (JSON chunk + BIN chunk)."""
import io, json, os, struct, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = args[0] if args else os.path.join(ROOT, "model", "sedimented.glb")
tex = int(sys.argv[sys.argv.index("--tex") + 1]) if "--tex" in sys.argv else 2048

m = json.load(open(os.path.join(ROOT, "model", "sedimented_model_v2.json")))
V = np.asarray(m["v"], np.float32).reshape(-1, 3); N = np.asarray(m["n"], np.float32).reshape(-1, 3)
UV = np.asarray(m["uv"], np.float32).reshape(-1, 2); TRI = np.asarray(m["tri"], np.uint32).reshape(-1, 3)
BI = np.asarray(m["bi"], np.uint16).reshape(-1, 4); BW = np.asarray(m["bw"], np.float32).reshape(-1, 4)
V[:, 0] *= -1; N[:, 0] *= -1; TRI = TRI[:, [0, 2, 1]]                      # left-handed -> right-handed
UV[:, 1] = 1 - UV[:, 1]                                                     # glTF's v runs downward
BW /= np.maximum(BW.sum(1, keepdims=True), 1e-6)
nrm = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(nrm > 1e-6, N / np.maximum(nrm, 1e-6), [0, 1, 0]).astype(np.float32)

def png_bytes(path):
    im = Image.open(path).convert("RGB")
    if im.size[0] > tex: im = im.resize((tex, tex), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG", optimize=True); return b.getvalue()
atlas = png_bytes(os.path.join(ROOT, "model", "sedimented_atlas_v2.png"))
normal = png_bytes(os.path.join(ROOT, "model", "normal_v2.png"))

# ---- buffer
blobs, views, accessors = [], [], []
def view(data, target=None):
    off = sum(len(b) for b in blobs); blobs.append(data); pad = (-len(data)) % 4
    if pad: blobs.append(b"\0" * pad)
    bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
    if target: bv["target"] = target
    views.append(bv); return len(views) - 1
def accessor(arr, ctype, atype, target, minmax=False):
    a = {"bufferView": view(arr.tobytes(), target), "componentType": ctype, "count": len(arr), "type": atype}
    if minmax: a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
    accessors.append(a); return len(accessors) - 1
FLOAT, USHORT, UINT = 5126, 5123, 5125
pos = accessor(V, FLOAT, "VEC3", 34962, True); nor = accessor(N, FLOAT, "VEC3", 34962)
uv = accessor(UV, FLOAT, "VEC2", 34962); idx = accessor(TRI.reshape(-1), UINT, "SCALAR", 34963)
joints = accessor(BI, USHORT, "VEC4", 34962); weights = accessor(BW, FLOAT, "VEC4", 34962)

# ---- skin: one node per bone, translation relative to its parent, bind pose = rest pose
bones = m["bones"]; world = [np.array(b["pos"], np.float32) * [-1, 1, 1] for b in bones]
nodes = []
for i, b in enumerate(bones):
    t = world[i] - (world[b["parent"]] if b["parent"] >= 0 else 0)
    nodes.append({"name": b["name"], "translation": t.tolist(), "children": []})
for i, b in enumerate(bones):
    if b["parent"] >= 0: nodes[b["parent"]]["children"].append(i)
for n in nodes:
    if not n["children"]: del n["children"]
ibm = np.zeros((len(bones), 4, 4), np.float32)
for i, w in enumerate(world):
    ibm[i] = np.eye(4); ibm[i][3, :3] = -w                                  # column-major: translation in the last row
ibm_acc = accessor(ibm.reshape(len(bones), 16), FLOAT, "MAT4", None)
roots = [i for i, b in enumerate(bones) if b["parent"] < 0]
mesh_node = len(nodes); nodes.append({"name": "Sedimented", "mesh": 0, "skin": 0})
img_atlas = view(atlas); img_normal = view(normal)

gltf = {
    "asset": {"version": "2.0", "generator": "Sedimented tools/export_glb.py"},
    "scene": 0, "scenes": [{"name": "Sedimented", "nodes": roots + [mesh_node]}],
    "nodes": nodes,
    "meshes": [{"name": "Sedimented", "primitives": [{"attributes": {"POSITION": pos, "NORMAL": nor, "TEXCOORD_0": uv, "JOINTS_0": joints, "WEIGHTS_0": weights}, "indices": idx, "material": 0}]}],
    "skins": [{"name": "SedimentedRig", "joints": list(range(len(bones))), "inverseBindMatrices": ibm_acc, "skeleton": roots[0]}],
    "materials": [{"name": "Sedimented", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.75},
                   "normalTexture": {"index": 1}, "doubleSided": False}],
    "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
    "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
    "images": [{"name": "atlas", "mimeType": "image/png", "bufferView": img_atlas}, {"name": "normal", "mimeType": "image/png", "bufferView": img_normal}],
    "bufferViews": views, "accessors": accessors,
}
bin_chunk = b"".join(blobs); gltf["buffers"] = [{"byteLength": len(bin_chunk)}]
js = json.dumps(gltf, separators=(",", ":")).encode(); js += b" " * ((-len(js)) % 4)
with open(out, "wb") as fh:
    fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_chunk)))
    fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
    fh.write(struct.pack("<II", len(bin_chunk), 0x004E4942)); fh.write(bin_chunk)
print(f"wrote {out}: {len(V)} verts, {len(TRI)} tris, {len(bones)} bones, {os.path.getsize(out) / 1e6:.1f} MB")
