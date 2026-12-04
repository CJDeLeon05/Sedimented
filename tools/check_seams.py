"""Seam check: how far each cylindrical island's seam-split triangles reach past the island, against its gutter.

    python tools/check_seams.py [model/sedimented_model_v2.json]

A triangle's island is the one its in-island corners sit in; a corner outside that island samples the gutter, and
one further out than the gutter samples whatever lies beyond (the gold flecks down the overskirt's back were this).
Gutters: hair 256, sash 64, skirt 48, torso 40, overskirt 32, others 12 (build_texture.py WRAP).
"""
import json, sys
import numpy as np
path = sys.argv[1] if len(sys.argv) > 1 else "model/sedimented_model_v2.json"
m = json.load(open(path)); W = 4096
uv = np.array(m["uv"], dtype=np.float64).reshape(-1, 2); tri = np.array(m["tri"]).reshape(-1, 3); rects = m["rects"]
u = uv[:, 0] * W; v = (1 - uv[:, 1]) * W
WRAP = {"hair": 256, "skirt": 48, "overskirt": 32, "sash": 64, "torso": 40}
names = list(rects); X = np.array([rects[n][0] for n in names]); Y = np.array([rects[n][1] for n in names])
Wd = np.array([rects[n][2] for n in names]); H = np.array([rects[n][3] for n in names])
isl = np.full(len(u), -1)
for i in range(len(names)):
    inside = (u >= X[i]) & (u <= X[i] + Wd[i]) & (v >= Y[i]) & (v <= Y[i] + H[i]); isl[inside] = i
ti = isl[tri]                                                     # island per corner (-1 = outside every island)
worst = {}; beyond = {}
for name in ("skirt", "overskirt", "sash", "torso", "hair", "sleeve_R", "sleeve_L"):
    i = names.index(name); g = WRAP.get(name, 12); x, w = X[i], Wd[i]
    own = (ti == i).any(1) & ((ti == i) | (ti == -1)).all(1)       # triangles of this island with a corner off it
    uu = u[tri[own]]; reach = np.maximum(x - uu, uu - (x + w)); reach = np.where(ti[own] == -1, reach, 0)
    worst[name] = reach.max() if reach.size else 0; beyond[name] = int((reach > g).sum())
    print(f"{name:10s} gutter {g:3d} px: seam corners reach at most {worst[name]:5.1f} px past the island; beyond the gutter: {beyond[name]}")
print("corners beyond their seam gutter:", sum(beyond.values()))
