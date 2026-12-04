"""Sanity check for the atlas layout: counts triangles whose UVs land outside their own island.

    python tools/check_islands.py [model/sedimented_model_v2.json]

A triangle "belongs" to the island most of its part's vertices sample. Triangles with a corner in a
different island (not just the gutter) are listed: those sample the wrong texture in game.
"""
import json, sys
import numpy as np
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "model/sedimented_model_v2.json"
m = json.load(open(path))
uv = np.array(m["uv"], dtype=np.float64).reshape(-1, 2); uv[:, 1] = 1 - uv[:, 1]   # JSON v is flipped w.r.t. rect y
V = np.array(m["v"], dtype=np.float64).reshape(-1, 3)
tri = np.array(m["tri"], dtype=np.int64).reshape(-1, 3)
part = np.array(m["part"]); rects = m["rects"]; W = 4096

def rect_of(u, v):
    for n, (x, y, w, h) in rects.items():
        if x / W <= u <= (x + w) / W and y / W <= v <= (y + h) / W: return n
    return None

total = 0
for pname in sorted(set(part.tolist())):
    idx = np.where(part == pname)[0]
    t = tri[np.isin(tri[:, 0], idx)]
    if not len(t): continue
    isl = np.array([[rect_of(*p) for p in tv] for tv in uv[t]], dtype=object)
    homes = Counter(i for i in isl.ravel() if i is not None)
    if not homes: continue
    # a triangle is wrong when its corners disagree on the island (one corner wandered off)
    bad = [k for k in range(len(t)) if len({i for i in isl[k] if i is not None}) > 1]
    total += len(bad)
    if bad:
        print(f"{pname}: {len(bad)} of {len(t)} tris have corners in different islands (islands used: {dict(homes)})")
        for k in bad[:8]:
            u = uv[t[k]][:, 0] * W; P = V[t[k]].mean(0)
            print(f"    {list(isl[k])}  u {u.min():.0f}-{u.max():.0f}  at x{P[0]:+.3f} y{P[1]:.3f} z{P[2]:+.3f}")
print(f"total mixed-island triangles: {total}")
