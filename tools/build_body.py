"""Step one of the model rebuild: ONE watertight body from a signed distance field.

Torso, neck, skirt, overskirt, sash and both sleeves are blended into a single field and meshed once, so
there are no intersecting parts or seams.  The hair field from build_model.py is included in the same mesh.
Hands get jointed fingers (a knuckle bone each, bent like the sprite).  The small hard-edged pieces
(collar, cockade, buckle, lace, teeth, mouth) stay as separate parts.

Output: model/body_v2.json  (v, n, tri, vc = vertex colours for preview, bi/bw skin weights, bones, plus
the separate parts as a second mesh).  blender/sedimented_blender.py `import2` turns it into a .blend,
decimates and renders it.  Nothing here touches the shipping pipeline.
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
VOXEL = 0.008

# ---------------------------------------------------------------- reuse the generator's sprites, profiles, rig and hair field
src = open(os.path.join(HERE, "build_model.py"), encoding="utf-8").read()
cut = src.index("# ----------------------------------------------------------------------------- atlas packing")
t0 = time.time()
exec(compile(src[:cut], "build_model.py(partial)", "exec"))
print(f"generator definitions loaded in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- lathe profiles as distance fields
def lathe_sdf(profile, X, Y_, Z, relief=None):
    """Signed distance (radial, approximate) to a surface of revolution with elliptical cross-section.
    profile rows: (y, a, zf, zb, cz) as in build_model.lathe; closed where a -> 0."""
    prof = sorted(profile, key=lambda r: r[0])
    ys = np.array([r[0] for r in prof], np.float32)
    a = np.interp(Y_, ys, [r[1] for r in prof]); zf = np.interp(Y_, ys, [r[2] for r in prof])
    zb = np.interp(Y_, ys, [r[3] for r in prof]); cz = np.interp(Y_, ys, [r[4] for r in prof])
    dz = Z - cz
    th = np.arctan2(X, -dz)
    sn, cs = np.sin(th), np.cos(th)
    b = np.where(-cs > 0, zf, zb)
    R = 1.0 / np.sqrt((sn / np.maximum(a, 1e-3)) ** 2 + (cs / np.maximum(b, 1e-3)) ** 2)
    if relief is not None: R = np.maximum(R + relief(th, Y_, R), 0.005)
    rho = np.sqrt(X * X + dz * dz)
    d = rho - R
    d = np.maximum(d, ys[0] - Y_)        # below the profile
    d = np.maximum(d, Y_ - ys[-1])       # above it
    return d.astype(np.float32)

def sd_cone_chain(X, Y_, Z, pts, radii):
    """Union of tapered capsules along a polyline (exact enough for blending)."""
    d = None
    for (p0, r0), (p1, r1) in zip(zip(pts, radii), zip(pts[1:], radii[1:])):
        c = sd_capsule(X, Y_, Z, p0, p1, r0, r1)
        d = c if d is None else np.minimum(d, c)
    return d

def bent_axis(A, B, droop, n=9):
    A = np.array(A, np.float32); B = np.array(B, np.float32); droop = np.array(droop, np.float32)
    return [A + (B - A) * t + droop * float(smooth(t)) ** 2 for t in np.linspace(0, 1, n)]

# ---------------------------------------------------------------- the body field
NECK_A = np.array([0, 2.02, 0.06], np.float32); NECK_B = np.array([0, 2.30, 0.06], np.float32)

def body_fields(X, Y_, Z):
    """Returns (combined signed distance, dict of component fields) for weighting."""
    f = {}
    f["skirt"] = lathe_sdf(skirt_profile, X, Y_, Z, relief=skirt_relief)
    f["torso"] = lathe_sdf(torso_profile, X, Y_, Z, relief=torso_relief)
    f["neck"] = sd_capsule(X, Y_, Z, NECK_A, NECK_B, 0.075, 0.075)
    # overskirt: a thin shell, open at the front below the waist, hem rising toward the front
    over = lathe_sdf(over_profile, X, Y_, Z, relief=over_relief)
    shell = np.abs(over) - 0.014
    rh = np.maximum(np.sqrt(X * X + Z * Z), 1e-6); phi = np.arccos(np.clip(-Z / rh, -1, 1))      # angle from straight ahead
    opening = 0.55 + 0.25 * smooth((Y(200) - Y_) / 0.6)
    shell = np.maximum(shell, (opening - phi) * 0.35)                                               # cut the front open
    front = np.clip(-Z / rh, 0, None); hem = Y(305) + front ** 1.5 * (Y(248) - Y(305))
    shell = np.maximum(shell, hem - Y_)
    f["overskirt"] = shell.astype(np.float32)
    sash = lathe_sdf(sash_profile, X, Y_, Z, relief=lambda th, yy, r: 0.004 * np.cos(16 * th))
    f["sash"] = (np.abs(sash) - 0.014).astype(np.float32)
    # sleeves: puffed upper arm, then the pagoda cone as an open shell (the bone forearm sits inside it)
    for tag, SH, EL, WR in (("R", SH_R, EL_R, WR_R), ("L", SH_L, EL_L, WR_L)):
        SH = np.array(SH, np.float32); EL = np.array(EL, np.float32); WR = np.array(WR, np.float32)
        pts = [SH + (EL - SH) * t for t, _ in puff]; rad = [r for _, r in puff]
        f["upper_" + tag] = sd_cone_chain(X, Y_, Z, pts, rad)
        end = EL + (WR - EL) * 0.97
        axis = bent_axis(EL, end, DROOP[tag])
        ts = np.linspace(0, 1, len(axis)); rad = np.interp(ts, [t for t, _ in fore], [r for _, r in fore])
        outer = sd_cone_chain(X, Y_, Z, axis, list(rad))
        inner = sd_cone_chain(X, Y_, Z, axis[1:], list(rad[1:] - 0.012))
        cone = np.maximum(outer, -inner)                                                             # hollow
        ax = (end - EL) / np.linalg.norm(end - EL)
        along = (X - EL[0]) * ax[0] + (Y_ - EL[1]) * ax[1] + (Z - EL[2]) * ax[2]
        cone = np.maximum(cone, along - np.linalg.norm(end - EL))                                     # open at the cuff
        f["fore_" + tag] = cone.astype(np.float32)
    f["hair"] = hair_field(X, Y_, Z)
    # blend: soft joins where cloth meets cloth, hard where shells lie on the body
    d = smin(f["skirt"], f["torso"], 0.04)
    d = smin(d, f["neck"], 0.03)
    for tag in ("R", "L"):
        d = smin(d, f["upper_" + tag], 0.035)
        d = np.minimum(d, f["fore_" + tag])
    d = np.minimum(d, f["overskirt"]); d = np.minimum(d, f["sash"])
    d = np.minimum(d, f["hair"])
    return d.astype(np.float32), f

# ---------------------------------------------------------------- mesh it (chunked along y to keep memory sane)
def mesh_field(lo, hi, voxel):
    from skimage.measure import marching_cubes
    lo = np.array(lo, np.float32); hi = np.array(hi, np.float32)
    xs = np.arange(lo[0], hi[0], voxel); ys = np.arange(lo[1], hi[1], voxel); zs = np.arange(lo[2], hi[2], voxel)
    F = np.empty((len(xs), len(ys), len(zs)), np.float32)
    step = 24
    for j0 in range(0, len(ys), step):
        X, Y_, Z = np.meshgrid(xs, ys[j0:j0 + step], zs, indexing="ij")
        F[:, j0:j0 + step, :], _ = body_fields(X, Y_, Z)
    verts, faces, _, _ = marching_cubes(F, level=0.0, spacing=(voxel, voxel, voxel))
    verts = (verts + lo).astype(np.float32)
    g = np.stack(np.gradient(F, voxel), -1)
    idx = np.clip(np.rint((verts - lo) / voxel).astype(int), 0, np.array(F.shape) - 1)
    N = g[idx[:, 0], idx[:, 1], idx[:, 2]]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return verts, faces.astype(np.int64), N.astype(np.float32)

t0 = time.time()
V, Fc, N = mesh_field((-0.95, -0.02, -0.95), (0.95, 2.95, 0.95), VOXEL)
print(f"body field meshed: {len(V)} verts, {len(Fc)} tris in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- which component owns each vertex -> skin weights
_, comp = body_fields(V[:, 0], V[:, 1], V[:, 2])
names = list(comp.keys()); stack = np.stack([comp[n] for n in names], 0)
owner = np.argmin(stack, 0)
w_skirt = chain_weights([(HIPS, 1.40), (SK1, 1.05), (SK2, 0.62), (SK3, 0.22)])
w_torso = chain_weights([(HIPS, 1.48), (SPINE, 1.65), (CHEST, 1.85), (NECK, 2.05)])
w_neck = chain_weights([(CHEST, 1.9), (NECK, 2.05), (HEAD, 2.25)])
def arm_weights(P, SH, EL, WR, ua, la, ha, upper):
    A = np.array(SH if upper else EL, np.float32); B = np.array(EL if upper else WR, np.float32)
    t = float(np.clip(np.dot(P - A, B - A) / max(1e-6, float(np.dot(B - A, B - A))), 0, 1))
    b0, b1 = (ua, la) if upper else (la, ha)
    if t < 0.8: return [(b0, 1.0)]
    f = min(1.0, (t - 0.8) / 0.2 * 0.6); return [(b0, 1 - f), (b1, f)]
BW = []
for i in range(len(V)):
    P = V[i]; n = names[owner[i]]
    if n in ("skirt", "overskirt", "sash"): w = w_skirt(P, None, 0, 0)
    elif n == "torso": w = w_torso(P, None, 0, 0)
    elif n == "neck": w = w_neck(P, None, 0, 0)
    elif n == "upper_R": w = arm_weights(P, SH_R, EL_R, WR_R, UA_R, LA_R, HA_R, True)
    elif n == "fore_R": w = arm_weights(P, SH_R, EL_R, WR_R, UA_R, LA_R, HA_R, False)
    elif n == "upper_L": w = arm_weights(P, SH_L, EL_L, WR_L, UA_L, LA_L, HA_L, True)
    elif n == "fore_L": w = arm_weights(P, SH_L, EL_L, WR_L, UA_L, LA_L, HA_L, False)
    else: w = hair_weights(P)
    BW.append(w)

# ---------------------------------------------------------------- preview colours: projected sprite for cloth, rule for hair
VC = np.zeros((len(V), 3), np.float32)
is_hair = owner == names.index("hair")
VC[~is_hair] = shade(V[~is_hair][None], N[~is_hair][None], "body")[0]
VC[is_hair] = shade_hair(V[is_hair][None], N[is_hair][None])[0]
# sleeve insides and the forearm cone's inner wall read darker
for tag in ("R", "L"):
    m = owner == names.index("fore_" + tag); VC[m] *= 0.85

# ---------------------------------------------------------------- jointed hands (separate mesh, bone colour)
hand_parts = []
FINGER_BONES = []
def finger(tag, k, base, d, L, bone_parent, side_curl):
    """Two-segment finger with a knuckle bone at the middle, bent slightly like the sprite."""
    d = unit(d); mid = base + d * (L * 0.55)
    d2 = unit(d + side_curl * 0.55)                                       # second segment curls inward
    tip = mid + d2 * (L * 0.45)
    jname = f"Finger_{tag}{k}"
    FINGER_BONES.append((jname, bone_parent, tuple(map(float, mid))))
    seg1 = polytube(f"{jname}_a", [base, base + d * (L * 0.2), mid], [0.015, 0.016, 0.012], 7, single(bone_parent), "bone")
    seg2 = polytube(f"{jname}_b", [mid - d2 * 0.012, mid + d2 * (L * 0.2), tip], [0.012, 0.010, 0.002], 7, single(jname), "bone")
    hand_parts.extend([seg1, seg2])

def jointed_hand(tag, bone_name, wrist, palm_dir, palm_normal, spread, lengths, curl_dir, colour="bone"):
    wrist = np.array(wrist, np.float32); palm_dir = unit(palm_dir); palm_normal = unit(palm_normal)
    palm_end = wrist + palm_dir * 0.12
    palm = tube(f"Palm_{tag}", wrist, palm_end, [(0, 0.03), (0.3, 0.055), (0.85, 0.055), (1, 0.045)], 12, 6,
                single(bone_name), up_hint=palm_normal, flat=(1.0, 0.5), solid=colour)
    hand_parts.append(palm)
    side = unit(np.cross(palm_normal, palm_dir))
    for k, (sx, L) in enumerate(zip(spread, lengths)):
        base = palm_end - palm_dir * 0.05 + side * sx
        finger(tag, k, base, palm_dir + side * (sx * 2.2), L + 0.05, bone_name, unit(curl_dir))

# right hand on the fan, fingers up the leaf and curling toward it; left hand hanging, fingers curling under
jointed_hand("R", HA_R, WR_R, fan_base - np.array(WR_R), fan_n, (-0.055, -0.028, 0.0, 0.028, 0.055), (0.20, 0.25, 0.28, 0.25, 0.20), -fan_n, "bone_sed")
jointed_hand("L", HA_L, WR_L, lap_dir, unit((0.1, 0.35, 0.93)), (-0.05, -0.025, 0.0, 0.025, 0.05), (0.24, 0.30, 0.32, 0.29, 0.23), (0.0, -0.3, -1.0))
# thumb on the fan hand keeps its old shape
for p in parts:
    if p.name == "Thumb_R": hand_parts.append(p)

# ---------------------------------------------------------------- separate hard parts kept from the generator
keep = [p for p in parts if p.solid is not None and not p.name.startswith(("Palm_", "Finger_", "Thumb_", "Forearm_"))]
keep += [p for p in parts if p.name.startswith("Forearm_") or p.name == "Face"]

def part_mesh(plist):
    v = []; n = []; c = []; tri = []; bw = []
    for p in plist:
        base = len(v); nr, ns = p.nr, p.ns
        if p.solid: cols = np.broadcast_to(np.array(SOLIDS[p.solid][1], np.float32), p.pos.shape)
        else: cols = shade(p.pos, p.nrm, p.variant)                     # projected sprite colour (the face)
        for i in range(nr + 1):
            for j in range(ns + 1):
                v.append(p.pos[i, j].tolist()); n.append(p.nrm[i, j].tolist()); c.append([float(x) for x in cols[i, j]]); bw.append(p.weight_fn(p.pos[i, j], p, i, j))
        for i in range(nr):
            for j in range(ns):
                a = base + i * (ns + 1) + j; b = a + 1; cc = a + (ns + 1); dd = cc + 1
                for t in ((a, cc, b), (b, cc, dd)):
                    A, B, C = (np.array(v[q]) for q in t)
                    nn = np.cross(B - A, C - A)
                    if np.linalg.norm(nn) < 1e-10: continue
                    if np.dot(nn, np.array(n[t[0]]) + np.array(n[t[1]]) + np.array(n[t[2]])) < 0: t = (t[0], t[2], t[1])
                    tri.extend(t)
    return v, n, c, tri, bw

pv, pn, pc, ptri, pbw = part_mesh(keep + hand_parts)

# ---------------------------------------------------------------- bones (+ finger joints) and export
bones_out = [{"name": n, "parent": (BONE_INDEX[p] if p else -1), "pos": list(pos)} for n, p, pos in BONES]
bidx = dict(BONE_INDEX)
for (jname, parent, pos) in FINGER_BONES:
    bidx[jname] = len(bones_out); bones_out.append({"name": jname, "parent": bidx[parent], "pos": list(pos)})
def pack_weights(BWl):
    bi = []; bwf = []
    for w in BWl:
        w = sorted(w, key=lambda t: -t[1])[:4]; tot = sum(t[1] for t in w)
        bi.extend([bidx[t[0]] for t in w] + [0] * (4 - len(w))); bwf.extend([round(t[1] / tot, 4) for t in w] + [0.0] * (4 - len(w)))
    return bi, bwf
bi, bwf = pack_weights(BW); pbi, pbwf = pack_weights(pbw)
out = {
    "bones": bones_out,
    "body": {"v": [round(float(c), 5) for p in V for c in p], "n": [round(float(c), 4) for p in N for c in p],
             "vc": [round(float(c), 4) for p in VC for c in p], "tri": [int(t) for t in Fc.reshape(-1)], "bi": bi, "bw": bwf,
             "owner": [int(o) for o in owner], "owner_names": names},
    "parts": {"v": [round(float(c), 5) for p in pv for c in p], "n": [round(float(c), 4) for p in pn for c in p],
              "vc": [round(float(c), 4) for p in pc for c in p], "tri": [int(t) for t in ptri], "bi": pbi, "bw": pbwf},
}
out["bones"] = [{"name": b["name"], "parent": int(b["parent"]), "pos": [float(c) for c in b["pos"]]} for b in out["bones"]]
out["body"]["bw"] = [float(w) for w in out["body"]["bw"]]; out["parts"]["bw"] = [float(w) for w in out["parts"]["bw"]]
out["body"]["bi"] = [int(i) for i in out["body"]["bi"]]; out["parts"]["bi"] = [int(i) for i in out["parts"]["bi"]]
with open(os.path.join(REPO_ROOT, "model", "body_v2.json"), "w") as fh: json.dump(out, fh, separators=(",", ":"))
print(f"wrote body_v2.json: body {len(V)} verts / {len(Fc)} tris, parts {len(pv)} verts, bones {len(bones_out)}")
