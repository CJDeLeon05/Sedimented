"""Model rebuild, steps one and two: ONE watertight body from a signed distance field, decimated to a game
budget, with planned UV islands.

- body field: torso, neck, skirt (with scalloped tiers), overskirt, sash, both sleeves -> one mesh
- hair field (from build_model.py) meshed separately at a finer voxel so the lock and bun stay crisp
- hands with jointed fingers (a knuckle bone each); the other hard-edged pieces kept from the generator
- decimation with Open3D (quadric), then cylindrical UV islands per region, packed into one 4K layout:
    skirt+overskirt+sash  around the vertical axis   (seam at the back)
    torso+neck            around the vertical axis   (seam at the back)
    each sleeve           around its own arm axis
    hair                  around the head axis
  the face keeps its projected rect; solid parts use flat-colour rects (as before)

Outputs: model/sedimented_model_v2.json (same format the Unity importer reads, plus "vc" preview colours),
         model/uv_layout_v2.png (the islands over a checker, for inspection)
Nothing here touches the shipping pipeline.
"""
import json, math, os, time
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
VOXEL_BODY = 0.008
VOXEL_HAIR = 0.0055
TRIS_BODY = 46000
TRIS_HAIR = 14000          # the strand grooves, the locks and the hood's edges need the detail

# ---------------------------------------------------------------- reuse the generator's sprites, profiles, rig and hair field
src = open(os.path.join(HERE, "build_model.py"), encoding="utf-8").read()
cut = src.index("# ----------------------------------------------------------------------------- atlas packing")
t0 = time.time()
exec(compile(src[:cut], "build_model.py(partial)", "exec"))
print(f"generator definitions loaded in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- fields
def skirt_relief_v2(th, yy, r):
    """Not a clean bell: the regular folds plus irregular bulges of varying depth, and bigger, uneven ruffle tiers."""
    f = smooth((Y(183) - yy) / (Y(183) - Y(300)))
    base = skirt_relief(th, yy, r) - 0.018 * f * np.cos(18 * th + 0.3)          # drop the even 18-fold ripple
    lumps = 0.030 * f * (np.sin(5.0 * th + 1.1) + 0.6 * np.sin(9.0 * th + 2.3 + 3.0 * yy) + 0.45 * np.sin(14.0 * th - 1.7 * yy + 0.4))
    creases = -0.048 * crease_field(th) * smooth((Y(235) - yy) / 0.25) * smooth((yy - Y(332)) / 0.03)   # grooves from below the drape to the flounce
    # the hem is pleated: a small frill (rows 300-332) and the main pleated flounce (332-368), both as sharp
    # triangle-wave pleats around the skirt, each band stitched on under a ridge
    tri = lambda k, ph: 2 * np.abs((((k * th + ph) / (2 * math.pi)) % 1.0) - 0.5) - 0.5     # -0.5..0.5, sharp
    # the frills are separate thin sheets (see frill_field); the solid skirt only carries their stitch ridges
    pleats = 0
    ridge = 0.010 * np.exp(-((yy - Y(332)) / 0.010) ** 2) + 0.008 * np.exp(-((yy - Y(301)) / 0.010) ** 2)
    under_drape = smooth((yy - Y(252)) / 0.03)                                   # the drape covers the skirt above its hem
    return (base + lumps) * (1 - 0.85 * under_drape) + pleats + ridge + creases

def lathe_sdf(profile, X, Y_, Z, relief=None):
    prof = sorted(profile, key=lambda r: r[0])
    ys = np.array([r[0] for r in prof], np.float32)
    a = np.interp(Y_, ys, [r[1] for r in prof]); zf = np.interp(Y_, ys, [r[2] for r in prof])
    zb = np.interp(Y_, ys, [r[3] for r in prof]); cz = np.interp(Y_, ys, [r[4] for r in prof])
    dz = Z - cz; th = np.arctan2(X, -dz); sn, cs = np.sin(th), np.cos(th)
    b = np.where(-cs > 0, zf, zb)
    R = 1.0 / np.sqrt((sn / np.maximum(a, 1e-3)) ** 2 + (cs / np.maximum(b, 1e-3)) ** 2)
    if relief is not None: R = np.maximum(R + relief(th, Y_, R), 0.005)
    d = np.sqrt(X * X + dz * dz) - R
    d = np.maximum(d, ys[0] - Y_); d = np.maximum(d, Y_ - ys[-1])
    return d.astype(np.float32)

def frill_radius(th, t, y_top, k, phase, amp, flare, wobble=0.0):
    """Radius of a frill sheet at angle th and hang t (0 at the stitch, 1 at the hem): the skirt's radius at the stitch
    line, flaring outward as it hangs, with k box pleats whose amplitude grows from a quarter at the stitch to `amp` at the hem."""
    prof = sorted(skirt_profile); ys = [r[0] for r in prof]
    a = float(np.interp(y_top, ys, [r[1] for r in prof])); zf = float(np.interp(y_top, ys, [r[2] for r in prof])); zb = float(np.interp(y_top, ys, [r[3] for r in prof]))
    sn, cs = np.sin(th), np.cos(th); b = np.where(-cs > 0, zf, zb)
    R0 = 1.0 / np.sqrt((sn / max(a, 1e-3)) ** 2 + (cs / np.maximum(b, 1e-3)) ** 2) + 0.004      # just outside the skirt at the stitch
    tri = 2 * np.abs((((k * th + phase) / (2 * np.pi)) % 1.0) - 0.5) - 0.5                       # -0.5..0.5 sharp pleats
    spread = t ** 2.2                                                                            # hangs straight, then curves out toward the floor
    return R0 + flare * spread + amp * (0.25 + 0.75 * spread) * tri * (1 + wobble * np.sin(3 * th + 1))
def frill_field(X, Y_, Z, y_top, y_bot, k, phase, amp, flare, thickness=0.014, wobble=0.0, meet=None):
    """A frill: a thin sheet of cloth stitched to the skirt along y_top, hanging to a zigzag hem at y_bot (see
    frill_radius); there is air under it. meet = (y_top_above, k, phase, amp, flare, wobble) of the sheet stitched
    above this one: this sheet's top then takes that sheet's hem radius, pleats included, and blends into its own
    shape over the first fifth of its hang, so the two layers meet at the seam all the way round."""
    th = np.arctan2(X, -Z)
    t = np.clip((y_top - Y_) / max(1e-6, (y_top - y_bot)), 0, 1)                                  # 0 at the stitch, 1 at the hem
    tri = 2 * np.abs((((k * th + phase) / (2 * np.pi)) % 1.0) - 0.5) - 0.5                       # -0.5..0.5 sharp pleats (for the hem)
    R = frill_radius(th, t, y_top, k, phase, amp, flare, wobble)
    if meet is not None:
        Rm = frill_radius(th, 1.0, *meet); R = R + (Rm - frill_radius(th, 0.0, y_top, k, phase, amp, flare, wobble)) * (1 - smooth(t / 0.2))
    rho = np.sqrt(X * X + Z * Z)
    sheet = np.abs(rho - R) - thickness / 2
    hem = y_bot + 0.018 * (0.5 - tri)                                                            # the troughs hang lower: a zigzag edge
    sheet = np.maximum(sheet, hem - Y_); sheet = np.maximum(sheet, Y_ - y_top)
    return sheet.astype(np.float32)

def sd_cone_chain(X, Y_, Z, pts, radii):
    d = None
    for (p0, r0), (p1, r1) in zip(zip(pts, radii), zip(pts[1:], radii[1:])):
        c = sd_capsule(X, Y_, Z, p0, p1, r0, r1); d = c if d is None else np.minimum(d, c)
    return d

def bent_axis(A, B, droop, n=9):
    """A sagging axis from A toward B, the same LENGTH as the straight run A-B (the sag bends it, never lengthens it)."""
    A = np.array(A, np.float32); B = np.array(B, np.float32); droop = np.array(droop, np.float32)
    L = float(np.linalg.norm(B - A))
    if not np.any(droop): return [A + (B - A) * t for t in np.linspace(0, 1, n)]
    dense = np.array([A + (B - A) * t + droop * float(smooth(t)) ** 2 for t in np.linspace(0, 1, 200)])
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    targets = np.linspace(0, min(L, cum[-1]), n)
    return [np.array([np.interp(t, cum, dense[:, k]) for k in range(3)], np.float32) for t in targets]

NECK_A = np.array([0, 1.95, 0.06], np.float32); NECK_B = np.array([0, 2.30, 0.06], np.float32)
# the hanging cuff: a small sag plus a TILTED rim cut, so the top of the opening stays at the wrist and the
# bottom hangs on past it (the hand leaves through the top of the opening, as in the sprite)
# the hanging cuff: the cone's own axis sags away below the wrist and its rim is at the sagged end, so the
# wrist stays at the TOP of the opening and the cloth below hangs free of the hand
SAG = {"R": (0.0, 0.0, 0.0), "L": (0.02, -0.22, 0.06)}
CUT_TILT = {"R": 0.0, "L": 0.0}
def cut_normal(tag, ax): return unit(ax + np.array([0, CUT_TILT[tag], 0], np.float32))
ARMS = {"R": (np.array(SH_R, np.float32), np.array(EL_R, np.float32), np.array(WR_R, np.float32), UA_R, LA_R, HA_R),
        "L": (np.array(SH_L, np.float32), np.array(EL_L, np.float32), np.array(WR_L, np.float32), UA_L, LA_L, HA_L)}

# the two hem sheets: (y_top, y_bot, k, phase, amp, flare, thickness, wobble). The small tier hangs half a row past
# the flounce's top (its hem used to stop two rows short, leaving bare skirt and air under its pleats), and the
# flounce's top is shaped to the tier's hem (FRILL1_MEET), so the seam at row 332 is closed all the way round.
FRILL1 = (Y(302), Y(332.5), 22, 1.2, 0.045, 0.08, 0.014, 0.25)
FRILL2 = (Y(333), Y(369), 28, 0.3, 0.070, 0.16, 0.014, 0.3)
FRILL1_MEET = (FRILL1[0], FRILL1[2], FRILL1[3], FRILL1[4], FRILL1[5], FRILL1[7])
def body_fields(X, Y_, Z):
    f = {}
    f["skirt"] = lathe_sdf(skirt_profile, X, Y_, Z, relief=skirt_relief_v2)
    f["skirt"] = np.maximum(f["skirt"], Y(352) - Y_)                                               # the solid skirt ends under the main frill's top
    # the tiers on the sprite's rows: each hangs almost straight, then curves outward near its hem so the
    # flounce lies out flatter over the floor (a trumpet foot) instead of dropping straight down
    f["frill"] = np.minimum(frill_field(X, Y_, Z, *FRILL1), frill_field(X, Y_, Z, *FRILL2, meet=FRILL1_MEET))
    f["torso"] = lathe_sdf(torso_profile, X, Y_, Z, relief=torso_relief)
    f["neck"] = sd_capsule(X, Y_, Z, NECK_A, NECK_B, 0.075, 0.075)
    # the drape, sculpted like the sprite: three rolled swags across the back, each sagging at the centre and
    # rolling out as a thick fold; two loose panels at the front that taper to hanging points
    def drape_relief(th, yy, r):                      # th: 0 at the back
        back = np.clip(np.cos(th), 0, None) ** 1.2
        rolls = 0
        for y0, amp in ((Y(212), 0.075), (Y(240), 0.085), (Y(268), 0.07)):
            yc = y0 - 0.05 * np.cos(th) ** 2                # the swag sags at the centre back
            rolls = rolls + amp * np.exp(-((yy - yc) / 0.045) ** 2) * (0.35 + 0.65 * back)
        gather = 0.012 * np.cos(7 * th + 1.0) * smooth((Y(195) - yy) / 0.3)
        # gathers converging on the knot at the centre front (th = pi there): ridges that tighten upward
        front = np.clip(-np.cos(th), 0, None)
        pull = 0.018 * front * np.cos(11 * (th - np.pi) * (0.6 + 1.2 * smooth((yy - Y(250)) / 0.3))) * smooth((yy - Y(250)) / 0.25)
        return rolls + gather + pull
    over = lathe_sdf(over_profile, X, Y_, Z, relief=drape_relief)
    shell = np.abs(over) - 0.022                                          # thick cloth
    rh = np.maximum(np.sqrt(X * X + Z * Z), 1e-6); phi = np.arccos(np.clip(Z / rh, -1, 1))   # 0 straight ahead
    fall = np.clip((Y(190) - Y_) / (Y(190) - Y(250)), 0, 1)
    opening = 0.04 + 0.70 * fall ** 0.7                                   # closed under the knot, wide at the hem
    shell = np.maximum(shell, (opening - phi) * 0.35)
    # hem: the front panels hang to a point at their inner edge and rise toward the sides; the back swags
    # end in a scalloped edge that sags at the centre
    side = smooth((phi - opening) / 0.5)                                  # 0 at the panel's inner edge, 1 a little way round
    hem = Y(249) - 0.03 * (1 - side) + 0.02 * np.abs(np.sin(4.5 * phi + 0.3)) - 0.02 * np.cos(phi) ** 2 * smooth((phi - 2.0) / 0.6)
    f["overskirt"] = np.maximum(shell, hem - Y_).astype(np.float32)
    # the sash: a band whose two halves sag toward the centre front and meet UNDER the knot; the knot (a flattened
    # pillow) is blended into the band so the two read as one piece of cloth
    _sp_ext = [_sash_row(Y(168), 0.010), _sash_row(Y(178), 0.010), _sash_row(Y(187), 0.018), _sash_row(Y(197), 0.012), _sash_row(Y(210), 0.012)]
    sash = lathe_sdf(_sp_ext, X, Y_, Z, relief=lambda th, yy, r: 0.004 * np.cos(16 * th))
    th_s = np.arctan2(X, -Z); front_s = np.clip(-np.cos(th_s), 0, None) ** 2
    yc = (Y(178) + Y(197)) / 2 - 0.048 * front_s                   # the band's centre line sags at the front, to the knot
    hh = (Y(178) - Y(197)) / 2 * (1 - 0.30 * front_s)              # and the band gathers narrower as it enters the knot
    band = np.maximum(np.abs(sash) - 0.014, np.abs(Y_ - yc) - hh)
    ka, kb, kc_ = 0.072, 0.046, 0.032
    q = np.sqrt(((X - knot[0]) / ka) ** 2 + ((Y_ - knot[1]) / kb) ** 2 + ((Z - knot[2]) / kc_) ** 2)
    knot_sd = (q - 1.0) * kc_
    f["sash"] = smin(band, knot_sd, 0.03).astype(np.float32)
    for tag, (SH, EL, WR, *_rest) in ARMS.items():
        pts = [SH + (EL - SH) * t for t, _ in puff]; rad = [r for _, r in puff]
        f["upper_" + tag] = sd_cone_chain(X, Y_, Z, pts, rad)
        end = EL + (WR - EL) * 0.97
        axis = bent_axis(EL, end, SAG[tag], n=13)
        ts = np.linspace(0, 1, len(axis)); rad = np.interp(ts, [t for t, _ in fore], [r for _, r in fore])
        outer = sd_cone_chain(X, Y_, Z, axis, list(rad)); inner = sd_cone_chain(X, Y_, Z, axis[1:], list(rad[1:] - 0.014))
        cone = np.maximum(outer, -inner)
        rim_c = axis[-1]; rim_ax = unit(axis[-1] - axis[-2])                 # open end: the plane through the sagged rim
        along = (X - rim_c[0]) * rim_ax[0] + (Y_ - rim_c[1]) * rim_ax[1] + (Z - rim_c[2]) * rim_ax[2]
        f["fore_" + tag] = np.maximum(cone, along).astype(np.float32)
    d = smin(f["skirt"], f["torso"], 0.04); d = smin(d, f["neck"], 0.03)
    d = np.minimum(d, f["frill"])
    for tag in ("R", "L"):
        d = smin(d, f["upper_" + tag], 0.035); d = np.minimum(d, f["fore_" + tag])
    d = np.minimum(d, f["overskirt"]); d = np.minimum(d, f["sash"])
    return d.astype(np.float32), f

def mesh_field(field_fn, lo, hi, voxel, chunk=24):
    from skimage.measure import marching_cubes
    lo = np.array(lo, np.float32); hi = np.array(hi, np.float32)
    xs = np.arange(lo[0], hi[0], voxel); ys = np.arange(lo[1], hi[1], voxel); zs = np.arange(lo[2], hi[2], voxel)
    F = np.empty((len(xs), len(ys), len(zs)), np.float32)
    for j0 in range(0, len(ys), chunk):
        X, Y_, Z = np.meshgrid(xs, ys[j0:j0 + chunk], zs, indexing="ij")
        F[:, j0:j0 + chunk, :] = field_fn(X, Y_, Z)
    verts, faces, _, _ = marching_cubes(F, level=0.0, spacing=(voxel, voxel, voxel))
    return (verts + lo).astype(np.float32), faces.astype(np.int64)

def decimate(verts, faces, target):
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts.astype(np.float64)), o3d.utility.Vector3iVector(faces))
    m = m.simplify_quadric_decimation(target_number_of_triangles=target)
    m.remove_degenerate_triangles(); m.remove_duplicated_vertices(); m.remove_unreferenced_vertices()
    m = m.filter_smooth_taubin(number_of_iterations=2)
    m.compute_vertex_normals()
    return np.asarray(m.vertices, np.float32), np.asarray(m.triangles, np.int64), np.asarray(m.vertex_normals, np.float32)

t0 = time.time()
bv, bf = mesh_field(lambda X, Y_, Z: body_fields(X, Y_, Z)[0], (-0.95, -0.02, -0.95), (0.95, 2.40, 0.95), VOXEL_BODY)
print(f"body meshed: {len(bf)} tris in {time.time() - t0:.0f} s"); t0 = time.time()
hv, hf = mesh_field(hair_field, (-0.42, 1.95, -0.40), (0.42, 2.95, 0.42), VOXEL_HAIR)
print(f"hair meshed: {len(hf)} tris in {time.time() - t0:.0f} s"); t0 = time.time()
bv, bf, bn = decimate(bv, bf, TRIS_BODY); hv, hf, hn = decimate(hv, hf, TRIS_HAIR)
print(f"decimated: body {len(bf)} tris, hair {len(hf)} tris in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- ownership, weights
_, comp = body_fields(bv[:, 0], bv[:, 1], bv[:, 2])
names = list(comp.keys()); owner = np.argmin(np.stack([comp[n] for n in names], 0), 0)
w_skirt = chain_weights([(HIPS, 1.40), (SK1, 1.05), (SK2, 0.62), (SK3, 0.22)])
w_torso = chain_weights([(HIPS, 1.48), (SPINE, 1.65), (CHEST, 1.85), (NECK, 2.05)])
w_neck = chain_weights([(CHEST, 1.9), (NECK, 2.05), (HEAD, 2.25)])
def arm_weights(P, tag, upper):
    SH, EL, WR, ua, la, ha = ARMS[tag]
    A, B = (SH, EL) if upper else (EL, WR)
    t = float(np.clip(np.dot(P - A, B - A) / max(1e-6, float(np.dot(B - A, B - A))), 0, 1))
    b0, b1 = (ua, la) if upper else (la, ha)
    if t < 0.8: return [(b0, 1.0)]
    f = min(1.0, (t - 0.8) / 0.2 * 0.6); return [(b0, 1 - f), (b1, f)]
BW = []
for i in range(len(bv)):
    P = bv[i]; n = names[owner[i]]
    if n in ("skirt", "overskirt", "sash", "frill"): BW.append(w_skirt(P, None, 0, 0))
    elif n == "torso": BW.append(w_torso(P, None, 0, 0))
    elif n == "neck": BW.append(w_neck(P, None, 0, 0))
    else: BW.append(arm_weights(P, n[-1], n.startswith("upper")))
HBW = [hair_weights(P) for P in hv]

# ---------------------------------------------------------------- UV islands
ATLAS = 4096
rects = {}   # name -> (x, y, w, h) in atlas pixels
def place(name, x, y, w, h): rects[name] = (x, y, w, h)
place("skirt", 48, 16, 2496, 1400)        # u around, v up: 2.5 m circumference x 1.4 m height; 48 px seam gutter on its left (build_texture WRAP)
# the draped layer and the sash get their own islands (they lie over the skirt); both are cylindrical with the seam at
# the back. Seam-split triangles reach ~22 px (overskirt) / ~58 px (sash) past their island, so the islands sit clear of the
# skirt island by its 48 px gutter plus their own (32 / 64, build_texture WRAP), and the sash's gutter ends at the atlas edge
place("overskirt", 2632, 16, 1408, 700)
place("sash", 2656, 740, 1376, 120)
place("torso", 56, 1440, 992, 560)        # 40 px seam gutter both sides: its back-seam triangles reach ~39 px
place("sleeve_R", 1100, 1440, 928, 560)   # ends 2040 incl. gutter: just short of the hair gutter (2300 - HAIR_WRAP)
place("hair", 2300, 1440, 1024, 560)        # 276 px free on its left, 772 on its right: room for the seam wrap (HAIR_WRAP)
HAIR_WRAP = 256                               # the hair's seam gutter, both sides (the other cylindrical islands get 12)
place("sleeve_L", 2104, 2016, 960, 560)
place("face", 16, 2016, 768, 512)         # the projected face, as before
place("fan", 800, 2016, 400, 692)         # fan crop rect (same size the generator uses at 4x)
for i, key in enumerate(SOLIDS): place("solid:" + key, 16 + (i % 12) * 330, 2740 + (i // 12) * 330, 320, 320)
place("fanleaf", 1230, 2016, 400, 400); place("ribbon", 1650, 2016, 64, 400)
place("lock", 1730, 2016, 360, 540)       # the two locks: u across the lock, v down it (strands run along it)

def rect_uv(name, u, v):
    x, y, w, h = rects[name]
    return [(x + u * w) / ATLAS, 1.0 - (y + (1.0 - v) * h) / ATLAS]

SKIRT_TOP = Y(179); TORSO_TOP = 2.32; HAIR_LO, HAIR_HI = 1.95, 2.95
def body_uv(P, n):
    x, y, z = float(P[0]), float(P[1]), float(P[2])
    if n in ("skirt", "frill"):
        th = (math.atan2(x, z) + math.pi) / (2 * math.pi)           # theta = 0 at the back: the island's edges meet behind her
        return rect_uv("skirt", th, np.clip(y / SKIRT_TOP, 0, 1))
    if n == "overskirt":
        th = (math.atan2(x, z) + math.pi) / (2 * math.pi)
        return rect_uv("overskirt", th, np.clip((y - Y(312)) / (Y(182) - Y(312)), 0, 1))
    if n == "sash":
        th = (math.atan2(x, z) + math.pi) / (2 * math.pi)
        return rect_uv("sash", th, np.clip((y - Y(208)) / (Y(170) - Y(208)), 0, 1))
    if n == "neck":
        return rect_uv("solid:skin", float(np.clip((y - 1.95) / 0.35, 0.05, 0.95)), 0.5)      # cream, a shade lighter toward the jaw
    if n == "torso":
        th = (math.atan2(x, (z - 0.08)) + math.pi) / (2 * math.pi)
        return rect_uv("torso", th, np.clip((y - Y(190)) / (TORSO_TOP - Y(190)), 0, 1))
    SH, EL, WR, *_ = ARMS[n[-1]]
    A, B = (SH, EL) if n.startswith("upper") else (EL, WR)
    ax = (B - A) / np.linalg.norm(B - A); u0 = unit(np.cross(ax, (0, 1, 0))); v0 = np.cross(ax, u0)
    rel = np.array(P) - A; t = float(np.dot(rel, ax) / np.linalg.norm(B - A))
    th = (math.atan2(float(np.dot(rel, v0)), float(np.dot(rel, u0))) + math.pi) / (2 * math.pi)
    # upper arm in the left half of the sleeve rect, forearm in the right half
    if n.startswith("upper"): return rect_uv("sleeve_" + n[-1], th * 0.5, np.clip(t, 0, 1))
    return rect_uv("sleeve_" + n[-1], 0.5 + th * 0.5, np.clip(t, 0, 1))
def hair_uv2(P):
    # raw theta round the head's axis; the crown pinch (hair_pinch) is applied AFTER the seam split, so that a
    # triangle straddling the back seam is unwrapped on the raw angle (a jump of ~1) and not on the pinched one
    th = (math.atan2(float(P[0]), (float(P[2]) - HAIR_C[2])) + math.pi) / (2 * math.pi)
    return rect_uv("hair", th, np.clip((float(P[1]) - HAIR_LO) / (HAIR_HI - HAIR_LO), 0, 1))
def hair_pinch(verts, uvs, extra):
    """Pinch the hair island's u towards the middle near the head's axis (the pole of the cylindrical mapping),
    so the triangles round the crown do not each span the whole island. Works on the unwrapped u (which may lie
    just outside the island after split_seam), so seam triangles pinch to the same place from both sides."""
    x, y, w, h = rects["hair"]
    for i, n in enumerate(extra):
        if n != "hair": continue
        P = verts[i]; th = (uvs[i][0] * ATLAS - x) / w
        r_axis = math.hypot(float(P[0]), float(P[2]) - HAIR_C[2])
        th = 0.5 + (th - 0.5) * float(smooth((r_axis - 0.03) / 0.10))
        uvs[i][0] = (x + th * w) / ATLAS
    return uvs

# a cylindrical seam: triangles that straddle theta = 0/1 need duplicated vertices on one side
def split_seam(verts, faces, normals, uvs, weights, extra):
    uvs = [list(u) for u in uvs]; verts = list(map(list, verts)); normals = list(map(list, normals)); weights = list(weights); extra = list(extra)
    faces = [list(f) for f in faces]
    cache = {}
    for f in faces:
        us = [uvs[i][0] for i in f]
        rw = rects[extra[f[0]]][2] / ATLAS if isinstance(extra[f[0]], str) and extra[f[0]] in rects else 0
        # a straddle shows as a jump of more than a third of the island's own width
        if rw > 0 and (max(us) - min(us)) > 0.25 * rw:
            # duplicate the vertices on the "high u" side with u shifted down by the rect width
            hi = [i for i in f if uvs[i][0] > (min(us) + max(us)) / 2]
            # ...but only when that makes the triangle narrower in u: a wide triangle near the hair's crown
            # (the pole of the mapping) is not a straddle, and shifting it would send it into the next island
            shifted = [uvs[i][0] - rw if i in hi else uvs[i][0] for i in f]
            if (max(shifted) - min(shifted)) >= (max(us) - min(us)): continue
            for k in range(3):
                i = f[k]
                if i in hi:
                    key = (i, "wrap")
                    if key not in cache:
                        cache[key] = len(verts)
                        verts.append(list(verts[i])); normals.append(list(normals[i])); weights.append(weights[i]); extra.append(extra[i])
                        w = rects[extra[i]][2] / ATLAS if isinstance(extra[i], str) and extra[i] in rects else 0
                        uvs.append([uvs[i][0] - w, uvs[i][1]])
                    f[k] = cache[key]
    return np.array(verts, np.float32), np.array(faces, np.int64), np.array(normals, np.float32), uvs, weights, extra

rect_of = {"skirt": "skirt", "frill": "skirt", "overskirt": "overskirt", "sash": "sash", "torso": "torso", "neck": "solid:skin",
           "upper_R": "sleeve_R", "fore_R": "sleeve_R", "upper_L": "sleeve_L", "fore_L": "sleeve_L"}
# each triangle belongs to ONE region (the one owning its centroid); corners on a region boundary are duplicated
# so no triangle ever spans two islands
cent = bv[bf].mean(axis=1)
_, ccomp = body_fields(cent[:, 0], cent[:, 1], cent[:, 2])
tri_owner = np.argmin(np.stack([ccomp[n] for n in names], 0), 0)
key_index = {}; nv2 = []; nn2 = []; uv2 = []; bw2 = []; own2 = []; faces2 = []
for t in range(len(bf)):
    region = names[tri_owner[t]]; corners = []
    for vi in bf[t]:
        key = (int(vi), region)
        if key not in key_index:
            key_index[key] = len(nv2)
            nv2.append(bv[vi]); nn2.append(bn[vi]); uv2.append(body_uv(bv[vi], region)); own2.append(rect_of[region])
            P = bv[vi]
            if region in ("skirt", "overskirt", "sash", "frill"): bw2.append(w_skirt(P, None, 0, 0))
            elif region == "torso": bw2.append(w_torso(P, None, 0, 0))
            elif region == "neck": bw2.append(w_neck(P, None, 0, 0))
            else: bw2.append(arm_weights(P, region[-1], region.startswith("upper")))
        corners.append(key_index[key])
    faces2.append(corners)
bv, bf, bn, buv, BW, bown = np.array(nv2, np.float32), np.array(faces2, np.int64), np.array(nn2, np.float32), uv2, bw2, own2
bv, bf, bn, buv, BW, bown = split_seam(bv, bf, bn, buv, BW, bown)
# the locks get their own island (their texture runs along them, not round the head)
_LD, _LS, _LT = lock_coords(hv[:, 0], hv[:, 1], hv[:, 2])
_HD = sd_ellipsoid(hv[:, 0], hv[:, 1], hv[:, 2], HAIR_C, HAIR_R)
is_lock = (_LD < 0.015) & (_HD > 0.012)                 # on a lock, clear of the head's shell
huv = [hair_uv2(P) for P in hv]
huv_lock = [rect_uv("lock", float(np.clip(_LS[i], 0, 1)), float(np.clip(1 - _LT[i], 0, 1))) for i in range(len(hv))]
def split_rects(verts, faces, normals, uv_a, uv_b, in_b, weights, name_a, name_b):
    """Each triangle takes island A or island B (B when at least two of its corners lie in B); a corner used by
    both islands is duplicated, so no triangle spans two islands."""
    verts = list(map(list, verts)); normals = list(map(list, normals)); weights = list(weights)
    uvs = [list(u) for u in uv_a]; extra = [name_a] * len(verts); faces = [list(f) for f in faces]; alt = {}
    for f in faces:
        if sum(1 for i in f if in_b[i]) < 2: continue
        for k in range(3):
            i = f[k]
            if i not in alt:
                alt[i] = len(verts); verts.append(list(verts[i])); normals.append(list(normals[i])); weights.append(weights[i]); uvs.append(list(uv_b[i])); extra.append(name_b)
            f[k] = alt[i]
    return np.array(verts, np.float32), np.array(faces, np.int64), np.array(normals, np.float32), uvs, weights, extra
hv, hf, hn, huv, HBW, HEX = split_rects(hv, hf, hn, huv, huv_lock, is_lock, HBW, "hair", "lock")
print(f"lock island: {int(is_lock.sum())} verts")
hv, hf, hn, huv, HBW, HEX = split_seam(hv, hf, hn, huv, HBW, HEX)
huv = hair_pinch(hv, huv, HEX)
print(f"seams split: body {len(bv)} verts, hair {len(hv)} verts")

# ---------------------------------------------------------------- hands with jointed fingers, cuff lace seated in the rim, kept parts
hand_parts = []; FINGER_BONES = []; HAND_MESHES = []
def sd_ellip_axes(X, Y_, Z, c, ax, up, r_along, r_side, r_thick):
    """Ellipsoid with its long axis along `ax`, thin axis along `up`."""
    ax = unit(ax); up = unit(up - ax * np.dot(up, ax)); sd = np.cross(ax, up)
    dx = X - c[0]; dy = Y_ - c[1]; dz = Z - c[2]
    a = dx * ax[0] + dy * ax[1] + dz * ax[2]; b = dx * sd[0] + dy * sd[1] + dz * sd[2]; t = dx * up[0] + dy * up[1] + dz * up[2]
    q = np.sqrt((a / r_along) ** 2 + (b / r_side) ** 2 + (t / r_thick) ** 2)
    return (q - 1.0) * min(r_along, r_side, r_thick)

def smooth_hand(tag, bone_name, wrist, palm_dir, palm_normal, spread, lengths, curl_dir, colour="bone", thumb=None, curl_k=0.55):
    """One blended field: a flat palm, five two-segment fingers that curl at a knuckle, optional thumb.
    Returns a mesh (verts, faces, normals) plus per-vertex bone names and a 0..1 'reach' for the colour gradient."""
    wrist = np.array(wrist, np.float32); palm_dir = unit(palm_dir); palm_normal = unit(palm_normal)
    side = unit(np.cross(palm_normal, palm_dir)); curl = unit(curl_dir)
    palm_c = wrist + palm_dir * 0.065; palm_end = wrist + palm_dir * 0.12
    chains = []   # (base, mid, tip, joint name)
    for k, (sx, L) in enumerate(zip(spread, lengths)):
        base = palm_end - palm_dir * 0.03 + side * sx
        d = unit(palm_dir + side * (sx * 2.2)); L = (L + 0.05) * 0.8
        mid = base + d * (L * 0.55); d2 = unit(d + curl * curl_k); tip = mid + d2 * (L * 0.45)
        jname = f"Finger_{tag}{k}"; FINGER_BONES.append((jname, bone_name, tuple(map(float, mid))))
        chains.append((base, mid, tip, jname))
    def field(X, Y_, Z):
        d = sd_ellip_axes(X, Y_, Z, palm_c, palm_dir, palm_normal, 0.068, 0.052, 0.022)
        d = smin(d, sd_capsule(X, Y_, Z, wrist - palm_dir * 0.02, wrist + palm_dir * 0.03, 0.028, 0.03), 0.02)   # the wrist
        for (base, mid, tip, _) in chains:
            fseg = smin(sd_capsule(X, Y_, Z, base, mid, 0.014, 0.011), sd_capsule(X, Y_, Z, mid, tip, 0.011, 0.0025), 0.010)
            d = smin(d, fseg, 0.014)
        if thumb is not None:
            tb, tm, tt = thumb
            d = smin(d, smin(sd_capsule(X, Y_, Z, tb, tm, 0.015, 0.012), sd_capsule(X, Y_, Z, tm, tt, 0.012, 0.003), 0.010), 0.016)
        return d
    allpts = [wrist, palm_end] + [c[2] for c in chains] + ([thumb[2]] if thumb is not None else [])
    lo = np.min(allpts, axis=0) - 0.05; hi = np.max(allpts, axis=0) + 0.05
    v, f, n = sdf_mesh(field, lo, hi, 0.0035)
    v, f, n = decimate(v, f, 3200)
    # weights: a vertex past a knuckle (closer to the second segment than the first) belongs to that finger's joint
    bones = []; reach = []
    for P in v:
        best = bone_name; bestd = 1e9
        for (base, mid, tip, jname) in chains:
            d1 = np.linalg.norm(np.cross(P - base, mid - base)) / max(1e-6, np.linalg.norm(mid - base)) if np.dot(P - base, mid - base) > 0 else 1e9
            d2 = np.linalg.norm(np.cross(P - mid, tip - mid)) / max(1e-6, np.linalg.norm(tip - mid)) if np.dot(P - mid, tip - mid) > 0 else 1e9
            if d2 < d1 and d2 < 0.02 and d2 < bestd: bestd = d2; best = jname
        bones.append(best); reach.append(float(np.clip(np.dot(P - wrist, palm_dir) / 0.33, 0, 1)))
    HAND_MESHES.append((v, f, n, bones, reach, colour))

FAN_NORMAL = unit(np.array(fan_n, np.float32))                  # the leaf's front-face normal (the generator's fan_n)
FAN_SHIFT = -0.05 * FAN_NORMAL                                   # the fan is moved back behind the hand by this much
_fb = np.array(fan_base, np.float32); _fup = unit(np.array(fan_up, np.float32)); _frt = unit(np.array(fan_right, np.float32))
def _fanpt(u, r, nn): return _fb + _fup * u + _frt * r + FAN_NORMAL * nn           # (up the leaf, across it, out of its face)
# the leaf (after FAN_SHIFT) spans n = -0.117..-0.090 and the hand lies at n = -0.05; the thumb leaves the palm's
# side, passes under the pivot (no leaf there) and lies on the back face of the leaf
thumb_pts = (_fanpt(-0.060, 0.040, -0.050), _fanpt(-0.028, 0.056, -0.100), _fanpt(0.075, 0.016, -0.142))   # longer: reaches further up the back of the leaf
_pd = np.array(fan_base) - np.array(WR_R); _pd = unit(_pd - FAN_NORMAL * np.dot(_pd, FAN_NORMAL))   # along the leaf, not through it
smooth_hand("R", HA_R, WR_R, _pd, FAN_NORMAL, (-0.045, -0.015, 0.015, 0.045), (0.21, 0.26, 0.25, 0.20), -FAN_NORMAL, "bone_sed", thumb=thumb_pts, curl_k=0.40)
lap_dir = unit((0.18, -0.72, 0.68))
smooth_hand("L", HA_L, WR_L, lap_dir, unit((0.1, 0.5, 0.85)), (-0.05, -0.025, 0.0, 0.025, 0.05), (0.24, 0.30, 0.32, 0.29, 0.23), (0.0, -1.0, 0.15))
# cuff lace: a ring just inside the cone's rim, thick enough to overlap it
lace_parts = []
for tag, (SH, EL, WR, ua, la, ha) in ARMS.items():
    end = EL + (WR - EL) * 0.97; axis = bent_axis(EL, end, SAG[tag], n=13)
    nc = unit(axis[-1] - axis[-2]); c = np.array(axis[-1]) - nc * 0.006    # the rim plane of the sagged cone
    u0 = unit(np.cross(nc, (0, 1, 0))); v0 = np.cross(nc, u0)
    angs = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    ring = []
    for a in angs:
        dirv = u0 * math.cos(a) + v0 * math.sin(a)
        rs = np.linspace(0.02, 0.36, 171)
        pts = c[None, :] + rs[:, None] * dirv[None, :]
        fld = body_fields(pts[:, 0], pts[:, 1], pts[:, 2])[1]["fore_" + tag]
        hit = np.where(fld <= 0)[0]
        r_edge = rs[hit].max() if len(hit) else fore[-1][1]           # outermost point still inside the wall
        ring.append(c + dirv * (r_edge - 0.005))
    radii = [0.013 + 0.010 * abs(math.sin(9 * a)) for a in angs]
    ring.append(ring[0]); radii.append(radii[0])                        # close the loop: no missing bead at the seam
    lace_parts.append(polytube(f"CuffLace_{tag}", ring, radii, 8, single(la), "lace_purple", up_hint=nc, closed=True))
keep = [p for p in parts if p.solid is not None and not p.name.startswith(("Palm_", "Finger_", "Thumb_", "Forearm_", "CuffLace_"))]
keep += [p for p in parts if p.name.startswith("Forearm_") or p.name == "Face"]
for p in parts:
    if p.name in ("SashTail_R", "SashTail_L"): keep.append(p)

def part_mesh(plist):
    v = []; n = []; uv = []; tri = []; bw = []; vc = []; names_ = []
    for p in plist:
        base = len(v); nr, ns = p.nr, p.ns; names_.extend([p.name] * ((nr + 1) * (ns + 1)))
        if p.solid:
            x0, y0, w, h = rects["solid:" + p.solid]
            cols = np.broadcast_to(np.array(SOLIDS[p.solid][1], np.float32), p.pos.shape)
        else:
            x0, y0, w, h = rects["face"]; cols = shade(p.pos, p.nrm, p.variant)
        for i in range(nr + 1):
            for j in range(ns + 1):
                if p.solid:
                    tt = p.tube_t[i] if p.tube_t is not None else 0.5
                    uv.append([(x0 + tt * w) / ATLAS, 1.0 - (y0 + h / 2) / ATLAS])
                else:
                    uv.append([(x0 + (j / ns) * w) / ATLAS, 1.0 - (y0 + (1 - i / nr) * h) / ATLAS])
                v.append(p.pos[i, j].tolist()); n.append(p.nrm[i, j].tolist()); vc.append([float(c) for c in cols[i, j]]); bw.append(p.weight_fn(p.pos[i, j], p, i, j))
        for i in range(nr):
            for j in range(ns):
                a = base + i * (ns + 1) + j; b = a + 1; cc = a + (ns + 1); dd = cc + 1
                for t in ((a, cc, b), (b, cc, dd)):
                    A, B, C = (np.array(v[q]) for q in t)
                    nn = np.cross(B - A, C - A)
                    if np.linalg.norm(nn) < 1e-10: continue
                    if np.dot(nn, np.array(n[t[0]]) + np.array(n[t[1]]) + np.array(n[t[2]])) < 0: t = (t[0], t[2], t[1])
                    tri.extend(t)
    return v, n, uv, tri, bw, vc, names_
pv, pn, puv, ptri, pbw, pvc, pnames = part_mesh(keep + hand_parts + lace_parts)

# ---------------------------------------------------------------- preview colours for the body/hair (projection + rule, as before)
bvc = shade(bv[None], bn[None], "body")[0]
for tag in ("R", "L"):
    m = np.array([o == "sleeve_" + tag for o in bown]); bvc[m] *= 0.95
hvc = shade_hair(hv[None], hn[None])[0]

# ---------------------------------------------------------------- the fan: built by the generator; its UVs re-homed into the v2 atlas
t0 = time.time()
gen = {"__name__": "build_model_full", "__file__": os.path.join(HERE, "build_model.py")}
exec(compile(src, "build_model.py(full)", "exec"), gen)
print(f"generator ran in full in {time.time() - t0:.0f} s (fan extracted)")
gV, gN, gUV, gTRI, gBW, gplaced = gen["V"], gen["Nn"], gen["UV"], gen["TRI"], gen["BW"], gen["placed"]
v0, v1, t0_, t1_ = gen["FAN_V0"], gen["FAN_V1"], gen["FAN_T0"], gen["FAN_T1"]
gen_name = {"Fan": "fan", "FanLeaf": "fanleaf", "Ribbon": "ribbon"}
def rehome(uv):
    px, py = uv[0] * 4096, (1 - uv[1]) * 4096
    for name, (x, y, w, h) in gplaced.items():
        if x - 4 <= px <= x + w + 4 and y - 4 <= py <= y + h + 4:
            tgt = rects.get(gen_name.get(name, name))
            if tgt is None: break
            lu, lv = (px - x) / w, (py - y) / h
            X0, Y0, W, H = tgt
            return [(X0 + lu * W) / ATLAS, 1 - (Y0 + lv * H) / ATLAS]
    return [uv[0], uv[1]]
fan_v = [[float(gV[i][k]) + float(FAN_SHIFT[k]) for k in range(3)] for i in range(v0, v1)]; fan_n = [gN[i] for i in range(v0, v1)]
fan_uv = [rehome(gUV[i]) for i in range(v0, v1)]; fan_bw = [gBW[i] for i in range(v0, v1)]
fan_tri = [t - v0 for t in gTRI[t0_:t1_]]
fan_vc = [[0.45, 0.3, 0.45]] * len(fan_v)
print(f"fan: {len(fan_v)} verts, {len(fan_tri)//3} tris")

# ---------------------------------------------------------------- bones and export
bones_out = [{"name": n, "parent": (BONE_INDEX[p] if p else -1), "pos": [float(c) for c in pos]} for n, p, pos in BONES]
for b in bones_out:
    if b["name"] in ("Fan", "Streamer_1", "Streamer_2"): b["pos"] = [b["pos"][k] + float(FAN_SHIFT[k]) for k in range(3)]   # the fan's bones go with it
bidx = dict(BONE_INDEX)
for (jname, parent, pos) in FINGER_BONES:
    bidx[jname] = len(bones_out); bones_out.append({"name": jname, "parent": bidx[parent], "pos": list(pos)})
def pack(BWl):
    bi = []; bwf = []
    for w in BWl:
        w = sorted(w, key=lambda t: -t[1])[:4]; tot = sum(t[1] for t in w)
        bi.extend([int(bidx[t[0]]) for t in w] + [0] * (4 - len(w))); bwf.extend([round(float(t[1] / tot), 4) for t in w] + [0.0] * (4 - len(w)))
    return bi, bwf

def merge(*meshes):
    V = []; N = []; UV = []; TRI = []; BWm = []; VC = []; SEC = []; PART = []
    for (v, n, uv, tri, bw, vc, sec, part) in meshes:
        base = len(V)
        V.extend(map(list, v)); N.extend(map(list, n)); UV.extend(map(list, uv)); BWm.extend(bw); VC.extend(map(list, vc)); SEC.extend([sec] * len(v))
        PART.extend([part] * len(v) if isinstance(part, str) else list(part))
        TRI.extend(int(base + t) for t in np.asarray(tri).reshape(-1))
    return V, N, UV, TRI, BWm, VC, SEC, PART
# the body's vertices named by the region that owns them (the same rule that picks each triangle's island)
_REGION_NAME = {"skirt": "Skirt", "frill": "Frill", "overskirt": "Overskirt", "sash": "Sash", "torso": "Torso", "neck": "Neck",
                "upper_R": "UpperArm_R", "fore_R": "Forearm_R", "upper_L": "UpperArm_L", "fore_L": "Forearm_L"}
_, _vcomp = body_fields(bv[:, 0], bv[:, 1], bv[:, 2])
bpart = [_REGION_NAME.get(names[i], names[i]) for i in np.argmin(np.stack([_vcomp[n] for n in names], 0), 0)]
hpart = ["Lock" if e == "lock" else "Hair" for e in HEX]
hand_meshes = []
for (v, f, n, bones, reach, colour) in HAND_MESHES:
    x0, y0, w, h = rects["solid:" + colour]
    uv = [[(x0 + r * w) / ATLAS, 1.0 - (y0 + h / 2) / ATLAS] for r in reach]
    bw = [[(b, 1.0)] for b in bones]
    vc = [list(np.array(SOLIDS[colour][0]) * (1 - r) + np.array(SOLIDS[colour][1]) * r) for r in reach]
    hand_meshes.append((v, n, uv, f, bw, vc, "hand", "Hand_R" if any("_R" in b for b in bones) else "Hand_L"))
V, N, UV, TRI, BWm, VC, SEC, PART = merge((bv, bn, buv, bf, BW, bvc, "body", bpart), (hv, hn, huv, hf, HBW, hvc, "hair", hpart),
                                          (pv, pn, puv, ptri, pbw, pvc, "parts", pnames), (fan_v, fan_n, fan_uv, fan_tri, fan_bw, fan_vc, "fan", "Fan"), *hand_meshes)
# the hem cut into parts on the sprite's tier lines (the user's cut planes: A3 = row 300, A2 = row 332). The shape is
# untouched: triangles crossing a plane are sliced on it (shared cut vertices, one copy per side, so each band is its
# own closed part), then everything of the skirt and the frills in a band becomes one part.
def cut_bands(V, N, UV, TRI, BWm, VC, SEC, PART, members, planes, SHEET=None, sheet_names=None):
    """planes: [(y, name_below), ...] from the top down; members: the part names to cut. Returns the new TRI.
    SHEET (per vertex, 0 = none) names a cloth layer that keeps its own part whatever side of a plane it hangs on
    (sheet_names[id]); the planes then only decide the solid cloth between the layers."""
    if SHEET is None: SHEET = [0] * len(V)
    planes = sorted(planes, key=lambda t: -t[0]); tris = [TRI[i:i + 3] for i in range(0, len(TRI), 3)]
    def lerp_vertex(a, b, t, side):
        key = (min(a, b), max(a, b), side)
        if key in cache: return cache[key]
        V.append([V[a][k] * (1 - t) + V[b][k] * t for k in range(3)])
        n = [N[a][k] * (1 - t) + N[b][k] * t for k in range(3)]; ln = math.sqrt(sum(c * c for c in n)) or 1.0
        N.append([c / ln for c in n]); UV.append([UV[a][k] * (1 - t) + UV[b][k] * t for k in range(2)])
        VC.append([VC[a][k] * (1 - t) + VC[b][k] * t for k in range(len(VC[a]))])
        w = {}
        for bn_, bw_ in BWm[a]: w[bn_] = w.get(bn_, 0.0) + bw_ * (1 - t)
        for bn_, bw_ in BWm[b]: w[bn_] = w.get(bn_, 0.0) + bw_ * t
        BWm.append(sorted(w.items(), key=lambda kv: -kv[1])[:4]); SEC.append(SEC[a]); PART.append(PART[a]); SHEET.append(SHEET[a] or SHEET[b])
        cache[key] = len(V) - 1; return cache[key]
    for yp, _ in planes:
        cache = {}; out = []
        for tri in tris:
            if not all(PART[i] in members for i in tri): out.append(tri); continue
            above = [V[i][1] > yp for i in tri]
            if all(above) or not any(above): out.append(tri); continue
            lone = [k for k in range(3) if above[k] == (sum(above) == 1)][0]           # the corner alone on its side
            a, b, c = tri[lone], tri[(lone + 1) % 3], tri[(lone + 2) % 3]
            tab = (yp - V[a][1]) / (V[b][1] - V[a][1]); tac = (yp - V[a][1]) / (V[c][1] - V[a][1])
            sa = above[lone]                                                              # a's side: True = above
            ab_a, ac_a = lerp_vertex(a, b, tab, sa), lerp_vertex(a, c, tac, sa)           # copies for a's side
            ab_o, ac_o = lerp_vertex(a, b, tab, not sa), lerp_vertex(a, c, tac, not sa)   # copies for the other side
            out += [[a, ab_a, ac_a], [ab_o, b, c], [ab_o, c, ac_o]]
        tris = out
    # name every member vertex by its band (cut vertices sit on a plane: they take the band of their own side)
    tri_of = {}
    for tri in tris:
        for i in tri: tri_of.setdefault(i, tri)
    for i in range(len(V)):
        if PART[i] not in members: continue
        # a vertex exactly on a plane belongs to its triangles' side (one copy per side): use a triangle's centroid height
        t = tri_of.get(i); yc = sum(V[j][1] for j in t) / 3 if t else V[i][1]
        for yp, name in planes:
            if yc < yp: PART[i] = name
        if SHEET[i] and sheet_names: PART[i] = sheet_names[SHEET[i]]          # a cloth layer stays whole (its hem may dip past a plane)
        if PART[i] == "Frill": PART[i] = "Skirt"                                 # whatever of the frills pokes above the top cut
    return [int(i) for tri in tris for i in tri]
# which frill sheet a frill vertex is on (1 = the small tier, 2 = the flounce): the nearer of the two fields
_fr1 = frill_field(bv[:, 0], bv[:, 1], bv[:, 2], *FRILL1)
_fr2 = frill_field(bv[:, 0], bv[:, 1], bv[:, 2], *FRILL2, meet=FRILL1_MEET)
SHEET = [((1 if _fr1[i] <= _fr2[i] else 2) if bpart[i] == "Frill" else 0) for i in range(len(bv))] + [0] * (len(V) - len(bv))
# the solid skirt is cut on the flounce's top edge (row 333, 8 mm under the user's A2 plane): the strip of bare skirt
# between the two sheets reads as the upper layer, so it must not end up in Flounce
TRI = cut_bands(V, N, UV, TRI, BWm, VC, SEC, PART, {"Skirt", "Frill"}, [(Y(300), "Tier"), (Y(333), "Flounce")], SHEET, {1: "Tier", 2: "Flounce"})
print(f"hem cut into parts: {len(V)} verts, {len(TRI)//3} tris; " + ", ".join(f"{n} {PART.count(n)}" for n in ("Skirt", "Tier", "Flounce", "Frill")))
# feet on the floor: the hem is the lowest point
_ymin = min(v[1] for v in V)
for v in V: v[1] -= _ymin
bones_out = [{"name": b["name"], "parent": int(b["parent"]), "pos": [float(b["pos"][0]), float(b["pos"][1] - (_ymin if b["parent"] >= 0 else 0.0)), float(b["pos"][2])]} for b in bones_out]
print(f"dropped by {_ymin:.3f} m")
TARGET_HEIGHT = 2.85
_s = float(TARGET_HEIGHT / max(float(v[1]) for v in V))
for v in V: v[0] *= _s; v[1] *= _s; v[2] *= _s
bones_out = [{"name": b["name"], "parent": b["parent"], "pos": [float(b["pos"][0]) * _s, float(b["pos"][1]) * _s, float(b["pos"][2]) * _s]} for b in bones_out]
print(f"scaled by {_s:.4f} to {TARGET_HEIGHT} m")
bi, bwf = pack(BWm)
out = {"height": TARGET_HEIGHT, "bones": bones_out,
       "v": [round(float(c), 5) for p in V for c in p], "n": [round(float(c), 4) for p in N for c in p],
       "uv": [round(float(c), 6) for p in UV for c in p], "tri": TRI, "bi": bi, "bw": bwf,
       "vc": [round(float(c), 4) for p in VC for c in p], "section": SEC, "part": PART, "rects": rects,
       # back to the generator's space and the front sprite's pixels: gen = json / scale + (0, y_offset, 0);
       # col = (axis - gen_x / s) / ups, row = (bot - gen_y / s) / ups  (the generator's X(col) / Y(row))
       "gen": {"scale": _s, "y_offset": float(_ymin), "s": float(F.s), "axis": float(F.axis), "bot": float(F.bot), "ups": int(UPS), "atlas": int(ATLAS)}}
with open(os.path.join(REPO_ROOT, "model", "sedimented_model_v2.json"), "w") as fh: json.dump(out, fh, separators=(",", ":"))
print(f"wrote sedimented_model_v2.json: {len(V)} verts, {len(TRI)//3} tris, {len(bones_out)} bones")

# ---------------------------------------------------------------- UV layout image: islands drawn over a checker
img = Image.new("RGB", (ATLAS, ATLAS), (40, 40, 40)); dr = ImageDraw.Draw(img)
for name, (x, y, w, h) in rects.items():
    for cy in range(y, y + h, 64):
        for cx in range(x, x + w, 64):
            dr.rectangle([cx, cy, min(cx + 63, x + w - 1), min(cy + 63, y + h - 1)], fill=(90, 90, 110) if ((cx - x) // 64 + (cy - y) // 64) % 2 else (150, 150, 170))
    dr.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 200, 60), width=3); dr.text((x + 8, y + 8), name, fill=(255, 230, 120))
uvpx = [(u * ATLAS, (1 - v) * ATLAS) for (u, v) in UV]
for i in range(0, len(TRI), 3):
    a, b, c = TRI[i:i + 3]
    dr.polygon([uvpx[a], uvpx[b], uvpx[c]], outline=(20, 200, 255))
img.resize((2048, 2048), Image.LANCZOS).save(os.path.join(REPO_ROOT, "model", "uv_layout_v2.png"))
img.save(os.path.join(REPO_ROOT, "model", "uv_checker_v2.png"))
print("wrote uv_layout_v2.png / uv_checker_v2.png")
