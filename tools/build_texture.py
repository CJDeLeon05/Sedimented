"""Step three: the layered texture for the v2 model, painted into its UV islands instead of projected.

Layers, per island:
  cloth    mottled patchwork in the dress palette (model/palette.json), hard-edged like the sprite
  folds    dark fold strokes where the skirt geometry actually folds (same formula as the relief), tier edges, bustle
  decals   the gold patches cut from the sprites (model/decals/), placed where the sprite shows them
  ao       Blender's ambient-occlusion bake (model/ao_v2.png) multiplied in
Hair is painted by the hair rule, the face is projected from the sprite as before, the fan and the flat-colour
parts keep their rects.  Output: model/sedimented_atlas_v2.png
"""
import json, math, os, time
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__)); REPO_ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(REPO_ROOT, "model")
FAN_CROP = (42, 215, 0, 100)   # rows r0..r1, cols c0..c1 of the front sprite (the generator defines this after the cut point)
AO_STRENGTH = 0.22
PATCH_M = 0.26          # patch size in metres: the sprite's cloth is a few big patches, not a fine mottle
OUTLINE_PX = 7          # black outline between patches, like the sprite's ink lines

src = open(os.path.join(HERE, "build_model.py"), encoding="utf-8").read()
cut = src.index("# ----------------------------------------------------------------------------- atlas packing")
t0 = time.time(); exec(compile(src[:cut], "build_model.py(partial)", "exec")); print(f"generator loaded in {time.time() - t0:.0f} s")

m = json.load(open(os.path.join(MODEL_DIR, "sedimented_model_v2.json")))
rects = {k: tuple(v) for k, v in m["rects"].items()}
HAIR_WRAP = 256                                  # the hair island's seam gutter (build_body.py places it with that room)
ATLAS = 4096
pal_info = json.load(open(os.path.join(MODEL_DIR, "palette.json")))
PAL = np.array([p["rgb"] for p in pal_info["palette"]], np.float32); SHARE = np.array([p["share"] for p in pal_info["palette"]], np.float32)
DECALS = pal_info["decals"]
atlas = np.zeros((ATLAS, ATLAS, 3), np.float32); atlas[:] = FALLBACK
HEIGHT = np.zeros((ATLAS, ATLAS), np.float32)      # relief for the normal map: grooves negative, stitched patches positive

# ---------------------------------------------------------------- helpers
def value_noise(h, w, cells_y, cells_x, seed):
    rng = np.random.default_rng(seed); g = rng.random((cells_y + 1, cells_x + 1)).astype(np.float32)
    yy = np.linspace(0, cells_y, h, endpoint=False); xx = np.linspace(0, cells_x, w, endpoint=False)
    y0 = np.floor(yy).astype(int); x0 = np.floor(xx).astype(int); fy = (yy - y0)[:, None]; fx = (xx - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    return (g[y0][:, x0] * (1 - fy) * (1 - fx) + g[y0 + 1][:, x0] * fy * (1 - fx) + g[y0][:, x0 + 1] * (1 - fy) * fx + g[y0 + 1][:, x0 + 1] * fy * fx)

def patchwork(h, w, metres_w, metres_h, seed):
    """Hard-edged mottling in the palette, with patch size in metres so every island matches."""
    cy = max(2, int(round(metres_h / PATCH_M))); cx = max(2, int(round(metres_w / PATCH_M)))
    n = 0.65 * value_noise(h, w, cy, cx, seed) + 0.35 * value_noise(h, w, cy * 2, cx * 2, seed + 1)
    # map the noise through the palette's cumulative shares so each tone covers about its share of the cloth
    edges = np.cumsum(SHARE) / SHARE.sum()
    idx = np.searchsorted(edges, np.clip((n - n.min()) / (n.max() - n.min() + 1e-6), 0, 0.999))
    idx = np.clip(idx, 0, len(PAL) - 1)
    col = PAL[idx] * (1.08 + 0.05 * value_noise(h, w, cy * 8, cx * 8, seed + 3))[..., None]   # a touch lighter than the sampled tones
    # ink outline along every patch boundary (the sprite draws its patches with black lines between them)
    boundary = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        boundary |= np.roll(idx, (dy, dx), (0, 1)) != idx
    ink = boundary.astype(np.float32)
    r = OUTLINE_PX // 2
    for _ in range(r):
        ink = np.maximum.reduce([ink, np.roll(ink, 1, 0), np.roll(ink, -1, 0), np.roll(ink, 1, 1), np.roll(ink, -1, 1)])
    ink = (ink + np.roll(ink, 1, 0) + np.roll(ink, -1, 0) + np.roll(ink, 1, 1) + np.roll(ink, -1, 1)) / 5
    ink_col = np.array([0.05, 0.03, 0.05], np.float32)
    return col * (1 - ink[..., None] * 0.9) + ink_col * ink[..., None] * 0.9

ZC = json.load(open(os.path.join(MODEL_DIR, "zone_colours.json")))
def zc(zone, which, lift=1.0): return np.array(ZC[zone][which], np.float32) * lift
# the dress's colours by zone, sampled raw from the sprites (model/zone_colours.json); nothing hand-tuned below
WHITE   = zc("skirt_mid", "lit")
LILAC   = zc("skirt_lower", "lit")
VIOLET  = zc("skirt_lower", "deep")
PINK    = zc("skirt_lower", "stain")
NAVY    = zc("sleeve_R", "stain") * np.array([1.0, 1.1, 1.45], np.float32)   # the sampled navy, with its blue kept under the game's warm light
MAGENTA = zc("sleeve_L", "stain")
HEM     = zc("ruffles", "lit")
HEM_LT  = zc("ruffles", "lit") * 1.12
FLESH   = zc("drape", "lit")
WINE    = zc("drape", "deep")
ROSE    = zc("drape", "stain")
PLUM    = zc("waist_band", "deep")
BODICE_STAIN = zc("bodice", "stain"); BODICE_DEEP = zc("bodice", "deep")
SLEEVE_WHITE = zc("sleeve_L", "lit")

def zone_cloth(h, w, metres_w, metres_h, seed, base, splotches, outline=0.55, cells_m=PATCH_M):
    """base colour with hard-edged splotches: splotches = [(colour, share)], share of the area each covers.
    Ink lines only around the splotches, and only on some of them, like the sprite."""
    cy = max(2, int(round(metres_h / cells_m))); cx = max(2, int(round(metres_w / cells_m)))
    n = 0.65 * value_noise(h, w, cy, cx, seed) + 0.35 * value_noise(h, w, cy * 2, cx * 2, seed + 1)
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    col = np.broadcast_to(base, (h, w, 3)).copy(); idx = np.zeros((h, w), np.int32)
    lo = 0.0
    total = sum(sh for _, sh in splotches)
    # splotches take the top `total` of the noise range, darkest tones deepest
    thresholds = []
    acc = 1.0
    for k, (c, sh) in enumerate(sorted(splotches, key=lambda t: -t[1])):
        acc -= sh; thresholds.append((acc, c, k + 1))
    for (t, c, k) in thresholds:
        m = (n >= t) & (idx == 0); col[m] = c; idx[m] = k
    col = col * (1.0 + 0.05 * (value_noise(h, w, cy * 8, cx * 8, seed + 3) - 0.5))[..., None]
    boundary = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)): boundary |= np.roll(idx, (dy, dx), (0, 1)) != idx
    keep = value_noise(h, w, cy * 3, cx * 3, seed + 9) > (1 - outline)          # only some edges are inked
    ink = (boundary & keep).astype(np.float32)
    for _ in range(2):
        ink = np.maximum.reduce([ink, np.roll(ink, 1, 0), np.roll(ink, -1, 0), np.roll(ink, 1, 1), np.roll(ink, -1, 1)])
    ink = (ink + np.roll(ink, 1, 0) + np.roll(ink, -1, 0) + np.roll(ink, 1, 1) + np.roll(ink, -1, 1)) / 5
    ink_col = np.array([0.05, 0.03, 0.05], np.float32)
    return col * (1 - ink[..., None] * 0.85) + ink_col * ink[..., None] * 0.85

def stains(h, w, metres_w, metres_h, seed, base, stain, core, share, cells_m=0.30, share2=0.0, stain2=None):
    """Stain splotches: ragged organic blots of `stain` over `base`, a darker `core` deeper inside each blot,
    no outlines.  An optional second stain colour for a few blots."""
    cy = max(2, int(round(metres_h / cells_m))); cx = max(2, int(round(metres_w / cells_m)))
    n = (0.55 * value_noise(h, w, cy, cx, seed) + 0.30 * value_noise(h, w, cy * 2, cx * 2, seed + 1)
         + 0.15 * value_noise(h, w, cy * 6, cx * 6, seed + 2))                       # the fine octave makes the edges ragged
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    t = np.quantile(n, 1 - share)
    depth = np.clip((n - t) / max(1e-6, (n.max() - t)), 0, 1)                     # 0 at a blot's edge, 1 at its heart
    col = np.broadcast_to(base, (h, w, 3)).astype(np.float32).copy()
    inside = n > t
    blot = stain * (1 - depth[..., None] * 0.7) + core * depth[..., None] * 0.7
    col[inside] = blot[inside]
    if stain2 is not None and share2 > 0:
        n2 = value_noise(h, w, cy, cx, seed + 7); t2 = np.quantile(n2, 1 - share2)
        m2 = (n2 > t2) & ~inside; col[m2] = stain2
    grain = 1.0 + 0.04 * (value_noise(h, w, cy * 8, cx * 8, seed + 3) - 0.5)
    return col * grain[..., None]

def draw_decal(name, cx_px, cy_px, scale_x, scale_y, rect, wrap_u=False, rot_deg=0.0):
    """Composite a decal at rect-local pixel centre, scaled from sprite pixels to rect pixels."""
    x0, y0, w, h = rects[rect]
    im = Image.open(os.path.join(MODEL_DIR, "decals", name)).convert("RGBA")
    im = im.resize((max(2, int(im.width * scale_x)), max(2, int(im.height * scale_y))), Image.LANCZOS)
    if rot_deg: im = im.rotate(rot_deg, expand=True, resample=Image.BICUBIC)
    d = np.asarray(im).astype(np.float32) / 255
    for dx in ([0, w, -w] if wrap_u else [0]):
        px = int(round(x0 + cx_px + dx - d.shape[1] / 2)); py = int(round(y0 + cy_px - d.shape[0] / 2))
        xa, ya = max(px, x0), max(py, y0); xb, yb = min(px + d.shape[1], x0 + w), min(py + d.shape[0], y0 + h)
        if xb <= xa or yb <= ya: continue
        sub = d[ya - py:yb - py, xa - px:xb - px]; a = sub[..., 3:4]
        atlas[ya:yb, xa:xb] = atlas[ya:yb, xa:xb] * (1 - a) + sub[..., :3] * a
        HEIGHT[ya:yb, xa:xb] = np.maximum(HEIGHT[ya:yb, xa:xb], a[..., 0] * 0.6)        # a sewn-on patch stands proud

def rect_fill(name, img, wrap=12):
    """Fill a rect; cylindrical islands also get their opposite edge painted into the gutter so the seam samples cleanly."""
    if name == "hair": wrap = HAIR_WRAP                      # the hair's seam-split triangles reach far past the island
    x0, y0, w, h = rects[name]; atlas[y0:y0 + h, x0:x0 + w] = img[:h, :w]
    if wrap and name in ("skirt", "overskirt", "sash", "torso", "hair", "sleeve_R", "sleeve_L"):
        atlas[y0:y0 + h, x0 - wrap:x0] = img[:h, w - wrap:w]; atlas[y0:y0 + h, x0 + w:x0 + w + wrap] = img[:h, :wrap]
def height_fill(name, img):
    x0, y0, w, h = rects[name]; HEIGHT[y0:y0 + h, x0:x0 + w] = np.maximum(HEIGHT[y0:y0 + h, x0:x0 + w], img[:h, :w]) if img.min() >= 0 else img[:h, :w]

# ---------------------------------------------------------------- skirt island
SKIRT_TOP = Y(179)
def skirt_radius(y):
    prof = sorted(skirt_profile); ys = [r[0] for r in prof]; return float(np.interp(y, ys, [r[1] for r in prof]))
x0, y0, w, h = rects["skirt"]
vv = 1.0 - (np.arange(h) + 0.5) / h; yy = (vv * SKIRT_TOP)[:, None]            # model height per row
upper = stains(h, w, 2.6, SKIRT_TOP, 11, WHITE, LILAC, VIOLET, 0.22)
lower = stains(h, w, 2.6, SKIRT_TOP, 12, LILAC, VIOLET, VIOLET * 0.8, 0.26, share2=0.10, stain2=PINK)
ruffle = stains(h, w, 2.6, SKIRT_TOP, 17, HEM, VIOLET, VIOLET * 0.8, 0.18, cells_m=0.2, share2=0.2, stain2=HEM_LT)
# the lilac bleeds up into the white along a hard, uneven border: tongues of lilac reach up, islands of each
# colour sit across the line, and the border is inked like every other patch edge
u_line = (np.arange(w) + 0.5) / w
border = Y(272) + 0.09 * (np.sin(u_line * 2 * math.pi * 3 + 0.4) + 0.6 * np.sin(u_line * 2 * math.pi * 7 + 2.0) + 0.4 * np.sin(u_line * 2 * math.pi * 13 + 1.1)) / 2
wob = value_noise(h, w, 6, 14, 71) - 0.5
is_upper = (yy > border[None, :] + 0.12 * wob)
cloth = np.where(is_upper[..., None], upper, lower)
wR = (yy < Y(327) + 0.012 * np.sin(u_line * 2 * math.pi * 11)[None, :])
cloth = np.where(wR[..., None], ruffle, cloth)
# no ink on the colour change itself: the lilac just stops and the white begins (only the ruffle edge is drawn)
edge = np.zeros((h, w), bool)
for dy, dx in ((0, 1), (1, 0)): edge |= (np.roll(wR, (dy, dx), (0, 1)) != wR)
ink = edge.astype(np.float32)
for _ in range(3): ink = np.maximum.reduce([ink, np.roll(ink, 1, 0), np.roll(ink, -1, 0), np.roll(ink, 1, 1), np.roll(ink, -1, 1)])
ink = (ink + np.roll(ink, 1, 0) + np.roll(ink, -1, 0) + np.roll(ink, 1, 1) + np.roll(ink, -1, 1)) / 5
cloth = cloth * (1 - ink[..., None] * 0.85) + np.array([0.05, 0.03, 0.05], np.float32) * ink[..., None] * 0.85
uu = (np.arange(w) + 0.5) / w; th_gen = (uu * 2 * math.pi)[None, :]             # generator theta: 0 = back, pi = front
# fold strokes at the relief troughs, growing downward; wider lower down
f = smooth((Y(183) - yy) / (Y(183) - Y(300)))
# the black lines sit in the creases the geometry has: same angles, a stroke that widens lower down
stroke = np.clip(crease_field(th_gen) * 1.3 - 0.35, 0, 1) * smooth((Y(238) - yy) / 0.22) * np.ones((1, w))
stroke *= (yy > Y(332)).astype(np.float32)
# the pleated bands: a dark line along each stitched ridge, and shadow in every pleat's trough
for yedge in (Y(332), Y(301)):
    stroke = np.maximum(stroke, np.clip(1 - np.abs(yy - yedge) / 0.010, 0, 1))
tri = lambda k, ph: 2 * np.abs((((k * th_gen + ph) / (2 * math.pi)) % 1.0) - 0.5)        # 0 at the trough, 1 at the crest
band1 = ((yy < Y(302)) & (yy > Y(331))).astype(np.float32); band2 = ((yy < Y(333)) & (yy > Y(369))).astype(np.float32)
pleat_shadow = band1 * np.clip(1 - tri(22, 1.2) / 0.18, 0, 1) + band2 * np.clip(1 - tri(28, 0.3) / 0.18, 0, 1)
facet = band2 * (((28 * th_gen + 0.3) / (2 * math.pi)) % 1.0 < 0.5) * 0.35 + band1 * (((22 * th_gen + 1.2) / (2 * math.pi)) % 1.0 < 0.5) * 0.3
stroke = np.maximum(stroke, np.maximum(pleat_shadow * 0.85, facet))
# bustle gathers at the back: a few vertical strokes fading toward the sides
back = np.clip(np.cos(th_gen), 0, None) ** 2
gather = np.clip(1 - ((np.cos(5 * th_gen) + 1) / 2) / 0.06, 0, 1) * back * smooth((yy - Y(300)) / 0.2) * smooth((Y(240) - yy) / 0.1)
stroke = np.maximum(stroke, gather)
dark = np.array([0.06, 0.03, 0.06], np.float32)
cloth = cloth * (1 - stroke[..., None] * 0.92) + dark * stroke[..., None] * 0.92
rect_fill("skirt", cloth)
height_fill("skirt", -stroke * 1.0 + 0.5 * (band1 * tri(22, 1.2) + band2 * tri(28, 0.3)))

# decals on the skirt: from each sprite, mapped by where the patch sits on the body
def skirt_u(theta_mine): return (theta_mine + math.pi) / (2 * math.pi)   # my theta: 0 = front, +pi/2 = her right
Fsp = {n: SPR[n] for n in ("Front", "Back", "Left", "Right")}
for dec in DECALS:
    S = Fsp[dec["sprite"]]; cx, cy = dec["centre"]; row, col = cy * UPS, cx * UPS
    y = (S.bot - row) * S.s
    region = "skirt" if y < Y(190) else ("torso" if abs(col - S.axis) * S.s < 0.27 else "sleeve")
    if region != "skirt": continue
    R = skirt_radius(y) + 0.02
    if dec["sprite"] == "Front":
        x = (S.axis - col) * S.s; theta = math.asin(max(-1, min(1, x / R)))
    elif dec["sprite"] == "Back":
        x = (col - S.axis) * S.s; theta = math.copysign(math.pi - math.asin(max(-1, min(1, abs(x) / R))), x)
    elif dec["sprite"] == "Left":
        z = (S.axis - col) * S.s; theta = -math.acos(max(-1, min(1, z / R)))
    else:
        z = (S.axis - col) * S.s; theta = math.acos(max(-1, min(1, z / R)))
    u = skirt_u(theta); v = y / SKIRT_TOP
    sx = (w / (2 * math.pi * R)) * S.s; sy = (h / SKIRT_TOP) * S.s
    draw_decal(dec["file"], u * w, (1 - v) * h, sx, sy, "skirt", wrap_u=True)

# ---------------------------------------------------------------- torso island
TORSO_TOP = 2.32; TORSO_BOT = Y(190)
x0, y0, w, h = rects["torso"]
cloth = stains(h, w, 1.3, TORSO_TOP - TORSO_BOT, 23, SLEEVE_WHITE, zc("skirt_mid", "stain"), zc("skirt_mid", "deep"), 0.30, cells_m=0.24)   # same cloth as the sleeves (the bodice sample was polluted by the cockade)
vv = 1.0 - (np.arange(h) + 0.5) / h; yy = (TORSO_BOT + vv * (TORSO_TOP - TORSO_BOT))[:, None]
uu = (np.arange(w) + 0.5) / w; th_mine = (uu * 2 * math.pi - math.pi)[None, :]
# the crossed ribbons of the bodice: two diagonal mauve bands across the front, as in torso_relief
lateral = th_mine * 0.21; front = np.clip(np.cos(th_mine), 0, None)
band = lambda d: smooth((0.055 - np.abs(d)) / 0.02)
ribbons = (band((yy - BOW_Y) - 1.1 * lateral) + band((yy - BOW_Y) + 1.1 * lateral)) * smooth((0.20 - np.abs(lateral)) / 0.05)
ribbons = np.clip(ribbons, 0, 1) * smooth((yy - Y(170)) / 0.05) * smooth((Y(112) - yy) / 0.05) * (front > 0.3)
mauve = zc("cockade", "stain")
cloth = cloth * (1 - ribbons[..., None] * 0.92) + mauve * ribbons[..., None] * 0.92
# a dark seam line down the centre back and under the bust
seam = np.clip(1 - np.abs(th_mine - (-math.pi)) / 0.025, 0, 1) + np.clip(1 - np.abs(th_mine - math.pi) / 0.025, 0, 1)
cloth = cloth * (1 - seam[..., None] * 0.7) + dark * seam[..., None] * 0.7
rect_fill("torso", cloth)
height_fill("torso", ribbons * 0.5 - seam * 0.6)
for dec in DECALS:
    S = Fsp[dec["sprite"]]; cx, cy = dec["centre"]; row, col = cy * UPS, cx * UPS
    y = (S.bot - row) * S.s
    if not (Y(190) <= y <= TORSO_TOP) or abs(col - S.axis) * S.s >= 0.27: continue
    R = 0.21
    if dec["sprite"] == "Front": x = (S.axis - col) * S.s; theta = math.asin(max(-1, min(1, x / R)))
    elif dec["sprite"] == "Back": x = (col - S.axis) * S.s; theta = math.copysign(math.pi - math.asin(max(-1, min(1, abs(x) / R))), x)
    else: continue
    u = (theta + math.pi) / (2 * math.pi); v = (y - TORSO_BOT) / (TORSO_TOP - TORSO_BOT)
    draw_decal(dec["file"], u * w, (1 - v) * h, (w / (2 * math.pi * R)) * S.s * 0.8, (h / (TORSO_TOP - TORSO_BOT)) * S.s * 0.8, "torso", wrap_u=True)

# ---------------------------------------------------------------- sleeves: patchwork plus the sprite's upper-arm patches
for tag in ("R", "L"):
    x0, y0, w, h = rects["sleeve_" + tag]
    # both sleeves: dark magenta stains with bits of the drape's wine; her right shoulder also wears the navy blot
    cloth = stains(h, w, 1.2, 0.9, 31 if tag == "R" else 37, SLEEVE_WHITE, MAGENTA, zc("sleeve_L", "deep"), 0.28, cells_m=0.24, share2=0.07, stain2=WINE)
    vv_ = 1.0 - (np.arange(h) + 0.5) / h; uu_ = (np.arange(w) + 0.5) / w; VV, UU = np.meshgrid(vv_, uu_, indexing="ij")
    if tag == "L":
        # the left sleeve's cone carries one large dark-violet splotch (the sprite's), painted over the lilac
        rag = value_noise(h, w, 5, 9, 61)
        blot = (UU > 0.5) & (VV > 0.35 + 0.1 * (rag - 0.5)) & (VV < 0.95) & (np.abs(UU - 0.78) < 0.17 + 0.1 * (rag - 0.5))
        cloth = np.where(blot[..., None], (VIOLET * 0.9 * (0.95 + 0.1 * rag)[..., None]), cloth)
    if tag == "R":
        rag = value_noise(h, w, 4, 8, 53)
        navy = (VV < 0.32 + 0.12 * (rag - 0.5)) & (UU < 0.5) & (np.abs(UU - 0.22) < 0.22 + 0.08 * (rag - 0.5))   # the shoulder end of the upper-arm island (v = 0 at the shoulder)
        cloth = np.where(navy[..., None], NAVY * (0.95 + 0.1 * rag)[..., None], cloth)
    # a fold line where the puff meets the forearm cone (t ~ 0.5 of the island), and the open cuff's inside darker
    vv = 1.0 - (np.arange(h) + 0.5) / h
    line = np.clip(1 - np.abs(vv - 0.02) / 0.02, 0, 1)[:, None] * np.ones((1, w))
    cloth = cloth * (1 - line[..., None] * 0.6) + dark * line[..., None] * 0.6
    rect_fill("sleeve_" + tag, cloth)
sleeve_decals = [d for d in DECALS if (lambda S, cy, cx: (S.bot - cy * UPS) * S.s > Y(190) and abs(cx * UPS - S.axis) * S.s >= 0.27)(Fsp[d["sprite"]], d["centre"][1], d["centre"][0])]
if sleeve_decals:
    x0, y0, w, h = rects["sleeve_R"]; draw_decal(sleeve_decals[0]["file"], 0.30 * w, (1 - 0.22) * h, 0.8, 0.8, "sleeve_R")
    x0, y0, w, h = rects["sleeve_L"]; draw_decal(sleeve_decals[min(1, len(sleeve_decals) - 1)]["file"], 0.78 * w, (1 - 0.30) * h, 0.85, 0.85, "sleeve_L")   # gold patch above the violet blot
for i, dec in enumerate(sleeve_decals[1:6]):
    S = Fsp[dec["sprite"]]; tag = "R" if (dec["sprite"] == "Front" and dec["centre"][0] * UPS < S.axis) or dec["sprite"] == "Right" else "L"
    x0, y0, w, h = rects["sleeve_" + tag]
    u = 0.18 + 0.2 * (i % 2); v = 0.55 - 0.25 * ((i // 2) % 2)
    draw_decal(dec["file"], u * w, (1 - v) * h, 0.9, 0.9, "sleeve_" + tag)

# ---------------------------------------------------------------- the drape: fleshy red, velvet wine shadows in its folds
x0, y0, w, h = rects["overskirt"]
vv = 1.0 - (np.arange(h) + 0.5) / h; yy = (Y(312) + vv * (Y(182) - Y(312)))[:, None]
uu = (np.arange(w) + 0.5) / w; th_gen = (uu * 2 * math.pi)[None, :]
base_drape = zc("drape_front", "lit") * 0.5 + zc("drape", "lit") * 0.5
cloth = np.broadcast_to(base_drape, (h, w, 3)) * (0.98 + 0.04 * value_noise(h, w, 6, 30, 41))[..., None]
# velvet darkening toward the hanging lower parts, and the front panels (away from the back) read darker still
hang = smooth((Y(205) - yy) / 0.35) * np.ones((1, w))
front_side = 1 - np.clip(np.cos(th_gen), 0, None)
shade_amt = np.clip(hang * 0.35 + front_side * 0.25, 0, 0.55)
cloth = cloth * (1 - shade_amt[..., None]) + WINE * shade_amt[..., None]
# under each rolled swag a hard band of wine shadow, sagging with the swag; its top edge inked
back = np.clip(np.cos(th_gen), 0, None) ** 1.2
shadow = np.zeros((h, w), bool)
for y0_ in (Y(212), Y(240), Y(268)):
    yc = y0_ - 0.05 * np.cos(th_gen) ** 2
    shadow |= (yy < yc - 0.035) & (yy > yc - 0.085 - 0.02 * back)
shadow &= (back > 0.15)
cloth = np.where(shadow[..., None], cloth * 0.45 + WINE * 0.55, cloth)
edge = np.zeros((h, w), bool)
for dy, dx in ((0, 1), (1, 0)): edge |= np.roll(shadow, (dy, dx), (0, 1)) != shadow
ink = edge.astype(np.float32)
for _ in range(2): ink = np.maximum.reduce([ink, np.roll(ink, 1, 0), np.roll(ink, -1, 0), np.roll(ink, 1, 1), np.roll(ink, -1, 1)])
cloth = cloth * (1 - ink[..., None] * 0.8) + np.array([0.05, 0.03, 0.05], np.float32) * ink[..., None] * 0.8
rect_fill("overskirt", cloth)
x0, y0, w, h = rects["sash"]
band = np.broadcast_to(PLUM, (h, w, 3)) * (0.9 + 0.2 * value_noise(h, w, 2, 40, 5))[..., None]
rect_fill("sash", band)

# ---------------------------------------------------------------- hair: the rule, painted on the real hair surface
# Each texel takes the position and normal of the hair vertices nearest to it in UV space (not a stand-in cylinder),
# so the strands converge on the bun across the crown as well, and the island's pole at the crown has nothing to show.
x0, y0, w, h = rects["hair"]
from scipy.spatial import cKDTree
_gen = m["gen"]; _Vb = np.asarray(m["v"], np.float32).reshape(-1, 3); _Nb = np.asarray(m["n"], np.float32).reshape(-1, 3)
_UVb = np.asarray(m["uv"], np.float32).reshape(-1, 2); _hi = np.where(np.asarray(m["part"]) == "Hair")[0]
_Pg = _Vb[_hi] / _gen["scale"] + np.array([0, _gen["y_offset"], 0], np.float32)          # back to generator space
# the outer surface only: the cavity wall round the face shares the island's texels and would speckle the lookup
_out = ((_Pg - np.array(HAIR_C, np.float32)) * _Nb[_hi]).sum(1) > 0
_hi, _Pg = _hi[_out], _Pg[_out]
_px = np.stack([_UVb[_hi, 0] * ATLAS, (1 - _UVb[_hi, 1]) * ATLAS], -1)
_tx, _ty = np.meshgrid(x0 + np.arange(w) + 0.5, y0 + np.arange(h) + 0.5)
_d, _k = cKDTree(_px).query(np.stack([_tx.ravel(), _ty.ravel()], -1), k=6)
_wt = 1.0 / np.maximum(_d, 0.5); _wt /= _wt.sum(1, keepdims=True)
from scipy.ndimage import gaussian_filter
P = (_Pg[_k] * _wt[..., None]).sum(1).reshape(h, w, 3); P = np.stack([gaussian_filter(P[..., i], 2.0) for i in range(3)], -1).astype(np.float32)
N = (_Nb[_hi][_k] * _wt[..., None]).sum(1).reshape(h, w, 3); N = np.stack([gaussian_filter(N[..., i], 2.0) for i in range(3)], -1)
N = (N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
_hair = shade_hair(P, N)
rect_fill("hair", _hair)
_g = hair_strands(P[..., 0], P[..., 1], P[..., 2]); _gf = hair_strands(P[..., 0], P[..., 1], P[..., 2], n=47, width=0.20)
_pole = smooth((np.sqrt(P[..., 0] ** 2 + (P[..., 2] - HAIR_C[2]) ** 2) - 0.05) / 0.12)      # same fade as the colour (see shade_hair)
_g = _g * _pole; _gf = _gf * _pole
height_fill("hair", -(0.7 * _g + 0.25 * _gf).astype(np.float32))

# ---------------------------------------------------------------- the locks: cream, darker toward the tip, strands running down them
x0, y0, w, h = rects["lock"]
U, Vv = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)       # V: 0 at the root, 1 at the tip
k = 0.45 * smooth((Vv - 0.45) / 0.45)                                      # the root matches the head beside it; darker toward the tip
col = HAIR_COLOUR[None, None, :] * (1 - k[..., None]) + HAIR_SHADOW[None, None, :] * k[..., None]
wave = 0.06 * np.sin(Vv * 9 + U * 4)
fade = (0.25 + 0.75 * smooth((Vv - 0.08) / 0.35)) * smooth((0.5 - np.abs(U - 0.5)) / 0.16)   # stripes fade in below the root, out at the edges
g = np.exp(-((((U * 3 + wave) % 1.0) - 0.5) / 0.16) ** 2) * fade; gf = np.exp(-((((U * 13 + wave * 2) % 1.0) - 0.5) / 0.22) ** 2) * fade
col = col * (1 - 0.11 * g - 0.03 * gf)[..., None] * (1 - 0.15 * smooth((np.abs(U - 0.5) - 0.40) / 0.08))[..., None]
rect_fill("lock", col.astype(np.float32)); height_fill("lock", -(0.7 * g + 0.25 * gf).astype(np.float32))

# ---------------------------------------------------------------- face: projected from the sprite over the face grid, as before
face = next(p for p in parts if p.name == "Face")
x0, y0, w, h = rects["face"]
ys_, xs_ = np.mgrid[y0:y0 + h, x0:x0 + w]
u = (xs_ + 0.5 - x0) / w; v = 1.0 - (ys_ + 0.5 - y0) / h
fi = np.clip(v, 0, 1) * face.nr; fj = np.clip(u, 0, 1) * face.ns
def bilerp(G, fi, fj):
    i0 = np.clip(np.floor(fi).astype(int), 0, G.shape[0] - 2); j0 = np.clip(np.floor(fj).astype(int), 0, G.shape[1] - 2)
    ti = np.clip(fi - i0, 0, 1)[..., None]; tj = np.clip(fj - j0, 0, 1)[..., None]
    return G[i0, j0] * (1 - ti) * (1 - tj) + G[i0 + 1, j0] * ti * (1 - tj) + G[i0, j0 + 1] * (1 - ti) * tj + G[i0 + 1, j0 + 1] * ti * tj
Pf = bilerp(face.pos, fi, fj); Nf = bilerp(face.nrm, fi, fj); Nf /= np.maximum(np.linalg.norm(Nf, axis=-1, keepdims=True), 1e-6)
atlas[y0:y0 + h, x0:x0 + w] = shade(Pf, Nf, "body")

# ---------------------------------------------------------------- fan crop, fan leaf camo, ribbon, flat colours (as the generator does)
x0, y0, w, h = rects["fan"]
crop = np.dstack([F.limb[FAN_CROP[0] * UPS:FAN_CROP[1] * UPS, FAN_CROP[2] * UPS:FAN_CROP[3] * UPS], F.alpha[FAN_CROP[0] * UPS:FAN_CROP[1] * UPS, FAN_CROP[2] * UPS:FAN_CROP[3] * UPS]])
crop = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255
atlas[y0:y0 + h, x0:x0 + w] = dilate_fill(crop[..., :3], crop[..., 3] > 0.5, 40)
x0, y0, w, h = rects["fanleaf"]
nz = 0.55 * value_noise(h, w, 7, 7, 3) + 0.30 * value_noise(h, w, 15, 15, 11) + 0.15 * value_noise(h, w, 31, 31, 5)
tones = np.array([[0.29, 0.16, 0.33], [0.42, 0.28, 0.43], [0.60, 0.50, 0.58]], np.float32)
atlas[y0:y0 + h, x0:x0 + w] = tones[np.digitize(nz, [0.44, 0.56])] * (0.96 + 0.08 * value_noise(h, w, 63, 63, 7))[..., None]
x0, y0, w, h = rects["ribbon"]
U = (np.arange(w) + 0.5) / w; Vv = (np.arange(h) + 0.5) / h; U, Vv = np.meshgrid(U, Vv)
base = np.array([0.76, 0.70, 0.63], np.float32); edge = smooth((np.abs(U - 0.5) - 0.36) / 0.08); seam = np.exp(-((U - 0.5) / 0.045) ** 2) * 0.55
atlas[y0:y0 + h, x0:x0 + w] = base * (1 - np.maximum(edge, seam))[..., None] + dark * np.maximum(edge, seam)[..., None]
SOLIDS["sash"] = (tuple(zc("waist_band", "deep")), tuple(zc("waist_band", "deep") * 1.15))   # the band
SOLIDS["knot"] = (tuple(zc("drape", "deep")), tuple(zc("drape_front", "lit")))                 # the knot and tails: the drape's cloth
for key, (c0, c1) in SOLIDS.items():
    x0, y0, w, h = rects["solid:" + key]
    grad = np.linspace(0, 1, w)[None, :, None]; atlas[y0:y0 + h, x0:x0 + w] = np.array(c0) * (1 - grad) + np.array(c1) * grad

# ---------------------------------------------------------------- ambient occlusion from the bake
ao_path = os.path.join(MODEL_DIR, "ao_v2.png")
if os.path.exists(ao_path):
    ao = np.asarray(Image.open(ao_path).convert("L").resize((ATLAS, ATLAS), Image.BILINEAR)).astype(np.float32) / 255
    ao = ao[::-1]                                     # Blender images are bottom-up
    for name in ("skirt", "overskirt", "sash", "torso", "sleeve_R", "sleeve_L"):      # not the hair: its island bakes black
        x0, y0, w, h = rects[name]
        occ = ao[y0:y0 + h, x0:x0 + w]
        atlas[y0:y0 + h, x0:x0 + w] *= (1 - AO_STRENGTH + AO_STRENGTH * occ ** 1.4)[..., None]
    print("applied AO")

# normal map from the height layer (tangent space, +Y up as Unity reads it)
# cylindrical islands: copy each one's opposite edge into its gutter first, so the blur and the gradient see a
# continuous surface across the UV seam instead of the neighbouring island (that made a dark line down the back of the hair)
for _n in ("skirt", "overskirt", "sash", "torso", "hair", "sleeve_R", "sleeve_L"):
    x0, y0, w, h = rects[_n]; _wr = HAIR_WRAP if _n == "hair" else 12
    HEIGHT[y0:y0 + h, x0 - _wr:x0] = HEIGHT[y0:y0 + h, x0 + w - _wr:x0 + w]; HEIGHT[y0:y0 + h, x0 + w:x0 + w + _wr] = HEIGHT[y0:y0 + h, x0:x0 + _wr]
# every island: extend its edge texels a few pixels into the unused atlas around it, so a UV that sits exactly on an
# island's border (the lock island clips its coordinates to the edge) does not get the dark background blended in
# by the texture filter and the mipmaps. Nearest island wins, ring by ring; the cylindrical gutters above are kept.
EDGE_PAD = 6
_filled = np.zeros((ATLAS, ATLAS), bool)
for _n, (x0, y0, w, h) in rects.items():
    _wr = (HAIR_WRAP if _n == "hair" else 12) if _n in ("skirt", "overskirt", "sash", "torso", "hair", "sleeve_R", "sleeve_L") else 0
    _filled[y0:y0 + h, x0 - _wr:x0 + w + _wr] = True
for _d in range(1, EDGE_PAD + 1):
    for _n, (x0, y0, w, h) in rects.items():
        _wr = (HAIR_WRAP if _n == "hair" else 12) if _n in ("skirt", "overskirt", "sash", "torso", "hair", "sleeve_R", "sleeve_L") else 0
        xa, xb = x0 - _wr, x0 + w + _wr                                       # the island incl. its seam gutter
        for ys, yd in ((y0, y0 - _d), (y0 + h - 1, y0 + h - 1 + _d)):        # a row above / below
            if 0 <= yd < ATLAS:
                m_ = ~_filled[yd, xa:xb]; atlas[yd, xa:xb][m_] = atlas[ys, xa:xb][m_]; HEIGHT[yd, xa:xb][m_] = HEIGHT[ys, xa:xb][m_]; _filled[yd, xa:xb] |= m_
        for xs, xd in ((xa, xa - _d), (xb - 1, xb - 1 + _d)):                # a column left / right
            if 0 <= xd < ATLAS:
                m_ = ~_filled[y0:y0 + h, xd]; atlas[y0:y0 + h, xd][m_] = atlas[y0:y0 + h, xs][m_]; HEIGHT[y0:y0 + h, xd][m_] = HEIGHT[y0:y0 + h, xs][m_]; _filled[y0:y0 + h, xd] |= m_
print(f"padded island edges by {EDGE_PAD} px")
hgt = np.asarray(Image.fromarray((np.clip(HEIGHT * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32) / 255 * 2 - 1
gx = np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1); gy = np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)
NSTR = 6.0
nx = -gx * NSTR; ny = gy * NSTR; nz = np.ones_like(nx)
ln = np.sqrt(nx * nx + ny * ny + nz * nz); nrm = np.stack([nx / ln, ny / ln, nz / ln], -1)
Image.fromarray((np.clip(nrm * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)).save(os.path.join(MODEL_DIR, "normal_v2.png"))
out = Image.fromarray((np.clip(atlas, 0, 1) * 255).astype(np.uint8))
out.save(os.path.join(MODEL_DIR, "sedimented_atlas_v2.png"))
# sheen mask: 1 on the gold (patches, forehead, ring, rosette), a low base everywhere else; the plugin scales it
_R, _G, _B = atlas[..., 0], atlas[..., 1], atlas[..., 2]; _gr = _G / np.maximum(_R, 1e-3)
_gold = (_R > 0.55) & (_G > 0.40) & (_R - _B > 0.28) & (_gr > 0.62) & (_gr < 0.95) & (_B < 0.6)
_mask = np.where(_gold, 1.0, 0.36).astype(np.float32)
_mask = np.asarray(Image.fromarray((_mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)))
Image.fromarray(_mask).resize((2048, 2048), Image.BILINEAR).convert("RGBA").save(os.path.join(MODEL_DIR, "mask_v2.png"))
print("wrote mask_v2.png (gold share %.3f)" % _gold.mean())
out.resize((1024, 1024), Image.LANCZOS).save(os.path.join(MODEL_DIR, "atlas_v2_small.png"))
print("wrote sedimented_atlas_v2.png")
