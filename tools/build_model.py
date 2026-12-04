"""Builds The Sedimented's mesh, rig and baked texture from the four directional sprites.

Output (in ../model):
  sedimented_model.json  - vertices / normals / uvs / triangles / skin weights / bone tree
  sedimented_atlas.png   - baked colour atlas
  clean_*.png            - the cleaned "body" sprites used for projection (debug)

The model is built in the sprites' own pose (fan arm raised, other hand resting on the skirt) so every
surface point can be textured by projecting the matching sprite straight onto it.  Before projecting,
the sprites are cleaned up so the result reads as a painted 3D object rather than a decal:
  * arms, hands and the fan are masked out of the "body" copies and in-painted with dress colour
  * the face is masked out of the "hair" copies
  * the black silhouette outline is eroded away (interior line art stays)
  * the painter's own large-scale shading is flattened so the game's lighting does the shading
Small parts (hands, collar, bow, rosettes, buckle, teeth, mouth) are real geometry in flat colours.

Model space: +Y up, +Z the direction she faces, +X her right-hand side.  Units: metres.
"""
import json, math, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SPRITES = os.path.join(HERE, "..", "sprites")
SPRITES_X4 = os.path.join(HERE, "..", "sprites_x4")   # Real-ESRGAN (realesrgan-x4plus-anime) 4x upscales of sprites/
OUT = os.path.join(HERE, "..", "model")
os.makedirs(OUT, exist_ok=True)

HEIGHT = 2.9           # metres, floor to top of hair
UPS = 4                # sprites are used at 4x: Real-ESRGAN output when present, else the vector-style clean-up
PALETTE = 56           # colours kept per sprite during the clean-up
ATLAS = 4096
GUTTER = 16
FALLBACK = np.array([0.20, 0.13, 0.22], np.float32)   # dark dress purple for unseen texels
HAIR_COLOUR = np.array([0.81, 0.79, 0.71], np.float32)   # sampled from the sprite's hair
HAIR_SHADOW = np.array([0.58, 0.50, 0.47], np.float32)
DELIGHT = 0.55         # 0 = keep the sprite's painted shading, 1 = flatten it completely
OUTLINE_ERODE = 3 * UPS   # px of silhouette outline to strip before projecting

# flat colours for the small geometric parts: (colour at t=0, colour at t=1) along a tube
SOLIDS = {
    "bone":   ((0.66, 0.58, 0.50), (0.84, 0.80, 0.72)),   # hands: darker at the knuckles, paler at the tips
    "ribbon": ((0.56, 0.52, 0.57), (0.56, 0.52, 0.57)),
    "collar": ((0.227, 0.161, 0.173), (0.29, 0.20, 0.20)),   # sampled from the front sprite's collar panels (25th / 75th percentile)
    "collar_in": ((0.07, 0.045, 0.06), (0.10, 0.065, 0.085)),   # the collar's inside, in shadow: it shows through the panel grooves as the sprite's black lines
    "mauve":  ((0.40, 0.17, 0.29), (0.50, 0.24, 0.36)),   # the bodice ribbon / bow: plum magenta
    "mauve_dk": ((0.18, 0.08, 0.15), (0.24, 0.10, 0.19)), # grooves between the cockade's six segments
    "gold":   ((0.82, 0.66, 0.26), (0.92, 0.80, 0.42)),
    "plate":  ((0.86, 0.84, 0.82), (0.86, 0.84, 0.82)),
    "mouth":  ((0.04, 0.02, 0.04), (0.08, 0.05, 0.08)),
    "skin":   ((0.74, 0.70, 0.60), (0.80, 0.76, 0.66)),   # the mask's base cream, for the neck
    "teeth":  ((0.90, 0.88, 0.82), (0.96, 0.95, 0.90)),
    "hairin": ((0.46, 0.43, 0.41), (0.52, 0.49, 0.46)),   # inside of the hair shell
    "fanleaf": ((0.36, 0.25, 0.34), (0.50, 0.37, 0.43)),  # the fan's cloth, sampled from the sprite
    "fanbone": ((0.60, 0.53, 0.52), (0.72, 0.65, 0.62)),  # fan ribs / web lines / tassel cap
    "lace":   ((0.50, 0.44, 0.43), (0.60, 0.54, 0.52)),   # grey-taupe cloth puffs along the fan's edge
    "lace_purple": ((0.48, 0.22, 0.60), (0.66, 0.36, 0.78)),  # the purple lace at the cuffs
    "sash":   ((0.25, 0.05, 0.14), (0.30, 0.08, 0.17)),   # waist band
    "knot":   ((0.27, 0.06, 0.15), (0.50, 0.35, 0.35)),   # the sash's knot and tails (build_texture overrides with sampled drape tones)
    "hair":   ((0.80, 0.78, 0.70), (0.81, 0.79, 0.71)),
    "bone_sed": ((0.78, 0.73, 0.64), (0.50, 0.31, 0.19)),  # fan hand: bone at the base, sediment-brown toward the tips
}

# ----------------------------------------------------------------------------- image helpers
def shift(a, dy, dx):
    return np.roll(a, (dy, dx), (0, 1))

def dilate_fill(rgb, solid, steps=None):
    """Fill non-solid pixels with the colour of the nearest solid pixel (jump flooding)."""
    h, w = solid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    sy = np.where(solid, yy, -1).astype(np.int32); sx = np.where(solid, xx, -1).astype(np.int32)
    best = np.where(solid, 0.0, np.inf).astype(np.float32)
    k = 1
    while k < max(h, w): k *= 2
    while k >= 1:
        for dy in (-k, 0, k):
            for dx in (-k, 0, k):
                if dy == 0 and dx == 0: continue
                cy = np.roll(sy, (dy, dx), (0, 1)); cx = np.roll(sx, (dy, dx), (0, 1))
                valid = cy >= 0
                if dy > 0: valid[:dy, :] = False
                elif dy < 0: valid[dy:, :] = False
                if dx > 0: valid[:, :dx] = False
                elif dx < 0: valid[:, dx:] = False
                d = (yy - cy).astype(np.float32) ** 2 + (xx - cx).astype(np.float32) ** 2
                take = valid & (d < best)
                best[take] = d[take]; sy[take] = cy[take]; sx[take] = cx[take]
        k //= 2
    sy = np.where(sy < 0, yy, sy); sx = np.where(sx < 0, xx, sx)
    return rgb[sy, sx]

def unpixelate(im, ups=UPS, colours=PALETTE):
    """Vector-style clean-up of a cel-shaded sprite: quantise to its palette, upscale, and smooth the
    boundaries between colour regions so pixel stair-steps become clean curves."""
    rgb = im[..., :3]; a = im[..., 3] > 0.5
    filled = dilate_fill(rgb, a)
    pil = Image.fromarray((filled * 255).astype(np.uint8)).quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    labels = np.asarray(pil, dtype=np.int32); pal = np.asarray(pil.getpalette()[: 3 * colours], np.float32).reshape(-1, 3) / 255
    labels = np.where(a, labels, colours)            # transparent = extra label
    nlab = colours + 1
    big = np.repeat(np.repeat(labels, ups, 0), ups, 1)
    h, w = big.shape
    r = max(1, int(round(0.8 * ups)))
    onehot = np.zeros((nlab, h, w), np.float32)
    for l in range(nlab):
        m = (big == l).astype(np.float32)
        if m.any(): onehot[l] = box_blur(box_blur(m, r), r)
    wgt = onehot ** 4; wsum = wgt.sum(0) + 1e-9
    out_a = 1.0 - wgt[colours] / wsum
    opaque = wgt[:colours].sum(0) + 1e-9
    out_rgb = np.tensordot(wgt[:colours] / opaque, pal, axes=(0, 0))
    return np.dstack([out_rgb, (out_a > 0.5).astype(np.float32)]).astype(np.float32)

def mirror_fill(rgb, solid, axis):
    """Fill non-solid pixels from their mirror image across the vertical axis where that pixel is solid
    (the dress is near-symmetric, so this gives real pattern instead of streaks), then nearest-fill the rest."""
    h, w = solid.shape
    cols = np.arange(w); mc = np.rint(2 * axis - cols).astype(int)
    ok = (mc >= 0) & (mc < w); mc = np.clip(mc, 0, w - 1)
    src_solid = solid[:, mc] & ok[None, :]
    take = (~solid) & src_solid
    out = rgb.copy(); out[take] = rgb[:, mc][take]
    return dilate_fill(out, solid | take)

def erode(solid, r):
    out = solid.copy()
    for _ in range(r):
        out = out & shift(out, 1, 0) & shift(out, -1, 0) & shift(out, 0, 1) & shift(out, 0, -1)
    return out

def box_blur(a, r):
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

def delight(rgb, solid, k, r=22):
    """Flatten large-scale painted shading while keeping the pattern detail."""
    L = 0.30 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    sm = solid.astype(np.float32)
    Lb = box_blur(L * sm, r) / np.maximum(box_blur(sm, r), 1e-3)
    mean = L[solid].mean()
    f = (mean / np.maximum(Lb, 0.06)) ** k
    return np.clip(rgb * f[..., None], 0, 1)

# ----------------------------------------------------------------------------- sprites
FACE_MASKS = {   # the face, masked out of the "hair" copies
    "Front": [(28, 104, 108, 160)], "Back": [], "Left": [(26, 98, 58, 100)], "Right": [(26, 98, 131, 173)],
}
PATCH_FROM = {   # (row0, row1, col0, col1, dx): fill this box from the pixels dx columns away (same rows), feathered
    "Front": [(186, 224, 118, 158, -46), (196, 258, 118, 166, -50)],   # the painted waist tie; the lap hand (both geometry now)
}
PATCH_FROM_V = {}
def feather_box(h, w, ra, rb, ca, cb, m):
    """Blend weight 1 inside the box, falling to 0 over m px at its edges."""
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum(np.minimum(yy - ra, rb - 1 - yy), np.minimum(xx - ca, cb - 1 - xx)).astype(np.float32)
    return np.clip((d + m) / m, 0, 1) * (d > -m)
LIMB_MASKS = {   # arms / hands / fan, masked out of the "body" copies
    "Front": [(40, 218, 0, 84), (150, 218, 158, 210)],
    "Back":  [(28, 148, 158, 253), (118, 205, 193, 240)],
    "Left":  [(96, 262, 0, 126)],
    "Right": [(96, 262, 106, 231)],
}

PATCH_FROM_SPRITE = {   # (row0, row1, col0, col1, source sprite, dcol): paint this box with the source sprite's pixels
    "Front": [(122, 162, 114, 160, "Back", -15)],     # the cockade (it is geometry now) <- the back's plain bodice
}
_IM_CACHE = {}
def load_sprite(name):
    if name not in _IM_CACHE:
        x4 = os.path.join(SPRITES_X4, f"Sisyphe-The_Sedimented-{name}.png")
        if os.path.exists(x4):
            im = np.asarray(Image.open(x4).convert("RGBA")).astype(np.float32) / 255
        else:
            im = np.asarray(Image.open(os.path.join(SPRITES, f"Sisyphe-The_Sedimented-{name}.png")).convert("RGBA")).astype(np.float32) / 255
            im = unpixelate(im)
        solid = im[..., 3] > 0.5
        _IM_CACHE[name] = (im, delight(im[..., :3], solid, DELIGHT, r=22 * UPS))
    return _IM_CACHE[name]

class Sprite:
    def __init__(self, name):
        im, _ = load_sprite(name)
        self.name = name
        self.alpha = im[..., 3]
        solid = self.alpha > 0.5
        self.h, self.w = solid.shape
        rows = np.where(solid.any(1))[0]; self.top, self.bot = int(rows.min()), int(rows.max())
        self.s = HEIGHT / (self.bot - self.top)           # metres per pixel
        r0 = self.top + int((self.bot - self.top) * 0.86); r1 = self.top + int((self.bot - self.top) * 0.92)
        cols = np.where(solid[r0:r1].any(0))[0]
        self.axis = (cols.min() + cols.max()) / 2.0       # column of the vertical body axis (hem centre)
        if name == "Front": self.axis = 136.0 * UPS + (UPS - 1) / 2   # the hem is lopsided; head and torso centre on 136
        self.orig = im[..., :3]
        rgb = load_sprite(name)[1].copy()
        for (ra, rb, ca, cb, src, dc) in PATCH_FROM_SPRITE.get(name, []):
            ra, rb, ca, cb, dc = ra * UPS, rb * UPS, ca * UPS, cb * UPS, dc * UPS
            rgb[ra:rb, ca:cb] = load_sprite(src)[1][ra:rb, ca + dc:cb + dc]
        self.raw = dilate_fill(rgb, solid)
        core = erode(solid, OUTLINE_ERODE)
        self.limb = dilate_fill(rgb, core); self.limb_a = core
        body = core.copy()
        for (ra, rb, ca, cb) in LIMB_MASKS[name]: body[ra * UPS:rb * UPS, ca * UPS:cb * UPS] = False
        fill = lambda img, m: mirror_fill(img, m, self.axis)      # all four views: the dress is near-symmetric
        for (ra, rb, ca, cb, dx) in PATCH_FROM.get(name, []):
            ra, rb, ca, cb, dx = ra * UPS, rb * UPS, ca * UPS, cb * UPS, dx * UPS
            src = np.roll(rgb, -dx, axis=1)
            wgt = feather_box(self.h, self.w, ra, rb, ca, cb, 6 * UPS)[..., None]
            rgb = rgb * (1 - wgt) + src * wgt
        self.body = fill(rgb, body); self.body_a = body
        hair = body.copy()
        for (ra, rb, ca, cb) in FACE_MASKS[name]: hair[ra * UPS:rb * UPS, ca * UPS:cb * UPS] = False
        self.hair = fill(rgb, hair); self.hair_a = hair
        print(f"sprite {name}: {self.w}x{self.h} rows {self.top}-{self.bot} axis col {self.axis:.1f} scale {self.s*1000:.2f} mm/px")

    def sample(self, row, col, variant):
        rgb_img, a_img = {"body": (self.body, self.body_a), "hair": (self.hair, self.hair_a)}.get(variant, (self.limb, self.limb_a))
        r = np.clip(row, 0, self.h - 1.001); c = np.clip(col, 0, self.w - 1.001)
        r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int); fr = (r - r0)[..., None]; fc = (c - c0)[..., None]
        rgb = (rgb_img[r0, c0] * (1-fr) * (1-fc) + rgb_img[r0+1, c0] * fr * (1-fc)
               + rgb_img[r0, c0+1] * (1-fr) * fc + rgb_img[r0+1, c0+1] * fr * fc)
        a = a_img[np.rint(r).astype(int), np.rint(c).astype(int)]
        inside = (row >= 0) & (row < self.h) & (col >= 0) & (col < self.w)
        return rgb, a & inside

SPR = {n: Sprite(n) for n in ("Front", "Back", "Left", "Right")}
F = SPR["Front"]
F.s0 = F.s * UPS                                 # metres per ORIGINAL sprite pixel
def Y(row): return (F.bot - row * UPS) * F.s      # original front-sprite row -> model height
def X(col): return (F.axis - col * UPS) * F.s     # original front-sprite column -> model x

VIEWS = [
    ("Front", np.array([0, 0,  1.0]), lambda S, P: (S.bot - P[..., 1] / S.s, S.axis - P[..., 0] / S.s)),
    ("Back",  np.array([0, 0, -1.0]), lambda S, P: (S.bot - P[..., 1] / S.s, S.axis + P[..., 0] / S.s)),
    ("Left",  np.array([-1.0, 0, 0]), lambda S, P: (S.bot - P[..., 1] / S.s, S.axis - P[..., 2] / S.s)),
    ("Right", np.array([ 1.0, 0, 0]), lambda S, P: (S.bot - P[..., 1] / S.s, S.axis + P[..., 2] / S.s)),
]

def shade_hair(P, N):
    """The hair is a flat cream mass in the sprite with a darker lower back: paint it by rule."""
    dx = P[..., 0]; dz = P[..., 2] - 0.06
    rh = np.maximum(np.sqrt(dx * dx + dz * dz), 1e-6)
    back = np.clip(dz / rh, 0, 1)
    th = np.arctan2(dx, -dz)
    k = 0.55 * back * smooth((2.58 - P[..., 1]) / 0.30) + 0.35 * smooth((2.32 - P[..., 1]) / 0.12)
    k = np.clip(k, 0, 1)
    col = HAIR_COLOUR[None, None, :] * (1 - k[..., None]) + HAIR_SHADOW[None, None, :] * k[..., None]
    col = col * (1.0 + 0.04 * np.clip(N[..., 1], 0, 1))[..., None]
    g = hair_strands(P[..., 0], P[..., 1], P[..., 2]); gf = hair_strands(P[..., 0], P[..., 1], P[..., 2], n=47, width=0.20)
    # beside a lock the strands run straight down, as the lock's own do, so the two islands meet without a visible change
    thl = np.arctan2(P[..., 0], P[..., 2] - HAIR_C[2]); dl = np.full(np.shape(thl), 9.0)
    for tk, yk in _LOCK_THY: dl = np.minimum(dl, np.sqrt(((thl - tk) * 0.30) ** 2 + (P[..., 1] - yk) ** 2))
    wl = smooth((0.11 - dl) / 0.07)
    gv = np.exp(-(((((thl * 36 / (2 * np.pi)) + 0.08 * np.sin(5 * P[..., 1])) % 1.0) - 0.5) / 0.14) ** 2)
    g = g * (1 - wl) + 0.8 * gv * wl; gf = gf * (1 - wl)
    # no painted strands at the island's pole (the crown, within ~15 cm of the head's axis): the pinched texels there
    # have no stable tangent direction, so anything painted turns into rings. The mesh grooves carry the flow there.
    pole = smooth((np.sqrt(P[..., 0] ** 2 + (P[..., 2] - HAIR_C[2]) ** 2) - 0.05) / 0.12)
    g = g * pole; gf = gf * pole
    col = col * (1.0 - 0.14 * g - 0.04 * gf)[..., None]              # the gathered strands, and fine streaks between them
    return np.clip(col, 0, 1)

def shade(P, N, variant):
    """Colour for surface points P with normals N by blending the four sprite projections."""
    if variant == "hair": return shade_hair(P, N)
    acc = np.zeros(P.shape[:-1] + (3,), np.float32); wsum = np.zeros(P.shape[:-1], np.float32)
    Nh = N.copy(); Nh[..., 1] = 0
    ln = np.linalg.norm(Nh, axis=-1, keepdims=True)
    Nh = np.where(ln > 0.05, Nh / np.maximum(ln, 1e-6), np.array([0, 0, 1.0]))
    invalid_w = 0.02 if variant == "hair" else 0.2
    for name, d, proj in VIEWS:
        S = SPR[name]
        w = np.clip((Nh * d).sum(-1), 0, None) ** 1.5
        row, col = proj(S, P)
        rgb, ok = S.sample(row, col, variant)
        w = w * np.where(ok, 1.0, invalid_w)
        acc += rgb * w[..., None]; wsum += w
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    out[wsum < 1e-4] = HAIR_COLOUR if variant == "hair" else FALLBACK
    return out

# ----------------------------------------------------------------------------- geometry helpers
class Part:
    def __init__(self, name, pos, nrm, weight_fn, variant="body", solid=None):
        self.name = name; self.pos = pos; self.nrm = nrm; self.weight_fn = weight_fn; self.variant = variant
        self.solid = solid                      # key into SOLIDS: flat colour instead of projection
        self.nr, self.ns = pos.shape[0] - 1, pos.shape[1] - 1
        self.rect = None; self.tube_t = None
        self.underside = None                   # colour forced on down-facing texels (skirt, hair)
        self.bake_nrm = None                    # normals to project with, when they differ from the mesh normals
        self.tint = 1.0                         # brightness multiplier for the projected colour
        self.cut = None                         # predicate(P) -> True where triangles are removed

def grid_normals(P):
    du = np.zeros_like(P); dv = np.zeros_like(P)
    du[1:-1] = P[2:] - P[:-2]; du[0] = P[1] - P[0]; du[-1] = P[-1] - P[-2]
    Q = P[:, :-1]; d = np.roll(Q, -1, 1) - np.roll(Q, 1, 1)
    dv[:, :-1] = d; dv[:, -1] = d[:, 0]
    n = np.cross(dv, du)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(ln > 1e-9, n / np.maximum(ln, 1e-9), 0)
    for i in (0, P.shape[0] - 1):
        bad = (np.abs(n[i]).sum(-1) < 0.5); src = n[1] if i == 0 else n[-2]; n[i][bad] = src[bad]
    return n

def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def unit(v): v = np.array(v, np.float32); return v / np.linalg.norm(v)

def lathe(name, profile, segs, rows, weight_fn, variant="body", relief=None):
    """profile: list of (y, a, zf, zb, cz): x half-width, front/back half-depth, centre z offset.
    relief(theta, y, r) -> radius offset for surface detail."""
    prof = np.array(profile, np.float32)
    pts = np.c_[prof[:, 0], (prof[:, 1] + prof[:, 2] + prof[:, 3]) / 3]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    if callable(rows): t = np.asarray(rows(cum, prof[:, 0]), np.float64); rows = len(t) - 1     # given outright
    else: t = np.linspace(0, cum[-1], rows + 1)
    y = np.interp(t, cum, prof[:, 0]); a = np.interp(t, cum, prof[:, 1])
    zf = np.interp(t, cum, prof[:, 2]); zb = np.interp(t, cum, prof[:, 3]); cz = np.interp(t, cum, prof[:, 4])
    if isinstance(segs, np.ndarray): th = np.asarray(segs, np.float64); segs = len(th) - 1       # given outright
    else: th = np.linspace(0, 2 * math.pi, segs + 1)
    sn, cs = np.sin(th), np.cos(th)
    P = np.zeros((rows + 1, segs + 1, 3), np.float32)
    for i in range(rows + 1):
        b = np.where(-cs > 0, zf[i], zb[i])
        r = 1.0 / np.sqrt((sn / max(a[i], 1e-4)) ** 2 + (cs / np.maximum(b, 1e-4)) ** 2)
        r = np.where(a[i] < 1e-3, 0, r)
        if relief is not None and a[i] > 1e-3: r = np.maximum(r + relief(th, y[i], r), 0.01)
        P[i, :, 0] = r * sn; P[i, :, 1] = y[i]; P[i, :, 2] = cz[i] - r * cs
    N = grid_normals(P)
    C = np.zeros_like(P); C[..., 1] = P[..., 1]; C[..., 2] = cz[:, None]
    flip = ((P - C) * N).sum(-1) < 0; N[flip] *= -1
    for i in (0, rows):
        if a[i] < 1e-3: N[i] = np.array([0, -1, 0]) if y[i] < y[rows // 2] else np.array([0, 1, 0])
    return Part(name, P, N, weight_fn, variant)

def dense_samples(lo, hi, n_coarse, d_lo, d_hi, n_fine):
    """n_coarse even steps over lo..hi, with the band d_lo..d_hi resampled at n_fine steps instead."""
    coarse = np.linspace(lo, hi, n_coarse + 1); fine = np.linspace(d_lo, d_hi, n_fine + 1)
    return np.sort(np.concatenate([coarse[(coarse < d_lo - 1e-9) | (coarse > d_hi + 1e-9)], fine]))

def lathe_open(name, profile, segs, rows, weight_fn, opening, variant="body", relief=None, scale=1.0):
    """Like lathe(), but each row only spans the closed part of the revolution: opening(y) gives the
    half-angle (radians, measured from straight ahead) that is left open.  Rows sweep from the
    opening's one edge, round the back, to its other edge, so the edge is a smooth curve."""
    prof = np.array(profile, np.float32)
    pts = np.c_[prof[:, 0], (prof[:, 1] + prof[:, 2] + prof[:, 3]) / 3]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, cum[-1], rows + 1)
    y = np.interp(t, cum, prof[:, 0]); a = np.interp(t, cum, prof[:, 1]) * scale
    zf = np.interp(t, cum, prof[:, 2]) * scale; zb = np.interp(t, cum, prof[:, 3]) * scale; cz = np.interp(t, cum, prof[:, 4])
    P = np.zeros((rows + 1, segs + 1, 3), np.float32)
    for i in range(rows + 1):
        half = math.pi - float(opening(y[i]))                  # closed half-span, measured from the back
        th = np.linspace(-half, half, segs + 1); sn, cs = np.sin(th), np.cos(th)
        b = np.where(-cs > 0, zf[i], zb[i])
        r = 1.0 / np.sqrt((sn / max(a[i], 1e-4)) ** 2 + (cs / np.maximum(b, 1e-4)) ** 2)
        r = np.where(a[i] < 1e-3, 0, r)
        if relief is not None and a[i] > 1e-3: r = np.maximum(r + relief(th, y[i], r), 0.01)
        P[i, :, 0] = r * sn; P[i, :, 1] = y[i]; P[i, :, 2] = cz[i] - r * cs
    # normals: finite differences without wrap-around
    du = np.zeros_like(P); dv = np.zeros_like(P)
    du[1:-1] = P[2:] - P[:-2]; du[0] = P[1] - P[0]; du[-1] = P[-1] - P[-2]
    dv[:, 1:-1] = P[:, 2:] - P[:, :-2]; dv[:, 0] = P[:, 1] - P[:, 0]; dv[:, -1] = P[:, -1] - P[:, -2]
    N = np.cross(dv, du); ln = np.linalg.norm(N, axis=-1, keepdims=True); N = np.where(ln > 1e-9, N / np.maximum(ln, 1e-9), 0)
    C = np.zeros_like(P); C[..., 1] = P[..., 1]; C[..., 2] = cz[:, None]
    flip = ((P - C) * N).sum(-1) < 0; N[flip] *= -1
    for i in (0, rows):
        if a[i] < 1e-3: N[i] = np.array([0, -1, 0]) if y[i] < y[rows // 2] else np.array([0, 1, 0])
    part = Part(name, P, N, weight_fn, variant); part.open = True
    return part

def bent_tube(name, A, B, droop, radii, segs, rows, weight_fn, variant="limb", solid=None, flip=False, pinch=0.0):
    """Like tube(), but the centre line sags by `droop` (a vector) toward the far end, so the far rim is
    offset from the arm's axis; `pinch` flattens the far rim's upper wall against the axis (cloth resting on the arm)."""
    A = np.array(A, np.float32); B = np.array(B, np.float32); droop = np.array(droop, np.float32)
    ax = unit(B - A); u = unit(np.cross(ax, (0, 1, 0))); v = np.cross(ax, u)
    rt = np.array(radii, np.float32)
    t = np.linspace(0, 1, rows + 1); r = np.interp(t, rt[:, 0], rt[:, 1])
    th = np.linspace(0, 2 * math.pi, segs + 1)
    P = np.zeros((rows + 1, segs + 1, 3), np.float32)
    for i in range(rows + 1):
        c = A + (B - A) * t[i] + droop * smooth(t[i]) ** 2
        ring = np.outer(np.cos(th), u) + np.outer(np.sin(th), v)
        upness = np.clip(ring @ np.array([0, 1, 0], np.float32), 0, 1)        # 1 on the top of the ring
        rr = r[i] * (1 - pinch * upness * smooth((t[i] - 0.3) / 0.7))
        P[i] = c + ring * rr[:, None]
    N = grid_normals(P)
    C = np.array([A + (B - A) * tt + droop * smooth(tt) ** 2 for tt in t])
    fl = ((P - C[:, None]) * N).sum(-1) < 0; N[fl] *= -1
    for i in (0, rows):
        if r[i] < 1e-3: N[i] = -ax if i == 0 else ax
    if flip: N = -N
    part = Part(name, P, N, weight_fn, variant, solid); part.tube_t = t
    return part

def tube(name, A, B, radii, segs, rows, weight_fn, variant="limb", up_hint=(0, 1, 0), flat=(1.0, 1.0), solid=None, flip=False, phase=0.0):
    """Capsule-ish tube from A to B. radii: list of (t, r). flat scales the two cross-section axes.
    flip=True turns it inside out (interior walls visible)."""
    A = np.array(A, np.float32); B = np.array(B, np.float32)
    ax = B - A; L = np.linalg.norm(ax); ax /= L
    u = np.cross(ax, up_hint)
    if np.linalg.norm(u) < 1e-3: u = np.cross(ax, (1, 0, 0))
    u /= np.linalg.norm(u); v = np.cross(ax, u)
    rt = np.array(radii, np.float32)
    t = np.linspace(0, 1, rows + 1); r = np.interp(t, rt[:, 0], rt[:, 1])
    th = np.linspace(0, 2 * math.pi, segs + 1) + phase
    P = np.zeros((rows + 1, segs + 1, 3), np.float32)
    for i in range(rows + 1):
        P[i] = A + ax * (t[i] * L) + np.outer(np.cos(th) * r[i] * flat[0], u) + np.outer(np.sin(th) * r[i] * flat[1], v)
    N = grid_normals(P)
    C = A + np.outer(t * L, ax)
    fl = ((P - C[:, None]) * N).sum(-1) < 0; N[fl] *= -1
    for i in (0, rows):
        if r[i] < 1e-3: N[i] = -ax if i == 0 else ax
    if flip: N = -N
    part = Part(name, P, N, weight_fn, variant, solid); part.tube_t = t
    return part

def polytube(name, pts, radius, segs, weight_fn, solid, up_hint=(0, 1, 0), closed=False, flat=(1.0, 1.0)):
    """Tube along a 3D polyline. radius: scalar or per-point list. flat scales the two cross-section axes
    (the first lies across the path, the second along up_hint): a ribbon is flat=(1, small)."""
    pts = np.array(pts, np.float32); n_ = len(pts)
    rad = np.full(n_, radius, np.float32) if np.isscalar(radius) else np.array(radius, np.float32)
    th = np.linspace(0, 2 * math.pi, segs + 1)
    P = np.zeros((n_, segs + 1, 3), np.float32)
    up_hint = unit(up_hint)
    for i in range(n_):
        tangent = pts[min(i + 1, n_ - 1)] - pts[max(i - 1, 0)]
        if closed:
            tangent = pts[(i + 1) % n_] - pts[(i - 1) % n_]
        tangent = unit(tangent)
        u = np.cross(tangent, up_hint)
        if np.linalg.norm(u) < 1e-3: u = np.cross(tangent, (1, 0, 0))
        u = unit(u); v = np.cross(tangent, u)
        P[i] = pts[i] + np.outer(np.cos(th) * rad[i] * flat[0], u) + np.outer(np.sin(th) * rad[i] * flat[1], v)
    N = grid_normals(P)
    C = pts
    fl = ((P - C[:, None]) * N).sum(-1) < 0; N[fl] *= -1
    part = Part(name, P, N, weight_fn, "limb", solid); part.tube_t = np.linspace(0, 1, n_)
    return part

def metaball_mesh(spheres, k, voxel):
    """Smooth union of spheres [(centre, r)] as a distance field, meshed with marching cubes.
    Returns (verts, faces, normals) in model space; normals point outward."""
    from skimage.measure import marching_cubes
    C = np.array([c for c, r in spheres], np.float32); R = np.array([r for c, r in spheres], np.float32)
    lo = (C - R[:, None]).min(0) - 2 * k - 2 * voxel; hi = (C + R[:, None]).max(0) + 2 * k + 2 * voxel
    xs = np.arange(lo[0], hi[0], voxel); ys = np.arange(lo[1], hi[1], voxel); zs = np.arange(lo[2], hi[2], voxel)
    X, Y_, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    f = np.full(X.shape, 1e9, np.float32)
    for c, r in spheres:
        d = np.sqrt((X - c[0]) ** 2 + (Y_ - c[1]) ** 2 + (Z - c[2]) ** 2) - r
        h = np.clip(0.5 + 0.5 * (f - d) / k, 0, 1)
        f = f * (1 - h) + d * h - k * h * (1 - h)                      # polynomial smooth-min
    verts, faces, _, _ = marching_cubes(f, level=0.0, spacing=(voxel, voxel, voxel))
    verts = verts + lo
    # normals from the field gradient (outside is positive)
    g = np.stack(np.gradient(f, voxel), -1)
    idx = np.clip(np.rint((verts - lo) / voxel).astype(int), 0, np.array(f.shape) - 1)
    N = g[idx[:, 0], idx[:, 1], idx[:, 2]]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return verts.astype(np.float32), faces, N.astype(np.float32)

def blob(name, centre, radii, axis_dir, up_hint, segs, rows, weight_fn, solid, variant="limb"):
    """Ellipsoid: radii = (along axis_dir, across, thickness)."""
    axis_dir = unit(axis_dir); A = np.array(centre) - axis_dir * radii[0]; B = np.array(centre) + axis_dir * radii[0]
    prof = [(k, math.sqrt(max(0.0, 1 - (2 * k - 1) ** 2))) for k in np.linspace(0, 1, 9)]
    return tube(name, A, B, prof, segs, rows, weight_fn, variant, up_hint=up_hint, flat=(radii[1], radii[2]), solid=solid)

# ----------------------------------------------------------------------------- rig
BONES = []
def bone(name, parent, pos): BONES.append((name, parent, tuple(float(v) for v in pos))); return name
ROOT = bone("Root", None, (0, 0, 0))
HIPS = bone("Hips", ROOT, (0, Y(185), 0.03))
SK1 = bone("Skirt_1", HIPS, (0, 1.05, 0.0)); SK2 = bone("Skirt_2", SK1, (0, 0.62, 0.0)); SK3 = bone("Skirt_3", SK2, (0, 0.22, 0.0))
SPINE = bone("Spine", HIPS, (0, 1.65, 0.05)); CHEST = bone("Chest", SPINE, (0, 1.85, 0.08))
NECK = bone("Neck", CHEST, (0, 2.05, 0.07)); HEAD = bone("Head", NECK, (0, 2.20, 0.06)); BUN = bone("HairBun", HEAD, (0.14, 2.70, -0.03))
UPPER_LEN, FORE_LEN = 0.50, 0.32                          # the same on both sides
SH_R = np.array([0.19, 1.97, 0.12], np.float32)
EL_R = SH_R + unit((0.20, -0.37, 0.14)) * UPPER_LEN
WR_R = EL_R + unit((0.25, 0.85, 0.35)) * FORE_LEN         # forearm raised, so the hand leaves the cuff along its axis
AX_R = unit(WR_R - EL_R)
PALM_DIR_R = unit(0.7 * AX_R + 0.3 * np.array([0, 1.0, 0]))
fan_up = unit((-0.18, 1.0, 0.05))                         # leaf leans in toward her face
_n0 = unit((0.6, 0.0, 0.8)); fan_n = unit(_n0 - fan_up * np.dot(_n0, fan_up)); fan_right = unit(np.cross(fan_up, fan_n))
fan_base = WR_R + PALM_DIR_R * 0.13                        # palm centre, flat on the leaf's front face
FAN_PIVOT = tuple(float(v) for v in (fan_base - fan_n * 0.05 + fan_right * 0.02))
SH_R, EL_R, WR_R = tuple(map(float, SH_R)), tuple(map(float, EL_R)), tuple(map(float, WR_R))
UA_R = bone("UpperArm_R", CHEST, SH_R); LA_R = bone("LowerArm_R", UA_R, EL_R); HA_R = bone("Hand_R", LA_R, WR_R)
FAN = bone("Fan", HA_R, FAN_PIVOT)
RIB1 = bone("Streamer_1", FAN, (0.60, Y(140), 0.50)); RIB2 = bone("Streamer_2", RIB1, (0.60, Y(178), 0.50))
SH_L = np.array([-0.19, 1.97, 0.12], np.float32)
EL_L = SH_L + unit((-0.30, -0.46, 0.10)) * UPPER_LEN      # lifted a touch so the cuff clears the drape in the idle sway
WR_L = EL_L + unit((0.13, -0.06, 0.23)) * FORE_LEN
SH_L, EL_L, WR_L = tuple(map(float, SH_L)), tuple(map(float, EL_L)), tuple(map(float, WR_L))
UA_L = bone("UpperArm_L", CHEST, SH_L); LA_L = bone("LowerArm_L", UA_L, EL_L); HA_L = bone("Hand_L", LA_L, WR_L)
BONE_INDEX = {b[0]: i for i, b in enumerate(BONES)}

def chain_weights(chain):
    chain = sorted(chain, key=lambda c: c[1])
    def fn(P, part, i, j):
        y = P[1]
        if y <= chain[0][1]: return [(chain[0][0], 1.0)]
        if y >= chain[-1][1]: return [(chain[-1][0], 1.0)]
        for (b0, y0), (b1, y1) in zip(chain, chain[1:]):
            if y0 <= y <= y1:
                f = (y - y0) / (y1 - y0); f = f * f * (3 - 2 * f)
                return [(b0, 1 - f), (b1, f)]
    return fn
def single(bname): return lambda P, part, i, j: [(bname, 1.0)]
def tube_weights(b_start, b_end, blend_from=0.8):
    def fn(P, part, i, j):
        t = part.tube_t[i]
        if b_end is None or t < blend_from: return [(b_start, 1.0)]
        f = min(1.0, (t - blend_from) / (1 - blend_from) * 0.6)
        return [(b_start, 1 - f), (b_end, f)]
    return fn

# ----------------------------------------------------------------------------- skirt
parts = []
skirt_profile = [
    (Y(179), 0.00, 0.00, 0.00, 0.03),      # closed at the waist so you can't see down into the skirt from behind
    (Y(181), 0.14, 0.12, 0.11, 0.03),
    (Y(184), 0.17, 0.15, 0.14, 0.02),
    (Y(192), 0.27, 0.25, 0.30, 0.00),
    (Y(200), 0.37, 0.36, 0.50, 0.00),
    (Y(220), 0.52, 0.50, 0.60, 0.00),
    (Y(250), 0.52, 0.50, 0.56, 0.00),
    (Y(280), 0.52, 0.53, 0.58, 0.00),
    (Y(300), 0.58, 0.55, 0.65, 0.00),
    (Y(312), 0.71, 0.70, 0.75, 0.00),
    (Y(322), 0.72, 0.72, 0.76, 0.00),
    (Y(330), 0.81, 0.85, 0.85, 0.00),
    (Y(350), 0.81, 0.85, 0.85, 0.00),
    (Y(360), 0.68, 0.70, 0.70, 0.00),
    (Y(366), 0.30, 0.30, 0.30, 0.00),
    (Y(368), 0.00, 0.00, 0.00, 0.00),
]
# the skirt's big vertical creases (generator theta: 0 = back), as the sprite's black lines: irregular, a few deep ones
CREASES = [(0.15, 0.040, 0.10), (0.70, 0.030, 0.08), (1.30, 0.045, 0.11), (1.95, 0.028, 0.08), (2.50, 0.042, 0.10),
           (3.05, 0.030, 0.08), (3.65, 0.048, 0.11), (4.25, 0.032, 0.08), (4.85, 0.040, 0.10), (5.45, 0.030, 0.08), (5.95, 0.044, 0.11)]
def crease_field(th):
    """Sum of narrow V-grooves at the crease angles: 1 at a crease's centre, 0 between them."""
    g = 0.0
    for (a, depth, width) in CREASES:
        d = np.abs(((th - a + np.pi) % (2 * np.pi)) - np.pi)
        g = g + (depth / 0.048) * np.exp(-(d / width) ** 2)
    return g

def skirt_relief(th, yy, r):
    waist = Y(183)
    f = smooth((waist - yy) / (waist - Y(300)))                 # folds grow from the waist down
    folds = 0.018 * f * np.cos(18 * th + 0.3) + 0.008 * f * np.cos(7 * th + 2.0)
    tier1 = smooth((yy - Y(332)) / (Y(300) - Y(332))) * smooth((Y(298) - yy) / 0.06)
    tier2 = smooth((yy - Y(360)) / (Y(332) - Y(360))) * smooth((Y(330) - yy) / 0.05)
    scallop = 0.030 * tier1 * np.abs(np.sin(11 * th + 0.4)) + 0.035 * tier2 * np.abs(np.sin(13 * th))
    back = np.clip(np.cos(th), 0, None) ** 2
    bustle = 0.06 * back * smooth((yy - Y(245)) / 0.18) * smooth((Y(178) - yy) / 0.12)
    bustle += 0.02 * back * smooth((yy - Y(300)) / 0.2) * smooth((Y(240) - yy) / 0.1) * np.cos(5 * th)
    return folds + scallop + bustle
skirt = lathe("Skirt", skirt_profile, 96, 56, chain_weights([(HIPS, 1.40), (SK1, 1.05), (SK2, 0.62), (SK3, 0.22)]), relief=skirt_relief)
def stitch_relief(part, seam=0.010, stitch=0.005):
    """Press the surface in along the sprite's dark seam strokes and raise it along the red stitches."""
    col = shade(part.pos, part.nrm, part.variant)
    lum = 0.30 * col[..., 0] + 0.59 * col[..., 1] + 0.11 * col[..., 2]
    local = box_blur(lum, 3)                                   # neighbourhood brightness on the grid
    dark = smooth((0.22 - lum) / 0.12) * smooth((local - lum - 0.10) / 0.10)   # dark AND thinner than its surroundings
    red = smooth((col[..., 0] - col[..., 1] - 0.22) / 0.15) * smooth((col[..., 0] - 0.35) / 0.1)
    d = -seam * dark + stitch * red
    part.pos = (part.pos + part.nrm * d[..., None]).astype(np.float32)
    part.nrm = grid_normals(part.pos)
    C = np.zeros_like(part.pos); C[..., 0] = part.pos[..., 0].mean(axis=1, keepdims=True); C[..., 2] = part.pos[..., 2].mean(axis=1, keepdims=True); C[..., 1] = part.pos[..., 1]
    fl = ((part.pos - C) * part.nrm).sum(-1) < 0; part.nrm[fl] *= -1
stitch_relief(skirt, 0.006, 0.004)
skirt.underside = FALLBACK; parts.append(skirt)
# overskirt: a second layer draped over the hips, parted at the centre front, hanging lower at the back
over_profile = [(y_, a_ + 0.035, zf_ + 0.035, zb_ + 0.035, cz_) for (y_, a_, zf_, zb_, cz_) in skirt_profile if Y(312) <= y_ <= Y(182)]
def over_opening(yy): return 0.55 + 0.25 * float(smooth((Y(200) - yy) / 0.6))
def over_relief(th, yy, r):
    back = np.clip(np.cos(th), 0, None) ** 1.5
    tiers = sum(0.028 * np.exp(-((yy - y0) / 0.035) ** 2) for y0 in (Y(212), Y(240), Y(268)))
    return back * tiers + 0.010 * np.cos(9 * th) * smooth((Y(195) - yy) / 0.3)
over = lathe_open("Overskirt", over_profile, 72, 40, chain_weights([(HIPS, 1.40), (SK1, 1.05), (SK2, 0.62)]), over_opening, relief=over_relief)
def over_cut(P):
    dx, dz = P[0], P[2]; rh = math.sqrt(dx * dx + dz * dz) + 1e-6
    front = max(0.0, -dz / rh)
    hem = Y(305) + front ** 1.5 * (Y(248) - Y(305))        # hem rises toward the front
    return P[1] < hem
over.cut = over_cut; over.underside = FALLBACK; parts.append(over)
# waist sash wrapping the top of the overskirt, tied at the centre front
_sp = sorted(skirt_profile); _sy = [q[0] for q in _sp]
def _skirt_r(yy, i): return float(np.interp(yy, _sy, [q[i] for q in _sp]))
def _sash_row(yy, extra): return (yy, _skirt_r(yy, 1) + 0.035 + extra, _skirt_r(yy, 2) + 0.035 + extra, _skirt_r(yy, 3) + 0.035 + extra, 0.0)
sash_profile = [_sash_row(Y(178), 0.010), _sash_row(Y(187), 0.018), _sash_row(Y(197), 0.012)]
# the sash is projected from the sprites (unpatched "limb" copies, so the painted tie and fold strokes come through)
_sash = lathe("Sash", sash_profile, 96, 6, chain_weights([(HIPS, 1.45), (SPINE, 1.6)]), variant="limb",
              relief=lambda th, yy, r: 0.009 * np.cos(16 * th + 0.5) + 0.004 * np.cos(5 * th))
parts.append(_sash)
# the sash's knot: a big rounded knot just under the band at the centre front, with two broad flat tails
# hanging down and outward over the drape's front panels (as the sprite draws it)
def _drape_z(yy): return _skirt_r(yy, 2) + 0.035 + 0.022 + 0.045       # just outside the drape's sculpted front surface
# the knot itself is part of the body field (build_body blends it into the band); its centre is where the band's
# two halves meet after sagging at the centre front
KNOT_Y = (Y(178) + Y(197)) / 2 - 0.048
knot = np.array([0.0, KNOT_Y, _drape_z(KNOT_Y) + 0.010])
for sx in (1, -1):
    # a ribbon end: from under the knot, down and outward over the drape, tapering to a point; the band's own cloth
    ts = np.linspace(0, 1, 7)
    path = [np.array([sx * (0.025 + 0.16 * t), Y(197) + (Y(242) - Y(197)) * t, _drape_z(Y(197) + (Y(242) - Y(197)) * t)]) for t in ts]
    parts.append(polytube(f"SashTail_{'R' if sx > 0 else 'L'}", path, [0.040, 0.048, 0.052, 0.052, 0.048, 0.036, 0.004], 12, single(HIPS), "sash",
                          up_hint=(0, 0, 1), flat=(1.0, 0.18)))

# ----------------------------------------------------------------------------- torso + collar + bow
torso_profile = [
    (Y(189), 0.02, 0.02, 0.02, 0.08),
    (Y(185), 0.13, 0.11, 0.10, 0.08),
    (Y(170), 0.14, 0.12, 0.11, 0.08),
    (Y(155), 0.18, 0.17, 0.14, 0.08),
    (Y(145), 0.21, 0.20, 0.15, 0.08),
    (Y(128), 0.25, 0.20, 0.16, 0.08),
    (Y(122), 0.22, 0.12, 0.14, 0.08),      # the upper chest slopes back toward the neck so the collar can sit on it
    (Y(118), 0.14, 0.07, 0.10, 0.075),
    (Y(115), 0.00, 0.00, 0.00, 0.07),
]
BOW_Y, BOW_Z = Y(147), 0.08 + 0.20          # the knot of the chest bow sits on the bodice front, under the collar's ring
def torso_relief(th, yy, r):
    front = np.clip(-np.cos(th), 0, None)
    lateral = np.arctan2(np.sin(th), -np.cos(th)) * 0.21   # ~metres sideways across the front
    band = lambda d: smooth((0.035 - np.abs(d)) / 0.02)
    # the two diagonal ribbons of the X-shaped bow
    x_ribbons = (band((yy - BOW_Y) - 1.1 * lateral) + band((yy - BOW_Y) + 1.1 * lateral)) * smooth((0.20 - np.abs(lateral)) / 0.05)
    x_ribbons *= smooth((yy - Y(170)) / 0.05) * smooth((Y(112) - yy) / 0.05)
    return 0.012 * front * np.clip(x_ribbons, 0, 1)
torso = lathe("Torso", torso_profile, 48, 30, chain_weights([(HIPS, 1.48), (SPINE, 1.65), (CHEST, 1.85), (NECK, 2.05)]), relief=torso_relief)
stitch_relief(torso, 0.006, 0.003)
torso.underside = FALLBACK; parts.append(torso)
parts.append(tube("Neck", (0, 1.95, 0.06), (0, 2.30, 0.06), [(0, 0.075), (1, 0.075)], 16, 4,
                  chain_weights([(CHEST, 1.9), (NECK, 2.05), (HEAD, 2.25)]), solid="skin"))
# high flared collar
# high flared collar: a full cone from the shoulders up to just under the jaw, leaving only a sliver of neck
_cy0, _cy1 = Y(119.5), Y(119.5) + 0.115     # base just above the ring, rim ~4 cm under the chin: the neck shows inside it
_cw = chain_weights([(CHEST, 1.95), (NECK, 2.10), (HEAD, 2.22)])
def _collar_prof(k): return [(_cy0 + t * (_cy1 - _cy0), r * k, r * k, r * k, 0.09) for t, r in ((0, 0.115), (0.25, 0.135), (0.7, 0.175), (1, 0.21))]
def _pleat(th, yy, r):
    """Six flat wedge panels round the collar, a deep V groove between each pair (the sprite draws three panels
    across the front with the button on the middle one); the panels bow out a little and the grooves open upward."""
    t = smooth((yy - _cy0) / (_cy1 - _cy0))
    d = np.abs((((th - np.pi) * 3 / np.pi) % 1.0) - 0.5)          # 0 at a groove, 0.5 at a panel's centre (the front is a centre)
    return 0.008 * np.sin(np.pi * d) * (0.5 + 0.5 * t) - 0.032 * np.exp(-(d / 0.12) ** 2) * (0.3 + 0.7 * t)   # deep enough to cut through to the dark inner cone
_collar = lathe("Collar", _collar_prof(1.0), 132, 8, _cw, relief=_pleat); _collar.solid = "collar"; parts.append(_collar)
_inner = lathe("CollarInner", _collar_prof(0.92), 132, 8, _cw); _inner.solid = "collar_in"; _inner.nrm = -_inner.nrm; parts.append(_inner)
# the chest ribbon: a round pleated cockade with a scalloped frill edge, a gold button, and two ties below
def cockade(name, centre, R, segs, rows, weight_fn, solid):
    """A domed disc facing +Z with radial pleats and a frilled rim."""
    centre = np.array(centre, np.float32)
    th = np.linspace(0, 2 * math.pi, segs + 1)
    P = np.zeros((rows + 1, segs + 1, 3), np.float32)
    for i in range(rows + 1):
        t = i / rows
        seg6 = np.abs(np.sin(3 * th))                                                     # 0 on the six segment borders
        rr = R * t * (1 + 0.07 * smooth((seg6 - 0.1) / 0.5) * smooth((t - 0.6) / 0.4))   # six rounded lobes at the rim
        zz = 0.030 * (1 - t * t) * (0.6 + 0.4 * smooth((seg6 - 0.05) / 0.35)) + 0.004 * np.cos(18 * th) * smooth((t - 0.15) / 0.5)  # deep grooves between lobes
        P[i, :, 0] = centre[0] + rr * np.cos(th); P[i, :, 1] = centre[1] + rr * np.sin(th); P[i, :, 2] = centre[2] + zz
    N = grid_normals(P)
    fl = N[..., 2] < 0; N[fl] *= -1
    N[0] = np.array([0, 0, 1.0])
    part = Part(name, P, N, weight_fn, "limb", solid); part.tube_t = np.linspace(0.3, 1.0, rows + 1)
    return part
bow_centre = np.array([0.0, BOW_Y, BOW_Z])
parts.append(cockade("Cockade", bow_centre, 0.155, 84, 8, single(CHEST), "mauve"))
for k in range(6):   # the dark seams between the six segments
    a = math.pi / 3 * k + math.pi / 6
    parts.append(tube(f"CockadeSeam{k}", bow_centre + np.array([0, 0, 0.026]), bow_centre + np.array([0.150 * math.cos(a), 0.150 * math.sin(a), 0.006]),
                      [(0, 0.004), (1, 0.005)], 5, 2, single(CHEST), up_hint=(0, 0, 1), solid="mauve_dk"))
parts.append(blob("Rosette", bow_centre + np.array([0, 0, 0.034]), (0.032, 0.032, 0.016), (1, 0, 0), (0, 0, 1), 16, 8, single(CHEST), "gold"))
parts.append(blob("RosetteCore", bow_centre + np.array([0, 0, 0.052]), (0.012, 0.012, 0.008), (1, 0, 0), (0, 0, 1), 10, 6, single(CHEST), "mauve"))
for sx in (1, -1):
    parts.append(tube(f"Tie_{'R' if sx > 0 else 'L'}", bow_centre + np.array([sx * 0.03, -0.10, -0.004]), bow_centre + np.array([sx * 0.11, -0.40, -0.09]),
                      [(0, 0.045), (0.5, 0.050), (0.85, 0.042), (1, 0.004)], 10, 8, single(CHEST), up_hint=(0, 0, 1), flat=(1.0, 0.18), solid="mauve"))
def _torso_front(yy):
    prof = sorted(torso_profile); ys = [q[0] for q in prof]
    return float(np.interp(yy, ys, [q[4] for q in prof])) + float(np.interp(yy, ys, [q[2] for q in prof]))
_ring_c = np.array([0.0, Y(121.5), _torso_front(Y(121.5)) + 0.02])     # just below the collar's base, clear of the cone
parts.append(blob("CollarRing", _ring_c, (0.030, 0.030, 0.013), (1, 0, 0), (0, 0, 1), 14, 6, single(NECK), "gold"))
parts.append(blob("CollarRingHole", _ring_c + np.array([0.0, 0.0, 0.012]), (0.012, 0.012, 0.005), (1, 0, 0), (0, 0, 1), 10, 4, single(NECK), "collar"))
for sx in (1, -1):
    ys_ = [Y(123), Y(125.5), Y(128)]                                    # short: they end above the cockade's rim
    path = [np.array([sx * (0.015 + 0.055 * k / 2), y_, _torso_front(y_) + 0.012]) for k, y_ in enumerate(ys_)]   # spread like wings
    parts.append(polytube(f"CollarTie_{'R' if sx > 0 else 'L'}", path, [0.016, 0.015, 0.003], 8, single(NECK), "collar", up_hint=(0, 0, 1), flat=(1.0, 0.3)))
# the small white plate at the waist
parts.append(tube("Buckle", (0, Y(165), 0.08 + 0.18), (0, Y(165), 0.08 + 0.21), [(0, 0.03), (1, 0.03)], 4, 2, single(SPINE), solid="plate", phase=math.pi / 4))

# ----------------------------------------------------------------------------- head
# face: a narrower oval, pushed forward, flat at the front (the mask); cracks are pressed in from the sprite
face_profile = []
fcy, fry = Y(66), 0.27
for k in np.linspace(-1, 1, 13):
    yy = fcy + k * fry; f = math.sqrt(max(0.0, 1 - k * k)); chin = 1.0 - 0.18 * max(0.0, -k)
    face_profile.append((yy, 0.225 * f * chin, 0.16 * f, 0.16 * f, 0.13))
_face_th = dense_samples(0, 2 * math.pi, 72, math.pi - 0.80, math.pi + 0.80, 100)          # ~3.5 mm across the mouth
_face_rows = lambda cum, ys: dense_samples(0, cum[-1], 48, np.interp(Y(99), ys, cum), np.interp(Y(73), ys, cum), 56)   # ~4 mm
face = lathe("Face", face_profile, _face_th, _face_rows, single(HEAD))
MOUTH_C = np.array([X(140.5), Y(86), 0.0]); MOUTH_R = 0.080      # the painted mouth: a dark disc with white wedge teeth
MOUTH_DEPTH, TOOTH_RAISE = 0.045, 0.028
def _mouth_r(P): return np.sqrt((P[..., 0] - MOUTH_C[0]) ** 2 + (P[..., 1] - MOUTH_C[1]) ** 2)
def face_cracks(P, N):
    """Press the surface in along the sprite's dark crack lines (front-facing texels only), outside the mouth."""
    row = F.bot - P[..., 1] / F.s; col = F.axis - P[..., 0] / F.s
    r = np.clip(np.rint(row).astype(int), 1, F.h - 2); c = np.clip(np.rint(col).astype(int), 1, F.w - 2)
    lum = 0.30 * F.orig[..., 0] + 0.59 * F.orig[..., 1] + 0.11 * F.orig[..., 2]
    lum = np.minimum.reduce([lum[r, c], lum[r - 1, c], lum[r + 1, c], lum[r, c - 1], lum[r, c + 1]])
    dark = smooth((0.55 - lum) / 0.30)
    red = smooth((F.orig[r, c, 0] - F.orig[r, c, 1] - 0.15) / 0.2)       # the red stitches too
    depth = 0.012 * np.maximum(dark, 0.6 * red) * np.clip(N[..., 2], 0, 1) * (1 - smooth((MOUTH_R + 0.025 - _mouth_r(P)) / 0.02))
    return P - N * depth[..., None]
def face_mouth(P):
    """Carve the painted mouth straight back into the mask (along -z, the sprite's projection axis, so the paint
    and the relief stay registered): a bowl MOUTH_DEPTH deep over the painted disc, whose floor rises again
    under the light texels, the wedge teeth, by TOOTH_RAISE (most at their roots on the rim, less at the tips)."""
    rr = _mouth_r(P)
    bowl = MOUTH_DEPTH * smooth((MOUTH_R + 0.005 - rr) / 0.03)
    lum = 0.30 * F.orig[..., 0] + 0.59 * F.orig[..., 1] + 0.11 * F.orig[..., 2]
    k = 2; lum = np.pad(lum, k, mode="edge"); cs = lum.cumsum(0).cumsum(1)
    lum = (cs[2 * k:, 2 * k:] - cs[:-2 * k, 2 * k:] - cs[2 * k:, :-2 * k] + cs[:-2 * k, :-2 * k]) / (2 * k) ** 2   # 8 mm box blur
    row = F.bot - P[..., 1] / F.s; col = F.axis - P[..., 0] / F.s
    r = np.clip(np.rint(row).astype(int), 0, F.h - 1); c = np.clip(np.rint(col).astype(int), 0, F.w - 1)
    tooth = smooth((lum[r, c] - 0.38) / 0.18) * smooth((MOUTH_R - 0.008 - rr) / 0.012)
    raise_ = TOOTH_RAISE * tooth * (0.35 + 0.65 * smooth(rr / MOUTH_R))
    Q = P.copy(); Q[..., 2] -= np.maximum(bowl - raise_, 0.0)
    return Q
_n0 = face.nrm.copy()
face.pos = face_cracks(face.pos, face.nrm); face.pos = face_mouth(face.pos); face.nrm = grid_normals(face.pos)
_fl = (face.nrm * _n0).sum(-1) < 0; face.nrm[_fl] *= -1          # keep the lathe's outward orientation
parts.append(face)
# hair: ONE solid volume built from a signed distance field (thick, hugging the face, with the long right-side
# lock and the bun blended in) and meshed with marching cubes, so there are no seams or gaps between pieces.
def sdf_mesh(field_fn, lo, hi, voxel):
    from skimage.measure import marching_cubes
    lo = np.array(lo, np.float32); hi = np.array(hi, np.float32)
    xs = np.arange(lo[0], hi[0], voxel); ys = np.arange(lo[1], hi[1], voxel); zs = np.arange(lo[2], hi[2], voxel)
    X, Y_, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    f = field_fn(X, Y_, Z).astype(np.float32)
    verts, faces, _, _ = marching_cubes(f, level=0.0, spacing=(voxel, voxel, voxel))
    verts = verts + lo
    g = np.stack(np.gradient(f, voxel), -1)
    idx = np.clip(np.rint((verts - lo) / voxel).astype(int), 0, np.array(f.shape) - 1)
    N = g[idx[:, 0], idx[:, 1], idx[:, 2]]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return verts.astype(np.float32), faces, N.astype(np.float32)

def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return a * (1 - h) + b * h - k * h * (1 - h)
def sd_ellipsoid(X, Y_, Z, c, r):
    q = np.sqrt(((X - c[0]) / r[0]) ** 2 + ((Y_ - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2)
    return (q - 1.0) * min(r)
def sd_sphere(X, Y_, Z, c, r):
    return np.sqrt((X - c[0]) ** 2 + (Y_ - c[1]) ** 2 + (Z - c[2]) ** 2) - r
def sd_blade(X, Y_, Z, a, b, wa, wb, ta, tb, cz):
    """A flat tapered lock of hair: a capsule from a to b whose cross-section is wide (wa->wb) along the
    hair surface and thin (ta->tb) across it, 'radial' being measured from the head's vertical axis at z=cz."""
    a = np.array(a, np.float32); b = np.array(b, np.float32); ab = b - a; L2 = float(ab @ ab)
    t = np.clip(((X - a[0]) * ab[0] + (Y_ - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L2, 0, 1)
    cx = a[0] + ab[0] * t; cy = a[1] + ab[1] * t; cz_ = a[2] + ab[2] * t
    ox = X - cx; oy = Y_ - cy; oz = Z - cz_
    rl = np.maximum(np.sqrt(cx * cx + (cz_ - cz) ** 2), 1e-6); nx = cx / rl; nz = (cz_ - cz) / rl
    o_r = ox * nx + oz * nz                                  # across the hair surface (thin direction)
    rest2 = ox * ox + oy * oy + oz * oz - o_r * o_r          # along the surface
    w = wa + (wb - wa) * t; th = ta + (tb - ta) * t
    return np.sqrt((o_r * (w / th)) ** 2 + rest2) - w

def sd_capsule(X, Y_, Z, a, b, ra, rb):
    """Capsule from a to b with radius tapering ra -> rb."""
    a = np.array(a, np.float32); b = np.array(b, np.float32); ab = b - a; L2 = float(ab @ ab)
    t = np.clip(((X - a[0]) * ab[0] + (Y_ - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L2, 0, 1)
    px = X - (a[0] + ab[0] * t); py = Y_ - (a[1] + ab[1] * t); pz = Z - (a[2] + ab[2] * t)
    return np.sqrt(px * px + py * py + pz * pz) - (ra + (rb - ra) * t)

HAIR_C = (0.0, 2.49, 0.05); HAIR_R = (0.30, 0.335, 0.31)
FACE_C = (0.0, fcy, 0.14); CAV_R = (0.255, 0.31, 0.21)          # cavity around the face: ~4 cm of hair wall outside it
BUN_C = (0.23, 2.74, -0.04); BUN_R = 0.10
# the hair is gathered to the bun: strands sweep over the head and meet there, like meridians at a pole
_bp = unit(np.array(BUN_C, np.float32) - np.array(HAIR_C, np.float32)); _be1 = unit(np.cross(_bp, (0, 1, 0))); _be2 = np.cross(_bp, _be1)
def hair_strands(X, Y_, Z, n=9, width=0.11, wave=0.02):
    """0..1 groove mask of n strands converging on the bun, from the direction of (X, Y, Z) seen from the head's centre.
    Fades out at the bun (where they meet), at the far point opposite it, and over the brow."""
    vx = X - HAIR_C[0]; vy = Y_ - HAIR_C[1]; vz = Z - HAIR_C[2]
    L = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-6); vx = vx / L; vy = vy / L; vz = vz / L
    cp = vx * _bp[0] + vy * _bp[1] + vz * _bp[2]
    az = np.arctan2(vx * _be2[0] + vy * _be2[1] + vz * _be2[2], vx * _be1[0] + vy * _be1[1] + vz * _be1[2])
    psi = np.arccos(np.clip(cp, -1, 1))
    az = az + wave * np.sin(2.0 * psi + 3.0 * az) + 0.09 * np.sin(2.0 * az + 1.0)   # unevenly spaced; wave kept tiny so each strand runs straight to the bun
    m = ((az * n / (2 * np.pi)) % 1.0) - 0.5
    g = np.exp(-(m / width) ** 2)
    g = g * smooth((psi - 0.32) / 0.25) * smooth((2.45 - psi) / 0.35)
    g = g * (1 - 0.8 * smooth((vz - 0.35) / 0.3) * smooth((vy - 0.1) / 0.3))    # faint over the brow (the front is +z)
    return g
def bun_strands(X, Y_, Z, n=7, width=0.14):
    """The knot's own creases: lines over the bun from where it is tied, round to its far side."""
    vx = X - BUN_C[0]; vy = Y_ - BUN_C[1]; vz = Z - BUN_C[2]
    L = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-6); vx = vx / L; vy = vy / L; vz = vz / L
    az = np.arctan2(vx * _be2[0] + vy * _be2[1] + vz * _be2[2], vx * _be1[0] + vy * _be1[1] + vz * _be1[2])
    psi = np.arccos(np.clip(vx * _bp[0] + vy * _bp[1] + vz * _bp[2], -1, 1))
    m = ((az * n / (2 * np.pi)) % 1.0) - 0.5
    return np.exp(-(m / width) ** 2) * smooth((psi - 0.45) / 0.3) * smooth((2.7 - psi) / 0.3)
def hair_hem(X, Z):
    """Height of the hair's lower edge round the head: the jaw at the sides, two points hanging at the back corners
    with a V up at the nape between them, and her left front fringe short, ending in a point at mouth level."""
    th = np.arctan2(X, -(Z - HAIR_C[2]))                                 # 0 = back, +-pi = front, + = her right
    y = 2.17 + 0.05 * np.exp(-(th / 0.35) ** 2) - 0.07 * np.exp(-((np.abs(th) - 0.85) / 0.30) ** 2)
    left_front = smooth((-th - 1.25) / 0.25) * smooth((2.95 + th) / 0.2)
    return y + left_front * 0.17                                         # the short lock (LOCK_L) hangs below this
# her right: a flat lock lying on the cheek, wide along the hair and thin across it, curving forward to a point past the jaw
LOCK = [((0.17, 2.74, 0.06), 0.070, 0.030), ((0.245, 2.60, 0.13), 0.075, 0.034), ((0.26, 2.44, 0.21), 0.070, 0.032), ((0.245, 2.30, 0.26), 0.058, 0.026),
        ((0.225, 2.17, 0.29), 0.040, 0.018), ((0.20, 2.06, 0.31), 0.022, 0.011), ((0.175, 1.97, 0.325), 0.004, 0.003)]
def _catmull_rom(pts, sub):
    """Points on a Catmull-Rom spline through pts (each a tuple of numbers), sub samples per span."""
    P = np.array(pts, np.float64); n = len(P); out = []
    for i in range(n - 1):
        p0 = P[max(i - 1, 0)]; p1 = P[i]; p2 = P[i + 1]; p3 = P[min(i + 2, n - 1)]
        for t in np.linspace(0, 1, sub, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1]); return np.array(out)
_LOCK_DENSE = _catmull_rom([(*c, w, t) for c, w, t in LOCK], 8)      # (x, y, z, width, thickness) along one smooth curve
# her left: a shorter lock down the cheek, ending in a point at about mouth level
LOCK_L = [((-0.15, 2.66, 0.09), 0.060, 0.028), ((-0.245, 2.60, 0.13), 0.074, 0.033),      # rooted inside the hair (no fin at the crown) ((-0.26, 2.47, 0.20), 0.062, 0.028),
          ((-0.24, 2.37, 0.245), 0.042, 0.020), ((-0.215, 2.29, 0.27), 0.016, 0.009), ((-0.20, 2.25, 0.28), 0.003, 0.002)]
_LOCK_L_DENSE = _catmull_rom([(*c, w, t) for c, w, t in LOCK_L], 8)
_LOCK_THY = [(math.atan2(float(p[0]), float(p[2]) - HAIR_C[2]), float(p[1])) for p in list(_LOCK_DENSE) + list(_LOCK_L_DENSE)]   # (angle, height) along both locks
def lock_field(X, Y_, Z):
    """The long lock as one smooth tapered blade: a plain union of many short pieces along a spline (a smooth union
    of a few long pieces bulged at every joint)."""
    d = None
    for dense in (_LOCK_DENSE, _LOCK_L_DENSE):
        for a, b in zip(dense, dense[1:]):
            s = sd_blade(X, Y_, Z, a[:3], b[:3], a[3], b[3], a[4] * 0.8, b[4] * 0.8, HAIR_C[2])     # a flatter sheet
            d = s if d is None else np.minimum(d, s)
    return d
def lock_coords(X, Y_, Z):
    """For points on or near the locks: distance to the nearer lock, the coordinate across its width s (0..1) and
    along its length t (0 at the root, 1 at the tip), taken from the nearest piece of it."""
    best = None; S_ = None; T_ = None
    for dense in (_LOCK_DENSE, _LOCK_L_DENSE):
        n = len(dense) - 1
        for k, (a, b) in enumerate(zip(dense, dense[1:])):
            sd = sd_blade(X, Y_, Z, a[:3], b[:3], a[3], b[3], a[4], b[4], HAIR_C[2])
            ab = b[:3] - a[:3]; L2 = float(ab @ ab); u = ab / math.sqrt(L2)
            tt = np.clip(((X - a[0]) * ab[0] + (Y_ - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L2, 0, 1)
            cx = a[0] + ab[0] * tt; cy = a[1] + ab[1] * tt; cz_ = a[2] + ab[2] * tt
            rl = np.maximum(np.sqrt(cx * cx + (cz_ - HAIR_C[2]) ** 2), 1e-6); nx = cx / rl; nz = (cz_ - HAIR_C[2]) / rl
            wx = u[1] * nz; wy = u[2] * nx - u[0] * nz; wz = -u[1] * nx                   # across the lock's width
            wn = np.maximum(np.sqrt(wx * wx + wy * wy + wz * wz), 1e-6)
            w = a[3] + (b[3] - a[3]) * tt
            s = 0.5 + 0.5 * ((X - cx) * wx + (Y_ - cy) * wy + (Z - cz_) * wz) / (wn * np.maximum(w, 1e-3))
            t = (k + tt) / n
            if best is None: best, S_, T_ = sd, s, t
            else:
                m = sd < best; best = np.where(m, sd, best); S_ = np.where(m, s, S_); T_ = np.where(m, t, T_)
    return best, S_, T_
def hair_field(X, Y_, Z):
    d = sd_ellipsoid(X, Y_, Z, HAIR_C, HAIR_R) + 0.0045 * hair_strands(X, Y_, Z)    # grooves where the strands gather
    # the face window: an arch, narrow at the brow and widening down to the jaw, open to the front
    # the hairline is an arch (measured on the sprite: 2.70 m at the centre, 2.57 at the temples 19 cm out), and the
    # window widens from 19 cm half-width at the temples to 27 cm at the jaw
    w = 0.27 - 0.08 * smooth((Y_ - 2.40) / 0.30)
    d_open = np.maximum.reduce([0.12 - Z, np.abs(X) - w, Y_ - (2.70 - 3.8 * X * X)])
    d = np.maximum(d, -d_open)
    d = np.maximum(d, -sd_ellipsoid(X, Y_, Z, FACE_C, CAV_R))
    d = np.maximum(d, hair_hem(X, Z) - Y_)                              # the hem: see hair_hem
    d = smin(d, lock_field(X, Y_, Z), 0.075)                        # a soft merge into the hair mass
    d = smin(d, sd_sphere(X, Y_, Z, BUN_C, BUN_R) + 0.004 * bun_strands(X, Y_, Z), 0.04)
    d = np.maximum(d, -sd_sphere(X, Y_, Z, (0.0, 2.17, 0.06), 0.11)) # keep the neck clear
    return d
_hv, _hf, _hn = sdf_mesh(hair_field, (-0.42, 1.95, -0.40), (0.42, 2.95, 0.42), 0.009)
print("hair mesh:", len(_hv), "verts", len(_hf), "tris")
def hair_uv(P, N):
    fc = np.array(FACE_C); inside = (np.dot(N, fc - P) > 0.3) and (np.linalg.norm(P - fc) < 0.36)
    if inside:
        x0, y0, w, h = placed["solid:hairin"]; return [(x0 + 0.5 * w) / ATLAS, 1.0 - (y0 + 0.5 * h) / ATLAS]
    th = math.atan2(P[0], -(P[2] - HAIR_C[2])) % (2 * math.pi)
    x0, y0, w, h = placed["Hair"]
    return [(x0 + th / (2 * math.pi) * w) / ATLAS, 1.0 - (y0 + (1.0 - (P[1] - 2.0) / 0.95) * h) / ATLAS]
def hair_weights(P):
    wb = float(smooth((0.13 - np.linalg.norm(P - np.array(BUN_C))) / 0.06))
    return [(HEAD, 1.0 - wb), (BUN, wb)] if wb > 1e-3 else [(HEAD, 1.0)]
RAW_MESHES = [(_hv, _hf, _hn, hair_uv, hair_weights)]
# (the pointed side tips are cut from the hair shell itself, see hair_hem_cut)

# ----------------------------------------------------------------------------- arms (sleeves)
# puffed at the shoulder, then a tight sleeve down to the elbow, where the cone opens
puff = [(0, 0.05), (0.06, 0.14), (0.22, 0.145), (0.36, 0.075), (0.6, 0.06), (0.95, 0.058), (1, 0.05)]
# pagoda sleeve: a cone that opens from the elbow to a wide cuff at the wrist, open-ended with a dark lining
fore = [(0, 0.055), (0.05, 0.068), (0.3, 0.10), (0.7, 0.15), (1, 0.205)]
fore_in = [(0, 0.0), (0.03, 0.075), (0.3, 0.090), (0.7, 0.140), (1, 0.196)]   # closed at the elbow end
parts.append(tube("UpperArm_R", SH_R, EL_R, puff, 20, 12, tube_weights(UA_R, LA_R)))
parts.append(tube("UpperArm_L", SH_L, EL_L, puff, 20, 12, tube_weights(UA_L, LA_L)))
DROOP = {"R": (0.0, 0.0, 0.0), "L": (-0.04, -0.13, 0.05)}     # the left cuff hangs under its own weight
PINCH = {"R": 0.0, "L": 0.45}
for tag, el, wr, la, ha in (("R", EL_R, WR_R, LA_R, HA_R), ("L", EL_L, WR_L, LA_L, HA_L)):
    el = np.array(el, np.float32); wr = np.array(wr, np.float32); end = el + (wr - el) * 0.97
    parts.append(bent_tube(f"LowerArm_{tag}", el, end, DROOP[tag], fore, 24, 14, tube_weights(la, ha, 0.9), pinch=PINCH[tag]))
    _lin = bent_tube(f"SleeveLining_{tag}", el + (wr - el) * 0.06, end, DROOP[tag], fore_in, 24, 14, tube_weights(la, ha, 0.9), variant="limb", pinch=PINCH[tag])
    _lin.bake_nrm = _lin.nrm.copy(); _lin.nrm = -_lin.nrm; _lin.tint = 0.5; parts.append(_lin)      # the sleeve's reverse side, in shadow
    # the bony forearm inside the sleeve, running from the elbow out to the wrist
    _arm = tube(f"Forearm_{tag}", el - (wr - el) * 0.06, wr + (wr - el) * 0.02, [(0, 0.0), (0.04, 0.034), (0.2, 0.040), (0.8, 0.034), (1, 0.030)], 12, 10,
                tube_weights(la, ha, 0.85), solid="bone")
    _arm.tube_t = np.linspace(0.0, 0.35, _arm.nr + 1); parts.append(_arm)
for tag, el, wr, bn in (("R", EL_R, WR_R, LA_R), ("L", EL_L, WR_L, LA_L)):
    el = np.array(el, np.float32); wr = np.array(wr, np.float32); ax = unit(wr - el)
    c = el + (wr - el) * 0.97 + np.array(DROOP[tag], np.float32)
    u = unit(np.cross(ax, (0, 1, 0))); v = np.cross(ax, u)
    angs = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    def _rimr(a_):
        upness = max(0.0, math.cos(a_) * u[1] + math.sin(a_) * v[1])
        return 0.20 * (1 - PINCH[tag] * upness)
    ring_pts = [c + u * (_rimr(a) * math.cos(a)) + v * (_rimr(a) * math.sin(a)) for a in angs]
    radii = [0.007 + 0.009 * abs(math.sin(9 * a)) for a in angs]
    ring_pts.append(ring_pts[0]); radii.append(radii[0])                 # close the loop: no missing bead at the seam
    parts.append(polytube(f"CuffLace_{tag}", ring_pts, radii, 8, single(bn), "lace_purple", up_hint=ax, closed=True))

# ----------------------------------------------------------------------------- hands: palm + five long pointed fingers
def add_hand(tag, bone_name, wrist, palm_dir, palm_normal, finger_dirs, lengths, colour="bone"):
    wrist = np.array(wrist, np.float32); palm_dir = unit(palm_dir); palm_normal = unit(palm_normal)
    palm_end = wrist + palm_dir * 0.12
    palm = tube(f"Palm_{tag}", wrist, palm_end, [(0, 0.03), (0.3, 0.055), (0.85, 0.055), (1, 0.045)], 12, 6,
                single(bone_name), up_hint=palm_normal, flat=(1.0, 0.5), solid=colour)
    palm.tube_t = np.linspace(0.0, 0.4, palm.nr + 1); parts.append(palm)
    side = np.cross(palm_normal, palm_dir); side /= np.linalg.norm(side)
    for k, (d, L) in enumerate(zip(finger_dirs, lengths)):
        d = unit(d)
        base = palm_end - palm_dir * 0.06 + side * ((k - 2) * 0.022)          # starts well inside the palm
        f = tube(f"Finger_{tag}{k}", base, base + d * (L + 0.05), [(0, 0.014), (0.1, 0.017), (0.55, 0.011), (1, 0.002)], 8, 6,
                 single(bone_name), up_hint=palm_normal, solid=colour)
        f.tube_t = np.linspace(0.4, 1.0, f.nr + 1); parts.append(f)
    return palm_end, side

# (fan_up / fan_n / fan_right / fan_base are defined with the arm bones above)
# palm closes on the rivet; the fingers wrap around the base of the leaf (curling from the front over the edge)
# fingers spread up the front of the leaf like the sprite (straight, splayed)
palm_r, side_r = add_hand("R", HA_R, WR_R, fan_base - np.array(WR_R), fan_n,
         [fan_up + fan_right * sx + fan_n * 0.12 for sx in (0.55, 0.28, 0.0, -0.28, -0.55)],
         [0.20, 0.25, 0.28, 0.25, 0.20], colour="bone_sed")
# thumb comes round the other side and presses the leaf's back
thumb_base = np.array(FAN_PIVOT) - fan_n * 0.025 + fan_right * 0.035 - fan_up * 0.02
tp = [thumb_base, thumb_base + fan_up * 0.07 - fan_n * 0.015 - fan_right * 0.02, thumb_base + fan_up * 0.14 - fan_n * 0.012 - fan_right * 0.045, thumb_base + fan_up * 0.19 - fan_n * 0.006 - fan_right * 0.06]
tp = [thumb_base - fan_up * 0.04 - fan_right * 0.02] + tp
_th = polytube("Thumb_R", tp, [0.016, 0.014, 0.017, 0.012, 0.002], 6, single(HA_R), "bone_sed", up_hint=fan_n)
_th.tube_t = np.linspace(0.35, 1.0, len(tp)); parts.append(_th)
lap_dir = unit((0.25, -0.90, 0.30))
_lap_n = unit((0.1, 0.35, 0.93)); _lap_side = unit(np.cross(_lap_n, lap_dir))
add_hand("L", HA_L, WR_L, lap_dir, _lap_n,
         [unit(lap_dir + _lap_side * sx + _lap_n * 0.08) for sx in (-0.34, -0.17, 0.0, 0.17, 0.34)],
         [0.24, 0.30, 0.32, 0.29, 0.23])

# ----------------------------------------------------------------------------- atlas packing
rects = {}
def alloc(name, w, h): rects[name] = [w, h]
alloc("Skirt", 2048, 1408); alloc("Overskirt", 1024, 448); alloc("Sash", 1024, 96); alloc("SashKnot", 96, 96); alloc("SashTail_R", 96, 192); alloc("SashTail_L", 96, 192); alloc("Torso", 1024, 640); alloc("Face", 768, 512); alloc("Hair", 1024, 640); alloc("HairBun", 512, 256)
for n in ("UpperArm_R", "LowerArm_R", "UpperArm_L", "LowerArm_L", "SleeveLining_R", "SleeveLining_L"): alloc(n, 512, 320)
for key in SOLIDS: alloc("solid:" + key, 320, 320)   # big enough to survive the coarse mips seen from across a room
alloc("Ribbon", 64, 512); alloc("FanLeaf", 512, 512)
FAN_CROP = (42, 215, 0, 100)   # rows r0..r1, cols c0..c1 in the front sprite (fan leaf + streamers)
fan_h, fan_w = FAN_CROP[1] - FAN_CROP[0], FAN_CROP[3] - FAN_CROP[2]
FAN_UP = UPS
alloc("Fan", fan_w * FAN_UP, fan_h * FAN_UP)
x = y = GUTTER; shelf_h = 0; placed = {}
for name, (w, h) in sorted(rects.items(), key=lambda kv: -kv[1][1]):
    if x + w + GUTTER > ATLAS: x = GUTTER; y += shelf_h + GUTTER; shelf_h = 0
    placed[name] = (x, y, w, h); x += w + GUTTER; shelf_h = max(shelf_h, h)
assert y + shelf_h + GUTTER <= ATLAS, "atlas overflow"
for p in parts: p.rect = placed["solid:" + p.solid] if p.solid is not None else placed[p.name]

atlas = np.zeros((ATLAS, ATLAS, 3), np.float32); atlas[:] = FALLBACK
for key, (c0, c1) in SOLIDS.items():
    x0, y0, w, h = placed["solid:" + key]
    grad = np.linspace(0, 1, w + 6)[None, :, None]
    atlas[y0 - 3:y0 + h + 3, x0 - 3:x0 + w + 3] = np.array(c0) * (1 - grad) + np.array(c1) * grad

def value_noise(h, w, cells, seed):
    rng = np.random.default_rng(seed)
    g = rng.random((cells + 1, cells + 1)).astype(np.float32)
    yy = np.linspace(0, cells, h, endpoint=False); xx = np.linspace(0, cells, w, endpoint=False)
    y0 = np.floor(yy).astype(int); x0 = np.floor(xx).astype(int); fy = (yy - y0)[:, None]; fx = (xx - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    return (g[y0][:, x0] * (1 - fy) * (1 - fx) + g[y0 + 1][:, x0] * fy * (1 - fx) + g[y0][:, x0 + 1] * (1 - fy) * fx + g[y0 + 1][:, x0 + 1] * fy * fx)
fx_, fy_, fw2, fh2 = placed["FanLeaf"]
_nz = 0.55 * value_noise(fh2 + 6, fw2 + 6, 7, 3) + 0.30 * value_noise(fh2 + 6, fw2 + 6, 15, 11) + 0.15 * value_noise(fh2 + 6, fw2 + 6, 31, 5)
_tones = np.array([[0.29, 0.16, 0.33], [0.42, 0.28, 0.43], [0.60, 0.50, 0.58]], np.float32)
_idx = np.digitize(_nz, [0.44, 0.56])
_camo = _tones[_idx]
_camo = _camo * (0.96 + 0.08 * value_noise(fh2 + 6, fw2 + 6, 63, 7))[..., None]     # paper grain
atlas[fy_ - 3:fy_ + fh2 + 3, fx_ - 3:fx_ + fw2 + 3] = np.clip(_camo, 0, 1)

rx_, ry_, rw_, rh_ = placed["Ribbon"]
_u = (np.arange(rw_ + 6) - 3 + 0.5) / rw_; _v = (np.arange(rh_ + 6) - 3 + 0.5) / rh_
_U, _V = np.meshgrid(_u, _v)
_base = np.array([0.76, 0.70, 0.63], np.float32); _dark = np.array([0.14, 0.09, 0.12], np.float32)
_edge = smooth((np.abs(_U - 0.5) - 0.36) / 0.08)                       # dark border on both sides
_seam = np.exp(-((_U - 0.5) / 0.045) ** 2) * 0.55                       # centre seam
_band = 1.0 - 0.08 * (np.sin(_V * 60.0) > 0.6)                           # faint cross banding
_rib = (_base * _band[..., None]) * (1 - np.maximum(_edge, _seam)[..., None]) + _dark * np.maximum(_edge, _seam)[..., None]
atlas[ry_ - 3:ry_ + rh_ + 3, rx_ - 3:rx_ + rw_ + 3] = np.clip(_rib, 0, 1)

def bilerp_grid(G, fi, fj):
    i0 = np.clip(np.floor(fi).astype(int), 0, G.shape[0] - 2); j0 = np.clip(np.floor(fj).astype(int), 0, G.shape[1] - 2)
    ti = np.clip(fi - i0, 0, 1)[..., None]; tj = np.clip(fj - j0, 0, 1)[..., None]
    return (G[i0, j0] * (1 - ti) * (1 - tj) + G[i0 + 1, j0] * ti * (1 - tj) + G[i0, j0 + 1] * (1 - ti) * tj + G[i0 + 1, j0 + 1] * ti * tj)

def bake(part):
    x0, y0, w, h = part.rect; m = GUTTER // 2
    ys, xs = np.mgrid[y0 - m:y0 + h + m, x0 - m:x0 + w + m]
    u = (xs + 0.5 - x0) / w; v = 1.0 - (ys + 0.5 - y0) / h
    fi = np.clip(v, 0, 1) * part.nr; fj = np.clip(u, 0, 1) * part.ns
    P = bilerp_grid(part.pos, fi, fj); N = bilerp_grid(part.bake_nrm if part.bake_nrm is not None else part.nrm, fi, fj)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    col = shade(P, N, part.variant) * part.tint
    if part.underside is not None: col[N[..., 1] < -0.6] = part.underside
    atlas[y0 - m:y0 + h + m, x0 - m:x0 + w + m] = col

for p in parts:
    if p.solid is None: bake(p)
# the hair rect: cylindrical map around the head, coloured by the hair rule
hx0, hy0, hw, hh = placed["Hair"]
_u = (np.arange(hw + 6) - 3 + 0.5) / hw; _v = 1.0 - (np.arange(hh + 6) - 3 + 0.5) / hh
_U, _V = np.meshgrid(_u, _v); _th = _U * 2 * math.pi; _yy = 2.0 + _V * 0.95
_P = np.stack([0.30 * np.sin(_th), _yy, HAIR_C[2] - 0.30 * np.cos(_th)], -1); _N = np.stack([np.sin(_th), 0 * _th, -np.cos(_th)], -1)
atlas[hy0 - 3:hy0 + hh + 3, hx0 - 3:hx0 + hw + 3] = shade_hair(_P, _N)

fx0, fy0, fw, fh = placed["Fan"]
crop_rgb = F.limb[FAN_CROP[0] * UPS:FAN_CROP[1] * UPS, FAN_CROP[2] * UPS:FAN_CROP[3] * UPS]
crop_a = F.alpha[FAN_CROP[0] * UPS:FAN_CROP[1] * UPS, FAN_CROP[2] * UPS:FAN_CROP[3] * UPS]
crop = np.dstack([crop_rgb, crop_a])
crop = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((fw, fh), Image.BILINEAR)).astype(np.float32) / 255
rr, cc = np.mgrid[0:fh, 0:fw]
crop[(cc > 0.63 * fw) & (rr > 0.42 * fh), 3] = 0
fan_alpha = crop[..., 3]
atlas[fy0:fy0 + fh, fx0:fx0 + fw] = dilate_fill(crop[..., :3], fan_alpha > 0.5, 40)

# ----------------------------------------------------------------------------- mesh assembly
V = []; Nn = []; UV = []; TRI = []; BW = []
def add_grid_part(part):
    x0, y0, w, h = part.rect; base = len(V); nr, ns = part.nr, part.ns
    for i in range(nr + 1):
        for j in range(ns + 1):
            P = part.pos[i, j]; N = part.nrm[i, j]
            if part.solid is not None:
                tt = part.tube_t[i] if part.tube_t is not None else 0.5
                u, v = (x0 + tt * w) / ATLAS, 1.0 - (y0 + h / 2) / ATLAS
            else:
                u, v = (x0 + (j / ns) * w) / ATLAS, 1.0 - (y0 + (1 - i / nr) * h) / ATLAS
            V.append(P.tolist()); Nn.append(N.tolist()); UV.append([u, v]); BW.append(part.weight_fn(P, part, i, j))
    for i in range(nr):
        for j in range(ns):
            a = base + i * (ns + 1) + j; b = a + 1; c = a + (ns + 1); d = c + 1
            for tri in ((a, c, b), (b, c, d)):
                A, B, C = (np.array(V[k]) for k in tri)
                if part.cut is not None and sum(part.cut(q) for q in (A, B, C)) >= 2: continue
                n = np.cross(B - A, C - A)
                if np.linalg.norm(n) < 1e-10: continue
                if np.dot(n, np.array(Nn[tri[0]]) + np.array(Nn[tri[1]]) + np.array(Nn[tri[2]])) < 0: tri = (tri[0], tri[2], tri[1])
                TRI.extend(tri)
for p in parts: add_grid_part(p)
for (mv, mf, mn, uv_fn, w_fn) in RAW_MESHES:
    base = len(V)
    for q in range(len(mv)):
        V.append(mv[q].tolist()); Nn.append(mn[q].tolist()); UV.append(uv_fn(mv[q], mn[q])); BW.append(w_fn(mv[q]))
    for (ta, tb, tc) in mf:
        A, B, C = mv[ta], mv[tb], mv[tc]
        t = (ta, tb, tc) if np.dot(np.cross(B - A, C - A), mn[ta] + mn[tb] + mn[tc]) >= 0 else (ta, tc, tb)
        TRI.extend([int(base + q) for q in t])

parts_fan = []
def add_fan():
    """Folding fan held at its base: a thin slab (two faces + rim) traced from the sprite's alpha,
    plus two cloth streamers hanging from the rivet end below the hand."""
    n = fan_n; up = fan_up; right = fan_right
    r0, c0 = FAN_CROP[0], FAN_CROP[2]
    piv_row, piv_col = 125 - r0, 54 - c0
    pivot = np.array(FAN_PIVOT); s = F.s0
    THICK = 0.005
    def place(row, col, off=0.0, back=0.0):
        dx = (col - piv_col) * s; dy = -(row - piv_row) * s
        P = pivot + right * (-dx) + up * dy + n * (off - back)
        return P, ((fx0 + (col / fan_w) * fw) / ATLAS, 1.0 - (fy0 + (row / fan_h) * fh) / ATLAS)
    def emit(pts, tris, weight_of, off=0.0, flat_uv=None, back=0.0, uv_fn=None):
        for side in (1, -1):
            base = len(V)
            for (row, col) in pts:
                P, uv = place(row, col, side * off, back)
                if flat_uv is not None: uv = flat_uv
                if uv_fn is not None: uv = uv_fn(row, col)
                V.append(P.tolist()); Nn.append((n * side).tolist()); UV.append(list(uv)); BW.append(weight_of(row))
            for t in tris:
                A, B, C = (np.array(V[base + q]) for q in t)
                if np.dot(np.cross(B - A, C - A), n * side) < 0: t = (t[0], t[2], t[1])
                TRI.extend([base + q for q in t])
    # the leaf: a sector from the rivet, half-angle HALF, radius R (measured off the sprite: ~82 px)
    HALF, R_PX = 40.0, 74.0
    angs_leaf = np.linspace(-HALF, HALF, 41)
    ring = [(piv_row - R_PX * math.cos(math.radians(a_)), piv_col + R_PX * math.sin(math.radians(a_))) for a_ in angs_leaf]
    rad_s = np.full(len(angs_leaf), R_PX)
    leaf_pts = [(piv_row, piv_col)] + ring
    lx, ly, lw, lh = placed["FanLeaf"]
    leaf_uv_fn = lambda row, col: ((lx + (0.5 + (col - piv_col) / (2.3 * R_PX)) * lw) / ATLAS, 1.0 - (ly + (1.0 - (piv_row - row) / (1.15 * R_PX)) * lh) / ATLAS)
    emit(leaf_pts, [(0, 1 + k, 2 + k) for k in range(len(ring) - 1)], lambda row: [(FAN, 1.0)], off=THICK, uv_fn=leaf_uv_fn)
    # --- the fan's structure as geometry on the front face: ribs from the rivet, three web arcs, lace frill
    angs = angs_leaf
    radii_px = list(rad_s)
    def leaf_r(ang_deg): return float(np.interp(ang_deg, angs, radii_px)) * s
    def on_leaf(ang_deg, frac, off):
        a = math.radians(ang_deg); r_ = leaf_r(ang_deg) * frac
        return pivot + up * (r_ * math.cos(a)) + right * (-(r_ * math.sin(a))) + n * off
    rib_pts_all = []
    RIB_ANGS = np.linspace(-HALF + 1, HALF - 1, 7)
    for ang in RIB_ANGS:
        for side, off_ in (("F", THICK + 0.005), ("B", -THICK - 0.005)):
            pts_ = [on_leaf(ang, f, off_) for f in np.linspace(0.02, 0.97, 4)]                 # dead straight
            parts_fan.append(polytube(f"FanRib{side}{len(rib_pts_all)}", pts_, [0.0045, 0.0065, 0.0065, 0.0045], 6,
                                      lambda P, part, i, j: [(FAN, 1.0)], "fanbone", up_hint=n, flat=(1.0, 0.45)))   # wide and flat
        rib_pts_all.append(pts_)
    for frac in (0.55, 0.82):
        for side, off_ in (("F", THICK + 0.004), ("B", -THICK - 0.004)):
            pts_ = [on_leaf(ang, frac, off_) for ang in RIB_ANGS]                                 # straight bars, rib to rib
            parts_fan.append(polytube(f"FanWeb{side}{int(frac * 100)}", pts_, 0.0035, 5, lambda P, part, i, j: [(FAN, 1.0)], "fanbone", up_hint=n, flat=(1.0, 0.5)))
    # cloth puffs along the arc: spheres blended into one surface (smooth-min distance field + marching cubes)
    spheres = []
    for a_ in np.linspace(-HALF, HALF, 11):
        c_ = on_leaf(a_, 1.0, 0.0); c_ = c_ + unit(c_ - pivot) * 0.016
        spheres.append((c_, 0.037))
    for a_ in np.linspace(-HALF + 4, HALF - 4, 10):                     # second row, tucked behind and a little lower
        c_ = on_leaf(a_, 1.0, 0.0); c_ = c_ + unit(c_ - pivot) * 0.004 - n * 0.022
        spheres.append((c_, 0.028))
    mv, mf, mn = metaball_mesh(spheres, k=0.040, voxel=0.004)
    lx_, ly_, lw_, lh_ = placed["solid:lace"]; puff_uv = [(lx_ + lw_ * 0.6) / ATLAS, 1.0 - (ly_ + lh_ / 2) / ATLAS]
    base = len(V)
    for q in range(len(mv)):
        V.append(mv[q].tolist()); Nn.append(mn[q].tolist()); UV.append(list(puff_uv)); BW.append([(FAN, 1.0)])
    for (ta, tb, tc) in mf:
        A, B, C = mv[ta], mv[tb], mv[tc]
        t = (ta, tb, tc) if np.dot(np.cross(B - A, C - A), mn[ta] + mn[tb] + mn[tc]) >= 0 else (ta, tc, tb)
        TRI.extend([int(base + q) for q in t])
    # tassel cap under the rivet, where the streamers hang from
    # the small inverted fan at the rivet end (same cloth, three ribs), where the streamers hang from
    piv2 = pivot - up * 0.035
    R2, H2 = 0.06, 40.0
    # the rivet: a short solid spindle joining the leaf's apex to the mini fan's apex, so the two read as one object
    parts_fan.append(tube("FanRivet", pivot + up * 0.03, piv2 - up * 0.02, [(0, 0.004), (0.3, 0.014), (0.7, 0.014), (1, 0.004)], 10, 4,
                          lambda P, part, i, j: [(FAN, 1.0)], up_hint=n, solid="fanbone"))
    def on_mini(ang_deg, frac, off):
        a = math.radians(ang_deg)
        return piv2 - up * (R2 * frac * math.cos(a)) + right * (R2 * frac * math.sin(a)) + n * off
    for side in (1, -1):
        base = len(V)
        pts3 = [on_mini(0, 0, side * THICK)] + [on_mini(a_, 1.0, side * THICK) for a_ in np.linspace(-H2, H2, 17)]
        for q, P3 in enumerate(pts3):
            uu = 0.5 + (0.0 if q == 0 else (R2 * math.sin(math.radians(np.linspace(-H2, H2, 17)[q - 1]))) / (2.3 * R_PX * s))
            vv = 1.0 - (0.0 if q == 0 else (R2 * math.cos(math.radians(np.linspace(-H2, H2, 17)[q - 1]))) / (1.15 * R_PX * s))
            V.append(P3.tolist()); Nn.append((n * side).tolist()); UV.append([(lx + uu * lw) / ATLAS, 1.0 - (ly + vv * lh) / ATLAS]); BW.append([(FAN, 1.0)])
        for k in range(16):
            t = (0, 1 + k, 2 + k); A, B, C = (np.array(V[base + q]) for q in t)
            if np.dot(np.cross(B - A, C - A), n * side) < 0: t = (t[0], t[2], t[1])
            TRI.extend([base + q for q in t])
    for a_ in np.linspace(-H2 + 6, H2 - 6, 5):
        parts_fan.append(polytube(f"MiniRib{int(a_)}", [on_mini(a_, f, THICK + 0.003) for f in (0.05, 0.5, 0.97)], 0.003, 5, lambda P, part, i, j: [(FAN, 1.0)], "fanbone", up_hint=n))
    parts_fan.append(polytube("MiniRim", [on_mini(a_, 1.0, 0.0) for a_ in np.linspace(-H2, H2, 25)], 0.006, 6, lambda P, part, i, j: [(FAN, 1.0)], "fanbone", up_hint=n))
    # rim strip around the leaf so it reads as a slab
    base = len(V); loop = ring + [(piv_row, piv_col)]
    for (row, col) in loop:
        for side in (1, -1):
            P, uv = place(row, col, side * THICK)
            V.append(P.tolist()); Nn.append([0, 0, 0]); UV.append(list(uv)); BW.append([(FAN, 1.0)])
    m_ = len(loop)
    for k in range(m_):
        a0, a1 = base + 2 * k, base + 2 * k + 1; b0, b1 = base + 2 * ((k + 1) % m_), base + 2 * ((k + 1) % m_) + 1
        A, B, C, D = (np.array(V[q]) for q in (a0, a1, b0, b1))
        outward = np.cross(B - A, C - A); centre = (A + B + C + D) / 4
        if np.dot(outward, centre - pivot - up * 0.2) < 0: outward = -outward
        outward = outward / max(np.linalg.norm(outward), 1e-9)
        for q in (a0, a1, b0, b1): Nn[q] = outward.tolist()
        for t in ((a0, b0, a1), (a1, b0, b1)):
            Ta, Tb, Tc = (np.array(V[q]) for q in t)
            if np.dot(np.cross(Tb - Ta, Tc - Ta), outward) < 0: t = (t[0], t[2], t[1])
            TRI.extend(t)
    # (streamers removed: they could not hang without passing through the cuff)
FAN_V0, FAN_T0 = len(V), len(TRI)
add_fan()
for p in parts_fan:
    p.rect = placed["solid:" + p.solid]; add_grid_part(p)
FAN_V1, FAN_T1 = len(V), len(TRI)

_ymin = min(v[1] for v in V)
for v in V: v[1] -= _ymin
BONES = [(n_, p_, (pos[0], pos[1] - (_ymin if p_ is not None else 0.0), pos[2])) for (n_, p_, pos) in BONES]
print(f"dropped model by {_ymin:.3f} m so the hem sits on the floor")
BI = []; BWf = []
for w in BW:
    w = sorted(w, key=lambda t: -t[1])[:4]; tot = sum(t[1] for t in w)
    BI.extend([BONE_INDEX[t[0]] for t in w] + [0] * (4 - len(w))); BWf.extend([t[1] / tot for t in w] + [0.0] * (4 - len(w)))

model = {
    "height": HEIGHT,
    "bones": [{"name": n, "parent": (BONE_INDEX[p] if p else -1), "pos": list(pos)} for n, p, pos in BONES],
    "v": [round(float(c), 5) for p in V for c in p],
    "n": [round(float(c), 4) for p in Nn for c in p],
    "uv": [round(float(c), 6) for p in UV for c in p],
    "tri": [int(t) for t in TRI], "bi": [int(b) for b in BI], "bw": [round(float(w), 4) for w in BWf],
}
with open(os.path.join(OUT, "sedimented_model.json"), "w") as f: json.dump(model, f, separators=(",", ":"))
Image.fromarray((np.clip(atlas, 0, 1) * 255).astype(np.uint8)).save(os.path.join(OUT, "sedimented_atlas.png"))
Va = np.array(V); print(f"vertices {len(V)}, triangles {len(TRI)//3}, bones {len(BONES)}, parts {len(parts)}, bounds min {Va.min(0).round(2)} max {Va.max(0).round(2)}")
for S in SPR.values():
    Image.fromarray((np.dstack([S.body, S.body_a.astype(np.float32)]) * 255).astype(np.uint8)).save(os.path.join(OUT, f"clean_{S.name}.png"))
    Image.fromarray((np.dstack([S.raw, S.alpha]) * 255).astype(np.uint8)).save(os.path.join(OUT, f"unpix_{S.name}.png"))
print("done")
