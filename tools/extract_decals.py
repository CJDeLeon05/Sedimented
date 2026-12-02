"""Pull the reusable pieces out of the upscaled sprites for the layered texture:
  - the dress palette (the tones of the mottled cloth, with gold/red/black removed)
  - every gold patch as an RGBA decal with its red stitching and a sliver of outline, named by sprite and index
Writes model/decals/*.png and model/palette.json, plus a contact sheet model/decals_sheet.png.
"""
import json, os
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "model", "decals"); os.makedirs(OUT, exist_ok=True)

def load(name):
    return np.asarray(Image.open(os.path.join(ROOT, "sprites_x4", f"Sisyphe-The_Sedimented-{name}.png")).convert("RGBA")).astype(np.float32) / 255

def label(mask):
    """4-connected components, no scipy."""
    h, w = mask.shape; lab = np.zeros((h, w), np.int32); n = 0
    ys, xs = np.where(mask)
    for y, x in zip(ys, xs):
        if lab[y, x]: continue
        n += 1; stack = [(y, x)]; lab[y, x] = n
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n; stack.append((ny, nx))
    return lab, n

decals = []
palette_px = []
for name in ("Front", "Back", "Left", "Right"):
    im = load(name); r, g, b, a = [im[..., i] for i in range(4)]
    solid = a > 0.5
    gold = solid & (r > 0.62) & (g > 0.45) & (b < 0.42) & (r - b > 0.3)
    red = solid & (r > 0.45) & (g < 0.3) & (b < 0.35) & (r - g > 0.25)
    black = solid & (r + g + b < 0.45)
    # dress palette: skirt rows only (below the waist), not gold/red/black
    h = im.shape[0]; skirt = np.zeros_like(solid); skirt[int(h * 0.52):int(h * 0.95)] = True
    cloth = solid & skirt & ~gold & ~red & ~black
    palette_px.append(im[cloth][:, :3])
    # gold patches: components, dilated to include stitches and outline
    lab, n = label(gold)
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        if len(ys) < 1500: continue                         # tiny flecks
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        pad = 14
        y0, y1, x0, x1 = max(0, y0 - pad), min(h - 1, y1 + pad), max(0, x0 - pad), min(im.shape[1] - 1, x1 + pad)
        crop = im[y0:y1 + 1, x0:x1 + 1].copy()
        gm = (lab[y0:y1 + 1, x0:x1 + 1] == k)
        # alpha = the patch, grown by a few px so its black outline and red stitches come along
        grow = gm.copy()
        for _ in range(10):
            grow = grow | np.roll(grow, 1, 0) | np.roll(grow, -1, 0) | np.roll(grow, 1, 1) | np.roll(grow, -1, 1)
        keep = grow & (crop[..., 3] > 0.5)
        # only keep outline/stitch pixels in the grown band, not neighbouring cloth
        cr, cg, cb = crop[..., 0], crop[..., 1], crop[..., 2]
        band = grow & ~gm
        band_keep = band & (((cr + cg + cb) < 0.5) | ((cr > 0.45) & (cg < 0.3) & (cr - cg > 0.25)))
        alpha = (gm | band_keep).astype(np.float32)
        # feather the alpha edge slightly
        for _ in range(2):
            alpha = (alpha + np.roll(alpha, 1, 0) + np.roll(alpha, -1, 0) + np.roll(alpha, 1, 1) + np.roll(alpha, -1, 1)) / 5
        alpha = np.clip(alpha * 1.6, 0, 1)
        crop[..., 3] = alpha
        fn = f"gold_{name.lower()}_{len([d for d in decals if d['sprite'] == name])}.png"
        Image.fromarray((crop * 255).astype(np.uint8)).save(os.path.join(OUT, fn))
        decals.append({"file": fn, "sprite": name, "box": [int(x0), int(y0), int(x1), int(y1)], "centre": [float((x0 + x1) / 2 / 4), float((y0 + y1) / 2 / 4)], "area": int(len(ys))})
# palette: quantise the cloth pixels to 5 tones
px = np.concatenate(palette_px)
sub = px[np.random.default_rng(1).choice(len(px), min(60000, len(px)), replace=False)]
img = Image.fromarray((sub.reshape(-1, 1, 3) * 255).astype(np.uint8)).quantize(colors=6, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
pal = np.asarray(img.getpalette()[:18], np.float32).reshape(-1, 3) / 255
counts = np.bincount(np.asarray(img).reshape(-1), minlength=6)
order = np.argsort(-counts)
palette = [{"rgb": [round(float(c), 3) for c in pal[i]], "share": round(float(counts[i] / counts.sum()), 3)} for i in order]
json.dump({"palette": palette, "decals": decals}, open(os.path.join(ROOT, "model", "palette.json"), "w"), indent=1)
print("palette:", [p["rgb"] for p in palette]); print("decals:", len(decals))
# contact sheet
sheet = Image.new("RGBA", (1600, 900), (200, 200, 200, 255)); d = ImageDraw.Draw(sheet)
for i, p in enumerate(palette): d.rectangle([10 + i * 110, 10, 100 + i * 110, 100], fill=tuple(int(c * 255) for c in p["rgb"]))
x, y, rowh = 10, 120, 0
for dec in decals:
    im = Image.open(os.path.join(OUT, dec["file"])); im.thumbnail((260, 260))
    if x + im.width > 1590: x = 10; y += rowh + 10; rowh = 0
    sheet.alpha_composite(im, (x, y)); d.text((x, y + im.height), dec["file"], fill=(0, 0, 0, 255)); x += im.width + 10; rowh = max(rowh, im.height + 12)
sheet.save(os.path.join(ROOT, "model", "decals_sheet.png"))
