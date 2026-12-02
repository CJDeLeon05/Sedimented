"""Raw zone colours from the sprites: for each zone of the dress, the lit cloth tone, its stain tone and its
deepest shade, read straight from the pixels.  Writes model/zone_colours.json (used by build_texture.py) and
model/zone_swatches.png (a sheet of the sampled colours next to the sprite region they came from).
"""
import json, os
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name): return np.asarray(Image.open(os.path.join(ROOT, "sprites_x4", f"Sisyphe-The_Sedimented-{name}.png")).convert("RGBA")).astype(np.float32) / 255

# zone -> (sprite, boxes in original sprite pixels (c0, r0, c1, r1))
ZONES = {
    "bodice":        ("Front", [(112, 112, 165, 185)]),
    "sleeve_R":      ("Front", [(80, 108, 112, 160)]),          # the fan arm, image-left
    "sleeve_L":      ("Front", [(165, 108, 205, 160)]),
    "skirt_mid":     ("Front", [(100, 225, 170, 270)]),
    "skirt_lower":   ("Front", [(60, 272, 215, 328)]),
    "ruffles":       ("Front", [(40, 333, 230, 366)]),
    "drape":         ("Back",  [(60, 190, 200, 245)]),
    "drape_front":   ("Front", [(55, 195, 105, 245), (175, 195, 210, 245)]),
    "cockade":       ("Front", [(122, 128, 152, 152)]),
    "waist_band":    ("Front", [(112, 180, 160, 194)]),
}
def clusters(px, k=4):
    q = Image.fromarray((px.reshape(-1, 1, 3) * 255).astype(np.uint8)).quantize(colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.asarray(q.getpalette()[:3 * k], np.float32).reshape(-1, 3) / 255; cnt = np.bincount(np.asarray(q).reshape(-1), minlength=k)
    return [(pal[i], cnt[i] / cnt.sum()) for i in np.argsort(-cnt) if cnt[i] > 0]

out = {}; rows = []
for zone, (sprite, boxes) in ZONES.items():
    im = load(sprite); px = []
    for (c0, r0, c1, r1) in boxes:
        reg = im[r0 * 4:r1 * 4, c0 * 4:c1 * 4]; p = reg[reg[..., 3] > 0.5][:, :3]
        r, g, b = p[:, 0], p[:, 1], p[:, 2]; s = p.sum(1)
        gold = (r > 0.62) & (g > 0.45) & (b < 0.42) & (r - b > 0.3); red = (r > 0.45) & (g < 0.3) & (r - g > 0.25); black = s < 0.42
        px.append(p[~gold & ~red & ~black])
    p = np.concatenate(px)
    cl = clusters(p, 4)
    bylum = sorted(cl, key=lambda c: -c[0].sum())
    lit = bylum[0][0]; deep = bylum[-1][0]
    mids = [c for c in bylum[1:-1]]
    stain = max(mids, key=lambda c: c[1])[0] if mids else deep
    out[zone] = {"lit": [round(float(x), 3) for x in lit], "stain": [round(float(x), 3) for x in stain], "deep": [round(float(x), 3) for x in deep],
                 "shares": [round(float(c[1]), 2) for c in cl]}
    rows.append((zone, sprite, boxes[0], lit, stain, deep))
json.dump(out, open(os.path.join(ROOT, "model", "zone_colours.json"), "w"), indent=1)
for z, v in out.items(): print(f"{z:13s} lit {v['lit']}  stain {v['stain']}  deep {v['deep']}")

# swatch sheet
sheet = Image.new("RGB", (900, 70 * len(rows) + 10), (230, 230, 230)); d = ImageDraw.Draw(sheet)
for i, (zone, sprite, box, lit, stain, deep) in enumerate(rows):
    y = 10 + i * 70
    crop = Image.open(os.path.join(ROOT, "sprites_x4", f"Sisyphe-The_Sedimented-{sprite}.png")).convert("RGBA").crop(tuple(v * 4 for v in box))
    crop.thumbnail((200, 60)); bg = Image.new("RGBA", crop.size, (230, 230, 230, 255)); bg.alpha_composite(crop); sheet.paste(bg.convert("RGB"), (10, y))
    for j, c in enumerate((lit, stain, deep)):
        d.rectangle([230 + j * 70, y, 290 + j * 70, y + 60], fill=tuple(int(x * 255) for x in c))
    d.text((450, y + 20), f"{zone}: lit / stain / deep", fill=(20, 20, 20))
sheet.save(os.path.join(ROOT, "model", "zone_swatches.png"))
print("wrote zone_colours.json, zone_swatches.png")
