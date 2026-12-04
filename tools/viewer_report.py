"""Turn what was done in the Ping Viewer into suggestions in the generator's own terms.

    python tools/viewer_report.py [--archive] [--model model/sedimented_view.glb]

Reads, next to the view file: <model>.edits.json (parts moved / rotated / scaled, vertices dragged),
<model>.paint.json (brush dabs) and pings.json (pins with notes). Prints a report with every change in build
space (x = her right, y up, z = her front, metres) and as front-sprite columns/rows (the generator's X(col),
Y(row)), paints the brush strokes onto a copy of the atlas (model/viewer_paint_overlay.png, with a mask
model/viewer_paint_mask.png) and names the atlas islands they touch. --archive copies the inputs and the
report to model/suggestions/<timestamp>/ so an applied set keeps a record. Nothing here changes the model."""
import json, math, os, shutil, sys, time
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_glb import load_model, split_parts, MIRROR, ROOT

args = sys.argv[1:]
model_path = args[args.index("--model") + 1] if "--model" in args else os.path.join(ROOT, "model", "sedimented_view.glb")
model_path = os.path.abspath(model_path); mdir = os.path.dirname(model_path)
edits_path, paint_path, pings_path = model_path + ".edits.json", model_path + ".paint.json", os.path.join(mdir, "pings.json")
def load(p):
    try: return json.load(open(p, encoding="utf-8"))
    except FileNotFoundError: return None
edits, paint, pings = load(edits_path), load(paint_path), load(pings_path)
lines = []; say = lines.append

# ---- the model the edits were made against
m = load_model(); parts = split_parts(m); gen = json.load(open(os.path.join(ROOT, "model", "sedimented_model_v2.json"))).get("gen")
st = os.stat(model_path); version = f"{round(st.st_mtime * 1000)}-{st.st_size}"                 # the viewer's own version stamp
json_newer = os.stat(os.path.join(ROOT, "model", "sedimented_model_v2.json")).st_mtime > st.st_mtime
say(f"VIEWER REPORT  {os.path.basename(model_path)}  version {version}  parts {len(parts)}")
say("build space: x = her right, y = up, z = her front, metres; sprite = front-sprite column/row at 1x (the generator's X(col), Y(row))")
if json_newer: say("WARNING: the model JSON is newer than the view file. Re-export (python tools/export_glb.py --view) before trusting vertex indices.")
for name, d in (("edits", edits), ("paint", paint)):
    if d and d.get("modelVersion") and d["modelVersion"] != version: say(f"WARNING: {name} were made against version {d['modelVersion']}, not this file; treat positions as approximate.")

def to_build(p): return np.asarray(p, np.float32) * MIRROR
def sprite(pb):
    """build-space point -> (col, row) on the front sprite, or None when the JSON has no gen block."""
    if not gen: return None
    gx = pb[0] / gen["scale"]; gy = pb[1] / gen["scale"] + gen["y_offset"]
    return (gen["axis"] - gx / gen["s"]) / gen["ups"], (gen["bot"] - gy / gen["s"]) / gen["ups"]
def fmt_pt(pb, delta=False):
    s = "(" + ", ".join(f"{v:+.3f}" if delta else f"{v:.3f}" for v in pb) + ") m"
    sp = sprite(pb) if not delta else None
    if sp: s += f"  sprite col {sp[0]:.0f}, row {sp[1]:.0f}"
    elif delta and gen: s += f"  = ({pb[0] / (gen['s'] * gen['ups'] * gen['scale']):+.1f}, {pb[1] / (gen['s'] * gen['ups'] * gen['scale']):+.1f}) sprite px"
    return s
by_name = {name: k for k, (name, _, _) in enumerate(parts)}
def part_for(key=None, name=None):
    """The viewer's object key is its depth-first index: 0 = the scene root, then the parts in file order."""
    if name in by_name: return by_name[name]
    if key is not None and str(key).isdigit() and 1 <= int(key) <= len(parts): return int(key) - 1
    return None

# ---- parts moved, rotated, scaled
moved = []
for key, t in ((edits or {}).get("objects") or {}).items():
    k = part_for(key, t.get("name"))
    if k is None: say(f"  (object {key} '{t.get('name')}' not in this model)"); continue
    pos = to_build(t["position"]); q = np.asarray(t["quaternion"], np.float64); sc = np.asarray(t["scale"], np.float64)
    x, y, z, w = q; R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Mm = np.diag(MIRROR); R = Mm @ R @ Mm                                                        # into build space
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); axis = axis / (np.linalg.norm(axis) or 1)
    desc = []
    if np.abs(pos).max() > 5e-4: desc.append("moved " + fmt_pt(pos, True))
    if ang > 0.05: desc.append(f"rotated {ang:.1f} deg about ({axis[0]:+.2f}, {axis[1]:+.2f}, {axis[2]:+.2f})")
    if np.abs(sc - 1).max() > 5e-4: desc.append("scaled x" + ", ".join(f"{v:.3f}" for v in sc))
    if desc: moved.append(f"- {parts[k][0]}: " + "; ".join(desc))
say(""); say(f"PARTS MOVED ({len(moved)})"); lines.extend(moved or ["- none"])

# ---- vertices dragged
dragged = []
for key, e in ((edits or {}).get("vertices") or {}).items():
    k = part_for(key, e.get("name"))
    if k is None: say(f"  (mesh {key} '{e.get('name')}' not in this model)"); continue
    name, idx, _ = parts[k]; ids = np.array([int(i) for i in e["moves"]]); ids = ids[ids < len(idx)]
    if not len(ids): continue
    new = np.array([e["moves"][str(i)] for i in ids], np.float32); old = m["V"][idx[ids]]
    d = (new - old) * MIRROR; mag = np.linalg.norm(d, axis=1); c = to_build(old.mean(0))
    dragged.append(f"- {name}: {len(ids)} vertices around {fmt_pt(c)}; mean move {fmt_pt(d.mean(0), True)}, largest {mag.max():.3f} m, spread {np.ptp(old, 0).max():.3f} m")
say(""); say(f"VERTICES DRAGGED ({len(dragged)})"); lines.extend(dragged or ["- none"])

# ---- pings
pl = []
for p in (pings or {}).get("pings") or []:
    pb = to_build(p["viewer"]); note = f' "{p["note"]}"' if p.get("note") else ""
    pl.append(f"- {p['id']} [{p.get('status', 'open')}]{note} on {p.get('object') or '?'} at {fmt_pt(pb)}")
say(""); say(f"PINGS ({len(pl)})"); lines.extend(pl or ["- none"])

# ---- paint: dabs projected through the vertices under them onto the atlas
strokes = (paint or {}).get("strokes") or []
say(""); say(f"PAINT STROKES ({len(strokes)})")
if strokes:
    A = gen["atlas"] if gen else 4096; S = 2048; f = S / A
    atlas = Image.open(os.path.join(ROOT, "model", "sedimented_atlas_v2.png")).convert("RGBA").resize((S, S), Image.LANCZOS)
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0)); mask = Image.new("L", (S, S), 0); dl = ImageDraw.Draw(layer); dm = ImageDraw.Draw(mask)
    rects = m["rects"]
    def island(u, v):
        px, py = u * A, v * A
        for n, (x, y, w, h) in rects.items():
            if x <= px <= x + w and y <= py <= y + h: return n
        return "?"
    dens = {}
    for k, (name, idx, tris) in enumerate(parts):                                                # atlas px per metre, per part
        P = m["V"][idx]; T = m["UV"][idx]; e = tris[:, :2]
        dxyz = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1); duv = np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1) * A
        ok = dxyz > 1e-6; dens[k] = float(np.median(duv[ok] / dxyz[ok])) if ok.any() else 1000.0
    for si, s in enumerate(strokes):
        col = s.get("color", "#ff0000").lstrip("#"); rgb = tuple(int(col[i:i + 2], 16) for i in (0, 2, 4)); op = float(s.get("opacity", 1))
        touched = {}; isl = {}; n = 0; skipped = {}
        for d in s["dabs"]:
            k = part_for(d[0])
            if k is None: skipped[d[0]] = skipped.get(d[0], 0) + 1; continue
            name, idx, _ = parts[k]; P = m["V"][idx]; T = m["UV"][idx]; c = np.asarray(d[1:4], np.float32); r = float(d[7])
            near = np.where(np.linalg.norm(P - c, axis=1) <= r)[0]
            if not len(near): near = [int(np.argmin(np.linalg.norm(P - c, axis=1)))]
            touched[name] = touched.get(name, 0) + 1; n += 1
            ruv = max(1.5, r * dens[k] * f * 0.5)
            for i in near:
                u, v = T[i]; isl[island(u, v)] = isl.get(island(u, v), 0) + 1
                box = [u * S - ruv, v * S - ruv, u * S + ruv, v * S + ruv]
                dl.ellipse(box, fill=rgb + (int(255 * min(1, op)),)); dm.ellipse(box, fill=255)
        say(f"- stroke {si + 1}: #{col}, {n} dabs on " + ", ".join(f"{a} ({b})" for a, b in touched.items()) + "; atlas islands " + ", ".join(f"{a} ({b})" for a, b in sorted(isl.items(), key=lambda t: -t[1])))
        if skipped: say("  (not on a model part, skipped: " + ", ".join(f"{a} ({b} dabs)" for a, b in skipped.items()) + ")")
    Image.alpha_composite(atlas, layer).convert("RGB").save(os.path.join(ROOT, "model", "viewer_paint_overlay.png"))
    mask.save(os.path.join(ROOT, "model", "viewer_paint_mask.png"))
    say("  overlay: model/viewer_paint_overlay.png   mask: model/viewer_paint_mask.png  (2048, atlas space)")
else: say("- none")

text = "\n".join(lines); print(text)
if "--archive" in args:
    d = os.path.join(ROOT, "model", "suggestions", time.strftime("%Y%m%d-%H%M%S")); os.makedirs(d, exist_ok=True)
    for p in (edits_path, paint_path, pings_path):
        if os.path.exists(p): shutil.copy(p, d)
    for p in ("viewer_paint_overlay.png", "viewer_paint_mask.png"):
        if strokes and os.path.exists(os.path.join(ROOT, "model", p)): shutil.copy(os.path.join(ROOT, "model", p), d)
    open(os.path.join(d, "report.txt"), "w", encoding="utf-8").write(text + "\n"); print(f"archived to {d}")
