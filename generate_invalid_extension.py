#!/usr/bin/env python3
"""Generate INVALID house/tree images for the train/val calibration split.

Reuses generate_clip_thesis_dataset_extended_v6.py (same palette, backgrounds,
stroke widths, rotation, scale, position), so the only difference between a
valid and an invalid image is the error itself.

Only error types with an UNAMBIGUOUS per-caption ground truth are generated.
Contested types (trapezoid roof, circular canopy, near-miss, proportions ...)
are deliberately left out of calibration (Section 3.4.3).

Outputs (default ./dataset_invalid_calibration):
  images/{train,val}/{house,tree}/*.png
  metadata_invalid.csv      same columns as the v6 metadata + error_type,
                            generated_label and gt_* columns

Usage:
  python generate_invalid_extension.py --v6-metadata dataset_clip_thesis/metadata.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_clip_thesis_dataset_extended_v6 as g  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

# ----------------------------------------------------------------- CONFIG ---
EXT_SEED = 20261001            # different namespace from v6 (20260919)
DESIGN_ID_OFFSET = 1000        # v6 uses design ids 0..49 -> no overlap
DESIGNS_PER_TYPE = 8           # 8 designs x 5 variants = 40 images per type
VARIANTS_PER_DESIGN = 5
VAL_DESIGNS_PER_TYPE = 2       # 6 train + 2 val designs; test is NOT touched

# error type -> ground truth per caption (True/False). None = not defined.
ERROR_TYPES = {
    "house": {
        "missing_roof":       dict(gt_body=True,  gt_roof=False),
        "missing_body":       dict(gt_body=False, gt_roof=True),
        "wrong_body_shape":   dict(gt_body=False, gt_roof=True),   # body replaced by non-rectangle
        "unrelated":          dict(gt_body=False, gt_roof=False),
    },
    "tree": {
        "missing_trunk":      dict(gt_trunk=False, gt_canopy_any=True),
        "missing_canopy":     dict(gt_trunk=True,  gt_canopy_any=False, gt_canopy_triangular=False),
        "unrelated":          dict(gt_trunk=False, gt_canopy_any=False, gt_canopy_triangular=False),
    },
}
GT_COLS = ["gt_body", "gt_roof", "gt_trunk", "gt_canopy_any", "gt_canopy_triangular"]
EXTRA_FIELDS = ["generated_label", "error_type"] + GT_COLS

# "Unrelated" pool. NO triangle (valid roof/canopy shape) and NO rectangle/square
# (valid house body / trunk shape): those would make the caption GT ambiguous.
UNRELATED_SHAPES = ["circle", "star", "hexagon", "pentagon", "rhombus", "ellipse", "plus", "zigzag"]


# --------------------------------------------------------------- drawing ----
def star_points(cx, cy, r, n=5):
    pts = []
    for i in range(2 * n):
        rad = r if i % 2 == 0 else r * 0.42
        a = math.radians(-90 + i * 180 / n)
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return pts


def draw_unrelated(draw, spec, rng, outline, fill):
    cx, cy = spec.center_x, spec.center_y
    r = rng.uniform(90, 140) * spec.scale
    shape = rng.choice(UNRELATED_SHAPES)
    w = spec.stroke_width
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=w)
    elif shape == "ellipse":
        draw.ellipse([cx - r * 1.3, cy - r * 0.7, cx + r * 1.3, cy + r * 0.7], fill=fill, outline=outline, width=w)
    elif shape == "star":
        g.draw_polygon(draw, g.rotate_points(star_points(cx, cy, r), spec.rotation_deg, (cx, cy)), outline, fill, w)
    elif shape == "hexagon":
        g.draw_polygon(draw, g.rotate_points(g.regular_polygon(cx, cy, r, 6), spec.rotation_deg, (cx, cy)), outline, fill, w)
    elif shape == "pentagon":
        g.draw_polygon(draw, g.rotate_points(g.regular_polygon(cx, cy, r, 5), spec.rotation_deg, (cx, cy)), outline, fill, w)
    elif shape == "rhombus":
        pts = [(cx, cy - r), (cx + r * 0.7, cy), (cx, cy + r), (cx - r * 0.7, cy)]
        g.draw_polygon(draw, g.rotate_points(pts, spec.rotation_deg, (cx, cy)), outline, fill, w)
    elif shape == "plus":
        t = r * 0.3
        pts = [(cx - t, cy - r), (cx + t, cy - r), (cx + t, cy - t), (cx + r, cy - t), (cx + r, cy + t),
               (cx + t, cy + t), (cx + t, cy + r), (cx - t, cy + r), (cx - t, cy + t), (cx - r, cy + t),
               (cx - r, cy - t), (cx - t, cy - t)]
        g.draw_polygon(draw, g.rotate_points(pts, spec.rotation_deg, (cx, cy)), outline, fill, w)
    else:  # zigzag
        pts = [(cx - r + i * r / 3, cy + (r * 0.5 if i % 2 else -r * 0.5)) for i in range(7)]
        draw.line(g.rotate_points(pts, spec.rotation_deg, (cx, cy)), fill=outline, width=w + 1, joint="curve")


def render_house_invalid(img, draw, spec, error):
    """Geometry copied from v6 render_house (same rng order)."""
    rng = random.Random(spec.seed)
    body_w = rng.uniform(150, 220) * spec.scale
    body_h = rng.uniform(120, 175) * spec.scale
    roof_h = rng.uniform(85, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    left, right, top, bottom = cx - body_w / 2, cx + body_w / 2, cy - body_h / 2, cy + body_h / 2
    outline = g.PALETTE[spec.stroke_color_name]
    fill = g.PALETTE[spec.fill_color_name] if spec.filled else None
    rot = lambda p: g.rotate_points(p, spec.rotation_deg, (cx, cy))
    w2 = max(1, spec.stroke_width - 1)

    if error == "unrelated":
        draw_unrelated(draw, spec, random.Random(spec.seed + 7), outline, fill)
        return

    body = [(left, top), (right, top), (right, bottom), (left, bottom)]
    roof = [(left - body_w * 0.08, top), (cx, top - roof_h), (right + body_w * 0.08, top)]

    has_body = error != "missing_body"
    has_roof = error != "missing_roof"

    if error == "wrong_body_shape":
        # replace the rectangular body by a circle/hexagon/rhombus under the roof
        kind = random.Random(spec.seed + 3).choice(["circle", "hexagon", "rhombus"])
        r = body_w * 0.5
        if kind == "circle":
            draw.ellipse([cx - r, top, cx + r, top + 2 * r], fill=fill, outline=outline, width=spec.stroke_width)
        elif kind == "hexagon":
            g.draw_polygon(draw, rot(g.regular_polygon(cx, top + r, r, 6)), outline, fill, spec.stroke_width)
        else:
            g.draw_polygon(draw, rot([(cx, top), (cx + r, top + r), (cx, top + 2 * r), (cx - r, top + r)]),
                           outline, fill, spec.stroke_width)
    elif has_body:
        g.draw_polygon(draw, rot(body), outline, fill, spec.stroke_width)
    if has_roof:
        g.draw_polygon(draw, rot(roof), outline, fill, spec.stroke_width)

    # decorations only where they still make sense (same style mix as valid set)
    if has_body and error != "wrong_body_shape" and spec.style_variant != "roof_and_body_only":
        door_w, door_h = body_w * rng.uniform(0.18, 0.25), body_h * rng.uniform(0.40, 0.52)
        dx = rng.uniform(-body_w * 0.18, body_w * 0.18)
        door = [(cx + dx - door_w / 2, bottom - door_h), (cx + dx + door_w / 2, bottom - door_h),
                (cx + dx + door_w / 2, bottom), (cx + dx - door_w / 2, bottom)]
        g.draw_polygon(draw, rot(door), outline, fill, w2)


def render_tree_invalid(img, draw, spec, error):
    """Geometry copied from v6 render_tree (same rng order)."""
    rng = random.Random(spec.seed)
    trunk_w = rng.uniform(35, 60) * spec.scale
    trunk_h = rng.uniform(100, 160) * spec.scale
    canopy_r = rng.uniform(80, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    outline = g.PALETTE[spec.stroke_color_name]
    trunk_fill = g.PALETTE["orange"] if spec.filled else None
    canopy_fill = g.PALETTE["green"] if spec.filled else None
    rot = lambda p: g.rotate_points(p, spec.rotation_deg, (cx, cy))

    if error == "unrelated":
        draw_unrelated(draw, spec, random.Random(spec.seed + 7), outline, canopy_fill)
        return

    trunk_top = cy + canopy_r * 0.15
    trunk = [(cx - trunk_w / 2, trunk_top), (cx + trunk_w / 2, trunk_top),
             (cx + trunk_w / 2, trunk_top + trunk_h), (cx - trunk_w / 2, trunk_top + trunk_h)]
    if error == "missing_canopy":
        g.draw_polygon(draw, rot(trunk), outline, trunk_fill, spec.stroke_width)
        return

    # missing_trunk: canopy only. Canopy shape follows the valid mix; the GT for the
    # strict caption "a triangular tree canopy" is stored in spec.canopy_triangular.
    half_base = canopy_r * rng.uniform(0.82, 1.0)
    if spec.canopy_style == "triangular":
        canopy = [(cx, cy - canopy_r * 1.12), (cx - half_base, cy + canopy_r * 0.55), (cx + half_base, cy + canopy_r * 0.55)]
    else:
        canopy = g.regular_polygon(cx, cy - canopy_r * 0.15, canopy_r, rng.choice([8, 10, 12]))
    g.draw_polygon(draw, rot(canopy), outline, canopy_fill, spec.stroke_width)


# ------------------------------------------------------------------ main ----
def read_v6_seeds(path):
    seeds, designs = set(), set()
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seeds.add(int(r["seed"]))
                designs.add((r["class_name"], int(r["design_id"])))
    return seeds, designs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("dataset_invalid_calibration"))
    ap.add_argument("--v6-metadata", default=None, help="v6 metadata.csv, used to assert no seed/design overlap")
    a = ap.parse_args()

    used_seeds, used_designs = read_v6_seeds(a.v6_metadata)
    for split in ("train", "val"):
        for cls in g.CLASSES:
            (a.output / "images" / split / cls).mkdir(parents=True, exist_ok=True)

    rows, counter = [], 0
    for ci, cls in enumerate(g.CLASSES):
        for ti, (error, gt) in enumerate(ERROR_TYPES[cls].items()):
            for d in range(DESIGNS_PER_TYPE):
                design_id = DESIGN_ID_OFFSET + ti * 100 + d
                split = "val" if d >= DESIGNS_PER_TYPE - VAL_DESIGNS_PER_TYPE else "train"
                for v in range(VARIANTS_PER_DESIGN):
                    seed = EXT_SEED + ci * 10_000_000 + ti * 1_000_000 + d * 10_000 + v
                    assert seed not in used_seeds and (cls, design_id) not in used_designs, "overlap with v6!"
                    spec = g.make_spec(cls, design_id, v, seed)
                    spec.canopy_style = random.Random(seed + 11).choice(["triangular", "rounded"])
                    img = Image.new("RGB", (g.CANVAS_SIZE, g.CANVAS_SIZE), g.BACKGROUND_PALETTE[spec.background_name])
                    draw = ImageDraw.Draw(img)
                    (render_house_invalid if cls == "house" else render_tree_invalid)(img, draw, spec, error)

                    counter += 1
                    image_id = f"INV_{cls[:3].upper()}_{counter:04d}"
                    filename = f"{image_id}.png"
                    img.save(a.output / "images" / split / cls / filename, format="PNG", optimize=True)

                    row = g.metadata_row(spec, image_id, split, filename)
                    row["components"] = error
                    row["text_prompt"] = f"invalid {cls} drawing, {error}"
                    row["generated_label"] = "invalid"
                    row["error_type"] = error
                    gt_row = dict(gt)
                    if cls == "tree" and error == "missing_trunk":
                        gt_row["gt_canopy_triangular"] = spec.canopy_style == "triangular"
                    for c in GT_COLS:
                        row[c] = "" if gt_row.get(c) is None else int(gt_row[c])
                    rows.append(row)

    fields = g.CSV_FIELDS + EXTRA_FIELDS
    with (a.output / "metadata_invalid.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"Generated {len(rows)} invalid images -> {a.output.resolve()}")
    for cls in g.CLASSES:
        for e in ERROR_TYPES[cls]:
            n = sum(1 for r in rows if r["class_name"] == cls and r["error_type"] == e)
            print(f"  {cls:6s} {e:18s} {n}")


if __name__ == "__main__":
    main()
