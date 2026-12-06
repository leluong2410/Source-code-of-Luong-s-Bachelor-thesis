#!/usr/bin/env python3
"""Generate the INVALID house/tree images of the TEST split (Section 3.3.1).

13 error categories x VARIANTS (default 5) x 2 classes = 130 images, all split = "test".
Same renderer settings as v6 (palette, backgrounds, stroke, rotation, scale, position),
so the error is the only difference to a valid image.

Independence from calibration data
  - seeds   : EXT_SEED (20261101) namespace, differs from v6 (20260919) and from the
              calibration extension (20261001)
  - designs : ids 2000+, v6 uses 0-49, calibration extension 1000+
  - asserted against --v6-metadata and --calib-metadata when given

Ground truth per caption (explicit gt_* columns, read by evaluate_pillow_test.py)
  Only categories whose caption truth is unambiguous get gt_* values:
     missing_components, incorrect_shapes, unrelated
  All other categories leave gt_* blank = image-level label only ("invalid"
  because the drawing is not the requested composition).
  Tree "unrelated" uses only non-round shapes (star, rhombus, plus, zigzag), so
  gt_canopy_any = 0 is unambiguous.
  Categories that are arguable as valid drawings carry contested=1:
     additional_components, incorrect_proportions, near_miss, visually_similar
  Evaluate them separately with:
     --contested-errors additional_components incorrect_proportions near_miss visually_similar

Outputs (default ./dataset_invalid_test)
  images/test/{house,tree}/*.png
  metadata_invalid_test.csv   v6 columns + generated_label, error_type, contested, gt_* columns

Usage
  python generate_invalid_test.py --v6-metadata dataset_clip_thesis/metadata.csv \
         --calib-metadata dataset_invalid_calibration/metadata_invalid.csv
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
import generate_invalid_extension as ext  # noqa: E402
from generate_invalid_extension import draw_unrelated, star_points  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

EXT_SEED = 20261101
DESIGN_ID_OFFSET = 2000
GT_COLS = ["gt_body", "gt_roof", "gt_trunk", "gt_canopy_any", "gt_canopy_triangular"]
EXTRA_FIELDS = ["generated_label", "error_type", "contested"] + GT_COLS

CATEGORIES = [  # order = category index (seed namespace)
    "missing_components", "incorrect_shapes", "incorrect_component_count", "additional_components",
    "incorrect_position", "incorrect_proportions", "structural_violations", "partial_correctness",
    "near_miss", "unrelated", "incorrect_orientation", "incorrect_spatial_relationships",
    "visually_similar",
]
CONTESTED = {"additional_components", "incorrect_proportions", "near_miss", "visually_similar"}
SHAPES = ["circle", "star", "rhombus", "hexagon", "plus"]


def small_shape(draw, kind, cx, cy, r, outline, fill, w, rot):
    """Replacement shape centred at (cx, cy)."""
    if kind == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=w)
    elif kind == "star":
        g.draw_polygon(draw, rot(star_points(cx, cy, r)), outline, fill, w)
    elif kind == "rhombus":
        g.draw_polygon(draw, rot([(cx, cy - r), (cx + r * .7, cy), (cx, cy + r), (cx - r * .7, cy)]), outline, fill, w)
    elif kind == "hexagon":
        g.draw_polygon(draw, rot(g.regular_polygon(cx, cy, r, 6)), outline, fill, w)
    else:
        t = r * .3
        pts = [(cx - t, cy - r), (cx + t, cy - r), (cx + t, cy - t), (cx + r, cy - t), (cx + r, cy + t),
               (cx + t, cy + t), (cx + t, cy + r), (cx - t, cy + r), (cx - t, cy + t), (cx - r, cy + t),
               (cx - r, cy - t), (cx - t, cy - t)]
        g.draw_polygon(draw, rot(pts), outline, fill, w)


# ----------------------------------------------------------------- house ----
def render_house(draw, spec, cat, v):
    rng = random.Random(spec.seed)
    body_w = rng.uniform(150, 220) * spec.scale
    body_h = rng.uniform(120, 175) * spec.scale
    roof_h = rng.uniform(85, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    left, right, top, bottom = cx - body_w / 2, cx + body_w / 2, cy - body_h / 2, cy + body_h / 2
    outline = g.PALETTE[spec.stroke_color_name]
    fill = g.PALETTE[spec.fill_color_name] if spec.filled else None
    W, w2 = spec.stroke_width, max(1, spec.stroke_width - 1)
    rot = lambda p, extra=0: g.rotate_points(p, spec.rotation_deg + extra, (cx, cy))
    P = lambda pts, extra=0, w=W: g.draw_polygon(draw, rot(pts, extra), outline, fill, w)
    Ln = lambda pts: draw.line(rot(pts), fill=outline, width=W, joint="curve")
    body = [(left, top), (right, top), (right, bottom), (left, bottom)]
    roof = [(left - body_w * .08, top), (cx, top - roof_h), (right + body_w * .08, top)]

    def door(extra=0):
        if spec.style_variant == "roof_and_body_only":
            return
        dw, dh = body_w * rng.uniform(.18, .25), body_h * rng.uniform(.40, .52)
        dx = rng.uniform(-body_w * .18, body_w * .18)
        P([(cx + dx - dw / 2, bottom - dh), (cx + dx + dw / 2, bottom - dh),
           (cx + dx + dw / 2, bottom), (cx + dx - dw / 2, bottom)], extra, w2)

    gt, note = {}, ""
    if cat == "missing_components":
        if v % 2 == 0:
            P(body); door(); gt = dict(gt_body=1, gt_roof=0); note = "no_roof"
        else:
            P(roof); gt = dict(gt_body=0, gt_roof=1); note = "no_body"
    elif cat == "incorrect_shapes":
        if v % 2 == 0:
            kind = random.Random(spec.seed + 3).choice(["circle", "hexagon", "rhombus"])
            small_shape(draw, kind, cx, top + body_w * .5, body_w * .5, outline, fill, W, rot)
            P(roof); gt = dict(gt_body=0, gt_roof=1); note = f"body_as_{kind}"
        else:
            P(body); door()
            P([(left - body_w * .05, top), (right + body_w * .05, top),
               (right + body_w * .05, top - roof_h * .4), (left - body_w * .05, top - roof_h * .4)])
            gt = dict(gt_body=1, gt_roof=0); note = "roof_as_slab"
    elif cat == "incorrect_component_count":
        P(body); door()
        hw = body_w * .5
        P([(left - body_w * .04, top), (left + hw, top), (left + hw / 2, top - roof_h * .8)])
        P([(left + hw, top), (right + body_w * .04, top), (left + hw * 1.5, top - roof_h * .8)])
        note = "two_roofs"
    elif cat == "additional_components":
        P(body); P(roof); door()
        ex = min(body_w * .55, 110)
        small_shape(draw, "circle", cx + body_w * .8, cy - body_h * .9, ex * .3, outline, fill, W, rot)
        small_shape(draw, "star", cx - body_w * .8, cy - body_h * .8, ex * .35, outline, fill, W, rot)
        P([(cx + body_w * .55, bottom), (cx + body_w * .85, bottom), (cx + body_w * .85, bottom - body_h * .5), (cx + body_w * .55, bottom - body_h * .5)])
        note = "extra_sun_star_shed"
    elif cat == "incorrect_position":
        P(body); door()
        P([(p[0] + body_w * 1.0, p[1] + body_h * .05) for p in roof]); note = "roof_beside_body"
    elif cat == "incorrect_proportions":
        if v % 2 == 0:
            P(body); door()
            P([(left, top), (cx, top - roof_h * .18), (right, top)]); note = "tiny_roof"
        else:
            nw, nh = body_w * .3, body_h * 1.4
            nb = [(cx - nw / 2, cy - nh / 2), (cx + nw / 2, cy - nh / 2), (cx + nw / 2, cy + nh / 2), (cx - nw / 2, cy + nh / 2)]
            P(nb); P([(cx - nw * .8, cy - nh / 2), (cx, cy - nh / 2 - roof_h * 1.3), (cx + nw * .8, cy - nh / 2)])
            note = "narrow_tower"
    elif cat == "structural_violations":
        Ln([(left, top), (left, bottom), (right, bottom), (right, top)])   # no top edge, no roof base
        Ln([(left - body_w * .08, top + body_h * .1), (cx, top - roof_h), (right + body_w * .08, top + body_h * .1)])
        note = "open_walls_detached_roof"
    elif cat == "partial_correctness":
        Ln([(left, bottom), (left, top), (cx, top)])
        Ln([(left - body_w * .08, top), (cx, top - roof_h)])
        note = "half_body_half_roof"
    elif cat == "near_miss":
        P(body); door()
        gap = roof_h * .45
        P([(p[0], p[1] - gap) for p in roof]); note = "floating_roof"
    elif cat == "unrelated":
        shape = draw_unrelated(draw, spec, random.Random(spec.seed + 7), outline, fill)
        gt = dict(gt_body=0, gt_roof=0); note = shape
    elif cat == "incorrect_orientation":
        P(body, 180); P(roof, 180); note = "upside_down"
    elif cat == "incorrect_spatial_relationships":
        P(body); door()
        P([(cx - body_w * .2, cy + body_h * .15), (cx, cy - roof_h * .35), (cx + body_w * .2, cy + body_h * .15)])
        note = "roof_inside_body"
    elif cat == "visually_similar":
        P([(left, bottom), (left, top), (cx, top - roof_h), (right, top), (right, bottom)]); note = "pentagon_silhouette"
    return gt, note


# ------------------------------------------------------------------ tree ----
def render_tree(draw, spec, cat, v):
    rng = random.Random(spec.seed)
    trunk_w = rng.uniform(35, 60) * spec.scale
    trunk_h = rng.uniform(100, 160) * spec.scale
    canopy_r = rng.uniform(80, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    outline = g.PALETTE[spec.stroke_color_name]
    tfill = g.PALETTE["orange"] if spec.filled else None
    cfill = g.PALETTE["green"] if spec.filled else None
    W = spec.stroke_width
    rot = lambda p, extra=0: g.rotate_points(p, spec.rotation_deg + extra, (cx, cy))
    P = lambda pts, fl, extra=0: g.draw_polygon(draw, rot(pts, extra), outline, fl, W)
    Ln = lambda pts: draw.line(rot(pts), fill=outline, width=W, joint="curve")
    tri = random.Random(spec.seed + 11).choice(["triangular", "rounded"]) == "triangular"
    t_top = cy + canopy_r * .15
    trunk = [(cx - trunk_w / 2, t_top), (cx + trunk_w / 2, t_top),
             (cx + trunk_w / 2, t_top + trunk_h), (cx - trunk_w / 2, t_top + trunk_h)]
    half_base = canopy_r * rng.uniform(.82, 1.0)
    n_side = rng.choice([8, 10, 12])

    def canopy_pts(dx=0.0, dy=0.0, k=1.0):
        if tri:
            pts = [(cx, cy - canopy_r * 1.12), (cx - half_base, cy + canopy_r * .55), (cx + half_base, cy + canopy_r * .55)]
        else:
            pts = g.regular_polygon(cx, cy - canopy_r * .15, canopy_r, n_side)
        return [(cx + (x - cx) * k + dx, cy + (y - cy) * k + dy) for x, y in pts]

    gt, note = {}, ""
    if cat == "missing_components":
        if v % 2 == 0:
            P(trunk, tfill); gt = dict(gt_trunk=1, gt_canopy_any=0, gt_canopy_triangular=0); note = "no_canopy"
        else:
            P(canopy_pts(), cfill); gt = dict(gt_trunk=0, gt_canopy_any=1, gt_canopy_triangular=int(tri)); note = "no_trunk"
    elif cat == "incorrect_shapes":
        kind = SHAPES[v % len(SHAPES)]
        small_shape(draw, kind, cx, t_top + trunk_h * .75, max(trunk_w * 1.3, 36), outline, tfill, W, rot)
        P(canopy_pts(), cfill)
        gt = dict(gt_trunk=0, gt_canopy_any=1, gt_canopy_triangular=int(tri)); note = f"trunk_as_{kind}"
    elif cat == "incorrect_component_count":
        off = trunk_w * 1.4
        for s in (-1, 1):
            P([(x + s * off, y) for x, y in trunk], tfill)
        P(canopy_pts(), cfill); note = "two_trunks"
    elif cat == "additional_components":
        P(trunk, tfill); P(canopy_pts(), cfill)
        small_shape(draw, "circle", cx + canopy_r * 1.2, cy - canopy_r * 1.0, canopy_r * .28, outline, cfill, W, rot)
        small_shape(draw, "star", cx - canopy_r * 1.2, cy - canopy_r * .9, canopy_r * .3, outline, cfill, W, rot)
        Ln([(cx - canopy_r * 1.3, t_top + trunk_h), (cx + canopy_r * 1.3, t_top + trunk_h)]); note = "extra_sun_star_ground"
    elif cat == "incorrect_position":
        P(trunk, tfill); P(canopy_pts(dx=canopy_r * 1.9), cfill); note = "canopy_beside_trunk"
    elif cat == "incorrect_proportions":
        if v % 2 == 0:
            tall = [(cx - trunk_w / 2, t_top), (cx + trunk_w / 2, t_top), (cx + trunk_w / 2, t_top + trunk_h * 2.0), (cx - trunk_w / 2, t_top + trunk_h * 2.0)]
            P(tall, tfill); P(canopy_pts(k=.3, dy=canopy_r * .1), cfill); note = "tiny_canopy_tall_trunk"
        else:
            P([(cx - trunk_w * .25, t_top), (cx + trunk_w * .25, t_top), (cx + trunk_w * .25, t_top + trunk_h * .5), (cx - trunk_w * .25, t_top + trunk_h * .5)], tfill)
            P(canopy_pts(k=1.4, dy=-canopy_r * .2), cfill); note = "huge_canopy_stub_trunk"
    elif cat == "structural_violations":
        Ln([(cx - trunk_w / 2, t_top + trunk_h), (cx - trunk_w / 2, t_top)])
        Ln([(cx + trunk_w / 2, t_top + trunk_h), (cx + trunk_w / 2, t_top)])
        pts = canopy_pts()
        Ln(pts[: max(2, len(pts) - 2)]); note = "detached_trunk_lines_open_canopy"
    elif cat == "partial_correctness":
        P(trunk, tfill)
        pts = canopy_pts()
        mid = [p for p in pts if p[0] <= cx + 1]
        if len(mid) < 3:
            mid = pts[:3]
        Ln(mid); note = "half_canopy_outline"
    elif cat == "near_miss":
        P(trunk, tfill); P(canopy_pts(dy=-canopy_r * .9), cfill); note = "floating_canopy"
    elif cat == "unrelated":
        # tree pool excludes round shapes: a circle/polygon is indistinguishable from a round canopy
        old_pool = ext.UNRELATED_SHAPES
        ext.UNRELATED_SHAPES = ["star", "rhombus", "plus", "zigzag"]
        try:
            shape = draw_unrelated(draw, spec, random.Random(spec.seed + 7), outline, cfill)
        finally:
            ext.UNRELATED_SHAPES = old_pool
        gt = dict(gt_trunk=0, gt_canopy_any=0, gt_canopy_triangular=0); note = shape
    elif cat == "incorrect_orientation":
        P(trunk, tfill, 180); P(canopy_pts(), cfill, 180); note = "upside_down"
    elif cat == "incorrect_spatial_relationships":
        P(canopy_pts(), cfill)
        top_trunk = [(x, y - trunk_h - canopy_r * 1.3) for x, y in trunk]
        P(top_trunk, tfill); note = "trunk_above_canopy"
    elif cat == "visually_similar":
        draw_shape = [(cx - canopy_r * 1.3, cy), (cx - canopy_r * .9, cy - canopy_r * .55), (cx, cy - canopy_r * .8), (cx + canopy_r * .9, cy - canopy_r * .55), (cx + canopy_r * 1.3, cy)]
        P(draw_shape, cfill); P(trunk, tfill); note = "mushroom"
    return gt, note


# ------------------------------------------------------------------ main ----
def read_used(path):
    seeds, designs = set(), set()
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seeds.add(int(r["seed"])); designs.add((r["class_name"], int(r["design_id"])))
    return seeds, designs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("dataset_invalid_test"))
    ap.add_argument("--v6-metadata", default=None)
    ap.add_argument("--calib-metadata", default=None)
    ap.add_argument("--variants", type=int, default=5, help="variants per category and class (thesis: 5 -> 130 images)")
    a = ap.parse_args()

    used_seeds, used_designs = set(), set()
    for p in (a.v6_metadata, a.calib_metadata):
        s, d = read_used(p); used_seeds |= s; used_designs |= d
    for cls in g.CLASSES:
        (a.output / "images" / "test" / cls).mkdir(parents=True, exist_ok=True)

    rows, counter = [], 0
    for ci, cls in enumerate(g.CLASSES):
        for ki, cat in enumerate(CATEGORIES):
            for v in range(a.variants):
                seed = EXT_SEED + ci * 10_000_000 + ki * 10_000 + v
                design_id = DESIGN_ID_OFFSET + ki
                assert seed not in used_seeds and (cls, design_id) not in used_designs, "overlap with existing data!"
                spec = g.make_spec(cls, design_id, v, seed)
                img = Image.new("RGB", (g.CANVAS_SIZE, g.CANVAS_SIZE), g.BACKGROUND_PALETTE[spec.background_name])
                draw = ImageDraw.Draw(img)
                gt, note = (render_house if cls == "house" else render_tree)(draw, spec, cat, v)
                counter += 1
                image_id = f"INVT_{cls[:3].upper()}_{counter:04d}"
                fn = f"{image_id}.png"
                img.save(a.output / "images" / "test" / cls / fn, format="PNG", optimize=True)
                row = g.metadata_row(spec, image_id, "test", fn)
                row["components"] = f"{cat}:{note}"
                row["text_prompt"] = f"invalid {cls} drawing, {cat}"
                row["generated_label"] = "invalid"
                row["error_type"] = cat
                row["contested"] = int(cat in CONTESTED)
                for c in GT_COLS:
                    val = gt.get(c)
                    row[c] = "" if val is None else int(val)
                rows.append(row)

    with (a.output / "metadata_invalid_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=g.CSV_FIELDS + EXTRA_FIELDS)
        w.writeheader(); w.writerows(rows)

    print(f"Generated {len(rows)} invalid test images -> {a.output.resolve()}")
    for cls in g.CLASSES:
        with_gt = sum(1 for r in rows if r["class_name"] == cls and any(r[c] != "" for c in GT_COLS))
        print(f"  {cls}: {sum(1 for r in rows if r['class_name'] == cls)} images, {with_gt} with caption-level ground truth")
    print("Contested categories: " + " ".join(sorted(CONTESTED)))


if __name__ == "__main__":
    main()
