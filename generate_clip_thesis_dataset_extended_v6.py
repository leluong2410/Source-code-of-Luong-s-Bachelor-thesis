#!/usr/bin/env python3
"""Generate a synthetic two-class drawing dataset (house and tree) with Pillow.

Output structure:
    dataset_clip_thesis/
      images/{train,val,test}/{house,tree}/*.png
      metadata.csv
      dataset_summary.csv
      class_counts.csv

Only positive/valid examples are generated. No invalid or hard-negative
sample generation is included.

Default: 500 images total (250 house, 250 tree), split by design group.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw

CLASSES = ("house", "tree")
CANVAS_SIZE = 512
DEFAULT_TOTAL = 500
DEFAULT_SEED = 20260919
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

PALETTE = {
    "black": (20, 20, 20), "gray": (90, 90, 90), "red": (220, 60, 60),
    "blue": (55, 100, 220), "green": (55, 150, 80),
    "yellow": (235, 190, 45), "orange": (235, 125, 45),
    "purple": (145, 80, 180),
}
BACKGROUND_PALETTE = {
    "white": (255, 255, 255), "lightgray": (240, 240, 240),
    "cream": (250, 247, 238),
}

CSV_FIELDS = [
    "image_id", "class_name", "split", "design_id", "variant_id", "seed",
    "width", "height", "background", "stroke_color", "fill_color",
    "stroke_width", "filled", "rotation_deg", "scale", "center_x",
    "center_y", "position", "components", "style_variant", "text_prompt",
    "filename",
]

@dataclass
class RenderSpec:
    class_name: str
    design_id: int
    variant_id: int
    seed: int
    background_name: str
    stroke_color_name: str
    fill_color_name: str
    stroke_width: int
    filled: bool
    rotation_deg: float
    scale: float
    center_x: float
    center_y: float
    position: str
    components: str
    style_variant: str = "standard"


def rotate_points(points: Sequence[Tuple[float, float]], angle_deg: float,
                  center: Tuple[float, float]) -> List[Tuple[float, float]]:
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = center
    return [(cx + (x-cx)*ca - (y-cy)*sa,
             cy + (x-cx)*sa + (y-cy)*ca) for x, y in points]


def regular_polygon(cx: float, cy: float, radius: float, n: int,
                    rotation_deg: float = -90.0) -> List[Tuple[float, float]]:
    return [(cx + radius*math.cos(math.radians(rotation_deg+i*360.0/n)),
             cy + radius*math.sin(math.radians(rotation_deg+i*360.0/n)))
            for i in range(n)]


def draw_polygon(draw: ImageDraw.ImageDraw, points: Sequence[Tuple[float, float]],
                 outline: Tuple[int, int, int], fill: Tuple[int, int, int] | None,
                 width: int) -> None:
    draw.polygon(points, fill=fill)
    draw.line(list(points) + [points[0]], fill=outline, width=width, joint="curve")


def safe_center(rng: random.Random, margin: int = 150) -> Tuple[float, float, str]:
    x = rng.randint(margin, CANVAS_SIZE-margin)
    y = rng.randint(margin, CANVAS_SIZE-margin)
    horizontal = "left" if x < CANVAS_SIZE/3 else "right" if x > 2*CANVAS_SIZE/3 else "center"
    vertical = "top" if y < CANVAS_SIZE/3 else "bottom" if y > 2*CANVAS_SIZE/3 else "middle"
    if horizontal == "center" and vertical == "middle": pos = "center"
    elif vertical == "middle": pos = horizontal
    elif horizontal == "center": pos = vertical
    else: pos = f"{vertical}-{horizontal}"
    return x, y, pos


def make_spec(class_name: str, design_id: int, variant_id: int,
              seed: int) -> RenderSpec:
    rng = random.Random(seed)
    bg = rng.choice(list(BACKGROUND_PALETTE))
    stroke = rng.choice(list(PALETTE))
    fill = rng.choice([c for c in PALETTE if c != stroke])
    cx, cy, position = safe_center(rng)
    if class_name == "tree":
        style = rng.choice(["standard", "triangular_canopy", "reference_like", "reference_tree"])
        components = {
            "standard": "trunk_and_rounded_canopy",
            "triangular_canopy": "rectangular_trunk_triangular_canopy",
            "reference_like": "rectangular_trunk_rounded_canopy",
            "reference_tree": "circular_canopy_y_branch_trunk",
        }[style]
    else:
        style = rng.choice(["standard", "door_no_windows", "body_and_triangular_roof", "chimney", "roof_and_body_only"])
        components = {
            "standard": "body_triangular_roof_door_windows",
            "door_no_windows": "body_triangular_roof_one_door_no_windows",
            "body_and_triangular_roof": "rectangular_body_triangular_roof_door",
            "chimney": "body_triangular_roof_door_chimney",
            "roof_and_body_only": "rectangular_body_triangular_roof_only_no_door_no_windows",
        }[style]
    return RenderSpec(
        class_name=class_name, design_id=design_id, variant_id=variant_id,
        seed=seed, background_name=bg, stroke_color_name=stroke,
        fill_color_name=fill, stroke_width=rng.choice([2, 3, 4, 5, 7]),
        filled=rng.random() < 0.55,
        # Keep rotations moderate so the main object remains recognizable.
        rotation_deg=rng.choice([0, 0, 0, 10, -10, 15, -15, 25, -25]),
        scale=rng.uniform(0.70, 1.15), center_x=cx, center_y=cy,
        position=position, components=components, style_variant=style,
    )


def render_house(img: Image.Image, draw: ImageDraw.ImageDraw, spec: RenderSpec) -> None:
    rng = random.Random(spec.seed)
    body_w = rng.uniform(150, 220) * spec.scale
    body_h = rng.uniform(120, 175) * spec.scale
    roof_h = rng.uniform(85, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    left, right = cx-body_w/2, cx+body_w/2
    top, bottom = cy-body_h/2, cy+body_h/2
    body = [(left, top), (right, top), (right, bottom), (left, bottom)]
    roof = [(left-body_w*0.08, top), (cx, top-roof_h), (right+body_w*0.08, top)]
    body = rotate_points(body, spec.rotation_deg, (cx, cy))
    roof = rotate_points(roof, spec.rotation_deg, (cx, cy))
    outline = PALETTE[spec.stroke_color_name]
    fill = PALETTE[spec.fill_color_name] if spec.filled else None
    draw_polygon(draw, body, outline, fill, spec.stroke_width)
    draw_polygon(draw, roof, outline, fill, spec.stroke_width)

    # Every style has one door, except "roof_and_body_only".
    if spec.style_variant != "roof_and_body_only":
        door_w, door_h = body_w*rng.uniform(0.18, 0.25), body_h*rng.uniform(0.40, 0.52)
        dx = rng.uniform(-body_w*0.18, body_w*0.18)
        door = [(cx+dx-door_w/2, bottom-door_h), (cx+dx+door_w/2, bottom-door_h),
                (cx+dx+door_w/2, bottom), (cx+dx-door_w/2, bottom)]
        draw_polygon(draw, rotate_points(door, spec.rotation_deg, (cx, cy)),
                     outline, fill, max(1, spec.stroke_width-1))

    if spec.style_variant == "standard":
        win_w, win_h = body_w*0.15, body_h*0.15
        for side in (-1, 1):
            wx, wy = cx+side*body_w*0.28, top+body_h*0.30
            win = [(wx-win_w/2, wy-win_h/2), (wx+win_w/2, wy-win_h/2),
                   (wx+win_w/2, wy+win_h/2), (wx-win_w/2, wy+win_h/2)]
            draw_polygon(draw, rotate_points(win, spec.rotation_deg, (cx, cy)),
                         outline, PALETTE["yellow"] if spec.filled else None,
                         max(1, spec.stroke_width-1))

    if spec.style_variant == "chimney":
        chimney_w, chimney_h = body_w*0.12, roof_h*0.42
        chimney_x = cx+body_w*0.22
        chimney_bottom = top-roof_h*0.48
        chimney = [(chimney_x-chimney_w/2, chimney_bottom-chimney_h),
                   (chimney_x+chimney_w/2, chimney_bottom-chimney_h),
                   (chimney_x+chimney_w/2, chimney_bottom),
                   (chimney_x-chimney_w/2, chimney_bottom)]
        draw_polygon(draw, rotate_points(chimney, spec.rotation_deg, (cx, cy)),
                     outline, fill, max(1, spec.stroke_width-1))


def render_tree(img: Image.Image, draw: ImageDraw.ImageDraw, spec: RenderSpec) -> None:
    rng = random.Random(spec.seed)
    trunk_w = rng.uniform(35, 60) * spec.scale
    trunk_h = rng.uniform(100, 160) * spec.scale
    canopy_r = rng.uniform(80, 125) * spec.scale
    cx, cy = spec.center_x, spec.center_y
    outline = PALETTE[spec.stroke_color_name]
    trunk_fill = PALETTE["orange"] if spec.filled else None
    canopy_fill = PALETTE["green"] if spec.filled else None

    # Reference-style tree: circular crown with a Y-shaped branch/trunk.
    if spec.style_variant == "reference_tree":
        radius = canopy_r
        draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius],
                     outline=outline, width=spec.stroke_width)
        junction = (cx, cy+radius*0.58)
        left_branch = (cx-radius*0.55, cy-radius*0.05)
        right_branch = (cx+radius*0.55, cy-radius*0.10)
        trunk_end = (cx, cy+radius*1.55)
        draw.line([left_branch, junction, right_branch], fill=outline, width=spec.stroke_width)
        draw.line([junction, trunk_end], fill=outline, width=spec.stroke_width)
        return

    trunk_top = cy+canopy_r*0.15
    trunk_bottom = trunk_top+trunk_h
    trunk = [(cx-trunk_w/2, trunk_top), (cx+trunk_w/2, trunk_top),
             (cx+trunk_w/2, trunk_bottom), (cx-trunk_w/2, trunk_bottom)]
    if spec.style_variant == "triangular_canopy":
        half_base = canopy_r*rng.uniform(0.82, 1.0)
        canopy = [(cx, cy-canopy_r*1.12),
                  (cx-half_base, cy+canopy_r*0.55),
                  (cx+half_base, cy+canopy_r*0.55)]
    elif spec.style_variant == "reference_like":
        canopy = [
            (cx-canopy_r*.75, cy), (cx-canopy_r*.95, cy-canopy_r*.30),
            (cx-canopy_r*.65, cy-canopy_r*.78), (cx-canopy_r*.20, cy-canopy_r),
            (cx+canopy_r*.30, cy-canopy_r*.90), (cx+canopy_r*.78, cy-canopy_r*.55),
            (cx+canopy_r*.92, cy-canopy_r*.10), (cx+canopy_r*.75, cy+canopy_r*.28),
            (cx+canopy_r*.30, cy+canopy_r*.48), (cx-canopy_r*.30, cy+canopy_r*.46),
        ]
    else:
        canopy = regular_polygon(cx, cy-canopy_r*.15, canopy_r,
                                 rng.choice([8, 10, 12]))
    draw_polygon(draw, rotate_points(trunk, spec.rotation_deg, (cx, cy)),
                 outline, trunk_fill, spec.stroke_width)
    draw_polygon(draw, rotate_points(canopy, spec.rotation_deg, (cx, cy)),
                 outline, canopy_fill, spec.stroke_width)


def render(spec: RenderSpec) -> Image.Image:
    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), BACKGROUND_PALETTE[spec.background_name])
    draw = ImageDraw.Draw(img)
    if spec.class_name == "house":
        render_house(img, draw, spec)
    elif spec.class_name == "tree":
        render_tree(img, draw, spec)
    else:
        raise ValueError(f"Unsupported class: {spec.class_name}")
    return img


def split_design_ids(num_designs: int, seed: int) -> Dict[int, str]:
    ids = list(range(num_designs))
    random.Random(seed).shuffle(ids)
    n_train = round(num_designs*SPLIT_RATIOS["train"])
    n_val = round(num_designs*SPLIT_RATIOS["val"])
    # The remainder is assigned to test to ensure every design is used once.
    return ({i: "train" for i in ids[:n_train]} |
            {i: "val" for i in ids[n_train:n_train+n_val]} |
            {i: "test" for i in ids[n_train+n_val:]})


def allocate_variants(class_count: int, num_designs: int) -> List[Tuple[int, int]]:
    pairs = []
    for i in range(class_count):
        pairs.append((i % num_designs, i // num_designs))
    return pairs


def prepare_output(root: Path, overwrite: bool) -> None:
    if root.exists() and overwrite:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (root / "images" / split / cls).mkdir(parents=True, exist_ok=True)


def text_prompt(spec: RenderSpec) -> str:
    return f"valid {spec.class_name} drawing, {spec.components.replace('_', ' ')}, "            f"{'filled' if spec.filled else 'outline'}"


def metadata_row(spec: RenderSpec, image_id: str, split: str,
                 filename: str) -> Dict[str, object]:
    return {
        "image_id": image_id, "class_name": spec.class_name, "split": split,
        "design_id": spec.design_id, "variant_id": spec.variant_id,
        "seed": spec.seed, "width": CANVAS_SIZE, "height": CANVAS_SIZE,
        "background": spec.background_name, "stroke_color": spec.stroke_color_name,
        "fill_color": spec.fill_color_name, "stroke_width": spec.stroke_width,
        "filled": int(spec.filled), "rotation_deg": round(spec.rotation_deg, 2),
        "scale": round(spec.scale, 3), "center_x": round(spec.center_x, 1),
        "center_y": round(spec.center_y, 1), "position": spec.position,
        "components": spec.components, "style_variant": spec.style_variant,
        "text_prompt": text_prompt(spec), "filename": filename,
    }


def write_csv(path: Path, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_dataset(output_dir: Path, total: int, seed: int, overwrite: bool) -> None:
    if total < 2 or total % 2 != 0:
        raise ValueError("--total must be an even number of at least 2 so both classes have equal counts.")
    counts = {cls: total // 2 for cls in CLASSES}
    prepare_output(output_dir, overwrite)
    rows: List[Dict[str, object]] = []

    for class_index, class_name in enumerate(CLASSES):
        class_count = counts[class_name]
        # Use up to 50 design groups. At the default 250/class this yields
        # 35 train, 8 validation and 7 test designs, with 5 variants/design.
        num_designs = min(50, class_count)
        split_map = split_design_ids(num_designs, seed + class_index*1009)
        pairs = allocate_variants(class_count, num_designs)
        for local_index, (design_id, variant_id) in enumerate(pairs):
            image_seed = seed + class_index*1_000_000 + design_id*10_000 + variant_id
            spec = make_spec(class_name, design_id, variant_id, image_seed)
            image_id = f"{class_name[:3].upper()}_{local_index+1:04d}"
            filename = f"{image_id}.png"
            split = split_map[design_id]
            render(spec).save(output_dir/"images"/split/class_name/filename,
                              format="PNG", optimize=True)
            rows.append(metadata_row(spec, image_id, split, filename))

    rows.sort(key=lambda row: row["image_id"])
    write_csv(output_dir/"metadata.csv", rows, CSV_FIELDS)

    summary = []
    for cls in CLASSES:
        for split in ("train", "val", "test"):
            subset = [r for r in rows if r["class_name"] == cls and r["split"] == split]
            summary.append({"class_name": cls, "split": split, "count": len(subset)})
    write_csv(output_dir/"dataset_summary.csv", summary,
              ["class_name", "split", "count"])

    class_counts = []
    for cls in CLASSES:
        subset = [r for r in rows if r["class_name"] == cls]
        class_counts.append({
            "class_name": cls, "total": len(subset),
            "train": sum(r["split"] == "train" for r in subset),
            "val": sum(r["split"] == "val" for r in subset),
            "test": sum(r["split"] == "test" for r in subset),
        })
    write_csv(output_dir/"class_counts.csv", class_counts,
              ["class_name", "total", "train", "val", "test"])

    print("\nDataset generated successfully.")
    print(f"Output: {output_dir.resolve()}")
    print(f"Total images: {len(rows)}")
    print("\nClass counts:")
    for row in class_counts:
        print(f"  {row['class_name']:6s} total={row['total']:4d} "
              f"train={row['train']:4d} val={row['val']:4d} test={row['test']:4d}")
    print("\nFiles: metadata.csv, dataset_summary.csv, class_counts.csv")
    print("Images: images/{train,val,test}/{house,tree}/*.png")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate valid synthetic house and tree drawings."
    )
    parser.add_argument("--output", type=Path, default=Path("dataset_clip_thesis"),
                        help="Output directory.")
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL,
                        help="Total number of PNGs, split equally between house and tree (default: 500).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the output directory before generation.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(args.output, args.total, args.seed, args.overwrite)
