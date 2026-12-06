#!/usr/bin/env python3
"""
Calibrate the CLIP normalisation constants on the Pillow dataset (train/val ONLY).

Inputs
  --meta-valid    metadata.csv of generate_clip_thesis_dataset_extended_v6.py
  --meta-invalid  metadata_invalid.csv of generate_invalid_extension.py
  --images-valid / --images-invalid  image roots

Ground truth per caption
  invalid images: gt_* columns written by the extension generator
  valid images:   derived from style_variant (VALID_STYLE_GT below)
  Blank / None = contested -> excluded from that caption's statistics.

Usage
  LOG_SUBMISSIONS=0 python app_neudemo_1_final.py          # backend
  python calibrate_pillow.py collect --meta-valid dataset_clip_thesis/metadata.csv \
      --images-valid dataset_clip_thesis/images \
      --meta-invalid dataset_invalid_calibration/metadata_invalid.csv \
      --images-invalid dataset_invalid_calibration/images [--cross-class]
  python calibrate_pillow.py analyze

The test split is refused on purpose (no data leakage, Section 3.5.4).
"""
import argparse
import base64
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

# ---------------------------------------------------------------- config ----
CLASS_TO_TASK = {"house": "house", "tree": "tree"}
OTHER_TASK = {"house": "tree", "tree": "house"}

# Backend caption -> gt column. Add/rename if you change captions.
CAPTION_GT = {
    "a rectangular house body": "gt_body",
    "a triangular roof": "gt_roof",
    "a tree trunk": "gt_trunk",
    "a tree canopy": "gt_canopy_any",                    # option B caption
    "a triangular tree canopy": "gt_canopy_triangular",  # option A caption
}
GT_COLS = ["gt_body", "gt_roof", "gt_trunk", "gt_canopy_any", "gt_canopy_triangular"]

# Ground truth of VALID images by style_variant (None = contested).
_H = dict(gt_body=1, gt_roof=1)
VALID_STYLE_GT = {
    "house": {s: _H for s in ["standard", "door_no_windows", "body_and_triangular_roof",
                              "chimney", "roof_and_body_only"]},
    "tree": {
        "triangular_canopy": dict(gt_trunk=1, gt_canopy_any=1, gt_canopy_triangular=1),
        "standard":          dict(gt_trunk=1, gt_canopy_any=1, gt_canopy_triangular=0),
        "reference_like":    dict(gt_trunk=1, gt_canopy_any=1, gt_canopy_triangular=0),
        "reference_tree":    dict(gt_trunk=None, gt_canopy_any=1, gt_canopy_triangular=0),
    },
}

BACKGROUNDS = {"white": (255, 255, 255), "lightgray": (240, 240, 240), "cream": (250, 247, 238)}
SATISFIED_NORM, SEEN_NORM, PARTIAL_NORM = 0.55, 0.60, 0.35


# --------------------------------------------------------------- helpers ----
def auc(pos, neg):
    """Mann-Whitney AUC; 0.5 = no separation, <0.5 = anti-correlated."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def best_f1(pos, neg):
    """(balanced accuracy, raw cutoff) maximising balanced accuracy for 'satisfied' = raw >= cutoff.
    Balanced accuracy (not F1) because positives outnumber negatives: F1 then degenerates to
    'predict everything positive'. Function name kept for readability of call sites."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), None
    best = (-1.0, None)
    for t in np.unique(np.concatenate([pos, neg])):
        ba = ((pos >= t).mean() + (neg < t).mean()) / 2
        if ba > best[0]:
            best = (float(ba), float(t))
    return best


def f1_at(pos, neg, t):
    """Balanced accuracy of cutoff t on (pos, neg)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return ((pos >= t).mean() + (neg < t).mean()) / 2 if len(pos) and len(neg) else float("nan")


def touches_border(path, bg_name):
    a = np.array(Image.open(path).convert("RGB")).astype(int)
    ink = np.abs(a - np.array(BACKGROUNDS.get(bg_name, (255, 255, 255)))).sum(axis=2) > 0
    return bool(ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any())


def none_if_blank(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else int(float(v))


# --------------------------------------------------------------- collect ----
def load_meta(args):
    frames = []
    v = pd.read_csv(args.meta_valid)
    v["valid"] = True
    v["error_type"] = ""
    frames.append(v)
    if args.meta_invalid:
        inv = pd.read_csv(args.meta_invalid)
        inv["valid"] = False
        frames.append(inv)
    meta = pd.concat(frames, ignore_index=True)

    splits = [s.strip().lower() for s in args.splits.split(",")]
    if "test" in splits:
        sys.exit("Refusing to use the test split for calibration (data leakage).")
    meta = meta[meta.split.astype(str).str.lower().isin(splits)]
    return meta[meta.class_name.isin(CLASS_TO_TASK)]


def gt_for_row(r):
    """Per-caption ground truth dict for one metadata row."""
    if r.valid:
        d = VALID_STYLE_GT.get(r.class_name, {}).get(str(r.style_variant), {})
    else:
        d = {c: none_if_blank(r.get(c)) for c in GT_COLS}
    return {c: d.get(c) for c in GT_COLS}


def collect(args):
    meta = load_meta(args)
    print(f"{len(meta)} images (valid={int(meta.valid.sum())}, invalid={int((~meta.valid).sum())})")

    out = Path(args.out)
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev.image_id.astype(str), prev.eval_task, prev.cross.astype(bool)))
        print(f"Resuming: {len(done)} (image, task) pairs already collected")

    index = {}
    for root in {args.images_valid, args.images_invalid}:
        if root:
            index.update({p.stem: p for p in Path(root).rglob("*.png")})

    buf, n_err = [], 0
    for i, (_, r) in enumerate(meta.iterrows()):
        iid = str(r.image_id)
        path = index.get(iid)
        if path is None:
            print(f"  missing file for {iid}")
            continue
        own = CLASS_TO_TASK[r.class_name]
        runs = [(own, False)]
        if args.cross_class and r.valid:   # valid image of the other class = clean negative for task_sim
            runs.append((OTHER_TASK[own], True))
        b64 = base64.b64encode(path.read_bytes()).decode()
        gt = gt_for_row(r)
        base = dict(image_id=iid, cls=r.class_name, split=r.split, valid=bool(r.valid),
                    error_type=r.error_type, style_variant=r.get("style_variant", ""),
                    touches_border=touches_border(path, r.get("background", "white")),
                    **{c: gt[c] for c in GT_COLS})

        for task, cross in runs:
            if (iid, task, cross) in done:
                continue
            payload = {"image": b64, "task": task, "codeStats": {"lineCount": 0, "raw": ""},
                       "final": False, "debug": True,   # draft mode: raw similarities, constants not involved
                       "sessionId": "pillow-calibration", "draftIndex": i}
            try:
                res = requests.post(args.backend + "/analyze", json=payload, timeout=60)
                res.raise_for_status()
                dbg = res.json()["_debug"]
            except Exception as e:
                n_err += 1
                print(f"  [{iid}/{task}] error: {e}")
                continue
            row = {**base, "eval_task": task, "cross": cross}
            buf.append({**row, "kind": "task_sim", "label": "task", "raw": dbg["raw_task_sim"]})
            if not cross:   # requirements/optionals only for the image's own task
                for cap, s in dbg["raw_requirement_similarities"].items():
                    buf.append({**row, "kind": "requirement", "label": cap, "raw": s})
                for cap, s in dbg["raw_optional_similarities"].items():
                    buf.append({**row, "kind": "optional", "label": cap, "raw": s})

        if len(buf) >= 300:
            pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
            buf = []
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(meta)}")
    if buf:
        pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"Done. Errors: {n_err}. Output: {out}")


# --------------------------------------------------------------- analyze ----
def analyze(args):
    df = pd.read_csv(args.out)
    for c in ["valid", "cross", "touches_border"]:
        df[c] = df[c].astype(bool)
    n_all = df.image_id.nunique()
    if not args.keep_cropped:
        df = df[~df.touches_border]
    print(f"{df.image_id.nunique()} of {n_all} images kept "
          f"({'cropped images kept' if args.keep_cropped else 'cropped images removed'})\n")

    # ---------------- requirement captions ----------------
    req = df[(df.kind == "requirement") & (~df.cross)].copy()
    req["truth"] = req.apply(lambda r: r[CAPTION_GT[r.label]] if r.label in CAPTION_GT else np.nan, axis=1)
    unmapped = sorted(set(req.label) - set(CAPTION_GT))
    if unmapped:
        print(f"WARNING: captions without a gt column (skipped): {unmapped}\n")
    req = req.dropna(subset=["truth"])

    print("=== Per-caption (ground truth from gt_* columns) ===")
    print(f"{'caption':28s} {'n_T':>4s} {'n_F':>4s} {'mean_T':>8s} {'mean_F':>8s} {'AUC':>5s} {'bestBA':>6s} {'cutoff':>7s}")
    eligible = []
    for cap, g in req.groupby("label"):
        pos, neg = g[g.truth == 1].raw.to_numpy(), g[g.truth == 0].raw.to_numpy()
        a = auc(pos, neg)
        f1, t = best_f1(pos, neg)
        flag = ""
        if len(pos) < args.min_n or len(neg) < args.min_n:
            flag = "  <- too few samples"
        elif a < args.min_auc:
            flag = "  <- weak/anti-correlated, excluded from pooled cutoff"
        else:
            eligible.append(cap)
        mt = pos.mean() if len(pos) else float("nan")
        mf = neg.mean() if len(neg) else float("nan")
        ts = "n/a" if t is None else f"{t:.4f}"
        print(f"{cap:28s} {len(pos):4d} {len(neg):4d} {mt:8.4f} {mf:8.4f} {a:5.2f} {f1:6.2f} {ts:>7s}{flag}")

    if not eligible:
        sys.exit("\nNo caption is eligible (too few samples or AUC < min-auc). Cannot derive constants.")

    pool = req[req.label.isin(eligible)]
    _, req_cut = best_f1(pool[pool.truth == 1].raw, pool[pool.truth == 0].raw)

    # hold-out check: cutoff chosen on train, evaluated on val
    tr, va = pool[pool.split == "train"], pool[pool.split == "val"]
    if len(va) and len(tr):
        _, t_tr = best_f1(tr[tr.truth == 1].raw, tr[tr.truth == 0].raw)
        print(f"\nHold-out check (pooled requirements): cutoff on train = {t_tr:.4f}, "
              f"balanced acc on val = {f1_at(va[va.truth == 1].raw, va[va.truth == 0].raw, t_tr):.2f}")

    # ---------------- whole-image task similarity ----------------
    ts = df[df.kind == "task_sim"]
    pos_all, neg_all = [], []
    print("\n=== Whole-image task_sim (valid vs. invalid [+ cross-class]) ===")
    for task in sorted(ts.eval_task.unique()):
        own = ts[(ts.eval_task == task) & (~ts.cross)]
        p = own[own.valid]
        if task == "tree" and args.tree_task_sim_triangular_only:
            p = p[p.style_variant == "triangular_canopy"]
        n_own = own[~own.valid].raw
        n_cross = ts[(ts.eval_task == task) & (ts.cross)].raw
        n = pd.concat([n_own, n_cross])
        f1, t = best_f1(p.raw, n)
        print(f"{task:6s} n_valid={len(p):4d} n_invalid={len(n_own):4d} n_cross={len(n_cross):4d} "
              f"AUC={auc(p.raw, n):.2f} bestBA={f1:.2f} cutoff={t}")
        pos_all += p.raw.tolist()
        neg_all += n.tolist()
    _, task_cut = best_f1(pos_all, neg_all)
    if task_cut is None:
        sys.exit("\nNo negatives for task_sim. Generate invalid images or use --cross-class when collecting.")

    # ---------------- derive constants ----------------
    floor = float(np.percentile(req.raw, 5))
    req_scale = (req_cut - floor) / SATISFIED_NORM
    task_scale = (task_cut - floor) / SATISFIED_NORM
    print(f"\n=== Suggested constants (pooled over: {eligible}) ===")
    if req_scale <= 0 or task_scale <= 0:
        print("WARNING: a cutoff lies at or below the floor -> scale <= 0. "
              "The signal does not separate valid from invalid; do NOT use these values.")
    print(f"SIMILARITY_FLOOR    = {floor:.4f}")
    print(f"REQ_NORM_SCALE      = {req_scale:.4f}   # raw cutoff {req_cut:.4f} -> norm {SATISFIED_NORM}")
    print(f"TASK_SIM_NORM_SCALE = {task_scale:.4f}   # raw cutoff {task_cut:.4f} -> norm {SATISFIED_NORM}")
    print(f"# implied raw cutoffs: seen={floor + SEEN_NORM * req_scale:.4f}, "
          f"partial={floor + PARTIAL_NORM * req_scale:.4f}")
    print("OPTIONAL_RAW_THRESHOLD: unchanged (the Pillow dataset has no per-optional ground truth).")
    print("NOTE: constants are calibrated on house/tree only and shared by all 8 tasks (state this in Section 6.2).")


# ------------------------------------------------------------------ main ----
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "analyze"])
    ap.add_argument("--meta-valid", default="dataset_clip_thesis/metadata.csv")
    ap.add_argument("--meta-invalid", default="dataset_invalid_calibration/metadata_invalid.csv")
    ap.add_argument("--images-valid", default="dataset_clip_thesis/images")
    ap.add_argument("--images-invalid", default="dataset_invalid_calibration/images")
    ap.add_argument("--backend", default="http://localhost:5000")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--out", default="pillow_raw_similarities.csv")
    ap.add_argument("--cross-class", action="store_true",
                    help="collect: also score valid house images with the tree prompt and vice versa (negatives for task_sim)")
    ap.add_argument("--keep-cropped", action="store_true", help="analyze: keep images whose ink touches the border")
    ap.add_argument("--min-n", type=int, default=20, help="analyze: min positives AND negatives per caption")
    ap.add_argument("--min-auc", type=float, default=0.55,
                    help="analyze: caption must reach this AUC to enter the pooled cutoff")
    ap.add_argument("--tree-task-sim-triangular-only", action="store_true",
                    help="analyze: only triangular-canopy trees count as valid for the tree task_sim prompt")
    a = ap.parse_args()
    collect(a) if a.mode == "collect" else analyze(a)
