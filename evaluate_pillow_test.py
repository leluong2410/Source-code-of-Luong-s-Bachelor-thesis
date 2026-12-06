#!/usr/bin/env python3
"""
Evaluate the grading pipeline on the held-out Pillow TEST split (house and tree, Sections 3.5.1-3.5.5).

Nothing here changes any constant: run it AFTER the constants are frozen.

Step 1  collect   send every test image to /analyze twice (draft + final, debug=True)
                  and store raw similarities, draft status, final verdicts, ground truth.
Step 2  evaluate  accuracy / precision / recall / F1 / balanced accuracy (+ Wilson 95% CI)
                  (i)   requirement captions overall           (draft: seen, seen|partial; final: satisfied)
                  (ii)  per task and per caption
                  (iii) optional captions (separate, lower confidence)
                  (v)   ambiguous / contested images (excluded, counted, exported)
                  image-level verdict: system `passed` and "all requirements satisfied" vs. image label

Ground truth, in priority order
  1. explicit gt_* columns in the metadata (gt_body, gt_roof, gt_trunk, gt_canopy_any, ...)
  2. human_label == valid  -> VALID_STYLE_GT by style_variant (all requirements True if style unknown)
  3. human_label == invalid -> ERROR_RULES below, matched by substring of error_type
  4. otherwise unknown -> excluded from caption-level metrics (still used at image level)
  human_label = ambiguous -> excluded everywhere, reported separately (Section 3.5.2).

Usage
  LOG_SUBMISSIONS=0 python app_neudemo_1_final.py
  python evaluate_pillow_test.py collect  --meta dataset_clip_thesis/metadata.csv [more.csv ...] \
         --images-dir dataset_clip_thesis/images [more_dirs ...]
  python evaluate_pillow_test.py evaluate [--exclude-cropped] [--contested-errors near_miss visually_similar]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import calibrate_pillow as cp   # shared helpers: auc, touches_border, VALID_STYLE_GT, CAPTION_GT, ...

# ---------------------------------------------------------------- config ----
CLASS_TO_TASK = {"house": "house", "tree": "tree"}        # the Pillow dataset has only these two classes
PASS_MARK = {"house": 55, "tree": 55}                      # as in the frontend TASKS
OPTIONAL_RAW_THRESHOLD = 0.23                              # must equal the backend constant

HUMAN_COLS = ["human_label"]
GEN_COLS = ["generated_label", "validity_status", "validity", "is_valid", "valid"]
ERR_COLS = ["error_type", "error_category"]
ID_COLS = ["image_id", "image_identifier", "id"]

# error_type substring -> caption ground truth for INVALID images (edit to your 13 categories).
# Unmatched error types give unknown caption truth (image level only). 'unrelated' is not listed
# on purpose: random shapes can look like a roof, a body or a round canopy.
ERROR_RULES = [
    ("missing_roof",   dict(gt_body=1, gt_roof=0)),
    ("missing_body",   dict(gt_body=0, gt_roof=1)),
    ("missing_trunk",  dict(gt_trunk=0, gt_canopy_any=1)),
    ("missing_canopy", dict(gt_trunk=1, gt_canopy_any=0)),
]

# Optional-element truth for VALID house images, from the v6 generator styles.
OPTIONAL_GT_HOUSE = {
    "standard":                 {"a door or window": 1, "a chimney": 0},
    "door_no_windows":          {"a door or window": 1, "a chimney": 0},
    "body_and_triangular_roof": {"a door or window": 1, "a chimney": 0},
    "chimney":                  {"a door or window": 1, "a chimney": 1},
    "roof_and_body_only":       {"a door or window": 0, "a chimney": 0},
}


# --------------------------------------------------------------- helpers ----
def first_col(df, cands):
    return next((c for c in cands if c in df.columns), None)


def norm_label(v):
    s = str(v).strip().lower()
    if s in {"valid", "true", "1", "yes"}:
        return "valid"
    if s in {"invalid", "false", "0", "no"}:
        return "invalid"
    if s == "ambiguous":
        return "ambiguous"
    return None


def image_label(r):
    """human label wins over generated label (3.4.1); rows without any label are valid by construction (v6)."""
    for c in HUMAN_COLS + GEN_COLS:
        if c in r.index and pd.notna(r[c]):
            lab = norm_label(r[c])
            if lab:
                return lab
    return "valid"


def resolve_gt(r, label):
    gt = {c: None for c in cp.GT_COLS}
    if label == "ambiguous":
        return gt
    explicit = {c: cp.none_if_blank(r.get(c)) for c in cp.GT_COLS}
    if any(v is not None for v in explicit.values()):
        return explicit
    cls, style, err = r["class_name"], str(r.get("style_variant", "")), str(r.get("error_type", ""))
    if label == "valid":
        d = cp.VALID_STYLE_GT.get(cls, {}).get(style)
        if d is None:   # unknown style (e.g. generated-invalid but human-valid): every requirement holds
            d = {"house": dict(gt_body=1, gt_roof=1),
                 "tree": dict(gt_trunk=1, gt_canopy_any=1)}.get(cls, {})
        return {c: d.get(c) for c in cp.GT_COLS}
    for sub, d in ERROR_RULES:
        if sub in err:
            return {c: d.get(c) for c in cp.GT_COLS}
    return gt


def caption_truth(task, caption, gt, label):
    if label == "ambiguous":
        return None
    col = cp.CAPTION_GT.get(caption)
    return gt.get(col) if col else None


def draft_status(resp, cap):
    """Parse the descriptive sentences of draft mode (see build_draft_observation)."""
    if f"I can clearly see {cap}." in resp["seen"]:
        return "seen"
    if any(f"might be {cap} " in s for s in resp["seen"]):
        return "partial"
    if any(s.rstrip().endswith(f"you could add {cap}.") for s in resp["missing"]):
        return "missing"
    return "unknown"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def metrics(truth, pred):
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    tn, fn = int((~pred & ~truth).sum()), int((~pred & truth).sum())
    n = tp + fp + tn + fn
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and (prec + rec) else np.nan
    lo, hi = wilson(tp + tn, n)
    return dict(n=n, nT=tp + fn, nF=tn + fp, TP=tp, FP=fp, TN=tn, FN=fn,
                acc=(tp + tn) / n if n else np.nan, acc_lo=lo, acc_hi=hi,
                prec=prec, rec=rec, spec=spec, f1=f1, BA=np.nanmean([rec, spec]) if n else np.nan)


def table(df, group, pred_col, truth_col="truth"):
    rows = {}
    for key, g in df.groupby(group):
        rows[key] = metrics(g[truth_col].astype(bool), g[pred_col].astype(bool))
    return pd.DataFrame(rows).T


def show(title, tbl, out):
    print(f"\n=== {title} ===")
    if tbl is None or len(tbl) == 0:
        print("(no data)")
        return
    cols = ["n", "nT", "nF", "TP", "FP", "TN", "FN", "acc", "acc_lo", "acc_hi", "prec", "rec", "spec", "f1", "BA"]
    t = tbl[cols].copy()
    for c in ["n", "nT", "nF", "TP", "FP", "TN", "FN"]:
        t[c] = t[c].astype(int)
    print(t.to_string(float_format=lambda v: f"{v:.2f}"))
    small = t[(t.nT < 10) | (t.nF < 10)]
    if len(small):
        print(f"NOTE: fewer than 10 positives or negatives for: {list(small.index)} -> interpret with caution")
    o = t.copy()
    o.insert(0, "table", title)
    out.append(o.reset_index().rename(columns={"index": "group"}))


# --------------------------------------------------------------- collect ----
def load_meta(args):
    meta = pd.concat([pd.read_csv(p) for p in args.meta], ignore_index=True)
    splits = [s.strip().lower() for s in args.splits.split(",")]
    if splits != ["test"]:
        print("WARNING: evaluating on splits other than 'test' is not a held-out evaluation "
              "(train/val were used for calibration, Section 3.5.4).")
    meta = meta[meta.split.astype(str).str.lower().isin(splits)]
    return meta[meta.class_name.isin(CLASS_TO_TASK)].reset_index(drop=True)


def post(backend, b64, task, final, i):
    payload = {"image": b64, "task": task, "codeStats": {"lineCount": 0, "raw": ""},
               "passMark": PASS_MARK.get(task, 70), "final": final, "debug": True,
               "sessionId": "pillow-test-eval", "draftIndex": i}
    r = requests.post(backend + "/analyze", json=payload, timeout=90)
    r.raise_for_status()
    return r.json()


def collect(args):
    import base64
    meta = load_meta(args)
    id_c, err_c = first_col(meta, ID_COLS), first_col(meta, ERR_COLS)
    print(f"{len(meta)} test images; classes: {meta.class_name.value_counts().to_dict()}")

    try:
        health = requests.get(args.backend + "/health", timeout=10).json()
    except Exception as e:
        sys.exit(f"Backend not reachable: {e}")
    Path(args.out + ".info.json").write_text(json.dumps(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "health": health, "n_images": len(meta),
         "optional_threshold": OPTIONAL_RAW_THRESHOLD, "note": args.note}, indent=2))

    index = {}
    for root in args.images_dir:
        index.update({p.stem: p for p in Path(root).rglob("*.png")})

    out = Path(args.out)
    done = set(pd.read_csv(out).image_id.astype(str)) if out.exists() else set()
    if done:
        print(f"Resuming: {len(done)} images already collected")

    unmatched = {}
    n_err = 0
    for i, (_, r) in enumerate(meta.iterrows()):
        iid = str(r[id_c]).replace(".png", "")
        if iid in done:
            continue
        path = index.get(iid)
        if path is None:
            print(f"  missing file for {iid}")
            continue
        task, cls = CLASS_TO_TASK[r.class_name], r.class_name
        label = image_label(r)
        gt = resolve_gt(r, label)
        err = str(r[err_c]) if err_c and pd.notna(r[err_c]) else ""
        if label == "invalid" and all(v is None for v in gt.values()):
            unmatched[err] = unmatched.get(err, 0) + 1
        b64 = base64.b64encode(path.read_bytes()).decode()
        try:
            draft, final = post(args.backend, b64, task, False, i), post(args.backend, b64, task, True, i)
        except Exception as e:
            n_err += 1
            print(f"  [{iid}] error: {e}")
            continue

        style = str(r.get("style_variant", ""))
        base = dict(image_id=iid, cls=cls, task=task, split=r.split, img_label=label, error_type=err,
                    style_variant=style, touches_border=cp.touches_border(path, r.get("background", "white")))
        rows = []
        fin_req = {x["description"]: x for x in final["requirements"]}
        for cap, raw in draft["_debug"]["raw_requirement_similarities"].items():
            rows.append({**base, "kind": "requirement", "label": cap, "raw": raw,
                         "draft_status": draft_status(draft, cap),
                         "final_satisfied": bool(fin_req[cap]["satisfied"]),
                         "truth": caption_truth(task, cap, gt, label)})
        for cap, raw in draft["_debug"]["raw_optional_similarities"].items():
            og = OPTIONAL_GT_HOUSE.get(style, {}).get(cap) if (task == "house" and label == "valid") else None
            rows.append({**base, "kind": "optional", "label": cap, "raw": raw, "truth": og})
        rows.append({**base, "kind": "image", "label": "image", "raw": draft["_debug"]["raw_task_sim"],
                     "passed": bool(final["passed"]), "total": final["scores"]["total"],
                     "recognized_as": draft.get("recognizedAs"),
                     "truth": None if label == "ambiguous" else (1 if label == "valid" else 0)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(meta)}")

    print(f"Done. Errors: {n_err}. Output: {out}")
    if unmatched:
        print("\nInvalid images with NO caption-level truth (image level only). error_type -> count:")
        for k, v in sorted(unmatched.items(), key=lambda kv: -kv[1]):
            print(f"  {k or '(empty)'}: {v}")
        print("Add rules to ERROR_RULES for the categories whose caption truth is unambiguous.")


# -------------------------------------------------------------- evaluate ----
def evaluate(args):
    df = pd.read_csv(args.out)
    for c in ["touches_border", "final_satisfied", "passed"]:
        if c in df:
            df[c] = df[c].map({True: True, False: False, "True": True, "False": False})
    n_img_all = df.image_id.nunique()
    out = []

    # --- (v) overview, ambiguous, contested ---
    img = df[df.kind == "image"]
    print(f"Test images: {n_img_all}")
    print("by class and label:\n", pd.crosstab(img.cls, img.img_label).to_string())
    amb = img[img.img_label == "ambiguous"]
    print(f"\nAmbiguous (human label): {len(amb)} of {n_img_all} = {len(amb) / n_img_all:.1%} (excluded, Section 3.5.2)")
    contested_ids = set()
    if args.contested_errors:
        mask = img.error_type.fillna("").apply(lambda e: any(s in e for s in args.contested_errors))
        contested_ids = set(img[mask].image_id)
        print(f"Contested error types {args.contested_errors}: {len(contested_ids)} images (excluded, reported separately)")
    n_crop = int(img.touches_border.sum())
    print(f"Images whose drawing touches the canvas border: {n_crop}"
          f"{' (EXCLUDED)' if args.exclude_cropped else ' (kept; use --exclude-cropped for a sensitivity run)'}")

    excl = set(amb.image_id) | contested_ids
    if args.exclude_cropped:
        excl |= set(img[img.touches_border].image_id)
    main = df[~df.image_id.isin(excl)]

    sep = df[df.image_id.isin(set(amb.image_id) | contested_ids) & (df.kind != "optional")]
    sep.to_csv("pillow_test_ambiguous_contested.csv", index=False)
    print(f"Exported system output for excluded ambiguous/contested images: pillow_test_ambiguous_contested.csv ({sep.image_id.nunique()} images)")

    # --- (i)+(ii) requirement captions (CLIP-based) ---
    req = main[(main.kind == "requirement") & main.truth.notna()].copy()
    req["truth"] = req.truth.astype(int)
    unk = int((req.draft_status == "unknown").sum())
    if unk:
        print(f"WARNING: {unk} requirement rows with unparsable draft status")
    req["pred_seen"] = req.draft_status == "seen"
    req["pred_seen_partial"] = req.draft_status.isin(["seen", "partial"])
    req["pred_final"] = req.final_satisfied.astype(bool)
    req["all"] = "all requirement captions"
    for name, col in [("draft: 'seen'", "pred_seen"), ("draft: 'seen' or 'partial'", "pred_seen_partial"),
                      ("final: 'satisfied'", "pred_final")]:
        show(f"(i) OVERALL requirement captions, {name}", table(req, "all", col), out)
    show("(ii) per TASK, draft: 'seen'", table(req, "task", "pred_seen"), out)
    show("(ii) per CAPTION, draft: 'seen'", table(req, "label", "pred_seen"), out)
    show("(ii) per CAPTION, draft: 'seen' or 'partial'", table(req, "label", "pred_seen_partial"), out)
    show("(ii) per CAPTION, final: 'satisfied'", table(req, "label", "pred_final"), out)

    rr = []
    for cap, g in req.groupby("label"):
        rr.append(dict(caption=cap, AUC=cp.auc(g[g.truth == 1].raw, g[g.truth == 0].raw)))
    if rr:
        print("\nthreshold-free separation of the raw CLIP similarity (AUC):")
        print(pd.DataFrame(rr).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # --- image-level verdict ---
    allsat = (main[main.kind == "requirement"].groupby("image_id").final_satisfied.all()
              .rename("all_satisfied"))
    im = main[main.kind == "image"].merge(allsat, left_on="image_id", right_index=True, how="left")
    im = im[im.truth.notna()].copy()
    im["truth"] = im.truth.astype(int)
    show("IMAGE level: system verdict `passed` vs. image label", table(im, "task", "passed"), out)
    show("IMAGE level: 'all requirements satisfied' vs. image label", table(im, "task", "all_satisfied"), out)

    # --- (iii) optional captions ---
    opt = main[(main.kind == "optional") & main.truth.notna()].copy()
    if len(opt):
        opt["truth"] = opt.truth.astype(int)
        opt["pred"] = opt.raw >= args.optional_threshold
        t = table(opt, "label", "pred")
        t["AUC"] = [cp.auc(g[g.truth == 1].raw, g[g.truth == 0].raw) for _, g in opt.groupby("label")]
        show(f"(iii) OPTIONAL captions (valid house images only, raw >= {args.optional_threshold})", t, out)
        print("AUC:", t["AUC"].round(2).to_dict())
    else:
        print("\n=== (iii) OPTIONAL captions ===\n(no optional ground truth available)")

    pd.concat(out, ignore_index=True).to_csv("pillow_test_metrics.csv", index=False)
    print("\nAll tables saved to pillow_test_metrics.csv")


# ------------------------------------------------------------------ main ----
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "evaluate"])
    ap.add_argument("--meta", nargs="+", default=["dataset_clip_thesis/metadata.csv"])
    ap.add_argument("--images-dir", nargs="+", default=["dataset_clip_thesis/images"])
    ap.add_argument("--backend", default="http://localhost:5000")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--out", default="pillow_test_raw.csv")
    ap.add_argument("--note", default="", help="free text stored next to the raw CSV (e.g. constants version)")
    ap.add_argument("--exclude-cropped", action="store_true")
    ap.add_argument("--contested-errors", nargs="*", default=[],
                    help="error_type substrings treated as contested (excluded, exported separately)")
    ap.add_argument("--optional-threshold", type=float, default=OPTIONAL_RAW_THRESHOLD)
    a = ap.parse_args()
    collect(a) if a.mode == "collect" else evaluate(a)
