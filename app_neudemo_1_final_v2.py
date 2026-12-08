from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage
import torch
import open_clip
import base64
import io
import math
import json
import os
import time
import uuid

app = Flask(__name__)
CORS(app)

# ============================================================
# CLIP setup
# ============================================================
print("Loading CLIP model (open_clip)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="openai"
)
model = model.to(device)
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
print(f"CLIP loaded on {device}")

# ============================================================
# Task definitions
# ============================================================
TASKS = {
    "square_yellow": {
        "label": "Yellow square",
        "prompt": "a yellow square",
        "requirements": ["a square"],
        "optional": ["additional decoration", "a different composition", "additional visual details"],
    },
    "circle_red": {
        "label": "Red circle",
        "prompt": "a red circle",
        "requirements": ["a circle"],
        "optional": ["additional decoration", "a different composition", "additional visual details"],
    },
    "triangle_blue": {
        "label": "Blue triangle",
        "prompt": "a blue triangle",
        "requirements": ["a triangle"],
        "optional": ["additional decoration", "a different composition", "additional visual details"],
    },
    "star_orange": {
        "label": "Orange star",
        "prompt": "an orange star",
        "requirements": ["a star"],
        "optional": ["additional decoration", "a different composition", "additional visual details"],
    },
    "rectangle_green": {
        "label": "Green rectangle",
        "prompt": "a green rectangle",
        "requirements": ["a rectangle"],
        "optional": ["additional decoration", "a different composition", "additional visual details"],
    },
    "house": {
        "label": "House",
        "prompt": "a simple house with a rectangular body and triangular roof",
        "requirements": ["a rectangular house body", "a triangular roof"],
        "optional": [
            "a door or window",
            "a chimney",
        ],
    },
    "tree": {
        "label": "Tree",
        "prompt": "a simple tree with a trunk and a canopy",
        "requirements": ["a tree trunk", "a tree canopy"],
        "optional": ["decorative elements"],
    },
    "sun": {
        "label": "Sun",
        "prompt": "a sun with a circular center and rays",
        "requirements": ["a circular sun", "sun rays"],
        "optional": ["clouds or sky elements", "landscape elements", "decorative details"],
    },
}

# CLIP recognition labels. These are used for semantic recognition, not as a
# complete correctness test for composite tasks.
SHAPE_LABELS = [
    "a geometric square shape",
    "a rectangle",
    "a triangle",
    "a circle",
    "a star",
    "a trapezoid",
    "a hexagon",
    "a pentagon",
    "a rhombus",
    "a simple house with a roof",
    "a tree",
    "a sun with rays",
]
SHAPE_DISPLAY = {
    "a geometric square shape": "Square",
    "a rectangle": "Rectangle",
    "a triangle": "Triangle",
    "a circle": "Circle",
    "a star": "Star",
    "a trapezoid": "Trapezoid",
    "a hexagon": "Hexagon",
    "a pentagon": "Pentagon",
    "a rhombus": "Rhombus",
    "a simple house with a roof": "House",
    "a tree": "Tree",
    "a sun with rays": "Sun",
}

ALL_PROMPTS = []
for task in TASKS.values():
    ALL_PROMPTS.append(task["prompt"])
    ALL_PROMPTS.extend(task["requirements"])
    ALL_PROMPTS.extend(task["optional"])
ALL_PROMPTS.extend(SHAPE_LABELS)
ALL_PROMPTS = list(dict.fromkeys(ALL_PROMPTS))

with torch.no_grad():
    text_inputs = tokenizer(ALL_PROMPTS).to(device)
    text_features = model.encode_text(text_inputs)
    text_features /= text_features.norm(dim=-1, keepdim=True)
PROMPT_INDEX = {p: i for i, p in enumerate(ALL_PROMPTS)}

# ============================================================
# Calibration constants
# ============================================================
# Derived on the Pillow dataset (train+val only; test split untouched) with
# calibrate_pillow.py: 678 of 710 images (cropped images removed)
SIMILARITY_FLOOR = 0.1919
REQ_NORM_SCALE = 0.0918
TASK_SIM_NORM_SCALE = 0.1335
SATISFIED_NORM_THRESHOLD = 0.55
SEEN_NORM_THRESHOLD = 0.6
PARTIAL_NORM_THRESHOLD = 0.35
OPTIONAL_RAW_THRESHOLD = 0.23  
DEFAULT_PASS_MARK = 70 

SQUARE_ASPECT_TOLERANCE = 1.15  # long_side/short_side <= this => "square-like"
INK_SAT_THRESHOLD = 60          # 0-255 scale; grid/axes sit at 0, fills at 150-200+
INK_DARK_THRESHOLD = 80         # catches black pencil outlines saturation alone would miss
SHAPE_ASPECT_RULES = {
    "square_yellow":   {"requirement": "a square",    "wants_square": True,  "display_shape": "Square"},
    "rectangle_green": {"requirement": "a rectangle", "wants_square": False, "display_shape": "Rectangle"},
}

def ink_geometry(image, sat_threshold=INK_SAT_THRESHOLD, dark_threshold=INK_DARK_THRESHOLD):
    rgb = np.array(image.convert("RGB")).astype(np.int32)
    mx = rgb.max(axis=2); mn = rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) * 255.0 / np.maximum(mx, 1), 0)
    gray = 0.299*rgb[:, :, 0] + 0.587*rgb[:, :, 1] + 0.114*rgb[:, :, 2]
    ink = (sat > sat_threshold) | (gray < dark_threshold)

    ys, xs = np.where(ink)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if w == 0 or h == 0:
        return None
    long_side, short_side = max(w, h), min(w, h)
    ratio = long_side / short_side

    # Close small anti-aliasing gaps before the topology check, then find
    # which "not ink" pixels are still connected to the image border.
    ink_closed = ndimage.binary_closing(ink, structure=np.ones((3, 3)), iterations=2)
    labels, _ = ndimage.label(~ink_closed)
    border_labels = (set(labels[0, :].tolist()) | set(labels[-1, :].tolist())
                      | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist()))
    border_labels.discard(0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    center_label = labels[cy, cx]
    is_closed = bool(ink_closed[cy, cx]) or (center_label != 0 and center_label not in border_labels)
    return w, h, ratio, is_closed

def apply_aspect_override(image, task_key, req_scores):
    rule = SHAPE_ASPECT_RULES.get(task_key)
    if not rule:
        return None
    geo = ink_geometry(image)
    if geo is None:
        return None  # blank canvas -- let the near-floor CLIP score stand
    _, _, ratio, is_closed = geo
    is_square = ratio <= SQUARE_ASPECT_TOLERANCE
    aspect_matches = is_square if rule["wants_square"] else not is_square
    matches = is_closed and aspect_matches
    req_scores[rule["requirement"]] = (
        SIMILARITY_FLOOR + REQ_NORM_SCALE if matches else SIMILARITY_FLOOR
    )
    return matches

# ============================================================
# Helpers
# ============================================================
def decode_image(data):
    image_bytes = base64.b64decode(data["image"])
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")

def image_features(image):
    with torch.no_grad():
        f = model.encode_image(preprocess(image).unsqueeze(0).to(device))
        f /= f.norm(dim=-1, keepdim=True)
    return f

def similarity_to_prompt(image_f, prompt):
    with torch.no_grad():
        tf = text_features[PROMPT_INDEX[prompt]].unsqueeze(0)
        return float((image_f @ tf.T).item())

def recognition(image_f):
    with torch.no_grad():
        idx = [PROMPT_INDEX[p] for p in SHAPE_LABELS]
        tf = text_features[idx]
        sims = (100.0 * image_f @ tf.T).softmax(dim=-1)[0].cpu().tolist()
    ranked = sorted(zip(SHAPE_LABELS, sims), key=lambda x:x[1], reverse=True)
    return [
        {"shape": SHAPE_DISPLAY.get(lbl, lbl), "confidence": round(score*100,1)}
        for lbl, score in ranked
    ]

def clamp01(x):
    return max(0.0,min(1.0,x))

def compute_raw_signals(image, image_f, task_key, use_override=True):
    task=TASKS[task_key]
    req_scores={p:similarity_to_prompt(image_f,p) for p in task["requirements"]}
    aspect_matches = apply_aspect_override(image, task_key, req_scores) if use_override else None
    opt_scores={p:similarity_to_prompt(image_f,p) for p in task["optional"]}
    task_sim=similarity_to_prompt(image_f,task["prompt"])
    ranked=recognition(image_f)
    top1=ranked[0]
    # Only override the *displayed* recognition label when the geometry
    # positively confirms the target shape (aspect_matches is True) --
    # deliberately NOT when it's False, since "not a square" doesn't tell
    # us what CLIP's 12-way softmax *should* say instead (could genuinely
    # be a circle, a triangle, an incomplete outline, ...). This keeps
    # every other task, and the "not satisfied" case for these two tasks,
    # showing CLIP's own (uncalibrated but unmodified) guess as before.
    if aspect_matches:
        top1={"shape": SHAPE_ASPECT_RULES[task_key]["display_shape"], "confidence": 100.0}
    return task, req_scores, opt_scores, task_sim, ranked, top1

def build_draft_observation(task, req_scores, opt_scores, top1):
    """Descriptive, non-evaluative feedback for an in-progress (non-final)
    submission. This is the core deliverable of the revised thesis design:
    AI is used to SUPPORT creativity through descriptive, non-prescriptive
    observations while the student is still working, not to SCORE
    creativity. Accordingly this function returns no numeric score, no
    pass/fail verdict, and no novelty/creativity value of any kind -- only
    (a) what is already visible, (b) what is still missing relative to the
    task's required elements, phrased as an invitation rather than a
    deduction, and (c) a short list of optional, open-ended ideas the
    student is free to ignore."""
    seen=[]
    missing=[]
    requirement_status={}  # machine-readable mirror of the sentences above,
                            # for recognition-accuracy evaluation (RQ1a) --
                            # logged with the submission, not shown to the
                            # student, not used to change any wording.
    for req,raw in req_scores.items():
        norm=clamp01((raw-SIMILARITY_FLOOR)/REQ_NORM_SCALE)
        if norm>=SEEN_NORM_THRESHOLD:
            seen.append(f"I can clearly see {req}.")
            requirement_status[req]="seen"
        elif norm>=PARTIAL_NORM_THRESHOLD:
            seen.append(f"I can partly make out something that might be {req} -- you're on the right track.")
            requirement_status[req]="partial"
        else:
            missing.append(f"To move closer to “{task['prompt']}”, you could add {req}.")
            requirement_status[req]="missing"

    open_suggestions=[]
    optional_status={}  # same purpose as requirement_status, for optional
                         # elements. "present" uses the same OPTIONAL_RAW_THRESHOLD
                         # as the optional-feature detection in analyze_task(),
                         # so draft- and final-mode agree on what counts as
                         # "present" for the same caption.
    for opt,raw in opt_scores.items():
        is_present = raw>=OPTIONAL_RAW_THRESHOLD
        if not is_present:
            open_suggestions.append(f"If you'd like, you could also try adding {opt} -- totally optional.")
        optional_status[opt]="present" if is_present else "not_present"

    return {
        "seen":seen,
        "missing":missing,
        "openSuggestions":open_suggestions[:3],
        "recognizedAs":top1["shape"],
        "recognitionConfidence":top1["confidence"],
        "elementStatus":{
            "requirements":requirement_status,
            "optional":optional_status,
        },
    }

def analyze_task(image, image_f, task_key, use_override=True,pass_mark=DEFAULT_PASS_MARK):
    task,req_scores,opt_scores,task_sim,ranked,top1=compute_raw_signals(image,image_f,task_key,use_override)

    req_norm={p:clamp01((s-SIMILARITY_FLOOR)/REQ_NORM_SCALE) for p,s in req_scores.items()}
    req_avg=sum(req_norm.values())/len(req_norm)
    task_sim_norm=clamp01((task_sim-SIMILARITY_FLOOR)/TASK_SIM_NORM_SCALE)

    if len(task["requirements"]) > 1:
        overall=clamp01(max(req_avg, 0.75*req_avg+0.25*task_sim_norm))

        if top1["shape"] == task["label"] and top1["confidence"] >= 70 and req_avg >= 0.35:
            overall=max(overall,0.90)
    else:
        target=task["requirements"][0]
        overall=clamp01(0.55*task_sim_norm+0.45*req_norm[target])

    # Verdict is taken on the rounded integer score -- the same value the
    # student sees -- so a displayed 70 never fails a pass mark of 70.
    score = min(100, round(overall * 100))
    passed = score >= pass_mark

    optional_detected=[]
    for p,s in opt_scores.items():
        if s >= OPTIONAL_RAW_THRESHOLD:
            optional_detected.append({"feature":p,"similarity":round(s,3)})

    return {
        "task":task["label"],
        "task_match":round(task_sim,3),
        "top1":top1,
        "top3":ranked[:3],
        "requirements":[
            # Each requirement's satisfied flag comes from its OWN
            # normalised similarity score, using the same 0.55 threshold
            # used for single-requirement tasks -- never from the shared
            # composite "overall" value. This is what makes it possible for
            # a composite task's two requirements to show different
            # statuses when the evidence actually differs.
            {"description":p,"similarity":round(s,3),"satisfied": bool(req_norm[p]>=SATISFIED_NORM_THRESHOLD)}
            for p,s in req_scores.items()
        ],
        "task_completion":overall,   # unrounded c in [0,1]
        "score":score,               # round(100c), capped at 100
        "correctness_threshold_met":passed,
        "optional_features":optional_detected,
        # Raw similarity for EVERY optional caption, not just the ones that
        # cleared the 0.23 "present" threshold. Not shown to students; only
        # used by the debug echo in /analyze for calibrating that threshold
        # against real data (see the debug block in the /analyze route).
        "optional_raw":{p:round(s,4) for p,s in opt_scores.items()},
    }

def build_feedback(result, code_stats):
    """Feedback shown alongside the FINAL grade. Deliberately correctness-
    focused only: creativity is never scored or judged here, only supported
    descriptively during drafts via build_draft_observation() above."""
    task=result["task"]
    strengths=[]
    suggestions=[]
    completion=result["task_completion"]
    optional=result["optional_features"]

    if result["correctness_threshold_met"]:
        strengths.append(f"The drawing is clearly recognised as <strong>{task}</strong>.")
        strengths.append("The main task requirements appear to be satisfied.")
        if optional:
            strengths.append("You added visual elements beyond the minimum task requirements.")
    else:
        strengths.append(f"The system currently recognises the drawing primarily as <strong>{result['top1']['shape']}</strong>.")
        if completion < 0.45:
            suggestions.append(f"Make the main structure of the task <strong>{task}</strong> more clearly recognisable.")
        else:
            suggestions.append("The drawing is partly aligned with the task, but one or more required elements may be unclear.")

    if code_stats.get("lineCount",0) <= 3:
        suggestions.append("Your program is quite short. Once the task is correct, you can explore more structured details or repeated patterns.")

    return {"strengths":strengths,"suggestions":suggestions}

LOG_SUBMISSIONS = os.environ.get("LOG_SUBMISSIONS", "1") != "0"
SUBMISSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submissions")
IMAGES_DIR = os.path.join(SUBMISSIONS_DIR, "images")
LOG_PATH = os.path.join(SUBMISSIONS_DIR, "submissions.jsonl")
if LOG_SUBMISSIONS:
    os.makedirs(IMAGES_DIR, exist_ok=True)

def log_submission(task_key, code_stats, response, image_b64=None,
                    session_id="unknown-session", draft_index=0, is_final=False,
                    extra=None):
    if not LOG_SUBMISSIONS:
        return
    try:
        submission_id = str(uuid.uuid4())
        record = {
            "id": submission_id,
            "sessionId": session_id,
            "draftIndex": draft_index,
            "isFinal": is_final,
            "timestamp": time.time(),
            "task": task_key,
            "code": code_stats.get("raw", ""),
            "codeStats": {k: v for k, v in code_stats.items() if k != "raw"},
            "response": response,
        }
        if extra:
            record.update(extra)
        if image_b64:
            image_path = os.path.join(IMAGES_DIR, f"{submission_id}.png")
            with open(image_path, "wb") as img_f:
                img_f.write(base64.b64decode(image_b64))
            record["imagePath"] = os.path.relpath(image_path, SUBMISSIONS_DIR)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as log_err:
        # Logging must never break grading itself.
        print(f"[log_submission] warning: failed to log submission: {log_err}")

# ============================================================
# API
# ============================================================

@app.route("/analyze", methods=["POST"])
def analyze():
    data=request.get_json()
    if not data or "image" not in data or "task" not in data:
        return jsonify({"error":"Required fields: image, task"}),400
    task_key=data["task"]
    if task_key not in TASKS:
        return jsonify({"error":f"Unknown task: {task_key}"}),400

    # `final` distinguishes two fundamentally different modes (Methodology
    # Section 3.1/3.2), not just two response formats:
    #   final=False (default) -> DRAFT mode: purely descriptive, non-scored
    #     observations + open-ended suggestions, meant to be requested as
    #     many times as the student likes while still working.
    #   final=True             -> FINAL mode: a single correctness-only
    #     grade, computed once the student submits their finished work.
    # Creativity is never scored in either mode; it is only *supported*
    # through the draft-mode suggestions.
    is_final = bool(data.get("final", False))
    session_id = data.get("sessionId", "unknown-session")
    draft_index = data.get("draftIndex", 0)

    try:
        pass_mark = float(data.get("passMark", DEFAULT_PASS_MARK))
    except (TypeError, ValueError):
        pass_mark = DEFAULT_PASS_MARK

    try:
        image=decode_image(data)
        image_f=image_features(image)
        code_stats=data.get("codeStats",{})

        # Optional debug echo: raw (un-normalised) CLIP cosine similarities
        # for every requirement/optional caption plus the whole-image task
        # match.
        want_debug = bool(data.get("debug", False))
        use_override = not (want_debug and bool(data.get("disable_override", False)))
        if not is_final:
            # ---- DRAFT MODE: describe, suggest, never score. ----
            task,req_scores,opt_scores,task_sim,ranked,top1=compute_raw_signals(image,image_f,task_key,use_override)
            observation=build_draft_observation(task,req_scores,opt_scores,top1)
            response={
                "mode":"draft",
                "task":task["label"],
                "recognizedAs":observation["recognizedAs"],
                "recognitionConfidence":observation["recognitionConfidence"],
                "seen":observation["seen"],
                "missing":observation["missing"],
                "openSuggestions":observation["openSuggestions"],
                "methodNote":"This is draft feedback: a description of what the system currently recognises and open-ended ideas you're free to ignore. It is not a grade.",
            }
            if want_debug:
                response["_debug"]={
                    "raw_task_sim":round(task_sim,4),
                    "raw_requirement_similarities":{p:round(s,4) for p,s in req_scores.items()},
                    "raw_optional_similarities":{p:round(s,4) for p,s in opt_scores.items()},
                    "raw_top3":ranked[:3],
                    "override_applied":use_override,
                }
            # elementStatus is logged for the RQ1a evaluation but not sent
            # to the student, so the draft response stays purely descriptive.
            log_submission(task_key,code_stats,response,image_b64=data.get("image"),
                            session_id=session_id,draft_index=draft_index,is_final=False,
                            extra={"elementStatus":observation["elementStatus"]})
            return jsonify(response)

        # ---- FINAL MODE: correctness-only grading. ----
        result = analyze_task(image, image_f, task_key, use_override, pass_mark)
        feedback=build_feedback(result,code_stats)
        # The grade is 100% the CLIP-based correctness signal, matching this
        # thesis's "correctness-only" framing (Section 3.1/3.2). Score and
        # verdict are taken directly from analyze_task(), so both use the
        # same rounded value.
        correctness=result["score"]
        passed=result["correctness_threshold_met"]
        response={
            "mode":"final",
            "task":result["task"],
            "recognition":result["top1"],
            "top3":result["top3"],
            "requirements":result["requirements"],
            "taskCompletion":correctness,
            "passed":passed,
            "passMark":pass_mark,
            "optionalFeatures":result["optional_features"],
            "scores":{
                "correctness":correctness,
                "total":correctness,
            },
            "feedback":feedback,
            "methodNote":"This is the final, correctness-only grade. It does not score creativity; creative variation was supported through draft feedback only, never graded.",
        }
        if want_debug:
            response["_debug"]={
                "raw_task_sim":result["task_match"],
                # result["requirements"] already carries each requirement's
                # raw similarity (the "similarity" field) alongside the
                # system's satisfied/unsatisfied verdict for it, which is
                # exactly what's needed to compare against groundTruth.
                "raw_optional_similarities":result["optional_raw"],
                "override_applied":use_override,
            }
        log_submission(task_key,code_stats,response,image_b64=data.get("image"),
                        session_id=session_id,draft_index=draft_index,is_final=True)
        return jsonify(response)
    except Exception as e:
        return jsonify({"error":str(e)}),500

# Backward-compatible recognition endpoint.
@app.route("/recognize", methods=["POST"])
def recognize():
    data=request.get_json()
    if not data or "image" not in data:
        return jsonify({"error":"Missing image field"}),400
    try:
        image=decode_image(data)
        ranked=recognition(image_features(image))
        return jsonify({"shape":ranked[0]["shape"],"confidence":ranked[0]["confidence"],"top3":ranked[:3]})
    except Exception as e:
        return jsonify({"error":str(e)}),500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"ok","device":device,"grading":"CLIP recognition + task verification + descriptive (non-scored) formative feedback"})

if __name__=="__main__":
    app.run(host="0.0.0.0",port=5000,debug=False)