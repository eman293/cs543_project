"""
Phone distraction = phone classifier + head/eye gaze, fused.

Combines two existing pieces without changing either:
  * a 10-class ResNet driver-action classifier (checkpoint from the cs543_dd
    src/train.py, e.g. runs/r50_10c/best.pt), which sees the phone in the hand
  * driver_gaze.py (YOLO face/eye + MediaPipe), which measures where the head
    and eyes point
A small fusion model (fusion.json, fit by phone_gaze_train.py on held-out
drivers) turns both into one "eyes on phone" score per frame. On video, an
alert is raised when the score stays high for alert_s seconds (2 s default).

Images:

    from phone_gaze import PhoneGazePipeline
    pipe = PhoneGazePipeline("r50_10c_best.pt", "best.pt",
                             fronts="fronts_by_camera.json", fusion="fusion.json")
    r = pipe.predict("frame.jpg", camera=1)
    print(r["score"], r["eyes_on_phone"], r["p_phone"], r["head_pitch"])

Video:

    pipe.process_video("drive.mp4", camera=1, out_video="annotated.mp4", out_jsonl="frames.jsonl")

Command line:

    python phone_gaze.py r50_10c_best.pt best.pt --fronts fronts_by_camera.json --fusion fusion.json \
        --camera 1 frame1.jpg frame2.jpg --save annotated/
    python phone_gaze.py r50_10c_best.pt best.pt --fronts fronts_by_camera.json --fusion fusion.json \
        --camera 1 drive.mp4 --save annotated.mp4 --jsonl frames.jsonl --every 2

"camera" selects the per-camera calibration (front pose and fusion weights):
1 = AUC Camera 1 view (passenger side, real car), 2 = AUC Camera 2 view (lab rig).
"""

import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import driver_gaze as dg

CLASS_NAMES = ["safe driving", "text right", "phone right", "text left", "phone left",
               "radio", "drinking", "reach behind", "hair/makeup", "talk passenger"]
PHONE_CLASSES = (1, 2, 3, 4)
TEXT_CLASSES = (1, 3)
TALK_CLASSES = (2, 4)
TARGETS = {"looking": TEXT_CLASSES, "phone": PHONE_CLASSES}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
NAN = float("nan")


def _pick_device(device=None):
    import torch
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# ResNet phone classifier (checkpoint format of cs543_dd src/train.py)
# --------------------------------------------------------------------------- #
def load_pil(path, decode_size=512):
    """Opens a JPEG the way the classifier was trained: reduced-scale decode, RGB."""
    from PIL import Image
    img = Image.open(path)
    img.draft("RGB", (decode_size, decode_size))
    return img.convert("RGB")


def letterbox_tensor(pil_img, size):
    """Pads to square, resizes, normalises. Same steps as training (no crop, no flip)."""
    from PIL import Image
    import torch
    w, h = pil_img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(pil_img, ((s - w) // 2, (s - h) // 2))
    arr = np.asarray(canvas.resize((size, size), Image.BILINEAR), np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class _PathDataset:
    """Top-level (picklable) dataset so DataLoader workers can spawn on macOS."""

    def __init__(self, paths, size):
        self.paths, self.size = list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return letterbox_tensor(load_pil(self.paths[i]), self.size)


class PhoneClassifier:
    def __init__(self, checkpoint, device=None):
        import torch
        from torch import nn
        from torchvision import models

        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        args = ck["args"]
        if args.get("task") != "10class":
            raise ValueError(f"Fusion needs the 10-class classifier, got task={args.get('task')!r}")
        model = getattr(models, args["arch"])(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 10))
        model.load_state_dict(ck["model"])
        self.device = _pick_device(device)
        self.model = model.eval().to(self.device)
        self.size = int(args.get("img_size", 224))
        self.arch = args["arch"]

    def _run(self, batch):
        import torch
        with torch.no_grad():
            return torch.softmax(self.model(batch.to(self.device)), 1).cpu().numpy()

    def predict_bgr(self, bgr):
        from PIL import Image
        pil = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
        return self._run(letterbox_tensor(pil, self.size)[None])[0]

    def predict_paths(self, paths, batch_size=64, workers=4, progress=None):
        from torch.utils.data import DataLoader
        dl = DataLoader(_PathDataset(paths, self.size), batch_size=batch_size, shuffle=False,
                        num_workers=workers, persistent_workers=False)
        out = []
        for x in dl:
            out.append(self._run(x))
            if progress:
                progress(sum(len(o) for o in out))
        return np.concatenate(out) if out else np.zeros((0, 10), np.float32)


def phone_scores(probs):
    probs = np.asarray(probs)
    return dict(p_phone=float(probs[list(PHONE_CLASSES)].sum()),
                p_text=float(probs[list(TEXT_CLASSES)].sum()),
                p_talk=float(probs[list(TALK_CLASSES)].sum()),
                top_class=int(probs.argmax()))


# --------------------------------------------------------------------------- #
# Gaze: raw measurement once, then angles relative to a per-camera front
# --------------------------------------------------------------------------- #
RAW_KEYS = ["yolo_face", "mesh_found", "mesh_retry", "eyes_detected", "blink", "eyes_closed",
            "eye_yaw", "eye_pitch"] + [f"R{i}" for i in range(9)]
ANGLE_KEYS = ["head_yaw", "head_pitch", "head_roll", "gaze_yaw", "gaze_pitch"]


def load_fronts(fronts):
    if fronts is None:
        return {"": {"rotation": np.eye(3).tolist(), "eye_bias": [0.0, 0.0]}}
    if isinstance(fronts, (str, Path)):
        fronts = json.loads(Path(fronts).read_text())
    if "" not in fronts:
        raise ValueError("fronts must contain a global entry under the key ''")
    return fronts


class GazeMeasurer:
    """Wraps driver_gaze.DriverGazeEstimator and reuses its detector, landmarker
    and helper maths. Differences from DriverGazeEstimator.predict:
      * returns the raw head rotation and eye angles (camera frame), so fronts can
        be calibrated per camera and angles recomputed without re-running models
      * optional retry with a wider, larger face crop when MediaPipe finds no
        face mesh on the first try (frequent on the side-on AUC Camera 1 view)
    With retry=False the first pass is identical to DriverGazeEstimator.predict.
    """

    def __init__(self, weights, fronts=None, device=None, retry=True, **estimator_kwargs):
        self.est = dg.DriverGazeEstimator(str(weights), device=device, **estimator_kwargs)
        self.fronts = load_fronts(fronts)
        self.retry = retry

    def front_for(self, camera):
        return self.fronts.get(f"cam{camera}", self.fronts[""])

    def measure_raw(self, image):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        est = self.est
        raw = {k: NAN for k in RAW_KEYS}
        raw.update(yolo_face=0, mesh_found=0, mesh_retry=0, eyes_detected=0, eyes_closed=0,
                   face_box=None, eye_boxes=[None, None])
        res = est.detector.predict(img, conf=est.conf, imgsz=est.imgsz, device=est.device, verbose=False)[0]
        face, eye_l, eye_r = dg._pick_boxes(res)
        if face is None:
            return raw
        raw.update(yolo_face=1, face_box=[float(v) for v in face],
                   eye_boxes=[None if e is None else [float(v) for v in e] for e in (eye_l, eye_r)],
                   eyes_detected=int(eye_l is not None) + int(eye_r is not None))

        passes = [(0.3, 384), (0.6, 512)] if self.retry else [(0.3, 384)]
        for attempt, (margin, min_side) in enumerate(passes):
            face_img = dg._square_crop(img, face, margin)
            side = face_img.shape[0]
            mesh_input = cv2.resize(face_img, (min_side, min_side)) if side < min_side else face_img
            found = est._landmarks(mesh_input)
            if found:
                break
        else:
            return raw
        pts, shapes, matrix = found
        rotation = dg._view_alignment((face[0] + face[2]) / 2, (face[1] + face[3]) / 2,
                                      img.shape[1], img.shape[0], est.hfov_deg) @ dg._head_rotation(matrix)
        blink = (shapes.get("eyeBlinkLeft", 0) + shapes.get("eyeBlinkRight", 0)) / 2
        closed = blink > est.eyes_closed_blink
        raw.update(mesh_found=1, mesh_retry=attempt, blink=float(blink), eyes_closed=int(closed),
                   **{f"R{i}": float(v) for i, v in enumerate(rotation.reshape(-1))})

        scale = side / mesh_input.shape[0]
        sides = []
        for eye, box in ((dg.EYE_L, eye_l), (dg.EYE_R, eye_r)):
            a, b = eye["corners"]
            width_px = float(np.linalg.norm(pts[b] - pts[a])) * scale
            if width_px >= est.min_eye_px and (box is not None or not est.require_yolo_eyes):
                sides.append((width_px, *dg._eye_offsets(pts, eye)))
        if sides and not closed:
            w = np.array([s[0] ** 2 for s in sides])
            gx = float(np.average([s[1] for s in sides], weights=w))
            gy = float(np.average([s[2] for s in sides], weights=w))
            raw["eye_yaw"] = math.degrees(math.asin(float(np.clip(gx * est.eye_yaw_gain, -1, 1))))
            raw["eye_pitch"] = math.degrees(math.asin(float(np.clip(gy * est.eye_pitch_gain, -1, 1))))
        return raw

    def relative(self, raw, camera):
        """Head and gaze angles relative to the camera's calibrated front, same maths
        as DriverGazeEstimator.predict. Positive pitch = down."""
        out = {k: NAN for k in ANGLE_KEYS}
        if not raw.get("mesh_found"):
            return out
        front = self.front_for(camera)
        rotation = np.array([raw[f"R{i}"] for i in range(9)], float).reshape(3, 3)
        rel = np.array(front["rotation"]).T @ rotation
        flip = -1.0 if front.get("mirrored") else 1.0
        yaw, pitch = dg._angles_of(rel[:, 2])
        out.update(head_yaw=flip * yaw, head_pitch=pitch,
                   head_roll=flip * math.degrees(math.atan2(rel[1, 0], rel[0, 0])))
        if not _isnan(raw.get("eye_yaw", NAN)):
            bias = front["eye_bias"]
            gy, gp = dg._angles_of(rel @ dg._direction(raw["eye_yaw"] - bias[0], raw["eye_pitch"] - bias[1]))
            out.update(gaze_yaw=flip * gy, gaze_pitch=gp)
        return out


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# --------------------------------------------------------------------------- #
# Per-camera front calibration
# --------------------------------------------------------------------------- #
def _mean_rotation(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def calibrate_front(raw_rows, cluster_deg=10.0, seed=0, mirrored=False):
    """Front pose from frames labelled 'safe driving'. Even in those frames drivers
    glance at mirrors, so keep the densest cluster of head directions (same idea as
    the notebook's auto front) and average it. Eye bias = median eye angle there."""
    rows = [r for r in raw_rows if r.get("mesh_found")]
    if not rows:
        raise ValueError("No measurable faces to calibrate a front from.")
    rot = np.stack([np.array([r[f"R{i}"] for i in range(9)], float).reshape(3, 3) for r in rows])
    fwd = rot[:, :, 2]
    pick = np.random.default_rng(seed).choice(len(fwd), min(len(fwd), 2000), replace=False)
    limit = math.cos(math.radians(cluster_deg))
    centre = fwd[pick[int(np.argmax([(fwd @ fwd[i] >= limit).sum() for i in pick]))]]
    inlier = fwd @ centre >= limit
    eyes = [(r["eye_yaw"], r["eye_pitch"]) for r, ok in zip(rows, inlier)
            if ok and not _isnan(r.get("eye_yaw", NAN))]
    return {"rotation": _mean_rotation(rot[inlier]).tolist(),
            "eye_bias": (np.median(eyes, axis=0) if eyes else np.zeros(2)).tolist(),
            "frames": int(inlier.sum()), "share": float(inlier.mean()),
            "eye_frames": len(eyes), "mirrored": bool(mirrored)}


# --------------------------------------------------------------------------- #
# Fusion features and model
# --------------------------------------------------------------------------- #
PROB_COLUMNS = [f"p_c{i}" for i in range(10)]
# Two log-odds instead of all 10 probabilities: on the small validation set the
# 10-probability version overfit (Camera 1 PR-AUC 0.90 vs 0.94 with logits).
CLASSIFIER_FEATURES = ["logit_text", "logit_phone"]
GAZE_FEATURES = ["yolo_face", "mesh_found", "gaze_valid", "eyes_detected", "eyes_closed",
                 "head_yaw", "head_pitch", "head_roll", "gaze_yaw", "gaze_pitch",
                 "abs_head_yaw", "abs_gaze_yaw", "head_down", "gaze_down"]
INTERACTION_FEATURES = ["pphone_x_head_down", "pphone_x_gaze_down", "pphone_x_no_mesh",
                        "ptext_x_head_down", "ptext_x_no_mesh"]
FEATURE_SETS = {"classifier": CLASSIFIER_FEATURES, "gaze": GAZE_FEATURES,
                "fused": CLASSIFIER_FEATURES + GAZE_FEATURES,
                "fused_interactions": CLASSIFIER_FEATURES + GAZE_FEATURES + INTERACTION_FEATURES}
ANGLE_SCALE = 30.0  # degrees -> roughly unit range


def _logit(p, eps=1e-4):
    p = min(max(float(p), eps), 1 - eps)
    return math.log(p / (1 - p))


def fusion_features(probs, raw, rel):
    """One feature dict per frame. Missing angles become 0 and are flagged by
    mesh_found / gaze_valid, so 'face not measurable' is itself a signal."""
    probs = np.asarray(probs, float)
    f = {f"p_c{i}": float(probs[i]) for i in range(10)}
    a = {k: (0.0 if _isnan(rel[k]) else rel[k] / ANGLE_SCALE) for k in ANGLE_KEYS}
    mesh = float(bool(raw.get("mesh_found")))
    f.update(yolo_face=float(bool(raw.get("yolo_face"))), mesh_found=mesh,
             gaze_valid=float(not _isnan(rel["gaze_yaw"])),
             eyes_detected=float(raw.get("eyes_detected") or 0) / 2,
             eyes_closed=float(bool(raw.get("eyes_closed"))), **a,
             abs_head_yaw=abs(a["head_yaw"]), abs_gaze_yaw=abs(a["gaze_yaw"]),
             head_down=max(a["head_pitch"], 0.0), gaze_down=max(a["gaze_pitch"], 0.0))
    p_phone = probs[list(PHONE_CLASSES)].sum()
    p_text = probs[list(TEXT_CLASSES)].sum()
    f.update(logit_text=_logit(p_text), logit_phone=_logit(p_phone))
    f.update(pphone_x_head_down=p_phone * f["head_down"], pphone_x_gaze_down=p_phone * f["gaze_down"],
             pphone_x_no_mesh=p_phone * (1 - mesh), ptext_x_head_down=p_text * f["head_down"],
             ptext_x_no_mesh=p_text * (1 - mesh))
    return f


def apply_logistic(model, feats):
    x = np.array([feats[n] for n in model["features"]], float)
    z = ((x - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["coef"]) + model["intercept"]
    return float(1 / (1 + math.exp(-np.clip(z, -50, 50))))


def apply_rule(rule, feats):
    p_phone = sum(feats[f"p_c{i}"] for i in PHONE_CLASSES)
    p_text = sum(feats[f"p_c{i}"] for i in TEXT_CLASSES)
    down = feats["head_down"] * ANGLE_SCALE > rule["pitch_down"] or \
        feats["gaze_down"] * ANGLE_SCALE > rule["pitch_down"]
    hidden = feats["mesh_found"] == 0 and p_text > rule["t_text"]
    return float(p_phone > rule["t_phone"] and (down or hidden))


# --------------------------------------------------------------------------- #
# End-to-end pipeline
# --------------------------------------------------------------------------- #
class PhoneAlertTracker:
    """Temporal logic for video: 'smoothed' = mean score over the last smooth_s
    seconds; 'alert' turns on once smoothed has stayed above the threshold for
    alert_s seconds (NHTSA's 2 s eyes-off-road guideline)."""

    def __init__(self, smooth_s=0.5, alert_s=2.0):
        self.smooth_s, self.alert_s = smooth_s, alert_s
        self.recent, self.run_start = deque(), None

    def update(self, t, score, threshold):
        self.recent.append((t, score))
        while self.recent and t - self.recent[0][0] > self.smooth_s:
            self.recent.popleft()
        smoothed = float(np.mean([s for _, s in self.recent]))
        on = smoothed >= threshold
        self.run_start = (self.run_start if self.run_start is not None else t) if on else None
        duration = 0.0 if self.run_start is None else t - self.run_start
        return dict(smoothed=smoothed, on_phone_s=duration, alert=bool(on and duration >= self.alert_s))


class PhoneGazePipeline:
    def __init__(self, classifier, gaze_weights, fronts, fusion, device=None, gaze_device=None,
                 method="fused", retry=True, **estimator_kwargs):
        self.classifier = PhoneClassifier(classifier, device=device)
        self.gaze = GazeMeasurer(gaze_weights, fronts=fronts, device=gaze_device, retry=retry,
                                 **estimator_kwargs)
        self._set_fusion(fusion, method)

    @classmethod
    def from_estimator(cls, estimator, classifier, fronts, fusion, device=None, method="fused", retry=True):
        """Builds the pipeline around an existing DriverGazeEstimator, reusing its
        already-loaded YOLO detector and MediaPipe landmarker instead of loading new ones."""
        self = cls.__new__(cls)
        self.classifier = classifier if isinstance(classifier, PhoneClassifier) else \
            PhoneClassifier(classifier, device=device)
        gaze = GazeMeasurer.__new__(GazeMeasurer)
        gaze.est, gaze.fronts, gaze.retry = estimator, load_fronts(fronts), retry
        self.gaze = gaze
        self._set_fusion(fusion, method)
        return self

    def _set_fusion(self, fusion, method):
        self.fusion = json.loads(Path(fusion).read_text()) if isinstance(fusion, (str, Path)) else fusion
        if method not in ("rule", *FEATURE_SETS):
            raise ValueError(f"method must be rule or one of {list(FEATURE_SETS)}")
        self.method = method

    def _camera_model(self, camera):
        per = self.fusion["per_camera"]
        cam = str(camera) if str(camera) in per else next(iter(per))
        return per[cam]

    def predict(self, image, camera=1):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        probs = self.classifier.predict_bgr(img)
        raw = self.gaze.measure_raw(img)
        rel = self.gaze.relative(raw, camera)
        feats = fusion_features(probs, raw, rel)
        m = self._camera_model(camera)
        if self.method == "rule":
            score, thr = apply_rule(m["rule"], feats), 0.5
        else:
            model = m["models"][self.method]
            score, thr = apply_logistic(model, feats), model["threshold"]
        out = dict(camera=camera, target=self.fusion["target"], method=self.method,
                   score=score, threshold=thr, eyes_on_phone=bool(score >= thr),
                   **phone_scores(probs), **rel,
                   face_found=bool(raw["yolo_face"]), mesh_found=bool(raw["mesh_found"]),
                   eyes_closed=bool(raw["eyes_closed"]), face_box=raw["face_box"], eye_boxes=raw["eye_boxes"])
        out["top_class_name"] = CLASS_NAMES[out["top_class"]]
        return out

    def stream(self, source, camera=1, every=1, smooth_s=0.5, alert_s=2.0, max_frames=None, with_frame=False):
        """Per-frame results with temporal logic. 'smoothed' = mean score over the
        last smooth_s seconds; 'alert' turns on once smoothed has stayed above the
        threshold for alert_s seconds (NHTSA's 2 s eyes-off-road guideline)."""
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")
        live = isinstance(source, int) or "://" in str(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        tracker, start, index, done = PhoneAlertTracker(smooth_s, alert_s), time.time(), -1, 0
        try:
            while max_frames is None or done < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index % max(int(every), 1):
                    continue
                t = (time.time() - start) if live or fps <= 0 else index / fps
                r = self.predict(frame, camera)
                r.update(frame=index, time_s=t, **tracker.update(t, r["score"], r["threshold"]))
                done += 1
                yield (r, frame) if with_frame else r
        finally:
            cap.release()

    def process_video(self, source, camera=1, out_video=None, out_jsonl=None, show=False, on_result=None,
                      **stream_args):
        src = int(source) if str(source).isdigit() else str(source)
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        every = max(int(stream_args.get("every", 1)), 1)
        writer, jsonl, count = None, open(out_jsonl, "w") if out_jsonl else None, 0
        try:
            for r, frame in self.stream(src, camera=camera, with_frame=True, **stream_args):
                if on_result:
                    on_result(r)
                if jsonl:
                    jsonl.write(json.dumps(_jsonable(r)) + "\n")
                    jsonl.flush()
                if out_video or show:
                    shown = self.draw(frame, r)
                    if out_video:
                        if writer is None:
                            h, w = shown.shape[:2]
                            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     max(fps / every, 1.0), (w, h))
                        writer.write(shown)
                    if show:
                        cv2.imshow("phone_gaze (q to quit)", shown)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                count += 1
        finally:
            if writer is not None:
                writer.release()
            if jsonl:
                jsonl.close()
            if show:
                cv2.destroyAllWindows()
        return count

    @staticmethod
    def draw(image, r):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        out = img.copy()
        if r.get("face_box"):
            x1, y1, x2, y2 = map(int, r["face_box"])
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for box in r.get("eye_boxes") or []:
            if box:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        fmt = lambda v: "n/a" if _isnan(v) else f"{v:+.0f}"
        alert = r.get("alert", r["eyes_on_phone"])
        head = "ALERT: eyes on phone" if alert else ("eyes on phone" if r["eyes_on_phone"] else "ok")
        if "on_phone_s" in r and r["eyes_on_phone"]:
            head += f" ({r['on_phone_s']:.1f}s)"
        lines = [head,
                 f"score {r['score']:.2f} (thr {r['threshold']:.2f})  P(phone) {r['p_phone']:.2f}  "
                 f"P(text) {r['p_text']:.2f}  top: {r['top_class_name']}",
                 f"head yaw {fmt(r['head_yaw'])} pitch {fmt(r['head_pitch'])}  "
                 f"gaze yaw {fmt(r['gaze_yaw'])} pitch {fmt(r['gaze_pitch'])}"
                 + ("" if r["mesh_found"] else "  (face not measurable)")]
        colour = (0, 0, 255) if alert else (0, 165, 255) if r["eyes_on_phone"] else (0, 220, 0)
        scale = max(out.shape[1] / 1000, 0.4)
        for i, line in enumerate(lines):
            x, y = 10, int((i + 1) * 40 * scale)
            (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.rectangle(out, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
            cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour if i == 0 else (255, 255, 255),
                        1, cv2.LINE_AA)
        return out


def _jsonable(r):
    out = {}
    for k, v in r.items():
        if k in ("face_box", "eye_boxes"):
            continue
        if isinstance(v, (float, np.floating)):
            v = None if math.isnan(v) else round(float(v), 4)
        out[k] = v
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Eyes-on-phone detection: ResNet phone classifier + gaze, fused.")
    p.add_argument("classifier", help="10-class ResNet checkpoint (cs543_dd runs/<run>/best.pt)")
    p.add_argument("weights", help="YOLO face/eye .pt (this repo's best.pt)")
    p.add_argument("inputs", nargs="+", help="image file(s), or ONE video file / webcam index / stream URL")
    p.add_argument("--fronts", required=True, help="fronts_by_camera.json from phone_gaze_train.py")
    p.add_argument("--fusion", required=True, help="fusion.json from phone_gaze_train.py")
    p.add_argument("--camera", type=int, default=1, help="which calibration to use (1 or 2)")
    p.add_argument("--method", default="fused", choices=["rule", *FEATURE_SETS])
    p.add_argument("--device", default=None, help="classifier device: cuda, mps or cpu")
    p.add_argument("--gaze-device", default=None, help="YOLO device: 0, mps or cpu")
    p.add_argument("--no-retry", action="store_true", help="disable the second face-mesh attempt")
    p.add_argument("--save", help="annotated image (folder when several), or annotated video (.mp4)")
    p.add_argument("--jsonl", help="video: one JSON line per analysed frame")
    p.add_argument("--every", type=int, default=1, help="video: analyse every Nth frame")
    p.add_argument("--smooth-s", type=float, default=0.5, help="video: score averaging window in seconds")
    p.add_argument("--alert-s", type=float, default=2.0, help="video: seconds above threshold before alerting")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    pipe = PhoneGazePipeline(a.classifier, a.weights, a.fronts, a.fusion, device=a.device,
                             gaze_device=a.gaze_device, method=a.method, retry=not a.no_retry)
    VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
    first = a.inputs[0]
    if len(a.inputs) == 1 and (first.isdigit() or "://" in first or Path(first).suffix.lower() in VIDEO_EXT):
        n = pipe.process_video(first, camera=a.camera, out_video=a.save, out_jsonl=a.jsonl, show=a.show,
                               on_result=lambda r: print(json.dumps(_jsonable(r)), flush=True), every=a.every,
                               smooth_s=a.smooth_s, alert_s=a.alert_s, max_frames=a.max_frames)
        print(f"analysed {n} frames")
        raise SystemExit(0)
    for path in a.inputs:
        r = pipe.predict(path, camera=a.camera)
        print(path, json.dumps(_jsonable(r)))
        if a.save:
            dest = Path(a.save)
            if len(a.inputs) > 1:
                dest.mkdir(parents=True, exist_ok=True)
                dest = dest / Path(path).name
            cv2.imwrite(str(dest), pipe.draw(path, r))
