"""
Phone distraction = phone classifier + head/eye gaze, fused.

Runtime code used by driver_gaze.py --phone (PhoneDistractionEstimator):
  - PhoneClassifier: the 10-class ResNet from phone_distraction_detection/src/train.py
  - GazeMeasurer: head/eye angles from driver_gaze.py, relative to a per-camera front
  - fusion_features + apply_logistic: one "eyes on phone" score per frame
  - (fusion.json, fit by phone_gaze_train.py on held-out drivers)
  - PhoneAlertTracker: on video, alert once the score stays high for 2 s

"camera" selects the per-camera calibration (front pose and fusion weights):
1 = AUC Camera 1 view (passenger side, real car), 2 = AUC Camera 2 view (lab rig).
"""

import json
import math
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

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
NAN = float("nan")


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))

# ResNet phone classifier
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


class PhoneClassifier:
    def __init__(self, checkpoint, device=None):
        import torch
        from torch import nn
        from torchvision import models

        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        args = ck["args"]
        model = getattr(models, args["arch"])(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 10))
        model.load_state_dict(ck["model"])
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.eval().to(self.device)
        self.size = int(args.get("img_size", 224))

    def predict_batch(self, batch):
        import torch
        with torch.no_grad():
            return torch.softmax(self.model(batch.to(self.device)), 1).cpu().numpy()

    def predict_bgr(self, bgr):
        from PIL import Image
        pil = Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))
        return self.predict_batch(letterbox_tensor(pil, self.size)[None])[0]


# Gaze: raw measurement, then angles relative to a per-camera front
RAW_KEYS = ["yolo_face", "mesh_found", "mesh_retry", "eyes_detected", "blink", "eyes_closed",
            "eye_yaw", "eye_pitch"] + [f"R{i}" for i in range(9)]
ANGLE_KEYS = ["head_yaw", "head_pitch", "head_roll", "gaze_yaw", "gaze_pitch"]


class GazeMeasurer:
    """Reuses a driver_gaze.DriverGazeEstimator's detector, landmarker and maths, but
    returns the raw head rotation and eye angles so angles can be taken relative to
    each camera's own front. If MediaPipe finds no face mesh, it retries once with a
    wider, larger face crop (frequent on the side-on AUC Camera 1 view)."""

    def __init__(self, estimator, fronts, retry=True):
        self.est, self.retry = estimator, retry
        self.fronts = json.loads(Path(fronts).read_text()) if isinstance(fronts, (str, Path)) else fronts

    def measure_raw(self, image):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        est = self.est
        raw = {k: NAN for k in RAW_KEYS}
        raw.update(yolo_face=0, mesh_found=0, mesh_retry=0, eyes_detected=0, eyes_closed=0)
        res = est.detector.predict(img, conf=est.conf, imgsz=est.imgsz, device=est.device, verbose=False)[0]
        face, eye_l, eye_r = dg._pick_boxes(res)
        if face is None:
            return raw
        raw.update(yolo_face=1, eyes_detected=int(eye_l is not None) + int(eye_r is not None))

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
        front = self.fronts.get(f"cam{camera}", self.fronts[""])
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


# --------------------------------------------------------------------------- #
# Fusion features and model
# --------------------------------------------------------------------------- #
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
    a = {k: (0.0 if _isnan(rel[k]) else rel[k] / ANGLE_SCALE) for k in ANGLE_KEYS}
    mesh = float(bool(raw.get("mesh_found")))
    f = dict(yolo_face=float(bool(raw.get("yolo_face"))), mesh_found=mesh,
             gaze_valid=float(not _isnan(rel["gaze_yaw"])),
             eyes_detected=float(raw.get("eyes_detected") or 0) / 2,
             eyes_closed=float(bool(raw.get("eyes_closed"))), **a,
             abs_head_yaw=abs(a["head_yaw"]), abs_gaze_yaw=abs(a["gaze_yaw"]),
             head_down=max(a["head_pitch"], 0.0), gaze_down=max(a["gaze_pitch"], 0.0))
    p_phone = probs[list(PHONE_CLASSES)].sum()
    p_text = probs[list(TEXT_CLASSES)].sum()
    f.update(logit_text=_logit(p_text), logit_phone=_logit(p_phone),
             pphone_x_head_down=p_phone * f["head_down"], pphone_x_gaze_down=p_phone * f["gaze_down"],
             pphone_x_no_mesh=p_phone * (1 - mesh), ptext_x_head_down=p_text * f["head_down"],
             ptext_x_no_mesh=p_text * (1 - mesh))
    return f


def apply_logistic(model, feats):
    x = np.array([feats[n] for n in model["features"]], float)
    z = ((x - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["coef"]) + model["intercept"]
    return float(1 / (1 + math.exp(-np.clip(z, -50, 50))))


# Temporal alert and per-frame pipeline
class PhoneAlertTracker:
    """'smoothed' = mean score over the last smooth_s seconds; 'alert' turns on once
    smoothed has stayed above the threshold for alert_s seconds (NHTSA's 2 s guideline)."""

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
    """Per-frame eyes-on-phone score, built around an existing DriverGazeEstimator
    (reuses its loaded YOLO detector and MediaPipe landmarker)."""

    def __init__(self, estimator, classifier, fronts, fusion, device=None, method="fused", retry=True):
        if method not in FEATURE_SETS:
            raise ValueError(f"method must be one of {list(FEATURE_SETS)}")
        self.classifier = PhoneClassifier(classifier, device=device)
        self.gaze = GazeMeasurer(estimator, fronts, retry=retry)
        self.fusion = json.loads(Path(fusion).read_text()) if isinstance(fusion, (str, Path)) else fusion
        self.method = method

    from_estimator = classmethod(lambda cls, *a, **k: cls(*a, **k))  # name used by driver_gaze.py

    def predict(self, image, camera=1):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        probs = self.classifier.predict_bgr(img)
        raw = self.gaze.measure_raw(img)
        rel = self.gaze.relative(raw, camera)
        per = self.fusion["per_camera"]
        model = per.get(str(camera), next(iter(per.values())))["models"][self.method]
        score = apply_logistic(model, fusion_features(probs, raw, rel))
        return dict(camera=camera, method=self.method, score=score, threshold=model["threshold"],
                    eyes_on_phone=bool(score >= model["threshold"]),
                    p_phone=float(probs[list(PHONE_CLASSES)].sum()), p_text=float(probs[list(TEXT_CLASSES)].sum()),
                    p_talk=float(probs[list(TALK_CLASSES)].sum()), top_class_name=CLASS_NAMES[int(probs.argmax())],
                    mesh_found=bool(raw["mesh_found"]), **rel)
