"""
Images:

    from driver_gaze import DriverGazeEstimator

    est = DriverGazeEstimator("best.pt", front="front.json")
    r = est.predict("frame.jpg")
    print(r["head_yaw"], r["head_pitch"], r["gaze_yaw"], r["gaze_pitch"])

Video, webcam or stream:

    for r in est.stream("drive.mp4"):
        print(r["frame"], r["time_s"], r["head_yaw"], r["gaze_yaw"])

    est.process_video("drive.mp4", out_video="annotated.mp4", out_jsonl="angles.jsonl")

Command line:

    python driver_gaze.py best.pt frame.jpg --front front.json --save annotated.jpg
    python driver_gaze.py best.pt drive.mp4 --front front.json \
        --save annotated.mp4 --jsonl angles.jsonl --csv angles.csv --thresholds thresholds.json --every 2 --smooth 5
    python driver_gaze.py best.pt 0 --show  for webcam

Distraction label

    Every result also has status ("attentive", "distracted" or "unknown")
    change thresholds with DriverGazeEstimator(..., thresholds="thresholds.json") or thresholds={...}:

Phone distraction (optional, needs torch/torchvision and phone_gaze.py next to this file)

    Adds "is the driver looking at their phone?" from a ResNet phone classifier fused with
    head/eye gaze (see phone_gaze.py / phone_distraction_detection/). Results gain
    eyes_on_phone, phone_score, p_phone, p_text, ...; when eyes_on_phone is true, status
    becomes "distracted" with reason "eyes on phone" (also when the face is not measurable).
    On video, phone_alert turns on after alert_s (2 s) of continuous phone use.

    est = PhoneDistractionEstimator("best.pt", front="front.json", camera=1)
    python driver_gaze.py best.pt frame.jpg --front front.json --phone --camera 1 --save annotated.jpg
    python driver_gaze.py best.pt drive.mp4 --front front.json --phone --camera 1 --save annotated.mp4
"""

import csv
import json
import math
import os
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")

DEFAULT_THRESHOLDS = dict(
    head_yaw_left=30.0, head_yaw_right=30.0, head_pitch_up=25.0, head_pitch_down=20.0, head_roll=35.0,
    gaze_yaw_left=30.0, gaze_yaw_right=30.0, gaze_pitch_up=20.0, gaze_pitch_down=20.0,
    decision_mode="either", eyes_closed_is_distracted=False)

EYE_L = dict(corners=(33, 133), iris=468)
EYE_R = dict(corners=(362, 263), iris=473)

def _head_rotation(matrix):
    u, _, vt = np.linalg.svd(np.asarray(matrix)[:3, :3])
    return u @ vt

def _eye_offsets(pts, eye):
    a, b = pts[eye["corners"][0]], pts[eye["corners"][1]]
    width = float(np.linalg.norm(b - a)) + 1e-6
    ax = (b - a) / width
    down = np.array([-ax[1], ax[0]])
    off = pts[eye["iris"]] - (a + b) / 2
    return float(off @ ax) / (width / 2), float(off @ down) / width

def _square_crop(img, box, margin):
    x1, y1, x2, y2 = box
    side = max(int(round(max(x2 - x1, y2 - y1) * (1 + 2 * margin))), 2)
    left, top = int(round((x1 + x2) / 2 - side / 2)), int(round((y1 + y2) / 2 - side / 2))
    out = np.zeros((side, side, 3), img.dtype)
    sx1, sy1 = max(left, 0), max(top, 0)
    sx2, sy2 = min(left + side, img.shape[1]), min(top + side, img.shape[0])
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - top:sy2 - top, sx1 - left:sx2 - left] = img[sy1:sy2, sx1:sx2]
    return out

def _view_alignment(u, v, width, height, hfov_deg):
    if hfov_deg <= 0:
        return np.eye(3)
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    a = np.array([0.0, 0.0, -1.0])
    b = np.array([u - width / 2, -(v - height / 2), -f])
    b /= np.linalg.norm(b)
    k, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

def _direction(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)])

def _angles_of(v):
    return math.degrees(math.atan2(v[0], v[2])), math.degrees(math.asin(float(np.clip(-v[1], -1, 1))))

def _pick_boxes(result):
    b = result.boxes
    xyxy, cls, conf = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
    faces = [i for i in range(len(cls)) if cls[i] == 0]
    if not faces:
        return None, None, None
    area = lambda i: (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
    face = xyxy[max(faces, key=lambda i: area(i) * conf[i])]
    inside = [i for i in range(len(cls)) if cls[i] == 1
              and face[0] <= (xyxy[i, 0] + xyxy[i, 2]) / 2 <= face[2]
              and face[1] <= (xyxy[i, 1] + xyxy[i, 3]) / 2 <= face[3]]
    eyes = [xyxy[i] for i in sorted(inside, key=lambda i: -conf[i])[:2]]
    eyes.sort(key=lambda e: e[0])
    if len(eyes) == 2:
        return face, eyes[0], eyes[1]
    if len(eyes) == 1:
        left = (eyes[0][0] + eyes[0][2]) / 2 < (face[0] + face[2]) / 2
        return face, eyes[0] if left else None, None if left else eyes[0]
    return face, None, None

class DriverGazeEstimator:
    def __init__(self, weights, front=None, mirrored=False, hfov_deg=60.0, conf=0.25, imgsz=640, device=None,
                 face_model=None, eye_yaw_gain=1.25, eye_pitch_gain=2.5, eyes_closed_blink=0.6,
                 min_eye_px=12, require_yolo_eyes=True, thresholds=None):
        from ultralytics import YOLO

        self.detector = YOLO(str(weights))
        if self.detector.names.get(0) != "face" or self.detector.names.get(1) != "eye":
            raise ValueError(f"Expected a detector with classes face/eye, got {self.detector.names}")
        if device is None:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.mirrored, self.hfov_deg = mirrored, hfov_deg
        self.eye_yaw_gain, self.eye_pitch_gain = eye_yaw_gain, eye_pitch_gain
        self.eyes_closed_blink, self.min_eye_px, self.require_yolo_eyes = eyes_closed_blink, min_eye_px, require_yolo_eyes
        if isinstance(thresholds, (str, Path)):
            thresholds = json.loads(Path(thresholds).read_text())
        unknown = set(thresholds or {}) - set(DEFAULT_THRESHOLDS)
        if unknown:
            raise ValueError(f"Unknown threshold(s) {sorted(unknown)}. Valid: {sorted(DEFAULT_THRESHOLDS)}")
        self.thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        if self.thresholds["decision_mode"] not in ("either", "both", "head", "gaze"):
            raise ValueError("decision_mode must be 'either', 'both', 'head' or 'gaze'")

        if isinstance(front, (str, Path)):
            front = json.loads(Path(front).read_text())
        self.fronts = front or {"": {"rotation": np.eye(3).tolist(), "eye_bias": [0.0, 0.0]}}
        if "" not in self.fronts:
            raise ValueError("front must contain a global entry under the key ''.")

        if face_model is None:
            face_model = Path.home() / ".cache" / "driver_gaze" / "face_landmarker.task"
            if not face_model.exists():
                face_model.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_MODEL_URL, str(face_model) + ".part")
                os.replace(str(face_model) + ".part", face_model)
        vision = mp.tasks.vision
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def _landmarks(self, bgr):
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        h, w = bgr.shape[:2]
        pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
        shapes = {c.category_name: c.score for c in res.face_blendshapes[0]}
        return pts, shapes, np.array(res.facial_transformation_matrixes[0])

    def predict(self, image, group=""):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        out = dict(found=False, head_yaw=None, head_pitch=None, head_roll=None, gaze_yaw=None, gaze_pitch=None,
                   eyes_closed=None, face_box=None, eye_boxes=[None, None], eyes_detected=0,
                   status="unknown", distracted=None, reasons="face not measurable")

        result = self.detector.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        face, eye_l, eye_r = _pick_boxes(result)
        if face is None:
            return out
        out["face_box"] = [float(v) for v in face]
        out["eye_boxes"] = [None if e is None else [float(v) for v in e] for e in (eye_l, eye_r)]
        out["eyes_detected"] = int(eye_l is not None) + int(eye_r is not None)

        face_img = _square_crop(img, face, 0.3)
        side = face_img.shape[0]
        mesh_input = cv2.resize(face_img, (384, 384)) if side < 384 else face_img
        found = self._landmarks(mesh_input)
        if not found:
            return out
        pts, shapes, matrix = found
        rotation = _view_alignment((face[0] + face[2]) / 2, (face[1] + face[3]) / 2,
                                   img.shape[1], img.shape[0], self.hfov_deg) @ _head_rotation(matrix)
        front = self.fronts.get(group, self.fronts[""])
        rel = np.array(front["rotation"]).T @ rotation
        flip = -1.0 if self.mirrored else 1.0
        yaw, pitch = _angles_of(rel[:, 2])
        out.update(found=True, head_yaw=flip * yaw, head_pitch=pitch,
                   head_roll=flip * math.degrees(math.atan2(rel[1, 0], rel[0, 0])))
        blink = (shapes.get("eyeBlinkLeft", 0) + shapes.get("eyeBlinkRight", 0)) / 2
        out["eyes_closed"] = bool(blink > self.eyes_closed_blink)

        scale = side / mesh_input.shape[0]
        sides = []
        for name, eye, box in (("L", EYE_L, eye_l), ("R", EYE_R, eye_r)):
            a, b = eye["corners"]
            width_px = float(np.linalg.norm(pts[b] - pts[a])) * scale
            if width_px >= self.min_eye_px and (box is not None or not self.require_yolo_eyes):
                sides.append((width_px, *_eye_offsets(pts, eye)))
        if sides and not out["eyes_closed"]:
            w = np.array([s[0] ** 2 for s in sides])
            gx = float(np.average([s[1] for s in sides], weights=w))
            gy = float(np.average([s[2] for s in sides], weights=w))
            eye_yaw = math.degrees(math.asin(float(np.clip(gx * self.eye_yaw_gain, -1, 1))))
            eye_pitch = math.degrees(math.asin(float(np.clip(gy * self.eye_pitch_gain, -1, 1))))
            gaze = rel @ _direction(eye_yaw - front["eye_bias"][0], eye_pitch - front["eye_bias"][1])
            gy_, gp = _angles_of(gaze)
            out.update(gaze_yaw=flip * gy_, gaze_pitch=gp)
        return self.label(out)

    def label(self, r):
        t = self.thresholds
        if not r["found"] or r["head_yaw"] is None:
            r.update(status="unknown", distracted=None, reasons="face not measurable")
            return r

        def check(prefix, yaw, pitch, left, right, up, down):
            why = []
            if yaw > left: why.append(f"{prefix} left")
            if yaw < -right: why.append(f"{prefix} right")
            if pitch > down: why.append(f"{prefix} down")
            if pitch < -up: why.append(f"{prefix} up")
            return why

        head = check("head", r["head_yaw"], r["head_pitch"], t["head_yaw_left"], t["head_yaw_right"],
                     t["head_pitch_up"], t["head_pitch_down"])
        if abs(r["head_roll"]) > t["head_roll"]:
            head.append("head tilted")
        gaze_ok = r["gaze_yaw"] is not None
        gaze = check("eyes", r["gaze_yaw"], r["gaze_pitch"], t["gaze_yaw_left"], t["gaze_yaw_right"],
                     t["gaze_pitch_up"], t["gaze_pitch_down"]) if gaze_ok else []
        mode = t["decision_mode"]
        if mode == "head" or (mode in ("gaze", "both") and not gaze_ok):
            off, why = bool(head), head
        elif mode == "gaze":
            off, why = bool(gaze), gaze
        elif mode == "both":
            off, why = bool(head and gaze), head + gaze if head and gaze else []
        else:
            off, why = bool(head or gaze), head + gaze
        if t["eyes_closed_is_distracted"] and r["eyes_closed"]:
            off, why = True, why + ["eyes closed"]
        r.update(status="distracted" if off else "attentive", distracted=off, reasons=", ".join(why))
        return r

    ANGLE_KEYS = ("head_yaw", "head_pitch", "head_roll", "gaze_yaw", "gaze_pitch")

    def stream(self, source, group="", every=1, max_frames=None, smooth=1, with_frame=False):
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")
        live = isinstance(source, int) or "://" in str(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        history = {k: deque(maxlen=max(int(smooth), 1)) for k in self.ANGLE_KEYS}
        start, index, yielded = time.time(), -1, 0
        try:
            while max_frames is None or yielded < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index % max(int(every), 1):
                    continue
                r = self.predict(frame, group=group)
                if smooth > 1:
                    for k in self.ANGLE_KEYS:
                        if r[k] is not None:
                            history[k].append(r[k])
                        r[k] = float(np.median(history[k])) if history[k] and r["found"] else None
                    self.label(r)
                r["frame"] = index
                r["time_s"] = (time.time() - start) if live or fps <= 0 else index / fps
                r["processed"] = True
                yielded += 1
                yield (r, frame) if with_frame else r
        finally:
            cap.release()

    def process_video(self, source, out_video=None, out_jsonl=None, out_csv=None, show=False, on_result=None,
                      **stream_args):
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        every = max(int(stream_args.get("every", 1)), 1)
        writer = jsonl = csv_file = csv_out = None
        count = 0
        try:
            if out_jsonl:
                jsonl = open(out_jsonl, "w")
            if out_csv:
                csv_file = open(out_csv, "w", newline="")
            for r, frame in self.stream(source, with_frame=True, **stream_args):
                if on_result:
                    on_result(r)
                row = {k: v for k, v in r.items() if k not in ("face_box", "eye_boxes")}
                if jsonl:
                    jsonl.write(json.dumps(row) + "\n")
                    jsonl.flush()
                if csv_file:
                    if csv_out is None:
                        csv_out = csv.DictWriter(csv_file, fieldnames=list(row))
                        csv_out.writeheader()
                    csv_out.writerow(row)
                    csv_file.flush()
                if out_video or show:
                    shown = self.draw(frame, r)
                    if out_video:
                        if writer is None:
                            h, w = shown.shape[:2]
                            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     max(fps / every, 1.0), (w, h))
                        writer.write(shown)
                    if show:
                        cv2.imshow("driver_gaze (q to quit)", shown)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                count += 1
        finally:
            if writer is not None:
                writer.release()
            for f in (jsonl, csv_file):
                if f is not None:
                    f.close()
            if show:
                cv2.destroyAllWindows()
        return count

    @staticmethod
    def draw(image, result):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        out = img.copy()
        if result["face_box"]:
            x1, y1, x2, y2 = map(int, result["face_box"])
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for box in result["eye_boxes"]:
            if box:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        fmt = lambda v: "n/a" if v is None else f"{v:+.0f}"
        status = f"{result['status']}" + (f": {result['reasons']}" if result["reasons"] else "")
        colour = {"attentive": (0, 220, 0), "distracted": (0, 0, 255), "unknown": (0, 200, 255)}[result["status"]]
        lines = [status, "no face found" if not result["face_box"] else
                 f"head yaw {fmt(result['head_yaw'])} pitch {fmt(result['head_pitch'])} roll {fmt(result['head_roll'])}",
                 f"gaze yaw {fmt(result['gaze_yaw'])} pitch {fmt(result['gaze_pitch'])}"]
        scale = max(out.shape[1] / 1000, 0.4)
        for i, line in enumerate(lines):
            x, y = 10, int((i + 1) * 40 * scale)
            (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.rectangle(out, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
            cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour if i == 0 else (255, 255, 255), 1,
                        cv2.LINE_AA)
        return out


PHONE_DIR = Path(__file__).resolve().parent / "phone_distraction_detection"
PHONE_DEFAULTS = dict(
    classifier=PHONE_DIR / "runs" / "r50_10c" / "best.pt",
    fronts=PHONE_DIR / "runs" / "phone_gaze" / "fronts_by_camera.json",
    fusion=PHONE_DIR / "runs" / "phone_gaze" / "fusion.json")


def _phone_module():
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import phone_gaze
    return phone_gaze


class PhoneDistractionEstimator(DriverGazeEstimator):
    """DriverGazeEstimator plus phone-distraction detection. Every original output
    field is computed exactly as by DriverGazeEstimator; phone fields are added:

      eyes_on_phone   fused classifier+gaze decision for this frame
      phone_score     fused score (compare with phone_threshold)
      p_phone, p_text, p_talk, phone_top_class   ResNet classifier outputs
      phone_smoothed, on_phone_s, phone_alert    video only (stream/process_video)

    camera picks the per-camera calibration (1 = AUC Camera 1 view, 2 = Camera 2).
    phone_sets_status=True makes status "distracted" (reason "eyes on phone") when
    eyes_on_phone is true."""

    def __init__(self, weights, phone_classifier=None, phone_fronts=None, phone_fusion=None, camera=1,
                 phone_method="fused", phone_device=None, phone_sets_status=True, alert_s=2.0, smooth_s=0.5,
                 **kwargs):
        super().__init__(weights, **kwargs)
        self._init_phone(phone_classifier, phone_fronts, phone_fusion, camera, phone_method, phone_device,
                         phone_sets_status, alert_s, smooth_s)

    @classmethod
    def attach(cls, estimator, **phone_kwargs):
        """Adds phone detection to an existing DriverGazeEstimator in place, reusing
        its loaded models. Returns the same object."""
        estimator.__class__ = cls
        estimator._init_phone(**phone_kwargs)
        return estimator

    def _init_phone(self, phone_classifier=None, phone_fronts=None, phone_fusion=None, camera=1,
                    phone_method="fused", phone_device=None, phone_sets_status=True, alert_s=2.0, smooth_s=0.5):
        pg = _phone_module()
        paths = dict(classifier=phone_classifier or PHONE_DEFAULTS["classifier"],
                     fronts=phone_fronts or PHONE_DEFAULTS["fronts"], fusion=phone_fusion or PHONE_DEFAULTS["fusion"])
        for name, path in paths.items():
            if isinstance(path, (str, Path)) and not Path(path).exists():
                raise FileNotFoundError(f"phone {name} not found: {path}")
        self.phone = pg.PhoneGazePipeline.from_estimator(self, paths["classifier"], paths["fronts"], paths["fusion"],
                                                         device=phone_device, method=phone_method)
        self.camera, self.phone_sets_status = camera, phone_sets_status
        self.alert_s, self.smooth_s = alert_s, smooth_s
        self._phone_tracker = pg.PhoneAlertTracker

    def predict(self, image, group="", camera=None):
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if img is None:
            raise IOError(f"Cannot read image: {image}")
        r = super().predict(img, group=group)
        ph = self.phone.predict(img, camera or self.camera)
        r.update(eyes_on_phone=ph["eyes_on_phone"], phone_score=ph["score"], phone_threshold=ph["threshold"],
                 p_phone=ph["p_phone"], p_text=ph["p_text"], p_talk=ph["p_talk"],
                 phone_top_class=ph["top_class_name"], phone_smoothed=None, on_phone_s=None, phone_alert=None)
        return self.label(r)

    def label(self, r):
        r = super().label(r)
        if self.phone_sets_status and r.get("eyes_on_phone"):
            reasons = [x for x in (r.get("reasons") or "").split(", ") if x and x != "face not measurable"]
            r.update(status="distracted", distracted=True, reasons=", ".join(["eyes on phone"] + reasons))
        return r

    def stream(self, source, group="", every=1, max_frames=None, smooth=1, with_frame=False):
        tracker = self._phone_tracker(self.smooth_s, self.alert_s)
        for item in super().stream(source, group=group, every=every, max_frames=max_frames, smooth=smooth,
                                   with_frame=with_frame):
            r = item[0] if with_frame else item
            t = tracker.update(r["time_s"], r["phone_score"], r["phone_threshold"])
            r.update(phone_smoothed=t["smoothed"], on_phone_s=t["on_phone_s"], phone_alert=t["alert"])
            yield item

    def draw(self, image, result):
        out = DriverGazeEstimator.draw(image, result)
        if "eyes_on_phone" not in result:
            return out
        if result.get("phone_alert"):
            line, colour = f"PHONE ALERT ({result['on_phone_s']:.1f}s)", (0, 0, 255)
        elif result["eyes_on_phone"]:
            line, colour = "eyes on phone", (0, 165, 255)
        else:
            line, colour = "phone: no", (0, 220, 0)
        line += f"  score {result['phone_score']:.2f}/{result['phone_threshold']:.2f}  P(phone) {result['p_phone']:.2f}"
        scale = max(out.shape[1] / 1000, 0.4)
        x, y = 10, int(4 * 40 * scale)
        (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(out, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
        return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Head rotation and eye gaze for one or more driver images.")
    p.add_argument("weights", help="YOLO face/eye .pt from the notebook")
    p.add_argument("images", nargs="+", help="image file(s), or ONE video file / webcam index / stream URL")
    p.add_argument("--front", help="front.json from the run folder")
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--hfov", type=float, default=60.0)
    p.add_argument("--imgsz", type=int, default=640, help="use the YOLO_IMGSZ value the detector was trained with")
    p.add_argument("--device", default=None, help="cpu or 0 (default: GPU if available)")
    p.add_argument("--face-model", help="local face_landmarker.task (skips the download)")
    p.add_argument("--save", help="write the annotated image here (a folder when several images are given), "
                                  "or the annotated video (.mp4) for a video input")
    p.add_argument("--jsonl", help="video input: write one JSON line per frame to this file")
    p.add_argument("--csv", help="video input: write one CSV row per frame to this file")
    p.add_argument("--every", type=int, default=1, help="video input: analyse every Nth frame")
    p.add_argument("--smooth", type=int, default=1, help="video input: median over the last N analysed frames")
    p.add_argument("--max-frames", type=int, help="video input: stop after this many analysed frames")
    p.add_argument("--show", action="store_true", help="video input: live preview window, q to quit")
    p.add_argument("--group", default="", help="per-folder front key in front.json")
    p.add_argument("--thresholds", help="path to a thresholds JSON file, or a JSON string such as "
                                        "'{\"head_yaw_left\": 20}'")
    p.add_argument("--phone", action="store_true",
                   help="also detect phone distraction (ResNet + gaze fusion, see phone_gaze.py)")
    p.add_argument("--camera", type=int, default=1, help="--phone: calibration to use (1 or 2, AUC camera views)")
    p.add_argument("--phone-classifier", help="--phone: ResNet checkpoint (default: phone_distraction_detection/"
                                              "runs/r50_10c/best.pt)")
    p.add_argument("--phone-fronts", help="--phone: fronts_by_camera.json (default under phone_distraction_detection/)")
    p.add_argument("--phone-fusion", help="--phone: fusion.json (default under phone_distraction_detection/)")
    p.add_argument("--phone-method", default="fused", help="--phone: fused, fused_interactions, classifier, gaze or rule")
    p.add_argument("--phone-device", help="--phone: classifier device (cuda, mps or cpu)")
    p.add_argument("--alert-s", type=float, default=2.0, help="--phone, video: seconds of phone use before phone_alert")
    args = p.parse_args()

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    est = DriverGazeEstimator(args.weights, front=args.front, mirrored=args.mirrored, hfov_deg=args.hfov,
                              imgsz=args.imgsz, device=device, face_model=args.face_model,
                              thresholds=(args.thresholds if Path(args.thresholds).is_file() else json.loads(args.thresholds))
                              if args.thresholds else None)
    if args.phone:
        est = PhoneDistractionEstimator.attach(
            est, phone_classifier=args.phone_classifier, phone_fronts=args.phone_fronts, phone_fusion=args.phone_fusion,
            camera=args.camera, phone_method=args.phone_method, phone_device=args.phone_device, alert_s=args.alert_s)
    VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
    first = args.images[0]
    if len(args.images) == 1 and (first.isdigit() or "://" in first or Path(first).suffix.lower() in VIDEO_EXT):
        if first.isdigit() is False and "://" not in first and not Path(first).exists():
            raise SystemExit(f"Video not found: {first}")
        def echo(r):
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                              if k not in ("face_box", "eye_boxes", "processed")}), flush=True)

        try:
            n = est.process_video(first, out_video=args.save, out_jsonl=args.jsonl, out_csv=args.csv,
                                  show=args.show, on_result=echo, group=args.group, every=args.every,
                                  max_frames=args.max_frames, smooth=args.smooth)
        except KeyboardInterrupt:
            n = "some"
        print(f"analysed {n} frames", flush=True)
        raise SystemExit(0)

    for path in args.images:
        r = est.predict(path)
        print(path, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                                if k not in ("face_box", "eye_boxes")}))
        if args.save:
            dest = Path(args.save)
            if len(args.images) > 1:
                dest.mkdir(parents=True, exist_ok=True)
                dest = dest / Path(path).name
            cv2.imwrite(str(dest), est.draw(path, r))