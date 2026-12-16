"""
Fits the phone + gaze fusion used by phone_gaze.py / driver_gaze.py --phone.

Steps (outputs go to phone_distraction_detection/runs/phone_gaze/):
  1. extract    ResNet probabilities and raw gaze for train safe-driving frames
                (calibration) + all val + all test -> probs.csv, gaze_raw.csv.
                Cached: delete these CSVs to recompute.
  2. calibrate  per-camera "front" from train safe-driving frames -> fronts_by_camera.json
  3. fit        per camera, logistic regression on VAL drivers for each feature set,
                threshold = best val F1, scored once on TEST -> fusion.json, fusion_report.json
  4. labels     if gaze_labels.csv (hand labels of "eyes on phone") exists, scores every
                method against it -> gaze_labels_report.json
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "phone_distraction_detection"
sys.path[:0] = [str(HERE), str(PROJECT / "src")]
import data as D  # noqa: E402  (phone_distraction_detection/src/data.py)
import phone_gaze as pg  # noqa: E402

OUT = PROJECT / "runs" / "phone_gaze"
INDEX = PROJECT / "index.csv"
TARGET = pg.TEXT_CLASSES  # "eyes on phone" proxy from the dataset labels: texting (c1, c3)

# 1. Index and cached extraction (paths are relative to the dataset root)
def load_index(root):
    if not INDEX.exists():
        D.build_index(Path(root), 0.15, str(INDEX))
    with open(INDEX) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["camera"], r["cls"], r["frame"] = int(r["camera"]), int(r["cls"]), int(r["frame"])
    return rows


def needed_rows(rows, calib_max=600, seed=0):
    """All val + test frames, plus up to calib_max train safe-driving frames per camera."""
    rng = random.Random(seed)
    out = [r for r in rows if r["split"] in ("val", "test")]
    for cam in (1, 2):
        pool = [r for r in rows if r["split"] == "train" and r["camera"] == cam and r["cls"] == 0]
        out += pool if len(pool) <= calib_max else rng.sample(pool, calib_max)
    return out


class _PathDataset:
    """Top-level (picklable) so DataLoader workers can spawn on macOS."""

    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.paths[i])
        img.draft("RGB", (512, 512))  # reduced-scale JPEG decode, as in training
        return pg.letterbox_tensor(img.convert("RGB"), self.size)


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def extract(args, rows):
    from torch.utils.data import DataLoader
    todo = [r["path"] for r in needed_rows(rows)]
    full = [str(Path(args.root) / p) for p in todo]
    if not (OUT / "probs.csv").exists():
        clf = pg.PhoneClassifier(args.classifier)
        print(f"classifier on {len(todo)} images ...")
        dl = DataLoader(_PathDataset(full, clf.size), batch_size=64, num_workers=4)
        probs = np.concatenate([clf.predict_batch(x) for x in dl])
        write_csv(OUT / "probs.csv", ["path"] + [f"p_c{j}" for j in range(10)],
                  [{"path": p, **{f"p_c{j}": f"{v:.6f}" for j, v in enumerate(pr)}} for p, pr in zip(todo, probs)])
    if not (OUT / "gaze_raw.csv").exists():
        import driver_gaze as dg
        gm = pg.GazeMeasurer(dg.DriverGazeEstimator(args.weights), fronts=None)
        out, t0 = [], time.time()
        for i, (p, fp) in enumerate(zip(todo, full), 1):
            out.append({"path": p, **{k: v for k, v in gm.measure_raw(fp).items() if k in pg.RAW_KEYS}})
            if i % 200 == 0:
                print(f"  gaze {i}/{len(todo)}  {i / (time.time() - t0):.1f} img/s", flush=True)
        write_csv(OUT / "gaze_raw.csv", ["path"] + pg.RAW_KEYS, out)


def load_features(rows):
    def num(v):
        x = float(v) if v not in ("", None) else math.nan
        return int(x) if x.is_integer() and abs(x) < 10 else x
    probs, gaze = read_csv(OUT / "probs.csv"), read_csv(OUT / "gaze_raw.csv")
    return [{**r, "probs": np.array([float(probs[r["path"]][f"p_c{j}"]) for j in range(10)]),
             "raw": {k: num(gaze[r["path"]][k]) for k in pg.RAW_KEYS}}
            for r in rows if r["path"] in probs and r["path"] in gaze]


# 2. Per-camera front: densest 10-degree cluster of safe-driving head directions
def calibrate_front(raws, cluster_deg=10.0, seed=0):
    rows = [r for r in raws if r.get("mesh_found")]
    rot = np.stack([np.array([r[f"R{i}"] for i in range(9)], float).reshape(3, 3) for r in rows])
    fwd = rot[:, :, 2]
    pick = np.random.default_rng(seed).choice(len(fwd), min(len(fwd), 2000), replace=False)
    limit = math.cos(math.radians(cluster_deg))
    centre = fwd[pick[int(np.argmax([(fwd @ fwd[i] >= limit).sum() for i in pick]))]]
    inlier = fwd @ centre >= limit
    u, _, vt = np.linalg.svd(rot[inlier].sum(0))  # mean rotation of the cluster
    eyes = [(r["eye_yaw"], r["eye_pitch"]) for r, ok in zip(rows, inlier) if ok and not pg._isnan(r["eye_yaw"])]
    return {"rotation": (u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt).tolist(),
            "eye_bias": (np.median(eyes, axis=0) if eyes else np.zeros(2)).tolist(),
            "frames": int(inlier.sum()), "share": float(inlier.mean()), "eye_frames": len(eyes), "mirrored": False}

# 3. Fit and score
def best_f1_threshold(y, s):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    return float(t[int(np.argmax(2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)))])


def scores_at(y, s, thr):
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
    p, r, f, _ = precision_recall_fscore_support(y, (np.asarray(s) >= thr).astype(int), average="binary",
                                                 zero_division=0)
    both = len(set(y)) > 1
    return dict(threshold=float(thr), precision=float(p), recall=float(r), f1=float(f),
                pr_auc=float(average_precision_score(y, s)) if both else None,
                roc_auc=float(roc_auc_score(y, s)) if both else None, n=int(len(y)), n_pos=int(np.sum(y)))


def fit_logistic(items, y, names, C):
    from sklearn.linear_model import LogisticRegression
    X = np.array([[d["feats"][n] for n in names] for d in items], float)
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-8] = 1.0
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((X - mean) / std, y)
    return {"features": names, "mean": mean.tolist(), "std": std.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def fit(args, data):
    fusion = {"target": "looking", "positive_classes": list(TARGET), "per_camera": {}}
    report = {"target": "looking", "per_camera": {}}
    for cam in (1, 2):
        val = [d for d in data if d["camera"] == cam and d["split"] == "val"]
        test = [d for d in data if d["camera"] == cam and d["split"] == "test"]
        yv, yt = (np.array([int(d["cls"] in TARGET) for d in g]) for g in (val, test))
        models, rep = {}, {}
        for method, names in pg.FEATURE_SETS.items():
            m = fit_logistic(val, yv, names, args.C)
            sv, st = ([pg.apply_logistic(m, d["feats"]) for d in g] for g in (val, test))
            m["threshold"] = best_f1_threshold(yv, sv)
            models[method] = m
            rep[method] = {"val": scores_at(yv, sv, m["threshold"]), "test": scores_at(yt, st, m["threshold"])}
        # what the ResNet gives on its own, no refit
        sv, st = ([d["probs"][list(TARGET)].sum() for d in g] for g in (val, test))
        thr = best_f1_threshold(yv, sv)
        rep["classifier_sum"] = {"val": scores_at(yv, sv, thr), "test": scores_at(yt, st, thr)}
        fusion["per_camera"][str(cam)] = {"models": models}
        report["per_camera"][str(cam)] = rep
        print(f"\nCamera {cam} test ({rep['classifier_sum']['test']['n_pos']} texting of {len(test)}):"
              f"\n{'method':20s} {'PR-AUC':>7s} {'F1':>6s}")
        for key in ("classifier_sum", *pg.FEATURE_SETS):
            print(f"{key:20s} {rep[key]['test']['pr_auc']:7.3f} {rep[key]['test']['f1']:6.3f}")
    (OUT / "fusion.json").write_text(json.dumps(fusion, indent=1))
    (OUT / "fusion_report.json").write_text(json.dumps(report, indent=1))
    return fusion

# 4. Hand labels of "eyes on phone"
def eval_labels(data, fusion):
    with open(OUT / "gaze_labels.csv") as f:
        human = {r["path"]: int(r["eyes_on_phone"]) for r in csv.DictReader(f) if r["eyes_on_phone"] != ""}
    items = [d for d in data if d["path"] in human]
    out = {}
    for cam in ("1", "2", "all"):
        in_cam = items if cam == "all" else [d for d in items if str(d["camera"]) == cam]
        # phone-use subset: phone in hand, eyes on it or not? (the question gaze is for)
        for name, sub in ((cam, in_cam), (f"{cam} phone-use (c1-c4) only",
                                          [d for d in in_cam if d["cls"] in pg.PHONE_CLASSES])):
            y = np.array([human[d["path"]] for d in sub])
            if len(set(y)) < 2:
                continue
            texting = np.array([int(d["cls"] in TARGET) for d in sub])
            res = {"n": len(sub), "n_pos": int(y.sum()), "texting_label_agreement": float((texting == y).mean()),
                   "texting_label": scores_at(y, texting, 0.5)}
            for key in pg.FEATURE_SETS:  # centred on each camera's threshold so cameras pool fairly
                s = [pg.apply_logistic(m, d["feats"]) - m["threshold"]
                     for d in sub for m in [fusion["per_camera"][str(d["camera"])]["models"][key]]]
                res[key] = scores_at(y, np.array(s), 0.0)
            out[name] = res
            print(f"hand labels, camera {name}: {len(sub)} frames, {int(y.sum())} eyes-on-phone; PR-AUC " +
                  "  ".join(f"{k} {res[k]['pr_auc']:.3f}" for k in ("texting_label", *pg.FEATURE_SETS)))
    (OUT / "gaze_labels_report.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(D.DEFAULT_ROOT), help="dataset folder")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--classifier", default=str(PROJECT / "runs" / "r50_10c" / "best.pt"))
    ap.add_argument("--weights", default=str(HERE / "best.pt"), help="YOLO face/eye weights")
    ap.add_argument("--C", type=float, default=0.05, help="inverse L2 strength of the fusion regression")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = load_index(args.root)
    extract(args, rows)
    data = load_features(rows)

    fronts = {f"cam{cam}": calibrate_front([d["raw"] for d in data if d["split"] == "train" and d["camera"] == cam])
              for cam in (1, 2)}
    fronts[""] = fronts["cam1"]
    (OUT / "fronts_by_camera.json").write_text(json.dumps(fronts, indent=2))

    gm = pg.GazeMeasurer(None, fronts)  # relative() only: no models needed
    for d in data:
        d["feats"] = pg.fusion_features(d["probs"], d["raw"], gm.relative(d["raw"], d["camera"]))
    fusion = fit(args, data)
    if (OUT / "gaze_labels.csv").exists():
        eval_labels(data, fusion)
    print(f"\nwrote {OUT}")
