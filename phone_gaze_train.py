"""
Builds everything phone_gaze.py needs, on the AUC Distracted Driver v2 data
(v2_cam1_cam2_ split_by_driver), using a held-out-DRIVER split throughout.

Steps (run all at once with `all`, or one at a time):

  extract    run the ResNet classifier and the gaze measurer over
             train c0 (safe driving, for calibration) + all val + all test,
             caching to <out>/probs.csv and <out>/gaze_raw.csv (resumable)
  calibrate  per-camera "front" from TRAIN safe-driving frames
             -> <out>/fronts_by_camera.json (also loadable by driver_gaze.py:
                DriverGazeEstimator(front=..., ).predict(img, group="cam1"))
  fit        per camera, on VAL drivers: logistic regression for classifier-only,
             gaze-only and fused features, plus a hand-readable rule;
             thresholds picked on val (max F1), then scored once on TEST
             -> <out>/fusion.json, <out>/fusion_report.json, printed table
  eval-labels  scores every method against hand labels of "eyes on phone"
             made with phone_gaze_label.py (the AUC labels describe the action,
             not the gaze, so this is the only direct test of the gaze part)

Example:

    python phone_gaze_train.py all          # defaults below, or override:
    python phone_gaze_train.py all --classifier phone_distraction_detection/runs/r50_10c/best.pt \
        --weights best.pt --root "<dataset>/v2_cam1_cam2_ split_by_driver" \
        --out phone_distraction_detection/runs/phone_gaze

Defaults: dataset from $AUC_ROOT or the first auc.distracted.driver.dataset_v2
folder found above this file; index, classifier and outputs under
phone_distraction_detection/. CSVs store paths relative to the dataset root.

Split: no driver IDs exist in the AUC filenames, but frames are numbered in
the same driver order inside every class folder, so the last 15% of frame
numbers per (camera, class) are held out as validation, cut at the largest
nearby numbering gap. This is the same split as cs543_dd/src/data.py.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_gaze as pg  # noqa: E402

# --------------------------------------------------------------------------- #
# Dataset index with held-out-driver validation split
# --------------------------------------------------------------------------- #
INDEX_FIELDS = ["path", "camera", "split", "cls", "frame"]
DATASET_DIR = Path("auc.distracted.driver.dataset_v2") / "v2_cam1_cam2_ split_by_driver"
PROJECT_DIR = HERE / "phone_distraction_detection"


def default_root():
    """$AUC_ROOT if set, else the first folder above this file that holds the dataset."""
    if os.environ.get("AUC_ROOT"):
        return os.environ["AUC_ROOT"]
    for p in (HERE, *HERE.parents):
        if (p / DATASET_DIR).is_dir():
            return str(p / DATASET_DIR)
    return str(HERE.parent / DATASET_DIR)


def rel_key(path):
    """Path relative to the dataset root ('Camera 1/test/c1/10.jpg'). CSVs store this,
    so caches and labels work on any machine; old absolute paths are accepted too."""
    s = str(path).replace("\\", "/")
    i = s.find("split_by_driver/")
    return s[i + len("split_by_driver/"):] if i >= 0 else s


def resolve(root, path):
    return str(Path(root) / rel_key(path))


def scan(root):
    rows = []
    for cam in (1, 2):
        for split in ("train", "test"):
            for c in range(10):
                d = Path(root) / f"Camera {cam}" / split / f"c{c}"
                if d.is_dir():
                    rows += [dict(path=str(d / f), camera=cam, split=split, cls=c, frame=int(Path(f).stem))
                             for f in os.listdir(d) if f.lower().endswith(".jpg")]
    if not rows:
        raise FileNotFoundError(f"No images under {root}")
    return rows


def driver_holdout(rows, val_frac=0.15, snap_frac=0.05):
    groups = {}
    for r in rows:
        if r["split"] == "train":
            groups.setdefault((r["camera"], r["cls"]), []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["frame"])
        frames = [r["frame"] for r in g]
        k = int(round(len(g) * (1 - val_frac)))
        window = int(len(g) * snap_frac)
        lo, hi = max(1, k - window), min(len(g) - 1, k + window)
        if lo < hi:
            k = max(range(lo, hi + 1), key=lambda i: frames[i] - frames[i - 1])
        for r in g[k:]:
            r["split"] = "val"
    return rows


def load_index(args):
    if args.index and Path(args.index).exists():
        with open(args.index) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["path"] = resolve(args.root, r["path"])
            r["camera"], r["cls"], r["frame"] = int(r["camera"]), int(r["cls"]), int(r["frame"])
        return rows
    rows = driver_holdout(scan(args.root), args.val_frac)
    if args.index:
        with open(args.index, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            w.writeheader()
            w.writerows({**r, "path": rel_key(r["path"])} for r in rows)
    return rows


def needed_rows(rows, calib_classes, calib_max, seed=0):
    """Train frames of the calibration classes (capped per camera) + all val + test."""
    rng = random.Random(seed)
    out = [r for r in rows if r["split"] in ("val", "test")]
    for cam in (1, 2):
        pool = [r for r in rows if r["split"] == "train" and r["camera"] == cam and r["cls"] in calib_classes]
        out += pool if not calib_max or len(pool) <= calib_max else rng.sample(pool, calib_max)
    return out


# --------------------------------------------------------------------------- #
# Cached feature extraction
# --------------------------------------------------------------------------- #
def read_cache(path, root):
    """Rows keyed by absolute path under the current dataset root."""
    if not Path(path).exists():
        return {}
    with open(path) as f:
        return {resolve(root, r["path"]): r for r in csv.DictReader(f)}


def _append_rows(path, fields, rows):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows({**r, "path": rel_key(r["path"])} for r in rows)


def extract(args, rows):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = needed_rows(rows, args.calib_classes, args.calib_max)
    print(f"{len(todo)} images needed (train calibration subset + val + test)")

    probs_path = out / "probs.csv"
    done = read_cache(probs_path, args.root)
    missing = [r["path"] for r in todo if r["path"] not in done]
    if missing:
        clf = pg.PhoneClassifier(args.classifier, device=args.device)
        print(f"classifier ({clf.arch}, {clf.device}): {len(missing)} images")
        fields = ["path"] + pg.PROB_COLUMNS
        step = 512  # flush in chunks so an interrupted run keeps its work
        t0 = time.time()
        for i in range(0, len(missing), step):
            chunk = missing[i:i + step]
            probs = clf.predict_paths(chunk, batch_size=args.batch_size, workers=args.workers)
            _append_rows(probs_path, fields, [{"path": p, **{f"p_c{j}": f"{v:.6f}" for j, v in enumerate(pr)}}
                                              for p, pr in zip(chunk, probs)])
            print(f"  {i + len(chunk)}/{len(missing)}  ({time.time() - t0:.0f}s)", flush=True)
        del clf

    gaze_path = out / "gaze_raw.csv"
    done = read_cache(gaze_path, args.root)
    missing = [r["path"] for r in todo if r["path"] not in done]
    if missing:
        gm = pg.GazeMeasurer(args.weights, device=args.gaze_device, retry=not args.no_retry)
        print(f"gaze: {len(missing)} images")
        fields = ["path"] + pg.RAW_KEYS
        buf, t0 = [], time.time()
        for i, p in enumerate(missing, 1):
            raw = gm.measure_raw(p)
            buf.append({"path": p, **{k: raw[k] for k in pg.RAW_KEYS}})
            if len(buf) >= 50 or i == len(missing):
                _append_rows(gaze_path, fields, buf)
                buf = []
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(missing)}  {rate:.1f} img/s  eta {(len(missing) - i) / rate / 60:.1f} min",
                      flush=True)


def load_features(args, rows):
    out = Path(args.out)
    probs, gaze = read_cache(out / "probs.csv", args.root), read_cache(out / "gaze_raw.csv", args.root)
    data = []
    for r in rows:
        if r["path"] in probs and r["path"] in gaze:
            g = gaze[r["path"]]
            raw = {k: _num(g[k]) for k in pg.RAW_KEYS}
            data.append({**r, "probs": np.array([float(probs[r["path"]][f"p_c{j}"]) for j in range(10)]),
                         "raw": raw})
    return data


def _num(v):
    if v in ("", None):
        return float("nan")
    x = float(v)
    return int(x) if x.is_integer() and abs(x) < 10 else x


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def calibrate(args, data):
    fronts = {}
    for cam in (1, 2):
        calib = [d["raw"] for d in data if d["split"] == "train" and d["camera"] == cam
                 and d["cls"] in args.calib_classes]
        if not calib:
            print(f"camera {cam}: no calibration frames, skipped")
            continue
        f = pg.calibrate_front(calib, cluster_deg=args.cluster_deg, mirrored=cam in args.mirrored_cams)
        measured = sum(bool(r["mesh_found"]) for r in calib)
        print(f"camera {cam}: {len(calib)} safe-driving frames, {measured} with a face mesh, "
              f"front cluster {f['frames']} ({f['share']:.0%}), eye bias {np.round(f['eye_bias'], 1).tolist()}")
        fronts[f"cam{cam}"] = f
    if not fronts:
        raise SystemExit("No calibration frames found; run extract first.")
    fronts[""] = fronts.get("cam1", next(iter(fronts.values())))
    path = Path(args.out) / "fronts_by_camera.json"
    path.write_text(json.dumps(fronts, indent=2))
    print(f"wrote {path}")
    return fronts


# --------------------------------------------------------------------------- #
# Fusion fit + evaluation
# --------------------------------------------------------------------------- #
def feature_matrix(items, gm, names):
    feats = []
    for d in items:
        rel = gm.relative(d["raw"], d["camera"])
        d["rel"] = rel
        d["feats"] = pg.fusion_features(d["probs"], d["raw"], rel)
        feats.append([d["feats"][n] for n in names])
    return np.array(feats, float)


def best_f1_threshold(y, s):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


def scores_at(y, s, thr):
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
    pred = (np.asarray(s) >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    both = len(set(y)) > 1
    return dict(threshold=float(thr), precision=float(p), recall=float(r), f1=float(f),
                pr_auc=float(average_precision_score(y, s)) if both else None,
                roc_auc=float(roc_auc_score(y, s)) if both else None,
                n=int(len(y)), n_pos=int(np.sum(y)))


def fit_logistic(X, y, names, C):
    from sklearn.linear_model import LogisticRegression
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-8] = 1.0
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((X - mean) / std, y)
    return {"features": names, "mean": mean.tolist(), "std": std.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def fit_rule(items, y):
    best = None
    for t_phone in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        for pitch_down in (0, 5, 10, 15, 20, 25):
            for t_text in (0.3, 0.5, 0.7, 1.01):
                rule = dict(t_phone=t_phone, pitch_down=pitch_down, t_text=t_text)
                s = np.array([pg.apply_rule(rule, d["feats"]) for d in items])
                tp = float(((s == 1) & (y == 1)).sum())
                f1 = 2 * tp / max(s.sum() + y.sum(), 1)
                if best is None or f1 > best[0]:
                    best = (f1, rule)
    return best[1]


def _rel_to_repo(path):
    """Records which files were used without embedding this machine's home folder."""
    try:
        return Path(path).resolve().relative_to(HERE).as_posix()
    except ValueError:
        return Path(path).name


def fit(args, rows, data, fronts):
    gm = pg.GazeMeasurer.__new__(pg.GazeMeasurer)  # only .relative()/.front_for() needed: no models loaded
    gm.fronts = fronts
    positives = pg.TARGETS[args.target]
    fusion = {"target": args.target, "positive_classes": list(positives),
              "classifier": _rel_to_repo(args.classifier), "gaze_weights": _rel_to_repo(args.weights),
              "per_camera": {}}
    report = {"target": args.target, "per_camera": {}}

    for cam in (1, 2):
        val = [d for d in data if d["camera"] == cam and d["split"] == "val"]
        test = [d for d in data if d["camera"] == cam and d["split"] == "test"]
        if not val or not test:
            continue
        yv = np.array([int(d["cls"] in positives) for d in val])
        yt = np.array([int(d["cls"] in positives) for d in test])
        cam_models, cam_rep = {}, {}
        for method, names in pg.FEATURE_SETS.items():
            Xv, Xt = feature_matrix(val, gm, names), feature_matrix(test, gm, names)
            m = fit_logistic(Xv, yv, names, args.C)
            sv = np.array([pg.apply_logistic(m, d["feats"]) for d in val])
            st = np.array([pg.apply_logistic(m, d["feats"]) for d in test])
            m["threshold"] = best_f1_threshold(yv, sv)
            cam_models[method] = m
            cam_rep[method] = {"val": scores_at(yv, sv, m["threshold"]), "test": scores_at(yt, st, m["threshold"])}
        # raw classifier sum, no refit: what the ResNet gives on its own
        sv = np.array([d["probs"][list(positives)].sum() for d in val])
        st = np.array([d["probs"][list(positives)].sum() for d in test])
        thr = best_f1_threshold(yv, sv)
        cam_rep["classifier_sum"] = {"val": scores_at(yv, sv, thr), "test": scores_at(yt, st, thr)}
        rule = fit_rule(val, yv)
        cam_rep["rule"] = {"params": rule,
                           "val": scores_at(yv, [pg.apply_rule(rule, d["feats"]) for d in val], 0.5),
                           "test": scores_at(yt, [pg.apply_rule(rule, d["feats"]) for d in test], 0.5)}
        cam_rep["diagnostics"] = diagnostics(test)
        fusion["per_camera"][str(cam)] = {"models": cam_models, "rule": rule}
        report["per_camera"][str(cam)] = cam_rep

    (Path(args.out) / "fusion.json").write_text(json.dumps(fusion, indent=1))
    (Path(args.out) / "fusion_report.json").write_text(json.dumps(report, indent=1))
    print_report(report)
    print(f"\nwrote {Path(args.out) / 'fusion.json'} and fusion_report.json")


def diagnostics(items):
    """Measurability per class and how well calibrated head pitch separates
    texting from talking among phone frames."""
    from sklearn.metrics import roc_auc_score
    per_class = {}
    for c in range(10):
        g = [d for d in items if d["cls"] == c]
        if g:
            per_class[pg.CLASS_NAMES[c]] = {
                "n": len(g),
                "face_box": float(np.mean([d["raw"]["yolo_face"] == 1 for d in g])),
                "face_mesh": float(np.mean([d["raw"]["mesh_found"] == 1 for d in g])),
                "mesh_on_retry": float(np.mean([d["raw"]["mesh_found"] == 1 and d["raw"]["mesh_retry"] == 1
                                                for d in g])),
                "gaze_valid": float(np.mean([not math.isnan(d["rel"]["gaze_yaw"]) for d in g])),
                "median_head_pitch": _median([d["rel"]["head_pitch"] for d in g]),
                "median_head_yaw": _median([d["rel"]["head_yaw"] for d in g]),
            }
    phone = [d for d in items if d["cls"] in pg.PHONE_CLASSES and not math.isnan(d["rel"]["head_pitch"])]
    y = [int(d["cls"] in pg.TEXT_CLASSES) for d in phone]
    auc = roc_auc_score(y, [d["rel"]["head_pitch"] for d in phone]) if len(set(y)) > 1 else None
    return {"per_class": per_class, "text_vs_talk_head_pitch_auc": auc, "text_vs_talk_n": len(phone)}


def _median(v):
    v = [x for x in v if not math.isnan(x)]
    return float(np.median(v)) if v else None


def print_report(report):
    order = [("classifier_sum", "ResNet only (prob. sum)"), ("classifier", "ResNet only (refit on logits)"),
             ("gaze", "gaze only"), ("rule", "rule: phone AND looking down"), ("fused", "fused (LR)"),
             ("fused_interactions", "fused + interactions (LR)")]
    fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
    for cam, rep in report["per_camera"].items():
        t = rep["classifier_sum"]["test"]
        print(f"\n=== Camera {cam} test: target '{report['target']}' ({t['n_pos']} positives of {t['n']})")
        print(f"{'method':32s} {'PR-AUC':>7s} {'ROC-AUC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s}")
        for key, label in order:
            s = rep[key]["test"]
            print(f"{label:32s} {fmt(s['pr_auc']):>7s} {fmt(s['roc_auc']):>7s} {s['precision']:6.3f} "
                  f"{s['recall']:6.3f} {s['f1']:6.3f}")
        print(f"rule params: {rep['rule']['params']}")
        dg_ = rep["diagnostics"]
        auc = dg_["text_vs_talk_head_pitch_auc"]
        print(f"texting vs talking by calibrated head pitch: AUC {fmt(auc)} (n={dg_['text_vs_talk_n']})")
        print(f"{'class':16s} {'face box':>8s} {'mesh':>6s} {'retry':>6s} {'gaze':>6s} {'pitch':>6s} {'yaw':>6s}")
        for name, v in dg_["per_class"].items():
            pitch = "" if v["median_head_pitch"] is None else f"{v['median_head_pitch']:+.0f}"
            yaw = "" if v["median_head_yaw"] is None else f"{v['median_head_yaw']:+.0f}"
            print(f"{name:16s} {v['face_box']:8.0%} {v['face_mesh']:6.0%} {v['mesh_on_retry']:6.0%} "
                  f"{v['gaze_valid']:6.0%} {pitch:>6s} {yaw:>6s}")


def eval_labels(args, data):
    """Scores the fitted methods (thresholds from val, unchanged) against
    hand-made 'eyes on phone' labels from phone_gaze_label.py."""
    path = Path(args.labels or Path(args.out) / "gaze_labels.csv")
    if not path.exists():
        raise SystemExit(f"No labels at {path}; run phone_gaze_label.py first.")
    with open(path) as f:
        human = {resolve(args.root, r["path"]): int(r["eyes_on_phone"]) for r in csv.DictReader(f) if r["eyes_on_phone"] != ""}
    fronts = json.loads((Path(args.out) / "fronts_by_camera.json").read_text())
    fusion = json.loads((Path(args.out) / "fusion.json").read_text())
    gm = pg.GazeMeasurer.__new__(pg.GazeMeasurer)
    gm.fronts = fronts
    items = [d for d in data if d["path"] in human]
    for d in items:
        d["feats"] = pg.fusion_features(d["probs"], d["raw"], gm.relative(d["raw"], d["camera"]))
    print(f"{len(items)} hand-labelled frames with features")
    fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
    out = {}
    # The phone-only subsets ask the question gaze is for: phone in hand, eyes on it or not?
    # They also stay comparable when extra batches of phone frames are labelled.
    subsets = []
    for cam in ("1", "2", "all"):
        in_cam = items if cam == "all" else [d for d in items if str(d["camera"]) == cam]
        subsets += [(cam, in_cam), (f"{cam} phone-use (c1-c4) only",
                                    [d for d in in_cam if d["cls"] in pg.PHONE_CLASSES])]
    for cam, sub in subsets:
        if not sub or len({human[d["path"]] for d in sub}) < 2:
            continue
        y = np.array([human[d["path"]] for d in sub])
        texting = np.array([int(d["cls"] in pg.TEXT_CLASSES) for d in sub])
        agree = float((texting == y).mean())
        print(f"\n=== Camera {cam}: {len(sub)} frames, {int(y.sum())} eyes-on-phone; "
              f"dataset 'texting' label agrees with yours on {agree:.0%}")
        print(f"{'method':32s} {'PR-AUC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s}")
        res = {"n": len(sub), "n_pos": int(y.sum()), "texting_label_agreement": agree}
        res["texting_label"] = scores_at(y, texting, 0.5)
        for key in ("rule", *pg.FEATURE_SETS):
            s = []
            for d in sub:
                m = fusion["per_camera"][str(d["camera"])]
                if key == "rule":
                    s.append(pg.apply_rule(m["rule"], d["feats"]) - 0.5)
                else:
                    mod = m["models"][key]  # centre on each camera's own threshold so cameras pool fairly
                    s.append(pg.apply_logistic(mod, d["feats"]) - mod["threshold"])
            res[key] = scores_at(y, np.array(s), 0.0)
        for key, label in [("texting_label", "dataset texting label")] + [(k, k) for k in ("rule", *pg.FEATURE_SETS)]:
            r = res[key]
            print(f"{label:32s} {fmt(r['pr_auc']):>7s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}")
        out[cam] = res
    (Path(args.out) / "gaze_labels_report.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {Path(args.out) / 'gaze_labels_report.json'}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "calibrate", "fit", "all", "eval-labels"])
    ap.add_argument("--labels", default=None, help="eval-labels: CSV from phone_gaze_label.py "
                                                   "(default <out>/gaze_labels.csv)")
    ap.add_argument("--root", default=default_root(), help="dataset folder (default: $AUC_ROOT or found "
                                                           "by searching upward from this file)")
    ap.add_argument("--index", default=str(PROJECT_DIR / "index.csv"),
                    help="index CSV to reuse (or to write if missing)")
    ap.add_argument("--out", default=str(PROJECT_DIR / "runs" / "phone_gaze"))
    ap.add_argument("--classifier", default=str(PROJECT_DIR / "runs" / "r50_10c" / "best.pt"))
    ap.add_argument("--weights", default=str(HERE / "best.pt"), help="YOLO face/eye weights")
    ap.add_argument("--target", default="looking", choices=list(pg.TARGETS),
                    help="looking = texting (c1,c3); phone = any phone use (c1-c4)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--calib-classes", type=int, nargs="+", default=[0])
    ap.add_argument("--calib-max", type=int, default=600, help="max calibration frames per camera (0 = all)")
    ap.add_argument("--cluster-deg", type=float, default=10.0)
    ap.add_argument("--mirrored-cams", type=int, nargs="*", default=[],
                    help="cameras whose yaw/roll sign should be flipped (only changes left/right naming)")
    ap.add_argument("--C", type=float, default=0.05, help="inverse L2 strength of the fusion regression")
    ap.add_argument("--device", default=None, help="classifier device")
    ap.add_argument("--gaze-device", default=None, help="YOLO device (cpu, mps, 0)")
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = load_index(args)
    if args.step in ("extract", "all"):
        extract(args, rows)
    if args.step in ("calibrate", "fit", "all"):
        data = load_features(args, rows)
        print(f"{len(data)} images with cached features")
        fronts = calibrate(args, data) if args.step != "fit" else \
            json.loads((Path(args.out) / "fronts_by_camera.json").read_text())
        if args.step in ("fit", "all"):
            fit(args, rows, data, fronts)
    if args.step == "eval-labels":
        eval_labels(args, load_features(args, rows))


if __name__ == "__main__":
    main()
