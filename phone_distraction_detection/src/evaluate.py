"""
Evaluates a checkpoint on the held-out-driver TEST set, separately per camera.

Reports:
  - per-class precision/recall/F1 and a confusion matrix (PNG)
  - binary "phone" (c1-c4) and "looking at phone" (c1,c3) detection. For a
  - 10-class model these come from summing class probabilities. The alert threshold is
  - chosen on the VALIDATION split for a target recall, then applied unchanged to test.
  - predictions.csv with per-image probabilities (useful for error analysis)

Example:
    python src/evaluate.py runs/r50_10c/best.pt --target-recall 0.95
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

import data as D
from model import build_model, pick_device


@torch.no_grad()
def predict(model, samples, task, img_size, device, bs, workers):
    ds = D.DriverDataset(samples, task, D.build_transforms(img_size, train=False))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    model.eval()
    probs, y10 = [], []
    for x, _, cls, _ in dl:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        y10.append(cls)
    return torch.cat(probs).numpy(), torch.cat(y10).numpy()


def binary_scores(probs, task, which):
    """P(positive) for 'phone' or 'looking', from either a 10-class or binary model."""
    if task == "10class":
        cols = sorted(D.PHONE_CLASSES if which == "phone" else D.LOOKING_CLASSES)
        return probs[:, cols].sum(1)
    if task == which:
        return probs[:, 1]
    return None  # e.g. 'looking' model can't answer 'phone'


def threshold_for_recall(y, s, target):
    p, r, t = precision_recall_curve(y, s)
    ok = np.where(r[:-1] >= target)[0]
    return float(t[ok[-1]]) if len(ok) else 0.5  # highest threshold still meeting target


def binary_report(y, s, thr):
    pred = (s >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"threshold": thr, "precision": p, "recall": r, "f1": f,
            "pr_auc": average_precision_score(y, s), "n_pos": int(y.sum()), "n": int(len(y))}


def save_confusion(cm, names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(names), 0.8 + 0.6 * len(names)))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--root", default=None)
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    task, names = targs["task"], ck["class_names"]
    device = pick_device(a.device)
    model = build_model(targs["arch"], len(names), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    out = Path(a.ckpt).parent / "eval"
    out.mkdir(exist_ok=True)

    # the root saved in the checkpoint is from the training machine; fall back if it's not here
    root = a.root or (targs["root"] if Path(targs["root"]).is_dir() else D.DEFAULT_ROOT)
    idx = D.build_index(Path(root), targs["val_frac"])
    summary = {}
    rows = []
    for cam in a.cams:
        va, te = D.select(idx, "val", (cam,)), D.select(idx, "test", (cam,))
        pv, yv10 = predict(model, va, task, targs["img_size"], device, a.batch_size, a.workers)
        pt, yt10 = predict(model, te, task, targs["img_size"], device, a.batch_size, a.workers)
        tfn = D.TASKS[task][2]
        yt = np.array([tfn(c) for c in yt10])
        pred = pt.argmax(1)

        print(f"\n================ Camera {cam}  test n={len(te)} ================")
        print(classification_report(yt, pred, labels=list(range(len(names))),
                                    target_names=names, digits=3, zero_division=0))
        cm = confusion_matrix(yt, pred, labels=list(range(len(names))))
        save_confusion(cm, names, f"Camera {cam} test ({task})", out / f"confusion_cam{cam}.png")
        summary[f"cam{cam}"] = {"acc": float((yt == pred).mean()),
                                "report": classification_report(yt, pred, labels=list(range(len(names))),
                                                                target_names=names, output_dict=True,
                                                                zero_division=0)}

        for which, pos in (("phone", D.PHONE_CLASSES), ("looking", D.LOOKING_CLASSES)):
            sv, st = binary_scores(pv, task, which), binary_scores(pt, task, which)
            if sv is None:
                continue
            yvb = np.isin(yv10, list(pos)).astype(int)
            ytb = np.isin(yt10, list(pos)).astype(int)
            thr = threshold_for_recall(yvb, sv, a.target_recall)
            rep = {"thr@0.5": binary_report(ytb, st, 0.5),
                   f"thr@val_recall{a.target_recall}": binary_report(ytb, st, thr)}
            summary[f"cam{cam}"][which] = rep
            for k, r in rep.items():
                print(f"  {which:8s} {k:22s} thr={r['threshold']:.3f}  P={r['precision']:.3f} "
                      f"R={r['recall']:.3f} F1={r['f1']:.3f}  PR-AUC={r['pr_auc']:.3f}")

        for s, p in zip(te, pt):
            rows.append([s.path, cam, s.cls, int(p.argmax())] + [f"{v:.4f}" for v in p])

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "camera", "true_cls10", "pred"] + [f"p_{n}" for n in names])
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}/ (summary.json, predictions.csv, confusion_cam*.png)")


if __name__ == "__main__":
    main()
