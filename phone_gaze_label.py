"""
Hand-label "are the driver's eyes on the phone?" for a sample of TEST frames.

The AUC labels say what the driver is doing (texting, talking, ...), not where
they look, so they can't show whether gaze helps. These labels can:
phone_gaze_train.py eval-labels scores every method against them.

    python phone_gaze_label.py --n 200   (writes phone_distraction_detection/runs/phone_gaze/gaze_labels.csv)

Keys:  y = eyes on phone   n = not on phone   u = can't tell (skipped in scoring)
       b = back one        q = save and quit
Labels are appended to <out>/gaze_labels.csv; rerunning continues where you stopped.

Sample: half phone-use frames (c1-c4), half look-alike negatives (safe driving,
radio, drinking, hair/makeup), split evenly over both cameras. You see only the
image, not the dataset class, so the class doesn't bias your answer.

Extra batch (e.g. more Camera 2 phone-use frames, none repeated from the first 200):

    python phone_gaze_label.py --extra --cameras 2 --classes 1 2 3 4 --n 100 --seed 1
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_gaze_train as pt  # noqa: E402

FIELDS = ["path", "camera", "cls", "eyes_on_phone"]
NEGATIVE_CLASSES = (0, 5, 6, 8)


def sample_extra(rows, n, seed, cameras, classes, base_n=200, base_seed=0):
    """Additional batch: test frames of the given cameras/classes, spread evenly
    over (camera, class), excluding the base sample. Deterministic for a given
    seed, so quitting and rerunning resumes the same batch."""
    base = {r["path"] for r in sample(rows, base_n, base_seed)}
    rng = random.Random(seed)
    picked = []
    per = max(n // (len(cameras) * len(classes)), 1)
    for cam in cameras:
        for c in classes:
            pool = [r for r in rows if r["split"] == "test" and r["camera"] == cam and r["cls"] == c
                    and r["path"] not in base]
            picked += rng.sample(pool, min(per, len(pool)))
    rng.shuffle(picked)
    return picked


def sample(rows, n, seed):
    rng = random.Random(seed)
    test = [r for r in rows if r["split"] == "test"]
    picked = []
    for cam in (1, 2):
        for classes in ((1, 2, 3, 4), NEGATIVE_CLASSES):
            per_class = max(n // 4 // len(classes), 1)
            for c in classes:
                pool = [r for r in test if r["camera"] == cam and r["cls"] == c]
                picked += rng.sample(pool, min(per_class, len(pool)))
    rng.shuffle(picked)
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=pt.default_root())
    ap.add_argument("--index", default=str(pt.PROJECT_DIR / "index.csv"))
    ap.add_argument("--out", default=str(pt.PROJECT_DIR / "runs" / "phone_gaze"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=1100, help="display width in pixels")
    ap.add_argument("--extra", action="store_true",
                    help="label an extra batch that excludes the default 200-frame sample "
                         "(use with --cameras/--classes, and a new --seed for each further batch)")
    ap.add_argument("--cameras", type=int, nargs="+", default=[1, 2], help="--extra: cameras to draw from")
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4], help="--extra: classes to draw from")
    a = ap.parse_args()

    rows = pt.load_index(a)
    todo = sample_extra(rows, a.n, a.seed, a.cameras, a.classes) if a.extra else sample(rows, a.n, a.seed)
    path = Path(a.out) / "gaze_labels.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = {}
    if path.exists():
        with open(path) as f:
            labels = {pt.resolve(a.root, r["path"]): r for r in csv.DictReader(f)}

    def save():
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows({**v, "path": pt.rel_key(v["path"])} for v in labels.values())

    i = next((k for k, r in enumerate(todo) if r["path"] not in labels), len(todo))
    keys = {ord("y"): "1", ord("n"): "0", ord("u"): ""}
    while 0 <= i < len(todo):
        r = todo[i]
        img = cv2.imread(r["path"])
        scale = a.width / img.shape[1]
        img = cv2.resize(img, (a.width, int(img.shape[0] * scale)))
        done = sum(t["path"] in labels for t in todo)
        prev = labels.get(r["path"], {}).get("eyes_on_phone")
        msg = f"{done}/{len(todo)}  eyes on phone?  y / n / u(nsure)   b=back  q=quit" + \
              (f"   [current: {'y' if prev == '1' else 'n' if prev == '0' else 'u'}]" if prev is not None else "")
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("label: eyes on phone?", img)
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q"):
            break
        if k == ord("b"):
            i = max(i - 1, 0)
            continue
        if k in keys:
            labels[r["path"]] = dict(path=r["path"], camera=r["camera"], cls=r["cls"], eyes_on_phone=keys[k])
            save()
            i += 1
    save()
    cv2.destroyAllWindows()
    n_lab = sum(v["eyes_on_phone"] != "" for v in labels.values())
    print(f"{len(labels)} answered ({n_lab} yes/no) -> {path}")


if __name__ == "__main__":
    main()
