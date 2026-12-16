"""Dataset indexing, driver-held-out validation split, transforms and Dataset for
the AUC Distracted Driver v2 dataset (v2_cam1_cam2_ split_by_driver).

Layout expected:
    <root>/Camera 1/{train,test}/c0..c9/*.jpg   (1920x1080, real car)
    <root>/Camera 2/{train,test}/c0..c9/*.jpg   (640x480, lab rig, mirrored view)

Why the validation split works the way it does
----------------------------------------------
The official train/test split is already by driver, but there are no driver IDs
in the filenames, so we can't hold out drivers from train directly. Filenames are
frame numbers that run sequentially *within each class folder*, and drivers
appear in the same order in every class (checked by eye). So taking the last
`val_frac` of IDs in every class holds out roughly the same final few drivers
in all classes. Each cut is moved to the largest ID gap nearby, which is
usually a clip/driver boundary, to limit one driver ending up on both sides.
Never split randomly by image: neighbouring frames are near-duplicates and a
random split will report inflated (~99%) accuracy.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

DATASET_DIR = Path("auc.distracted.driver.dataset_v2") / "v2_cam1_cam2_ split_by_driver"


def _find_root() -> Path:
    """$AUC_ROOT if set, else the first folder above this file that holds the dataset."""
    if os.environ.get("AUC_ROOT"):
        return Path(os.environ["AUC_ROOT"])
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / DATASET_DIR).is_dir():
            return p / DATASET_DIR
    return here.parent.parent / DATASET_DIR


DEFAULT_ROOT = _find_root()

CLASS_NAMES = [
    "c0 safe driving", "c1 text right", "c2 phone right", "c3 text left",
    "c4 phone left", "c5 radio", "c6 drinking", "c7 reach behind",
    "c8 hair/makeup", "c9 talk passenger",
]
PHONE_CLASSES = {1, 2, 3, 4}     # any phone use
LOOKING_CLASSES = {1, 3}         # texting = eyes on the phone

def _identity(c): return c
def _is_phone(c): return int(c in PHONE_CLASSES)
def _is_looking(c): return int(c in LOOKING_CLASSES)


# Module-level functions, not lambdas: DataLoader workers on macOS/Windows are
# spawned and must pickle the dataset.
TASKS = {
    # task name -> (num_outputs, class names, mapping from 10-class idx to target)
    "10class": (10, CLASS_NAMES, _identity),
    "phone": (2, ["no phone", "phone"], _is_phone),
    "looking": (2, ["not looking", "looking at phone"], _is_looking),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Sample:
    path: str
    camera: int      # 1 or 2
    split: str       # train / val / test
    cls: int         # 0..9 original class
    frame: int       # numeric filename


# --------------------------------------------------------------------------- #
# Indexing and splitting
# --------------------------------------------------------------------------- #
def scan(root: Path = DEFAULT_ROOT) -> list[Sample]:
    """Lists every image under the official train/test folders."""
    out = []
    for cam in (1, 2):
        for split in ("train", "test"):
            for c in range(10):
                d = Path(root) / f"Camera {cam}" / split / f"c{c}"
                if not d.is_dir():
                    continue
                for f in os.listdir(d):
                    if f.lower().endswith(".jpg"):
                        out.append(Sample(str(d / f), cam, split, c, int(Path(f).stem)))
    if not out:
        raise FileNotFoundError(f"No images found under {root}")
    return out


def _snap_cut(frames: list[int], k: int, window: int) -> int:
    """Moves cut index k to the biggest frame-number gap within ±window."""
    lo, hi = max(1, k - window), min(len(frames) - 1, k + window)
    if lo >= hi:
        return k
    return max(range(lo, hi + 1), key=lambda i: frames[i] - frames[i - 1])


def driver_holdout_split(samples: list[Sample], val_frac: float = 0.15,
                         snap_frac: float = 0.05) -> list[Sample]:
    """Relabels the last `val_frac` of frames per (camera, class) as 'val'."""
    groups: dict[tuple[int, int], list[Sample]] = {}
    for s in samples:
        if s.split == "train":
            groups.setdefault((s.camera, s.cls), []).append(s)
    for g in groups.values():
        g.sort(key=lambda s: s.frame)
        frames = [s.frame for s in g]
        k = int(round(len(g) * (1 - val_frac)))
        k = _snap_cut(frames, k, int(len(g) * snap_frac))
        for s in g[k:]:
            s.split = "val"
    return samples


def build_index(root: Path = DEFAULT_ROOT, val_frac: float = 0.15,
                csv_path: str | None = None) -> list[Sample]:
    samples = driver_holdout_split(scan(root), val_frac)
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "camera", "split", "cls", "frame"])
            for s in samples:
                # relative to the dataset root so the CSV works on any machine
                w.writerow([Path(s.path).relative_to(root).as_posix(), s.camera, s.split, s.cls, s.frame])
    return samples


def select(samples, split: str, cameras=(1, 2)) -> list[Sample]:
    return [s for s in samples if s.split == split and s.camera in cameras]


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
class LetterboxSquare:
    """Pads to a square (keeping the aspect ratio) and resizes. Cam1 is 16:9, so a
    centre crop would cut off the driver's hands or head."""

    def __init__(self, size: int, fill=(0, 0, 0)):
        self.size, self.fill = size, fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), self.fill)
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas.resize((self.size, self.size), Image.BILINEAR)


def build_transforms(img_size: int = 224, train: bool = True):
    # No horizontal flip: it would turn c1 (text right) into c3 (text left) etc.
    if train:
        return T.Compose([
            LetterboxSquare(int(img_size * 1.1)),
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomRotation(10),
            T.ColorJitter(0.3, 0.3, 0.2, 0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            T.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ])
    return T.Compose([
        LetterboxSquare(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class DriverDataset(Dataset):
    def __init__(self, samples: list[Sample], task: str = "10class",
                 transform=None, decode_size: int = 512):
        self.samples = samples
        self.target_fn = TASKS[task][2]
        self.transform = transform
        self.decode_size = decode_size

    def __len__(self):
        return len(self.samples)

    def load(self, path: str) -> Image.Image:
        img = Image.open(path)
        # JPEG draft mode decodes at reduced scale: decoding a 1920x1080 frame is
        # ~4-8x faster this way and we downsample to 224 anyway.
        img.draft("RGB", (self.decode_size, self.decode_size))
        return img.convert("RGB")

    def __getitem__(self, i):
        s = self.samples[i]
        img = self.load(s.path)
        if self.transform:
            img = self.transform(img)
        return img, self.target_fn(s.cls), s.cls, s.camera


def class_weights(samples, task: str) -> torch.Tensor:
    """Inverse-frequency weights (mean 1) for the loss."""
    n_out, _, fn = TASKS[task]
    counts = torch.zeros(n_out)
    for s in samples:
        counts[fn(s.cls)] += 1
    w = counts.sum() / (n_out * counts.clamp(min=1))
    return w / w.mean()


def balanced_sampler(samples, task: str) -> WeightedRandomSampler:
    w = class_weights(samples, task)
    fn = TASKS[task][2]
    per_sample = torch.tensor([w[fn(s.cls)].item() for s in samples])
    return WeightedRandomSampler(per_sample, num_samples=len(samples), replacement=True)


if __name__ == "__main__":
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser(description="Build the index CSV and print split stats")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--csv", default="index.csv")
    a = ap.parse_args()
    idx = build_index(Path(a.root), a.val_frac, a.csv)
    for cam in (1, 2):
        for split in ("train", "val", "test"):
            c = Counter(s.cls for s in idx if s.camera == cam and s.split == split)
            print(f"Camera {cam} {split:5s} n={sum(c.values()):5d}  " +
                  " ".join(f"c{k}:{c[k]}" for k in range(10)))
    print(f"wrote {a.csv}")
