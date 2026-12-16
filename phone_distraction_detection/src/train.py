"""Two-stage fine-tuning of an ImageNet ResNet on AUC Distracted Driver v2.

Stage A: backbone frozen, train only the new head (lets the random head settle
         without wrecking pretrained features).
Stage B: unfreeze layer3+layer4 (or all), discriminative LRs, cosine decay.

The best checkpoint is chosen by validation macro-F1 on HELD-OUT DRIVERS (see
data.py). The test set is not used here; run evaluate.py afterwards.

Example:
    python src/train.py --arch resnet50 --task 10class --cams 1 2 --out runs/r50_10c
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

import data as D
from model import (backbone_params, build_model, freeze_bn_stats, head_params,
                   pick_device, set_trainable)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(D.DEFAULT_ROOT))
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    ap.add_argument("--task", default="10class", choices=list(D.TASKS))
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 2], help="cameras to train/validate on")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-ft", type=int, default=15)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--unfreeze", default="layer34", choices=["layer34", "all"])
    ap.add_argument("--imbalance", default="weights", choices=["weights", "sampler", "none"])
    ap.add_argument("--patience", type=int, default=5, help="early-stop epochs without val improvement")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap #images per split")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def make_loaders(a):
    idx = D.build_index(Path(a.root), a.val_frac)
    tr = D.select(idx, "train", a.cams)
    va = D.select(idx, "val", a.cams)
    if a.limit:
        g = torch.Generator().manual_seed(a.seed)
        tr = [tr[i] for i in torch.randperm(len(tr), generator=g)[:a.limit]]
        va = [va[i] for i in torch.randperm(len(va), generator=g)[:a.limit]]
    ds_tr = D.DriverDataset(tr, a.task, D.build_transforms(a.img_size, train=True))
    ds_va = D.DriverDataset(va, a.task, D.build_transforms(a.img_size, train=False))
    kw = dict(batch_size=a.batch_size, num_workers=a.workers,
              persistent_workers=a.workers > 0, pin_memory=torch.cuda.is_available())
    sampler = D.balanced_sampler(tr, a.task) if a.imbalance == "sampler" else None
    dl_tr = DataLoader(ds_tr, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, shuffle=False, **kw)
    return tr, va, dl_tr, dl_va


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    tot_loss, ys, ps = 0.0, [], []
    for x, y, *_ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        tot_loss += criterion(logits, y).item() * len(y)
        ys.append(y.cpu())
        ps.append(logits.argmax(1).cpu())
    y, p = torch.cat(ys), torch.cat(ps)
    return {"loss": tot_loss / len(y), "acc": (y == p).float().mean().item(),
            "macro_f1": f1_score(y, p, average="macro")}


def train_epoch(model, loader, device, criterion, opt, sched, scaler, use_amp):
    model.train()
    freeze_bn_stats(model)
    tot, n, correct = 0.0, 0, 0
    for x, y, *_ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if sched:
            sched.step()
        tot += loss.item() * len(y)
        n += len(y)
        correct += (logits.argmax(1) == y).sum().item()
    return {"loss": tot / n, "acc": correct / n}


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    use_amp = device.type == "cuda"

    tr, va, dl_tr, dl_va = make_loaders(a)
    n_out, names, _ = D.TASKS[a.task]
    print(f"device={device}  train={len(tr)}  val={len(va)}  task={a.task} ({n_out} outputs)")

    model = build_model(a.arch, n_out).to(device)
    w = D.class_weights(tr, a.task).to(device) if a.imbalance == "weights" else None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=a.label_smoothing)
    eval_crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, stale = [], -1.0, 0
    stages = [("head", a.epochs_head), ("finetune", a.epochs_ft)]
    for stage, n_epochs in stages:
        if n_epochs <= 0:
            continue
        set_trainable(model, stage, a.unfreeze)
        if stage == "head":
            opt = torch.optim.AdamW(head_params(model), lr=a.lr_head, weight_decay=a.weight_decay)
            sched = None
        else:
            bb = [p for p in backbone_params(model) if p.requires_grad]
            opt = torch.optim.AdamW([
                {"params": bb, "lr": a.lr_backbone},
                {"params": head_params(model), "lr": a.lr_head},
            ], weight_decay=a.weight_decay)
            total = n_epochs * len(dl_tr)
            warm = len(dl_tr)  # 1 epoch linear warmup, then cosine
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                                      else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"== stage {stage}: {n_epochs} epochs, {n_tr/1e6:.1f}M trainable params")

        for ep in range(n_epochs):
            t0 = time.time()
            trm = train_epoch(model, dl_tr, device, criterion, opt, sched, scaler, use_amp)
            vam = evaluate(model, dl_va, device, eval_crit)
            rec = {"stage": stage, "epoch": ep, "train": trm, "val": vam, "sec": time.time() - t0}
            history.append(rec)
            flag = ""
            if vam["macro_f1"] > best:
                best, stale, flag = vam["macro_f1"], 0, " *"
                torch.save({"model": model.state_dict(), "args": vars(a), "class_names": names,
                            "val": vam, "epoch": len(history)}, out / "best.pt")
            elif stage == "finetune":
                stale += 1
            print(f"[{stage} {ep+1}/{n_epochs}] train loss {trm['loss']:.3f} acc {trm['acc']:.3f} | "
                  f"val loss {vam['loss']:.3f} acc {vam['acc']:.3f} f1 {vam['macro_f1']:.3f} "
                  f"({rec['sec']:.0f}s){flag}")
            (out / "history.json").write_text(json.dumps(history, indent=1))
            if stage == "finetune" and stale >= a.patience:
                print(f"early stop: no val improvement for {a.patience} epochs")
                break

    torch.save({"model": model.state_dict(), "args": vars(a), "class_names": names}, out / "last.pt")
    print(f"best val macro-F1 {best:.4f}  -> {out/'best.pt'}")


if __name__ == "__main__":
    main()
