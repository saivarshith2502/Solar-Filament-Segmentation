"""Train the box-prompted TransUNet on GT-box filament crops.   python train.py"""
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from tqdm import tqdm

import config as C
from dataset import get_dataloader, get_dataset
from model import build_model

BATCH_SIZE = 4            # 8 GB VRAM at 448; drop to 2 on CUDA OOM
NUM_WORKERS = 2           # 0 if Windows worker spawning misbehaves
EPOCHS = 15
PATIENCE = 6
N_GROUPS, GROUPS_PER_EPOCH = 12, 2        # epoch 1 encoder frozen, +2 groups/epoch, all unfrozen at epoch 7
DEC_LR = (5e-4, 1e-5)                     # cosine start -> end, per epoch
ENC_LR = (5e-5, 1e-5)                     # from epoch 2
CLDICE_WEIGHT = 0.1
GRAD_CLIP = 1.0
USE_AMP = True


# ----------------------------------------------------------------------------- loss
def lovasz_grad(g):                                    # g [P] GT sorted by error
    inter = g.sum() - g.cumsum(0)
    union = g.sum() + (1.0 - g).cumsum(0)
    j = 1.0 - inter / union
    if len(g) > 1:
        j[1:] = j[1:] - j[:-1]
    return j


def lovasz_hinge(logits, labels):                      # [B, 1, H, W] each, mean over images
    losses = []
    for lg, lb in zip(logits.flatten(1), labels.flatten(1)):                     # [P] each
        err = 1.0 - lg * (2.0 * lb - 1.0)
        err_s, perm = torch.sort(err, descending=True)
        losses.append(torch.dot(F.relu(err_s), lovasz_grad(lb[perm.detach()])))
    return torch.stack(losses).mean()


def soft_skel(x, iters=10):
    opening = lambda z: F.max_pool2d(-F.max_pool2d(-z, 3, 1, 1), 3, 1, 1)
    sk = F.relu(x - opening(x))
    for _ in range(iters):
        x = -F.max_pool2d(-x, 3, 1, 1)
        d = F.relu(x - opening(x))
        sk = sk + F.relu(d - sk * d)
    return sk


def cl_dice_loss(probs, targets, eps=1.0):
    sp, st = soft_skel(probs), soft_skel(targets)
    dims = (1, 2, 3)
    prec = ((sp * targets).sum(dims) + eps) / (sp.sum(dims) + eps)
    rec = ((st * probs).sum(dims) + eps) / (st.sum(dims) + eps)
    return (1.0 - 2.0 * prec * rec / (prec + rec)).mean()


class SegLoss(nn.Module):
    """BCE + soft Dice + Lovasz hinge (+ small clDice). Always call in fp32."""
    def forward(self, logits, targets):                                          # [B, 1, H, W] fp32
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        dice = 1.0 - ((2 * (probs * targets).sum(dims) + 1) / (probs.sum(dims) + targets.sum(dims) + 1)).mean()
        loss = F.binary_cross_entropy_with_logits(logits, targets) + dice + lovasz_hinge(logits, targets)
        if CLDICE_WEIGHT > 0:
            loss = loss + CLDICE_WEIGHT * cl_dice_loss(probs, targets)
        return loss


@torch.no_grad()
def dice_iou(logits, targets, thr=0.5, eps=1e-6):                                # per-sample mean
    p = (torch.sigmoid(logits) > thr).float()
    dims = (1, 2, 3)
    inter, ps, ts = (p * targets).sum(dims), p.sum(dims), targets.sum(dims)
    return ((2 * inter + eps) / (ps + ts + eps)).mean(), ((inter + eps) / (ps + ts - inter + eps)).mean()


# ----------------------------------------------------------------------------- schedule
def cosine(a, b, t):
    return b + 0.5 * (a - b) * (1.0 + np.cos(np.pi * float(np.clip(t, 0.0, 1.0))))


def epoch_lrs(ep):                                                                # ep is 1-based
    dec = cosine(*DEC_LR, (ep - 1) / (EPOCHS - 1))
    enc = 0.0 if ep < 2 else cosine(*ENC_LR, (ep - 2) / (EPOCHS - 2))
    return dec, enc


def set_trainable(model, groups, ep):
    n = min(len(groups), GROUPS_PER_EPOCH * max(0, ep - 1))
    live = {id(p) for g in groups[len(groups) - n:] for p in g}                   # deepest n groups
    for p in model.vit.parameters():
        p.requires_grad = id(p) in live
    return n


# ----------------------------------------------------------------------------- loop
def run_epoch(model, loader, criterion, opt, scaler, device, train):
    model.train(train)
    tot = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "n": 0, "skipped": 0}
    amp = USE_AMP and device.type == "cuda"
    bar = tqdm(loader, desc="Train" if train else "Valid", leave=False)
    for x, y in bar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)  # [B,3,S,S], [B,1,S,S]
        with torch.set_grad_enabled(train):
            with autocast(device_type=device.type, enabled=amp):
                logits = model(x)                                                # [B, 1, S, S]
            loss = criterion(logits.float(), y)                                  # loss in fp32
            if train:
                if not torch.isfinite(loss):
                    tot["skipped"] += 1
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
        d, i = dice_iou(logits.detach().float(), y)
        b = x.size(0)
        tot["loss"] += loss.item() * b; tot["dice"] += d.item() * b; tot["iou"] += i.item() * b; tot["n"] += b
        bar.set_postfix(loss=f"{loss.item():.3f}", dice=f"{d.item():.3f}")
    n = max(1, tot["n"])
    if tot["skipped"]:
        print(f"   WARNING: skipped {tot['skipped']} non-finite batches")
    return tot["loss"] / n, tot["dice"] / n, tot["iou"] / n


def main():
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    print("Device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train_ds, val_ds = get_dataset(C.TRAIN_IMG_DIR, C.ANNOTATION_JSON, C.VAL_FRACTION, C.SEED,
                                   C.IMAGE_SIZE, C.PAD_RATIO, C.BBOX_JITTER, out_dir=C.OUTPUT_DIR)
    train_loader = get_dataloader(train_ds, BATCH_SIZE, True, NUM_WORKERS)
    val_loader = get_dataloader(val_ds, BATCH_SIZE, False, NUM_WORKERS)

    model = build_model(C.IMAGE_SIZE, pretrained=True).to(device)
    groups = model.encoder_groups(N_GROUPS)
    criterion = SegLoss().to(device)
    opt = torch.optim.AdamW([
        {"params": model.decoder_params(), "lr": DEC_LR[0], "weight_decay": 1e-4},
        {"params": list(model.vit.parameters()), "lr": 0.0, "weight_decay": 1e-3},
    ])
    scaler = GradScaler("cuda", enabled=USE_AMP and device.type == "cuda")

    best, bad = -1.0, 0
    best_path = os.path.join(C.OUTPUT_DIR, "best_segmentation_model.pth")
    last_path = os.path.join(C.OUTPUT_DIR, "last_segmentation_model.pth")
    hist_path = os.path.join(C.OUTPUT_DIR, "history.csv")
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "groups", "train_loss", "train_dice", "val_loss", "val_dice", "val_iou", "dec_lr", "enc_lr"])

    for ep in range(1, EPOCHS + 1):
        n_unf = set_trainable(model, groups, ep)
        dec_lr, enc_lr = epoch_lrs(ep)
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = dec_lr, enc_lr
        print(f"\nEpoch {ep:02d}/{EPOCHS} | encoder groups unfrozen {n_unf}/{len(groups)} | dec_lr {dec_lr:.1e} enc_lr {enc_lr:.1e}")

        tr_loss, tr_dice, _ = run_epoch(model, train_loader, criterion, opt, scaler, device, True)
        va_loss, va_dice, va_iou = run_epoch(model, val_loader, criterion, opt, scaler, device, False)
        print(f"Train loss {tr_loss:.4f} dice {tr_dice:.4f} | Val loss {va_loss:.4f} dice {va_dice:.4f} iou {va_iou:.4f}")
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, n_unf, tr_loss, tr_dice, va_loss, va_dice, va_iou, dec_lr, enc_lr])

        ckpt = {"epoch": ep, "model_state_dict": model.state_dict(), "val_dice": va_dice,
                "config": {"model": "transunet", "image_size": C.IMAGE_SIZE, "pad_ratio": C.PAD_RATIO}}
        torch.save(ckpt, last_path)
        if np.isfinite(va_dice) and va_dice > best:
            best, bad = va_dice, 0
            torch.save(ckpt, best_path)
            print(f"  -> saved best (val dice {best:.4f})")
        else:
            bad += 1
            if ep > N_GROUPS // GROUPS_PER_EPOCH + 1 and bad >= PATIENCE:   # only stop once fully unfrozen
                print("Early stopping.")
                break

    print(f"\nDone. Best val Dice {best:.4f} -> {best_path}")


if __name__ == "__main__":
    main()