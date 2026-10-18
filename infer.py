"""Inference and validation for YOLO-box -> prompt-conditioned segmentation.

Usage:
    python infer.py val   # PQ validation sweep; saves best_thresholds.json
    python infer.py test  # creates submission.csv using saved thresholds
"""

import itertools
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from torch.amp import autocast
from tqdm import tqdm
from ultralytics import YOLO

import config as C
from dataset import crop_with_prompt, split_photos
from model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONF_MIN = 0.20  # YOLO proposes boxes once; validation thresholds are applied afterwards.
RETRY_CONF = 0.15  # Fallback threshold when no box passes the selected confidence threshold.
CONF_GRID = (0.15, 0.20, 0.25, 0.30)
MASK_GRID = (0.50,)
MIN_VIS_GRID = (0.0, 0.5, 0.7)
MIN_SCORE_GRID = (0.0, 0.6, 0.8)
MIN_COMPONENT = 25  # Remove speckles smaller than this many pixels.
SEG_BATCH = 8
TTA_FLIPS = ([], [-1])  # Identity + horizontal flip. Use ([], [-2], [-1], [-1, -2]) for 4-way TTA.
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def find_checkpoint(path):
    """Accept either a checkpoint file or a directory containing best.pt."""
    if os.path.isfile(path):
        return path
    hits = [os.path.join(root, "best.pt") for root, _, files in os.walk(path) if "best.pt" in files]
    if not hits:
        raise FileNotFoundError(f"best.pt not found at/in {path}")
    return max(hits, key=os.path.getmtime)


def load_models():
    checkpoint_path = os.path.join(C.OUTPUT_DIR, "best_segmentation_model.pth")
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model = build_model(ckpt["config"]["image_size"], pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Segmenter: epoch {ckpt['epoch']}, val dice {ckpt['val_dice']:.4f}")
    return YOLO(find_checkpoint(C.YOLO_WEIGHTS)), model.eval()


@torch.no_grad()
def segment(model, crops, prompts):
    """Return probability maps [N, S, S], averaged over configured flip TTA."""
    if not crops:
        return np.empty((0, C.IMAGE_SIZE, C.IMAGE_SIZE), dtype=np.float32)

    xs = []
    for crop, prompt in zip(crops, prompts):
        im = (crop.astype(np.float32) / 255.0 - 0.5) / 0.5  # Match A.Normalize(0.5, 0.5).
        xs.append(np.stack([im, im, prompt.astype(np.float32)]))  # [3, S, S]
    x = torch.from_numpy(np.stack(xs))  # [N, 3, S, S]

    outputs = []
    for i in range(0, len(x), SEG_BATCH):
        xb = x[i : i + SEG_BATCH].to(DEVICE, non_blocking=True)
        accumulated = None
        for flip_dims in TTA_FLIPS:
            model_input = xb.flip(flip_dims) if flip_dims else xb
            with autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                probabilities = torch.sigmoid(model(model_input).float())
            if flip_dims:
                probabilities = probabilities.flip(flip_dims)
            accumulated = probabilities if accumulated is None else accumulated + probabilities
        outputs.append((accumulated / len(TTA_FLIPS))[:, 0].cpu().numpy())
    return np.concatenate(outputs, axis=0)


def propose(yolo, model, path):
    """Run detector and segmenter once per photo; return image shape and proposals."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 3:
        image = image[..., 0]
    height, width = image.shape

    result = yolo.predict(
        path,
        imgsz=C.YOLO_IMGSZ,
        conf=CONF_MIN,
        iou=0.5,
        max_det=300,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return (height, width), []

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    order = np.argsort(-confidences)
    boxes, confidences = boxes[order], confidences[order]

    crops, prompts, metadata = [], [], []
    for box, confidence in zip(boxes, confidences):
        if box[2] - box[0] <= 1 or box[3] - box[1] <= 1:
            continue
        crop_result = crop_with_prompt(image, box, C.PAD_RATIO, C.IMAGE_SIZE)
        if crop_result is None:
            continue
        crops.append(crop_result[0])
        prompts.append(crop_result[1])
        metadata.append({"conf": float(confidence), "win": crop_result[2]})

    if not crops:
        return (height, width), []

    for proposal, probability in zip(metadata, segment(model, crops, prompts)):
        proposal["prob"] = np.round(probability * 255).astype(np.uint8)
    return (height, width), metadata


def assemble(shape, props, conf_thr, mask_thr, min_vis=0.0, min_score=0.0):
    """Assemble non-overlapping instance masks from confidence-ordered proposals.

    min_vis:
        Minimum fraction of an instance's thresholded foreground that must remain
        visible after higher-confidence masks have claimed their pixels.
    min_score:
        Minimum mean predicted probability over the thresholded foreground.
    """
    height, width = shape
    selected = [p for p in props if p["conf"] >= conf_thr]
    if not selected:
        selected = [p for p in props if p["conf"] >= RETRY_CONF]

    occupied = np.zeros((height, width), dtype=bool)
    masks = []
    for proposal in selected:  # Proposals are confidence-sorted in propose().
        x1, y1, x2, y2 = map(int, proposal["win"])
        if x2 <= x1 or y2 <= y1:
            continue

        prob = cv2.resize(
            proposal["prob"].astype(np.float32) / 255.0,
            (x2 - x1, y2 - y1),
            interpolation=cv2.INTER_LINEAR,
        )
        binary = (prob > mask_thr).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n_labels > 1:
            keep = np.zeros(n_labels, dtype=bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_COMPONENT
            binary = keep[labels].astype(np.uint8)

        foreground = binary.astype(bool)
        if not foreground.any() or float(prob[foreground].mean()) < min_score:
            continue

        visible = foreground & ~occupied[y1:y2, x1:x2]
        if visible.sum() < max(1.0, min_vis * foreground.sum()):
            continue

        instance_mask = np.zeros((height, width), dtype=np.uint8)
        instance_mask[y1:y2, x1:x2] = visible.astype(np.uint8)
        occupied[y1:y2, x1:x2] |= visible
        masks.append(instance_mask)

    return masks


def to_rle(mask):
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))


def pq_counts(gt_rles, pred_rles, thr=0.5):
    """Return (sum of matched IoUs, TP, FP, FN) for one annotator record."""
    n_gt, n_pred = len(gt_rles), len(pred_rles)
    if n_gt == 0:
        return 0.0, 0, n_pred, 0
    if n_pred == 0:
        return 0.0, 0, 0, n_gt

    iou = np.asarray(mask_utils.iou(pred_rles, gt_rles, [0] * n_gt)).T  # [n_gt, n_pred]
    matched = iou > thr
    # Assembled predictions are mutually disjoint, and standard GT instance masks
    # should be disjoint; IoU > 0.5 therefore gives unambiguous pairwise matches.
    tp = int(matched.sum())
    fp = int((matched.sum(axis=0) == 0).sum())
    fn = int((matched.sum(axis=1) == 0).sum())
    return float(iou[matched].sum()), tp, fp, fn


def run_val():
    coco = COCO(C.ANNOTATION_JSON)
    _, val_ids = split_photos(coco, C.VAL_FRACTION, C.SEED)
    by_photo = {}
    for image_id in val_ids:
        gt_rles = [coco.annToRLE(annotation) for annotation in coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))]
        by_photo.setdefault(coco.imgs[image_id]["file_name"], []).append(gt_rles)

    yolo, model = load_models()
    cache = {
        name: propose(yolo, model, os.path.join(C.TRAIN_IMG_DIR, name))
        for name in tqdm(by_photo, desc="YOLO + segmenter")
    }

    results = []
    parameter_grid = itertools.product(CONF_GRID, MASK_GRID, MIN_VIS_GRID, MIN_SCORE_GRID)
    for conf_thr, mask_thr, min_vis, min_score in parameter_grid:
        totals = np.zeros(4, dtype=np.float64)
        for name, gt_lists in by_photo.items():
            shape, proposals = cache[name]
            predictions = [to_rle(mask) for mask in assemble(
                shape, proposals, conf_thr, mask_thr, min_vis, min_score
            )]
            for gt_rles in gt_lists:
                totals += pq_counts(gt_rles, predictions)

        sum_iou, tp, fp, fn = totals
        denominator = tp + 0.5 * fp + 0.5 * fn
        dq = tp / denominator if denominator else 0.0
        sq = sum_iou / tp if tp else 0.0
        results.append({
            "pq": dq * sq,
            "dq": dq,
            "sq": sq,
            "conf": conf_thr,
            "mask_thr": mask_thr,
            "min_vis": min_vis,
            "min_score": min_score,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        })

    df = pd.DataFrame(results).sort_values("pq", ascending=False)
    print("\nValidation threshold sweep:\n")
    print(df.round(4).to_string(index=False))
    best = df.iloc[0]
    threshold_path = os.path.join(C.OUTPUT_DIR, "best_thresholds.json")
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    with open(threshold_path, "w", encoding="utf-8") as file:
        json.dump({
            "conf": float(best.conf),
            "mask_thr": float(best.mask_thr),
            "min_vis": float(best.min_vis),
            "min_score": float(best.min_score),
            "val_pq": float(best.pq),
        }, file, indent=2)
    print(
        f"\nBest: PQ {best.pq:.4f} (DQ {best.dq:.4f}, SQ {best.sq:.4f}) "
        f"at conf={best.conf}, mask={best.mask_thr}, "
        f"min_vis={best.min_vis}, min_score={best.min_score}"
    )
    print(f"Saved thresholds to: {threshold_path}")


def run_test():
    threshold_path = os.path.join(C.OUTPUT_DIR, "best_thresholds.json")
    default_thresholds = {"conf": 0.30, "mask_thr": 0.50, "min_vis": 0.0, "min_score": 0.0}
    if os.path.exists(threshold_path):
        with open(threshold_path, "r", encoding="utf-8") as file:
            thresholds = {**default_thresholds, **json.load(file)}
    else:
        thresholds = default_thresholds
    print("Inference thresholds:", thresholds)

    yolo, model = load_models()
    paths = sorted(path for path in Path(C.TEST_IMG_DIR).rglob("*") if path.suffix.lower() in IMG_EXTS)
    rows, empty_images = [], 0
    for path in tqdm(paths, desc="Test"):
        shape, proposals = propose(yolo, model, str(path))
        masks = assemble(
            shape,
            proposals,
            thresholds["conf"],
            thresholds["mask_thr"],
            thresholds.get("min_vis", 0.0),
            thresholds.get("min_score", 0.0),
        )
        empty_images += int(not masks)
        rows.extend([
            {
                "filament_id": f"{path.stem}_{index}",
                "segmentation_rle": to_rle(mask)["counts"].decode("utf-8"),
            }
            for index, mask in enumerate(masks, start=1)
        ])

    submission = pd.DataFrame(rows, columns=["filament_id", "segmentation_rle"])
    assert submission["filament_id"].is_unique, "Duplicate filament_id values found."
    assert submission["segmentation_rle"].notna().all(), "Missing RLE predictions found."
    output_path = os.path.join(C.OUTPUT_DIR, "submission.csv")
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(
        f"Saved {len(submission)} filaments from {len(paths)} images "
        f"({empty_images} images with no prediction) -> {output_path}"
    )


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "val"
    if command == "val":
        run_val()
    elif command == "test":
        run_test()
    else:
        raise SystemExit("Usage: python infer.py [val|test]")
