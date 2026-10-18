"""
MAGFiLO YOLO box prediction + expanded crop cache.

Run from:
    D:\Solar Filament Segmentationv2

Install dependencies:
    pip install ultralytics opencv-python tqdm

This script:
- Loads best.pt from "Yolo Model" (searches recursively if needed).
- Uses relative paths for the dataset.
- Predicts boxes once for each training/test image.
- Expands boxes by 15% and clips them to image boundaries.
- Saves crops, a JSON lookup cache, and a box-size summary.
- Uses tqdm progress bars.
"""

import os
import json
import hashlib
import cv2
from tqdm import tqdm
from ultralytics import YOLO
import warnings
warnings.filterwarnings("ignore")


PROJECT_DIR = "."

# Checkpoint: direct path or folder searched recursively for best.pt.
BEST_PT = os.path.join("Yolo Model", "best.pt")


DATASET_DIR = os.path.join(
    "filament-segmentation-2026",
    "MAGFiLO_1.0_Kaggle_2026"
)

TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "train_images")
TEST_IMG_DIR = os.path.join(DATASET_DIR, "test", "test_images")

CACHE_DIR = "yolo_box_crop_cache"
CROPS_DIR = os.path.join(CACHE_DIR, "crops")

INFER_IMGSZ = 1024
BATCH_SIZE = 4       
CONF = 0.10
NMS_IOU = 0.50
MAX_DET = 300
EXPANSION = 0.15

DEVICE = 0
HALF = True
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# ============================================================================


def find_checkpoint(path):
    if os.path.isfile(path):
        return path

    if os.path.isdir(path):
        matches = []
        for root, _, files in os.walk(path):
            if "best.pt" in files:
                matches.append(os.path.join(root, "best.pt"))

        if matches:
            # Use the most recently modified best.pt if there are several.
            return max(matches, key=os.path.getmtime)

    raise FileNotFoundError(
        f"Could not find best.pt at/in: {path}\n"
        "Update BEST_PT to your checkpoint or its containing folder."
    )


def collect_images(folder):
    images = []
    if not os.path.isdir(folder):
        return images

    for root, _, files in os.walk(folder):
        for filename in files:
            if os.path.splitext(filename)[1].lower() in IMAGE_EXTS:
                images.append(os.path.join(root, filename))

    return sorted(images)


def unique_stem(image_path, image_root):
    relative_path = os.path.relpath(image_path, image_root)
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:8]
    stem = os.path.splitext(os.path.basename(image_path))[0]
    safe_stem = "".join(
        c if c.isalnum() or c in "-_." else "_"
        for c in stem
    )
    return f"{safe_stem}__{digest}"


def expand_box(box, image_width, image_height, expansion):
    x1, y1, x2, y2 = map(float, box)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    # expansion=0.15 adds 15% to total width/height, split across both sides.
    x1 -= width * expansion / 2.0
    x2 += width * expansion / 2.0
    y1 -= height * expansion / 2.0
    y2 += height * expansion / 2.0

    x1 = max(0, min(image_width, round(x1)))
    y1 = max(0, min(image_height, round(y1)))
    x2 = max(0, min(image_width, round(x2)))
    y2 = max(0, min(image_height, round(y2)))

    return int(x1), int(y1), int(x2), int(y2)


def main():
    print("Current working directory:", os.getcwd())

    checkpoint = find_checkpoint(BEST_PT)

    print("Checkpoint:", checkpoint)
    print("Dataset directory:", DATASET_DIR)
    print("Training image directory:", TRAIN_IMG_DIR)
    print("Test image directory:", TEST_IMG_DIR)

    if not os.path.isdir(TRAIN_IMG_DIR):
        raise FileNotFoundError(
            f"Training images not found: {TRAIN_IMG_DIR}\n"
            f"Expected under current directory: {os.getcwd()}\n"
            "Check DATASET_DIR in the CONFIG section."
        )

    if not os.path.isdir(TEST_IMG_DIR):
        raise FileNotFoundError(
            f"Test images not found: {TEST_IMG_DIR}\n"
            "Check DATASET_DIR in the CONFIG section."
        )

    train_images = collect_images(TRAIN_IMG_DIR)
    test_images = collect_images(TEST_IMG_DIR)

    sources = (
        [("train", p, TRAIN_IMG_DIR) for p in train_images]
        + [("test", p, TEST_IMG_DIR) for p in test_images]
    )

    if not sources:
        raise RuntimeError("No images found in the train/test image folders.")

    print(f"Training images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")
    print(f"Total images: {len(sources)}")
    print(f"Confidence threshold: {CONF}")
    print(f"Inference size: {INFER_IMGSZ}")
    print(f"Crop expansion: {EXPANSION:.0%}")
    print(f"Cache directory: {CACHE_DIR}")

    os.makedirs(CROPS_DIR, exist_ok=True)

    model = YOLO(checkpoint)

    cache = {
        "metadata": {
            "checkpoint": checkpoint,
            "inference_size": INFER_IMGSZ,
            "confidence_threshold": CONF,
            "nms_iou": NMS_IOU,
            "max_detections": MAX_DET,
            "expansion": EXPANSION,
            "bbox_format": "xyxy pixel coordinates in original image",
            "crop_format": "expanded and clipped xyxy pixel coordinates",
            "warning": "Predicted boxes are crop proposals, not ground-truth masks."
        },
        "images": {}
    }

    # Process batches for efficient inference; tqdm counts images.
    for start in tqdm(
        range(0, len(sources), BATCH_SIZE),
        desc="YOLO inference and crop saving",
        unit="batch"
    ):
        batch = sources[start:start + BATCH_SIZE]

        results = model.predict(
            source=[item[1] for item in batch],
            imgsz=INFER_IMGSZ,
            conf=CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            device=DEVICE,
            half=HALF,
            
        )

        for (split, image_path, image_root), result in zip(batch, results):
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"\nWARNING: unable to read image: {image_path}")
                continue

            image_height, image_width = image.shape[:2]
            stem = unique_stem(image_path, image_root)
            image_key = f"{split}/{stem}"

            crop_dir = os.path.join(CROPS_DIR, split, stem)
            os.makedirs(crop_dir, exist_ok=True)

            predictions = []

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                classes = result.boxes.cls.cpu().tolist()

                for idx, (box, score, class_id) in enumerate(
                    zip(boxes, scores, classes)
                ):
                    x1, y1, x2, y2 = map(float, box)
                    cx1, cy1, cx2, cy2 = expand_box(
                        box, image_width, image_height, EXPANSION
                    )

                    crop_path = None
                    if cx2 > cx1 and cy2 > cy1:
                        crop = image[cy1:cy2, cx1:cx2]
                        crop_path = os.path.join(
                            crop_dir, f"box_{idx:04d}.png"
                        )
                        if not cv2.imwrite(crop_path, crop):
                            raise IOError(f"Could not save crop: {crop_path}")

                    predictions.append({
                        "box_index": idx,
                        "class_id": int(class_id),
                        "confidence": float(score),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "expanded_crop_xyxy": [cx1, cy1, cx2, cy2],
                        "bbox_width": x2 - x1,
                        "bbox_height": y2 - y1,
                        "crop_width": cx2 - cx1,
                        "crop_height": cy2 - cy1,
                        "crop_path": crop_path
                    })

            cache["images"][image_key] = {
                "split": split,
                "filename": os.path.basename(image_path),
                "source_path": image_path,
                "image_width": image_width,
                "image_height": image_height,
                "num_boxes": len(predictions),
                "predictions": predictions
            }

    json_path = os.path.join(CACHE_DIR, "predicted_boxes_and_crops.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)

    all_boxes = [
        box
        for image_data in cache["images"].values()
        for box in image_data["predictions"]
    ]

    report_path = os.path.join(CACHE_DIR, "summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("YOLO BOX AND CROP SUMMARY\n")
        f.write("=" * 35 + "\n")
        f.write(f"Checkpoint: {checkpoint}\n")
        f.write(f"Images processed: {len(cache['images'])}\n")
        f.write(f"Training images found: {len(train_images)}\n")
        f.write(f"Test images found: {len(test_images)}\n")
        f.write(f"Total predicted boxes: {len(all_boxes)}\n")
        f.write(f"Expansion: {EXPANSION:.0%}\n")
        f.write(f"Confidence threshold: {CONF}\n")
        f.write(f"Inference size: {INFER_IMGSZ}\n\n")

        for field in (
            "bbox_width", "bbox_height", "crop_width", "crop_height"
        ):
            values = sorted(float(box[field]) for box in all_boxes)
            f.write(f"{field} (pixels)\n")

            if not values:
                f.write("  No detections\n\n")
                continue

            def percentile(q):
                index = round((len(values) - 1) * q)
                return values[index]

            f.write(f"  Mean:   {sum(values) / len(values):.2f}\n")
            f.write(f"  Median: {percentile(0.50):.2f}\n")
            f.write(f"  P90:    {percentile(0.90):.2f}\n")
            f.write(f"  P95:    {percentile(0.95):.2f}\n\n")

    print("\nCompleted successfully.")
    print("JSON cache:", json_path)
    print("Crop directory:", CROPS_DIR)
    print("Summary report:", report_path)
    print("Images processed:", len(cache["images"]))
    print("Predicted boxes:", len(all_boxes))


if __name__ == "__main__":
    main()
