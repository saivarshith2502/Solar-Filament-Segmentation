
import os
import json
import cv2
import numpy as np
from tqdm import tqdm
from pycocotools.coco import COCO


# ============================================================
# CONFIGURATION
# Run this script from your project root.
# ============================================================

DATASET_DIR = os.path.join(
    "filament-segmentation-2026",
    "MAGFiLO_1.0_Kaggle_2026",
)

TRAIN_IMG_DIR = os.path.join(
    DATASET_DIR,
    "train",
    "train_images",
)

ANNOTATION_JSON = os.path.join(
    DATASET_DIR,
    "train",
    "MAGFiLO_1.0_Annotations_kaggle2026_train.json",
)

BOX_CACHE_JSON = os.path.join(
    "yolo_box_crop_cache",
    "predicted_boxes_and_crops.json",
)

# Must match IMAGE_SIZE in train.py and dataset.py.
OUTPUT_SIZE = 384

MIN_CONFIDENCE = 0.10

OUTPUT_DIR = os.path.join(
    "yolo_box_crop_cache",
    f"processed_crops_{OUTPUT_SIZE}",
)

IMAGES_OUT_DIR = os.path.join(
    OUTPUT_DIR,
    "images",
)

MASKS_OUT_DIR = os.path.join(
    OUTPUT_DIR,
    "masks",
)

MANIFEST_PATH = os.path.join(
    OUTPUT_DIR,
    "metadata.json",
)

# False: reuse a completed cache.
# True: regenerate all cached crops.
FORCE_REBUILD = False

IMAGE_EXTS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
)


# ============================================================
# COCO MASK PROCESSING
# ============================================================

def make_merged_mask(coco, image_ids, height, width):
    """
    Merge all COCO annotations belonging to the same physical image
    into one binary foreground mask.
    """

    height = int(height)
    width = int(width)

    merged = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    for image_id in image_ids:

        annotation_ids = coco.getAnnIds(
            imgIds=[image_id]
        )

        annotations = coco.loadAnns(
            annotation_ids
        )

        for annotation in annotations:

            mask = coco.annToMask(annotation)

            merged = np.maximum(
                merged,
                mask.astype(np.uint8),
            )

    return merged


# ============================================================
# MAIN CACHE PREPARATION
# ============================================================

def main():

    # --------------------------------------------------------
    # Reuse an existing completed cache.
    # --------------------------------------------------------

    if (
        os.path.isfile(MANIFEST_PATH)
        and not FORCE_REBUILD
    ):
        with open(
            MANIFEST_PATH,
            "r",
            encoding="utf-8",
        ) as f:
            manifest = json.load(f)

        if (
            manifest.get("output_size") == OUTPUT_SIZE
            and manifest.get("min_confidence") == MIN_CONFIDENCE
        ):
            print("Processed crop cache already exists.")
            print(f"Cache directory: {OUTPUT_DIR}")
            print(
                "Cached crops:",
                len(manifest.get("samples", [])),
            )
            print("Reusing existing cache.")
            print("Set FORCE_REBUILD = True to regenerate.")
            return

        print("Existing cache configuration differs.")
        print("Rebuilding the cache.")

    # --------------------------------------------------------
    # Validate input paths.
    # --------------------------------------------------------

    required_paths = [
        ("Training images", TRAIN_IMG_DIR),
        ("COCO annotations", ANNOTATION_JSON),
        ("YOLO box cache", BOX_CACHE_JSON),
    ]

    for name, path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} not found:\n{path}"
            )

    os.makedirs(IMAGES_OUT_DIR, exist_ok=True)
    os.makedirs(MASKS_OUT_DIR, exist_ok=True)

    # Remove old crop PNGs before rebuilding, avoiding stale files.
    if FORCE_REBUILD:
        for directory in (IMAGES_OUT_DIR, MASKS_OUT_DIR):
            for filename in os.listdir(directory):
                if filename.lower().endswith(".png"):
                    os.remove(
                        os.path.join(directory, filename)
                    )

    # --------------------------------------------------------
    # Load cached YOLO predictions.
    # No YOLO inference is performed here.
    # --------------------------------------------------------

    with open(
        BOX_CACHE_JSON,
        "r",
        encoding="utf-8",
    ) as f:
        box_cache = json.load(f)

    entries_by_filename = {}

    for cache_key, entry in box_cache["images"].items():

        if entry.get("split") != "train":
            continue

        filename = entry["filename"]

        entries_by_filename.setdefault(
            filename,
            [],
        ).append(
            (cache_key, entry)
        )

    print(
        "Physical images in YOLO cache:",
        len(entries_by_filename),
    )

    # --------------------------------------------------------
    # Index source image paths.
    # --------------------------------------------------------

    image_paths = {}

    for root, _, filenames in os.walk(TRAIN_IMG_DIR):

        for filename in filenames:

            if filename.lower().endswith(IMAGE_EXTS):

                if filename in image_paths:
                    raise ValueError(
                        f"Duplicate image basename: {filename}. "
                        "The cache currently matches images by filename."
                    )

                image_paths[filename] = os.path.join(
                    root,
                    filename,
                )

    # --------------------------------------------------------
    # Load COCO annotation index once for this preparation run.
    # --------------------------------------------------------

    coco = COCO(ANNOTATION_JSON)

    records_by_filename = {}

    for image_id, info in coco.imgs.items():

        filename = os.path.basename(
            info["file_name"]
        )

        records_by_filename.setdefault(
            filename,
            [],
        ).append(image_id)

    # --------------------------------------------------------
    # Statistics.
    # --------------------------------------------------------

    stats = {
        "physical_images_in_cache": len(
            entries_by_filename
        ),
        "images_missing_on_disk": 0,
        "images_missing_annotations": 0,
        "images_unreadable": 0,
        "boxes_below_confidence": 0,
        "invalid_boxes": 0,
        "empty_masks_skipped": 0,
        "saved_crops": 0,
    }

    samples = []
    crop_counter = 0

    # --------------------------------------------------------
    # Process each physical image once.
    # --------------------------------------------------------

    for filename, entries in tqdm(
        entries_by_filename.items(),
        desc="Preparing crop cache",
        unit="image",
    ):

        image_path = image_paths.get(filename)

        if image_path is None:
            stats["images_missing_on_disk"] += 1
            continue

        image_ids = records_by_filename.get(
            filename,
            [],
        )

        if not image_ids:
            stats["images_missing_annotations"] += 1
            continue

        # Load original grayscale image once.
        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            stats["images_unreadable"] += 1
            continue

        height, width = image.shape[:2]

        # Decode and merge annotation masks once per image.
        first_info = coco.imgs[image_ids[0]]

        merged_mask = make_merged_mask(
            coco,
            image_ids,
            first_info.get("height", height),
            first_info.get("width", width),
        )

        if merged_mask.shape != (height, width):
            merged_mask = cv2.resize(
                merged_mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )

        # ----------------------------------------------------
        # Generate crops from existing predicted boxes.
        # ----------------------------------------------------

        for cache_key, entry in entries:

            predictions = entry.get(
                "predictions",
                [],
            )

            for prediction in predictions:

                confidence = float(
                    prediction.get("confidence", 0.0)
                )

                if confidence < MIN_CONFIDENCE:
                    stats["boxes_below_confidence"] += 1
                    continue

                try:
                    x1, y1, x2, y2 = map(
                        int,
                        prediction["expanded_crop_xyxy"],
                    )
                except (KeyError, TypeError, ValueError):
                    stats["invalid_boxes"] += 1
                    continue

                if x2 <= x1 or y2 <= y1:
                    stats["invalid_boxes"] += 1
                    continue

                # Make a square crop centered on the expanded box.
                side = max(
                    x2 - x1,
                    y2 - y1,
                )

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                sx1 = cx - side // 2
                sy1 = cy - side // 2

                sx2 = sx1 + side
                sy2 = sy1 + side

                crop_image = np.zeros(
                    (side, side),
                    dtype=np.uint8,
                )

                crop_mask = np.zeros(
                    (side, side),
                    dtype=np.uint8,
                )

                # Clip the source region to image boundaries.
                ix1 = max(0, sx1)
                iy1 = max(0, sy1)
                ix2 = min(width, sx2)
                iy2 = min(height, sy2)

                if ix2 <= ix1 or iy2 <= iy1:
                    stats["invalid_boxes"] += 1
                    continue

                # Destination offsets account for padding.
                dx1 = ix1 - sx1
                dy1 = iy1 - sy1

                dx2 = dx1 + (ix2 - ix1)
                dy2 = dy1 + (iy2 - iy1)

                crop_image[dy1:dy2, dx1:dx2] = (
                    image[iy1:iy2, ix1:ix2]
                )

                crop_mask[dy1:dy2, dx1:dx2] = (
                    merged_mask[iy1:iy2, ix1:ix2]
                )

                # Match the current dataset's foreground-only policy.
                if crop_mask.max() == 0:
                    stats["empty_masks_skipped"] += 1
                    continue

                # Resize once. The dataset will not resize again.
                crop_image = cv2.resize(
                    crop_image,
                    (OUTPUT_SIZE, OUTPUT_SIZE),
                    interpolation=cv2.INTER_AREA,
                )

                crop_mask = cv2.resize(
                    crop_mask,
                    (OUTPUT_SIZE, OUTPUT_SIZE),
                    interpolation=cv2.INTER_NEAREST,
                )

                crop_mask = (
                    crop_mask > 0
                ).astype(np.uint8)

                # Stable crop names for disk storage.
                crop_counter += 1
                crop_id = f"crop_{crop_counter:07d}"

                image_filename = crop_id + ".png"
                mask_filename = crop_id + ".png"

                image_path_out = os.path.join(
                    IMAGES_OUT_DIR,
                    image_filename,
                )

                mask_path_out = os.path.join(
                    MASKS_OUT_DIR,
                    mask_filename,
                )

                if not cv2.imwrite(
                    image_path_out,
                    crop_image,
                ):
                    raise IOError(
                        f"Could not save: {image_path_out}"
                    )

                if not cv2.imwrite(
                    mask_path_out,
                    crop_mask * 255,
                ):
                    raise IOError(
                        f"Could not save: {mask_path_out}"
                    )

                samples.append({
                    "filename": filename,
                    "source_path": image_path,
                    "cache_key": cache_key,
                    "box_index": prediction.get("box_index"),
                    "confidence": confidence,
                    "image_relpath": os.path.join(
                        "images",
                        image_filename,
                    ),
                    "mask_relpath": os.path.join(
                        "masks",
                        mask_filename,
                    ),
                })

    # --------------------------------------------------------
    # Save manifest last, so it represents a completed cache.
    # --------------------------------------------------------

    stats["saved_crops"] = len(samples)

    manifest = {
        "version": 1,
        "output_size": OUTPUT_SIZE,
        "min_confidence": MIN_CONFIDENCE,
        "source_box_cache": BOX_CACHE_JSON,
        "source_annotations": ANNOTATION_JSON,
        "samples": samples,
        "stats": stats,
    }

    temporary_path = MANIFEST_PATH + ".tmp"

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
        )

    os.replace(
        temporary_path,
        MANIFEST_PATH,
    )

    print("\nCrop cache preparation complete.")
    print(f"Cache directory: {OUTPUT_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")

    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
