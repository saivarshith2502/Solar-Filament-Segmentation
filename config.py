"""Shared settings. Edit here only: dataset.py, train.py, infer.py and model.py all read this file."""
import os

DATASET_DIR = os.path.join("filament-segmentation-2026", "MAGFiLO_1.0_Kaggle_2026")
TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "train_images")
TEST_IMG_DIR = os.path.join(DATASET_DIR, "test", "test_images")
ANNOTATION_JSON = os.path.join(DATASET_DIR, "train", "MAGFiLO_1.0_Annotations_kaggle2026_train.json")

YOLO_WEIGHTS = os.path.join("Yolo Model", "best.pt")   # file, or folder searched recursively for best.pt
YOLO_IMGSZ = 1280                                      # use the imgsz your detector was trained at

SEED = 42
VAL_FRACTION = 0.10      # split by physical photo; infer.py reuses the exact same split
IMAGE_SIZE = 448         # TransUNet needs a multiple of 16 (448 -> 28x28 ViT tokens)
PAD_RATIO = 0.20         # padding around the box before cropping
BBOX_JITTER = 0.10       # train-time box noise, imitates YOLO errors at test time

RUN_NAME = f"transunet_{IMAGE_SIZE}"
OUTPUT_DIR = os.path.join("segmentation_runs", RUN_NAME)