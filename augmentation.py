"""Paired image / mask / box-prompt augmentation. Geometry hits all three; photometric hits the image only."""
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

_EXTRA = {"box_prompt": "mask"}      # treat the prompt like a mask: same geometry, nearest interpolation


def train_augment():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-180, 180),
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, p=0.75),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.5, p=0.5),
        A.Normalize(mean=(0.5,), std=(0.5,)),          # u8 [0,255] -> [-1, 1]
        ToTensorV2(),                                  # image [1,S,S]; mask / box_prompt [S,S]
    ], additional_targets=_EXTRA)


def val_augment():
    return A.Compose([A.Normalize(mean=(0.5,), std=(0.5,)), ToTensorV2()], additional_targets=_EXTRA)