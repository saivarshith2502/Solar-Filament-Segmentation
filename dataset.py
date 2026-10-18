"""
Instance-level, box-prompted filament crops (one sample = one annotated filament of one annotator record).

    sample x [3, S, S] = [H-alpha, H-alpha, box prompt]     y [1, S, S] = that filament's mask only
Crops are cut on the fly from the full image with 20% padding and optional box jitter, stretched to S x S.
`crop_with_prompt` is shared with infer.py so training and inference see identical inputs.

    python dataset.py     # writes dataset_preview.png (top: train w/ aug+jitter, bottom: val)
"""
import os
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from augmentation import train_augment, val_augment


def split_photos(coco, val_fraction=0.15, seed=42):
    """Split by physical photo (file_name), so every annotator record of a photo stays together.
    Returns (train_ids, val_ids): COCO image ids."""
    by_photo = {}
    for iid, info in coco.imgs.items():
        by_photo.setdefault(info["file_name"], []).append(iid)
    tr, va = train_test_split(sorted(by_photo), test_size=val_fraction, random_state=seed, shuffle=True)
    return [i for p in tr for i in by_photo[p]], [i for p in va for i in by_photo[p]]


def crop_with_prompt(img, box, pad_ratio, size, mask=None):
    """Padded box crop stretched to [size, size] + rectangular box-prompt channel.

    img [H, W] u8, box (x1, y1, x2, y2) pixels, mask [H, W] u8 | None.
    Returns crop [S, S] u8, prompt [S, S] u8, window (cx1, cy1, cx2, cy2), mask crop [S, S] u8 | None.
    """
    H, W = img.shape
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    cx1, cy1 = max(0, int(round(x1 - pw))), max(0, int(round(y1 - ph)))
    cx2, cy2 = min(W, int(round(x2 + pw))), min(H, int(round(y2 + ph)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    h, w = cy2 - cy1, cx2 - cx1
    prompt = np.zeros((h, w), np.uint8)                                          # [h, w]
    prompt[max(0, int(round(y1 - cy1))):min(h, int(round(y2 - cy1))),
           max(0, int(round(x1 - cx1))):min(w, int(round(x2 - cx1)))] = 1
    sz = (size, size)
    crop = cv2.resize(img[cy1:cy2, cx1:cx2], sz, interpolation=cv2.INTER_LINEAR)  # [S, S]
    prompt = cv2.resize(prompt, sz, interpolation=cv2.INTER_NEAREST)              # [S, S]
    m = None if mask is None else cv2.resize(mask[cy1:cy2, cx1:cx2], sz, interpolation=cv2.INTER_NEAREST)
    return crop, prompt, (cx1, cy1, cx2, cy2), m


class FilamentInstanceDataset(Dataset):
    def __init__(self, coco, image_dir, image_ids, size=448, pad_ratio=0.20, jitter=0.0,
                 transform=None, cache_size=128):
        self.dir, self.size, self.pad, self.jitter, self.t = image_dir, size, pad_ratio, jitter, transform
        self.items = []                                   # (file_name, bbox xywh, RLE); coco itself is not kept
        for iid in image_ids:
            for ann in coco.loadAnns(coco.getAnnIds(imgIds=[iid])):
                if ann["bbox"][2] >= 2 and ann["bbox"][3] >= 2:
                    self.items.append((coco.imgs[iid]["file_name"], ann["bbox"], coco.annToRLE(ann)))
        self._cache, self._cap = OrderedDict(), cache_size   # small LRU of full images (4 MB each)

    def __len__(self):
        return len(self.items)

    def _image(self, name):
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            path = os.path.join(self.dir, os.path.basename(name))
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)                             # [H, W]
        if img is None:
            raise FileNotFoundError(path)
        self._cache[name] = img
        if len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return img

    def __getitem__(self, idx):
        name, (x, y, w, h), rle = self.items[idx]
        img = self._image(name)                                                  # [H, W] u8
        H, W = img.shape
        mask = mask_utils.decode(rle)                                            # [H, W] u8, this filament only
        if mask.shape != img.shape:
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        if self.jitter > 0:                                                      # simulate imperfect YOLO boxes
            dx, dy, dw, dh = np.random.uniform(-self.jitter, self.jitter, 4)
            x, y, w, h = x + dx * w, y + dy * h, w * (1 + dw), h * (1 + dh)
        w, h = max(2.0, w), max(2.0, h)
        x, y = min(max(0.0, x), W - 1.0), min(max(0.0, y), H - 1.0)
        crop, prompt, _, m = crop_with_prompt(img, (x, y, x + w, y + h), self.pad, self.size, mask)
        out = self.t(image=crop[..., None], mask=m, box_prompt=prompt)
        im = out["image"].float()                                                # [1, S, S]
        inp = torch.cat([im, im, out["box_prompt"].float()[None]], 0)            # [3, S, S]
        return inp, out["mask"].float()[None]                                    # [3, S, S], [1, S, S]


def get_dataset(image_dir, annotation_json, val_fraction=0.15, seed=42, size=448,
                pad_ratio=0.20, jitter=0.10, out_dir=None):
    coco = COCO(annotation_json)
    train_ids, val_ids = split_photos(coco, val_fraction, seed)
    train_ds = FilamentInstanceDataset(coco, image_dir, train_ids, size, pad_ratio, jitter, train_augment())
    val_ds = FilamentInstanceDataset(coco, image_dir, val_ids, size, pad_ratio, 0.0, val_augment())
    if out_dir:                                                                  # record the split
        os.makedirs(out_dir, exist_ok=True)
        for tag, ids in (("train", train_ids), ("val", val_ids)):
            names = sorted({coco.imgs[i]["file_name"] for i in ids})
            pd.DataFrame({"filename": names}).to_csv(os.path.join(out_dir, f"{tag}_images.csv"), index=False)
    print(f"Photos  train/val: {len({coco.imgs[i]['file_name'] for i in train_ids})}/"
          f"{len({coco.imgs[i]['file_name'] for i in val_ids})} | filament crops train/val: {len(train_ds)}/{len(val_ds)}")
    return train_ds, val_ds


def get_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0, pin_memory=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=pin_memory and torch.cuda.is_available(),
                      persistent_workers=num_workers > 0, drop_last=False)


if __name__ == "__main__":
    import config as C
    train_ds, val_ds = get_dataset(C.TRAIN_IMG_DIR, C.ANNOTATION_JSON, C.VAL_FRACTION, C.SEED,
                                   C.IMAGE_SIZE, C.PAD_RATIO, C.BBOX_JITTER)
    x, y = train_ds[0]
    print("x", tuple(x.shape), f"range [{x[:2].min():.2f}, {x[:2].max():.2f}]", "| prompt frac", f"{x[2].mean():.2f}",
          "| y", tuple(y.shape), "mask frac", f"{y.mean():.3f}")
    rows = []
    for ds in (train_ds, val_ds):
        tiles = []
        for i in np.random.RandomState(0).choice(len(ds), 6, replace=False):
            x, y = ds[int(i)]
            im = ((x[0].numpy() * 0.5 + 0.5) * 255).clip(0, 255)
            vis = np.stack([im] * 3, -1)                                         # [S, S, 3] BGR
            vis[x[2].numpy() > 0.5, 2] += 40                                     # prompt -> red tint
            vis[y[0].numpy() > 0.5, 1] += 90                                     # GT mask -> green
            tiles.append(cv2.resize(vis.clip(0, 255).astype(np.uint8), (224, 224)))
        rows.append(np.hstack(tiles))
    cv2.imwrite("dataset_preview.png", np.vstack(rows))
    print("wrote dataset_preview.png")