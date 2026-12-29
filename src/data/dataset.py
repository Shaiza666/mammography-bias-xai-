"""PyTorch dataset for paired CC/MLO breasts.

Each item is one breast with its CC and MLO views, the breast-level malignancy label and the
density group. Lesion masks are loaded only when ``load_masks=True`` (evaluation, XAI and
counterfactual experiments); they are never used during classification training or cropping.

Author: Shaiza Asghar
"""
from __future__ import annotations

import os

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocess import cache_key, preprocess_image, preprocess_mask

# Process-level in-memory cache of preprocessed views. Each entry stores the image as float16 and the
# breast mask as bool, so the full 1,320-view CBIS-DDSM cohort needs well under 1 GB of RAM and every
# epoch after the first avoids re-reading cache files from disk. DataLoader workers forked from the
# main process inherit the cache.
_MEM_CACHE: dict = {}


def clear_memory_cache() -> None:
    """Drop all in-memory cached views."""
    _MEM_CACHE.clear()

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def split_paths(value) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [p for p in str(value).split(";") if p and p.lower() != "nan"]


class PairedMammogramDataset(Dataset):
    def __init__(self, cohort: pd.DataFrame, split: Optional[str], preprocess_cfg: dict,
                 cache_dir: Optional[str] = None, train: bool = False, augment_cfg: Optional[dict] = None,
                 load_masks: bool = False):
        df = cohort if split is None else cohort[cohort["split"] == split]
        self.df = df.reset_index(drop=True)
        self.cfg = preprocess_cfg
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.train = train
        self.aug = augment_cfg or {}
        self.load_masks = load_masks
        self.in_memory = bool(preprocess_cfg.get("in_memory_cache", True))

    def __len__(self) -> int:
        return len(self.df)

    def _load_view(self, path: str, side: str):
        key = cache_key(path, side, self.cfg)
        if self.in_memory and key in _MEM_CACHE:
            img16, breast, tf_dict = _MEM_CACHE[key]
            return img16.astype(np.float32), breast, dict(tf_dict)
        img = breast = tf_dict = None
        if self.cache_dir:
            f = self.cache_dir / f"{key}.npz"
            if f.exists():
                try:
                    with np.load(f, allow_pickle=True) as z:
                        img, breast, tf_dict = z["image"], z["breast"].astype(bool), z["tf"].item()
                except Exception:  # partially written cache file: rebuild it below
                    img = None
        if img is None:
            img, breast, tf = preprocess_image(path, side, self.cfg)
            tf_dict = tf.to_dict()
            if self.cache_dir:
                # Uncompressed .npz: several times faster to write and to read than the compressed format.
                tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
                np.savez(tmp, image=img, breast=breast.astype(np.uint8), tf=np.array(tf_dict, dtype=object))
                os.replace(tmp, f)
        img = np.asarray(img, dtype=np.float32)
        breast = np.asarray(breast, dtype=bool)
        if self.in_memory:
            _MEM_CACHE[key] = (img.astype(np.float16), breast, dict(tf_dict))
        return img, breast, dict(tf_dict)

    def get_masks(self, idx: int):
        row = self.df.iloc[idx]
        out = {}
        for view in ("cc", "mlo"):
            _, _, tf = self._load_view(row[f"{view}_image"], row["side"])
            from src.data.preprocess import Transform
            tf_obj = Transform(**{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in tf.items()}) \
                if isinstance(tf, dict) else tf
            m = preprocess_mask(split_paths(row.get(f"{view}_masks")), row[f"{view}_image"], tf_obj)
            out[view] = m
        return out

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        cc, cc_b, _ = self._load_view(row["cc_image"], row["side"])
        mlo, mlo_b, _ = self._load_view(row["mlo_image"], row["side"])
        cc = torch.from_numpy(np.ascontiguousarray(cc)).float()[None]
        mlo = torch.from_numpy(np.ascontiguousarray(mlo)).float()[None]
        cc_b = torch.from_numpy(np.ascontiguousarray(cc_b)).bool()[None]
        mlo_b = torch.from_numpy(np.ascontiguousarray(mlo_b)).bool()[None]

        if self.train:
            cc, mlo, cc_b, mlo_b = self._augment(cc, mlo, cc_b, mlo_b)

        item = {
            "cc": cc.repeat(3, 1, 1),
            "mlo": mlo.repeat(3, 1, 1),
            "cc_breast": cc_b,
            "mlo_breast": mlo_b,
            "label": torch.tensor(float(row["label"])),
            "density_group": torch.tensor(int(row["density_group"])),
            "index": idx,
        }
        if self.load_masks:
            masks = self.get_masks(idx)
            for view in ("cc", "mlo"):
                m = masks[view]
                if m is None:
                    m = np.zeros(tuple(cc.shape[-2:]), dtype=np.uint8)
                    item[f"{view}_has_mask"] = False
                else:
                    item[f"{view}_has_mask"] = bool(m.sum() > 0)
                item[f"{view}_mask"] = torch.from_numpy(np.ascontiguousarray(m)).bool()[None]
        return item

    def _augment(self, cc, mlo, cc_b, mlo_b):
        import torchvision.transforms.functional as TF
        from torchvision.transforms import InterpolationMode

        if torch.rand(1).item() < self.aug.get("horizontal_flip_prob", 0.0):
            cc, mlo = torch.flip(cc, [2]), torch.flip(mlo, [2])
            cc_b, mlo_b = torch.flip(cc_b, [2]), torch.flip(mlo_b, [2])
        deg = float(self.aug.get("rotation_degrees", 0.0))
        if deg > 0:
            angle = float((torch.rand(1).item() * 2 - 1) * deg)
            cc = TF.rotate(cc, angle, interpolation=InterpolationMode.BILINEAR)
            mlo = TF.rotate(mlo, angle, interpolation=InterpolationMode.BILINEAR)
            cc_b = TF.rotate(cc_b.float(), angle, interpolation=InterpolationMode.NEAREST).bool()
            mlo_b = TF.rotate(mlo_b.float(), angle, interpolation=InterpolationMode.NEAREST).bool()
        jit = float(self.aug.get("intensity_jitter", 0.0))
        if jit > 0:
            scale = 1.0 + float((torch.rand(1).item() * 2 - 1) * jit)
            shift = float((torch.rand(1).item() * 2 - 1) * jit)
            cc = torch.where(cc_b, cc * scale + shift, cc)
            mlo = torch.where(mlo_b, mlo * scale + shift, mlo)
        return cc, mlo, cc_b, mlo_b
