"""Deterministic mammogram preprocessing.

Pipeline (identical for every image):
1. Load the image (DICOM via pydicom when available, otherwise PNG/JPEG via Pillow) as float32 grayscale.
2. Background removal: Otsu threshold on a downsampled copy, morphological opening/closing,
   largest connected component = breast mask, crop to the breast bounding box (small margin).
   Bright scanner border strips along the image edges are excluded first.
   The crop is derived from the image itself; lesion masks are never used.
3. Orientation standardisation: the chest-wall side is inferred from the image itself (the half
   that contains more breast tissue) and images with the chest wall on the right are flipped
   horizontally, so that the chest wall is on the left for every image. In CBIS-DDSM the stored
   laterality does not reliably indicate the chest-wall side (some left breasts are stored with
   the chest wall on the right and vice versa, and the CC and MLO views of one breast can even be
   stored facing opposite ways), so the side metadata is only recorded, not used for the flip.
   If the tissue distribution is ambiguous, the side metadata is used as a fallback.
4. Resize to a fixed size (bilinear).
5. Intensity normalisation: percentile clipping followed by z-score (breast pixels) or min-max.

The geometric parameters of steps 2-4 are stored in a ``Transform`` object so that exactly the
same crop, flip and resize can be applied to lesion masks for evaluation / XAI / counterfactuals.

Author: Shaiza Asghar
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


# --------------------------------------------------------------------------- loading
def load_image(path) -> np.ndarray:
    """Load a DICOM, PNG or JPEG image as a 2-D float32 array."""
    path = Path(path)
    if path.is_dir():
        cands = sorted(p for p in path.iterdir() if p.suffix.lower() in {".dcm", ".png", ".jpg", ".jpeg"})
        if not cands:
            raise FileNotFoundError(f"No image found in directory {path}")
        path = cands[0]
    if path.suffix.lower() == ".dcm":
        try:
            import pydicom
        except ImportError as e:  # pragma: no cover
            raise ImportError("Reading DICOM files requires pydicom: pip install pydicom") from e
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            arr = arr.max() - arr
        return arr
    with Image.open(path) as im:
        if im.mode not in ("L", "I", "I;16", "F"):
            im = im.convert("L")
        arr = np.asarray(im).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def load_mask_candidates(paths: Sequence[str], ref_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Pick the ROI mask among candidate files.

    CBIS-DDSM ROI series contain the binary mask and sometimes a cropped image. The mask is the
    candidate with the same size as the full mammogram and the most nearly binary intensities;
    candidates of a different size are ignored. Multiple abnormality masks are unioned.
    """
    masks = []
    groups: dict = {}
    for p in paths:
        if not p:
            continue
        try:
            arr = load_image(p)
        except Exception:
            continue
        groups.setdefault(arr.shape, []).append(arr)
    cands = groups.get(tuple(ref_shape))
    if not cands:
        # fall back to candidates that can be resized to the reference shape (same aspect ratio)
        best = None
        for shape, arrs in groups.items():
            if abs(shape[0] / shape[1] - ref_shape[0] / ref_shape[1]) < 0.02:
                if best is None or shape[0] * shape[1] > best[0][0] * best[0][1]:
                    best = (shape, arrs)
        if best is None:
            return None
        cands = [
            np.asarray(Image.fromarray(a).resize((ref_shape[1], ref_shape[0]), Image.NEAREST)) for a in best[1]
        ]
    for arr in cands:
        mx = float(arr.max())
        if mx <= 0:
            continue
        norm = arr / mx
        binary_fraction = float(((norm < 0.1) | (norm > 0.9)).mean())
        masks.append((binary_fraction, norm > 0.5))
    if not masks:
        return None
    # keep candidates that look like masks (highly binary); if none, take the most binary one
    binary = [m for bf, m in masks if bf > 0.98]
    if not binary:
        binary = [max(masks, key=lambda t: t[0])[1]]
    out = np.zeros(ref_shape, dtype=bool)
    for m in binary:
        out |= m
    return out.astype(np.uint8)


# --------------------------------------------------------------------------- breast mask
def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    sum_total = (hist * centers).sum()
    w_b = 0.0
    sum_b = 0.0
    best_var = -1.0
    thr = centers[0]
    for i in range(bins):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += hist[i] * centers[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var = var
            thr = centers[i]
    return float(thr)


def border_strip_mask(small: np.ndarray, white_level: float = 0.92, frac: float = 0.5,
                     max_frac: float = 0.08) -> np.ndarray:
    """Detect bright scanner border strips that run along the image edges.

    Many CBIS-DDSM JPEG mammograms contain saturated white strips along one or more edges.
    Such a strip is often connected to the breast at the chest wall, so the largest connected
    component would otherwise include it and the crop would keep the strip. Starting from each
    edge, consecutive rows/columns of which more than ``frac`` of the pixels are nearly white
    (>= ``white_level`` of the maximum) are marked, up to ``max_frac`` of the image size.
    """
    h, w = small.shape
    art = np.zeros((h, w), dtype=bool)
    hi = float(small.max())
    if hi <= 0:
        return art
    white = small >= white_level * hi
    lim_r = max(1, int(max_frac * h))
    lim_c = max(1, int(max_frac * w))
    k = 0
    while k < lim_r and white[k].mean() > frac:
        k += 1
    art[:k] = True
    k = 0
    while k < lim_r and white[h - 1 - k].mean() > frac:
        k += 1
    if k:
        art[h - k:] = True
    k = 0
    while k < lim_c and white[:, k].mean() > frac:
        k += 1
    art[:, :k] = True
    k = 0
    while k < lim_c and white[:, w - 1 - k].mean() > frac:
        k += 1
    if k:
        art[:, w - k:] = True
    return art


def breast_mask(img: np.ndarray, min_fraction: float = 0.05, max_side: int = 512) -> np.ndarray:
    """Binary breast mask from Otsu thresholding + morphology + largest connected component.

    Bright scanner border strips along the image edges are excluded before thresholding.
    """
    h, w = img.shape
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        small = np.asarray(
            Image.fromarray(img).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        ).astype(np.float32)
    else:
        small = img.astype(np.float32)
    art = border_strip_mask(small)
    if art.any():
        small = small.copy()
        small[art] = small.min()
    rng = float(small.max() - small.min())
    if rng <= 0:
        return np.ones_like(img, dtype=bool)
    norm = (small - small.min()) / rng
    thr = otsu_threshold(norm.ravel())
    # background is typically near zero; guard against Otsu landing too high
    fg = norm > max(thr * 0.5, 0.02)
    fg &= ~art
    fg = ndimage.binary_opening(fg, iterations=2)
    fg = ndimage.binary_closing(fg, iterations=3)
    labels, n = ndimage.label(fg)
    if n == 0:
        return np.ones_like(img, dtype=bool)
    sizes = ndimage.sum(fg, labels, index=np.arange(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    m = labels == largest
    m = ndimage.binary_fill_holes(m)
    if scale < 1.0:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
    if m.mean() < min_fraction:
        return np.ones_like(img, dtype=bool)
    return m


# --------------------------------------------------------------------------- transform
@dataclass
class Transform:
    orig_shape: Tuple[int, int]
    bbox: Tuple[int, int, int, int]  # r0, r1, c0, c1 (r1/c1 exclusive)
    flip: bool
    out_size: Tuple[int, int]  # height, width
    side: str
    side_source: str

    def to_dict(self) -> dict:
        return asdict(self)


def infer_side(mask: np.ndarray) -> str:
    """Side of the image that holds the chest wall: the half with more breast tissue."""
    w = mask.shape[1]
    left = mask[:, : w // 2].sum()
    right = mask[:, w // 2:].sum()
    return "L" if left >= right else "R"


def chest_wall_side(mask: np.ndarray, side: Optional[str], ambiguity: float = 0.10) -> Tuple[str, str]:
    """Decide on which image side the chest wall lies.

    Returns ("L" or "R", source). The decision is based on which half of the breast mask holds
    more tissue. Only if the two halves are nearly equal (relative difference below
    ``ambiguity``) and the side metadata is valid, the metadata is used (right breast -> chest
    wall on the right).
    """
    w = mask.shape[1]
    left = float(mask[:, : w // 2].sum())
    right = float(mask[:, w // 2:].sum())
    total = left + right
    if total > 0 and abs(left - right) / total >= ambiguity:
        return ("L" if left > right else "R"), "inferred_from_tissue"
    if side in ("L", "R"):
        return side, "metadata_fallback"
    return ("L" if left >= right else "R"), "inferred_from_tissue"


def compute_transform(img: np.ndarray, side: Optional[str], out_size: Tuple[int, int], margin: float = 0.02,
                      min_fraction: float = 0.05) -> Tuple[Transform, np.ndarray]:
    mask = breast_mask(img, min_fraction=min_fraction)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    h, w = img.shape
    if rows.size == 0 or cols.size == 0:
        r0, r1, c0, c1 = 0, h, 0, w
    else:
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        mr = int(round((r1 - r0) * margin))
        mc = int(round((c1 - c0) * margin))
        r0, r1 = max(0, r0 - mr), min(h, r1 + mr)
        c0, c1 = max(0, c0 - mc), min(w, c1 + mc)
    chest_side, side_source = chest_wall_side(mask, side)
    flip = chest_side == "R"
    return Transform(tuple(img.shape), (r0, r1, c0, c1), flip, tuple(out_size),
                     side if side in ("L", "R") else chest_side, side_source), mask


def apply_geometric(arr: np.ndarray, tf: Transform, nearest: bool = False) -> np.ndarray:
    r0, r1, c0, c1 = tf.bbox
    out = arr[r0:r1, c0:c1]
    if tf.flip:
        out = out[:, ::-1]
    resample = Image.NEAREST if nearest else Image.BILINEAR
    oh, ow = tf.out_size
    if nearest:
        im = Image.fromarray((out > 0).astype(np.uint8) * 255).resize((ow, oh), resample)
        return (np.asarray(im) > 127).astype(np.uint8)
    im = Image.fromarray(out.astype(np.float32), mode="F").resize((ow, oh), resample)
    return np.asarray(im).astype(np.float32)


def normalize_intensity(img: np.ndarray, breast: np.ndarray, low_p: float = 0.5, high_p: float = 99.5,
                        method: str = "zscore") -> np.ndarray:
    ref = img[breast] if breast.any() else img.ravel()
    lo, hi = np.percentile(ref, [low_p, high_p])
    if hi <= lo:
        hi = lo + 1e-6
    x = np.clip(img, lo, hi)
    if method == "minmax":
        x = (x - lo) / (hi - lo)
    else:
        b = x[breast] if breast.any() else x.ravel()
        mu, sd = float(b.mean()), float(b.std())
        x = (x - mu) / (sd + 1e-6)
    x = np.where(breast, x, 0.0 if method != "minmax" else 0.0)
    return x.astype(np.float32)


def preprocess_image(path, side: Optional[str], cfg: dict) -> Tuple[np.ndarray, np.ndarray, Transform]:
    """Return (normalised image, breast mask, transform) at the configured output size."""
    img = load_image(path)
    out_size = tuple(cfg.get("image_size", [512, 384]))
    tf, _ = compute_transform(img, side, out_size, cfg.get("crop_margin", 0.02), cfg.get("min_breast_fraction", 0.05))
    geo = apply_geometric(img, tf, nearest=False)
    breast = apply_geometric(breast_mask(img, cfg.get("min_breast_fraction", 0.05)).astype(np.uint8), tf, nearest=True).astype(bool)
    norm = normalize_intensity(geo, breast, cfg.get("low_percentile", 0.5), cfg.get("high_percentile", 99.5),
                               cfg.get("normalization", "zscore"))
    return norm, breast, tf


def preprocess_mask(mask_paths: Sequence[str], image_path, tf: Transform) -> Optional[np.ndarray]:
    """Load lesion mask candidates and apply the stored geometric transform (evaluation only)."""
    if not mask_paths:
        return None
    ref = load_image(image_path).shape
    m = load_mask_candidates(mask_paths, ref)
    if m is None:
        return None
    return apply_geometric(m, tf, nearest=True)


def cache_key(path, side, cfg: dict) -> str:
    s = f"{path}|{side}|{cfg.get('image_size')}|{cfg.get('low_percentile')}|{cfg.get('high_percentile')}|" \
        f"{cfg.get('normalization')}|{cfg.get('crop_margin')}|v2"
    return hashlib.md5(s.encode()).hexdigest()
