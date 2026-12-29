"""Counterfactual and shortcut-learning experiments.

1. Lesion occlusion vs size-matched random non-lesion breast-tissue occlusion (control). Occluded
   pixels are filled with the mean intensity of the breast tissue (and, as a second control, with a
   Gaussian-blurred version of the image). The change in malignancy probability is measured.
2. Border and acquisition-artifact removal: a strip along the image borders is set to background and
   small bright marker-like components outside the breast are removed; prediction consistency is
   measured.
3. Single-view drop: for multi-view models, CC or MLO is removed and the probability shift recorded.
4. "Right for the wrong reason" candidates: correctly classified test breasts whose attribution
   puts little positive energy inside the lesion and/or whose prediction barely changes when the
   lesion is occluded.

Limitations: occlusions introduce out-of-distribution inputs; a small change after lesion occlusion
may reflect redundancy between views or surrounding tissue rather than shortcut use, and a large
change after control occlusion may reflect sensitivity to the occlusion itself. Results should be
read together with the attribution metrics.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from src.data.dataset import PairedMammogramDataset
from src.eval.metrics import parse_run_name, select_threshold
from src.train import load_trained_model
from src.utils import ensure_dir, get_device, load_config, resolve_path
from src.xai.explainability import GradCAM, score_attribution


def _prob(model, cc, mlo, view_mask=None) -> float:
    with torch.no_grad():
        return float(torch.sigmoid(model(cc, mlo, view_mask)["logits"])[0])


def fill_region(img: torch.Tensor, region: np.ndarray, breast: np.ndarray, mode: str = "mean") -> torch.Tensor:
    out = img.clone()
    reg = torch.from_numpy(region.astype(bool)).to(img.device)
    if mode == "blur":
        arr = img[0].cpu().numpy()
        blurred = ndimage.gaussian_filter(arr, sigma=max(2.0, arr.shape[0] / 32))
        fill = torch.from_numpy(blurred).to(img.device)
        for c in range(out.shape[0]):
            out[c][reg] = fill[reg]
    else:
        b = breast.astype(bool)
        mean_val = float(img[0].cpu().numpy()[b].mean()) if b.any() else 0.0
        for c in range(out.shape[0]):
            out[c][reg] = mean_val
    return out


def random_tissue_region(lesion: np.ndarray, breast: np.ndarray, rng: np.random.RandomState,
                        attempts: int = 50) -> Optional[np.ndarray]:
    """Place a copy of the lesion shape at a random breast location that does not overlap the lesion."""
    ys, xs = np.where(lesion)
    if ys.size == 0:
        return None
    h, w = lesion.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    shape = lesion[y0:y1, x0:x1]
    sh, sw = shape.shape
    if sh >= h or sw >= w:
        return None
    for _ in range(attempts):
        ry = rng.randint(0, h - sh + 1)
        rx = rng.randint(0, w - sw + 1)
        cand = np.zeros_like(lesion, dtype=bool)
        cand[ry:ry + sh, rx:rx + sw] = shape
        if (cand & lesion).any():
            continue
        if (cand & breast).sum() < 0.8 * cand.sum():
            continue
        return cand
    return None


def remove_borders_and_artifacts(img: torch.Tensor, breast: np.ndarray, border_fraction: float = 0.03) -> torch.Tensor:
    """Zero a border strip and remove small components outside the main breast region."""
    out = img.clone()
    _, h, w = out.shape
    b = max(1, int(round(border_fraction * min(h, w))))
    out[:, :b, :] = 0
    out[:, -b:, :] = 0
    out[:, :, :b] = 0
    out[:, :, -b:] = 0
    # artifacts: foreground pixels not connected to the main breast component
    arr = out[0].cpu().numpy()
    fg = arr > (arr.min() + 0.05 * (arr.max() - arr.min() + 1e-6))
    labels, n = ndimage.label(fg)
    if n > 1:
        sizes = ndimage.sum(fg, labels, index=np.arange(1, n + 1))
        main = int(np.argmax(sizes)) + 1
        artifacts = (labels != main) & (labels != 0)
        if artifacts.any():
            a = torch.from_numpy(artifacts).to(out.device)
            for c in range(out.shape[0]):
                out[c][a] = 0
    return out


def run_counterfactuals_for_model(model, ds: PairedMammogramDataset, device, threshold: float, cfg_cf: dict,
                                 xai_scores: Optional[pd.DataFrame] = None, seed: int = 0,
                                 max_samples: Optional[int] = None) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    cam = GradCAM(model)
    rows = []
    n = len(ds) if max_samples is None else min(max_samples, len(ds))
    n_ctrl = int(cfg_cf.get("random_controls", 3))
    try:
        for i in range(n):
            item = ds[i]
            row = ds.df.iloc[i]
            cc = item["cc"][None].to(device)
            mlo = item["mlo"][None].to(device)
            p0 = _prob(model, cc, mlo)
            rec = {"patient_id": row["patient_id"], "breast_id": row["breast_id"], "y_true": int(row["label"]),
                   "y_prob": p0, "density_group": int(row["density_group"]),
                   "density_group_name": row["density_group_name"]}
            cams = cam(cc, mlo)

            lesion_drops, ctrl_drops, lesion_drops_blur = [], [], []
            energy_vals = []
            for view in ("cc", "mlo"):
                if view not in cams:
                    continue
                lesion = item[f"{view}_mask"][0].numpy().astype(bool)
                breast = item[f"{view}_breast"][0].numpy().astype(bool)
                if not item.get(f"{view}_has_mask", False) or lesion.sum() == 0:
                    continue
                energy_vals.append(score_attribution(cams[view], lesion, breast)["lesion_energy"])
                dil = ndimage.binary_dilation(lesion, iterations=2)
                for mode, store in (("mean", lesion_drops), ("blur", lesion_drops_blur)):
                    cc_o = fill_region(cc[0], dil, breast, mode)[None] if view == "cc" else cc
                    mlo_o = fill_region(mlo[0], dil, breast, mode)[None] if view == "mlo" else mlo
                    store.append(p0 - _prob(model, cc_o, mlo_o))
                for _ in range(n_ctrl):
                    reg = random_tissue_region(dil, breast, rng)
                    if reg is None:
                        continue
                    cc_o = fill_region(cc[0], reg, breast, "mean")[None] if view == "cc" else cc
                    mlo_o = fill_region(mlo[0], reg, breast, "mean")[None] if view == "mlo" else mlo
                    ctrl_drops.append(p0 - _prob(model, cc_o, mlo_o))
            rec["lesion_occlusion_drop"] = float(np.mean(lesion_drops)) if lesion_drops else np.nan
            rec["lesion_occlusion_drop_blur"] = float(np.mean(lesion_drops_blur)) if lesion_drops_blur else np.nan
            rec["control_occlusion_drop"] = float(np.mean(ctrl_drops)) if ctrl_drops else np.nan
            rec["lesion_minus_control_drop"] = rec["lesion_occlusion_drop"] - rec["control_occlusion_drop"]
            rec["gradcam_lesion_energy"] = float(np.mean(energy_vals)) if energy_vals else np.nan

            # border / artifact removal
            bf = float(cfg_cf.get("border_fraction", 0.03))
            cc_b = remove_borders_and_artifacts(cc[0], item["cc_breast"][0].numpy(), bf)[None]
            mlo_b = remove_borders_and_artifacts(mlo[0], item["mlo_breast"][0].numpy(), bf)[None]
            if not model.multiview and model.view == "cc":
                mlo_b = mlo
            if not model.multiview and model.view == "mlo":
                cc_b = cc
            rec["border_removed_prob"] = _prob(model, cc_b, mlo_b)
            rec["border_removal_abs_change"] = abs(rec["border_removed_prob"] - p0)
            rec["border_removal_pred_changed"] = bool((rec["border_removed_prob"] >= threshold) != (p0 >= threshold))

            # single-view drop (multi-view models only)
            if model.multiview:
                vm_cc = torch.tensor([[0.0, 1.0]], device=device)  # drop CC -> keep MLO
                vm_mlo = torch.tensor([[1.0, 0.0]], device=device)
                rec["drop_cc_prob"] = _prob(model, cc, mlo, vm_cc)
                rec["drop_mlo_prob"] = _prob(model, cc, mlo, vm_mlo)
                rec["drop_cc_abs_change"] = abs(rec["drop_cc_prob"] - p0)
                rec["drop_mlo_abs_change"] = abs(rec["drop_mlo_prob"] - p0)
            rows.append(rec)
    finally:
        cam.close()
    df = pd.DataFrame(rows)
    df["pred"] = (df["y_prob"] >= threshold).astype(int)
    df["correct"] = df["pred"] == df["y_true"]
    q = float(cfg_cf.get("wrong_reason_energy_quantile", 0.25))
    valid = df["gradcam_lesion_energy"].notna()
    e_thr = df.loc[valid, "gradcam_lesion_energy"].quantile(q) if valid.any() else np.nan
    d_thr = df.loc[valid, "lesion_minus_control_drop"].quantile(q) if valid.any() else np.nan
    df["right_for_wrong_reason"] = (
        df["correct"] & valid
        & ((df["gradcam_lesion_energy"] <= e_thr) | (df["lesion_minus_control_drop"] <= min(d_thr, 0.0)))
    )
    return df


def summarize_counterfactuals(df: pd.DataFrame) -> dict:
    def m(col):
        return float(df[col].mean()) if col in df.columns and df[col].notna().any() else float("nan")

    out = {
        "n": int(len(df)),
        "lesion_occlusion_drop": m("lesion_occlusion_drop"),
        "lesion_occlusion_drop_blur": m("lesion_occlusion_drop_blur"),
        "control_occlusion_drop": m("control_occlusion_drop"),
        "lesion_minus_control_drop": m("lesion_minus_control_drop"),
        "border_removal_abs_change": m("border_removal_abs_change"),
        "border_removal_pred_change_rate": m("border_removal_pred_changed"),
        "n_right_for_wrong_reason": int(df["right_for_wrong_reason"].sum()),
    }
    if "drop_cc_abs_change" in df.columns:
        out["drop_cc_abs_change"] = m("drop_cc_abs_change")
        out["drop_mlo_abs_change"] = m("drop_mlo_abs_change")
    for dens in ("low", "high"):
        sub = df[df["density_group_name"] == dens]
        out[f"lesion_minus_control_drop_{dens}"] = float(sub["lesion_minus_control_drop"].mean()) if len(sub) else float("nan")
    return out


def run_counterfactuals(cfg: dict, cohort_csv, output_dir, seed: Optional[int] = None,
                        models: Optional[List[str]] = None, device_pref: str = "auto",
                        max_samples: Optional[int] = None) -> pd.DataFrame:
    output_dir = Path(output_dir)
    cdir = ensure_dir(output_dir / "counterfactuals")
    device = get_device(device_pref)
    cohort = pd.read_csv(cohort_csv)
    pcfg = cfg["preprocess"]
    cache_dir = resolve_path(pcfg["cache_dir"]) if cfg["data"].get("cache_preprocessed", True) else None
    ds = PairedMammogramDataset(cohort, "test", pcfg, cache_dir, train=False, load_masks=True)
    seed = seed if seed is not None else cfg["seeds"][0]
    models = models or ["A", "B", "C", "D"]
    summaries = []
    for mname in models:
        rd = output_dir / "runs" / f"{mname}_erm_seed{seed}"
        if not (rd / "best.pt").exists():
            print(f"skip {rd.name}: no checkpoint")
            continue
        model, _ = load_trained_model(rd, device)
        val = pd.read_csv(rd / "preds_val.csv")
        thr = select_threshold(val["y_true"].to_numpy(), val["y_prob"].to_numpy(), cfg["eval"]["target_sensitivity"])
        df = run_counterfactuals_for_model(model, ds, device, thr, cfg.get("counterfactual", {}), seed=seed,
                                           max_samples=max_samples)
        df.insert(0, "model", mname)
        df["threshold"] = thr
        df.to_csv(cdir / f"counterfactuals_{mname}_seed{seed}.csv", index=False)
        wrong = df[df["right_for_wrong_reason"]].sort_values("gradcam_lesion_energy")
        wrong.to_csv(cdir / f"right_for_wrong_reason_{mname}_seed{seed}.csv", index=False)
        summaries.append({"model": mname, "seed": seed, "threshold": thr, **summarize_counterfactuals(df)})
    s = pd.DataFrame(summaries)
    s.to_csv(cdir / "counterfactual_summary.csv", index=False)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterfactual and shortcut experiments")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = resolve_path(args.cohort) if args.cohort else resolve_path(cfg["data"]["processed_dir"]) / "paired_cohort.csv"
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    s = run_counterfactuals(cfg, cohort, out, args.seed, args.models, args.device)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
