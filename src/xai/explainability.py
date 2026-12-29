"""Quantitative explainability: Grad-CAM and Integrated Gradients evaluated against lesion masks.

Both methods are implemented in plain PyTorch and work without extra packages. Captum can be used
for Integrated Gradients with ``--ig-backend captum`` if it is installed.

Metrics (per view, per breast with a non-empty lesion mask):
* Pointing game accuracy: 1 if the pixel with maximal attribution lies inside the lesion mask.
* Positive attribution energy inside the lesion: sum of positive attribution inside the mask
  divided by the total positive attribution.
* IoU: overlap between the thresholded explanation (pixels above a percentile of the attribution
  inside the breast region) and the lesion mask.

Attributions are computed with respect to the malignancy logit. Lesion masks are used only for
scoring, never for training or cropping. Results are summarised by view (CC vs MLO) and by density
group (low vs high). For Model D the view attention weights are compared with the attribution
quality of each view.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.dataset import PairedMammogramDataset
from src.eval.metrics import df_to_markdown, parse_run_name
from src.models.architectures import MODEL_VIEWS
from src.train import load_trained_model
from src.utils import ensure_dir, get_device, load_config, resolve_path


class GradCAM:
    """Grad-CAM for a chosen convolutional layer; returns a map per view for multi-view models."""

    def __init__(self, model):
        self.model = model
        self.activations: List[torch.Tensor] = []
        self.gradients: List[torch.Tensor] = []
        self.handles = []
        layer = model.backbone.cam_layer
        self.handles.append(layer.register_forward_hook(self._fwd))
        self.handles.append(layer.register_full_backward_hook(self._bwd))

    def _fwd(self, module, inp, out):
        self.activations.append(out)

    def _bwd(self, module, grad_in, grad_out):
        self.gradients.append(grad_out[0])

    def close(self):
        for h in self.handles:
            h.remove()

    def __call__(self, cc: torch.Tensor, mlo: torch.Tensor) -> Dict[str, np.ndarray]:
        self.activations.clear()
        self.gradients.clear()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(cc, mlo)
            out["logits"].sum().backward()
        # hooks fire in forward order: for multi-view models first CC then MLO
        views = [self.model.view] if not self.model.multiview else ["cc", "mlo"]
        maps = {}
        for i, view in enumerate(views):
            act = self.activations[i]
            grad = self.gradients[i]
            w = grad.mean(dim=(2, 3), keepdim=True)
            signed = (w * act).sum(dim=1, keepdim=True)
            cam = F.relu(signed)
            if float(cam.detach().max()) <= 0:
                # The ReLU map is empty when the evidence for the malignancy logit is net negative
                # (common for untrained or weakly trained models). Fall back to the magnitude of the
                # class-discriminative map so that localisation can still be scored.
                cam = signed.abs()
            size = cc.shape[-2:]
            cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
            maps[view] = cam[0, 0].detach().cpu().numpy()
        return maps


def integrated_gradients(model, cc: torch.Tensor, mlo: torch.Tensor, steps: int = 32,
                         backend: str = "torch") -> Dict[str, np.ndarray]:
    """Integrated Gradients from a zero baseline; attribution summed over channels (absolute)."""
    views = [model.view] if not model.multiview else ["cc", "mlo"]
    if backend == "captum":
        try:
            from captum.attr import IntegratedGradients as CaptumIG

            def fwd(a, b):
                return model(a, b)["logits"]

            ig = CaptumIG(fwd)
            attrs = ig.attribute((cc, mlo), baselines=(torch.zeros_like(cc), torch.zeros_like(mlo)), n_steps=steps)
            res = {}
            for view, a in zip(("cc", "mlo"), attrs):
                if view in views:
                    res[view] = a[0].abs().sum(0).detach().cpu().numpy()
            return res
        except ImportError:
            pass
    base_cc, base_mlo = torch.zeros_like(cc), torch.zeros_like(mlo)
    total_cc, total_mlo = torch.zeros_like(cc), torch.zeros_like(mlo)
    for k in range(1, steps + 1):
        alpha = k / steps
        x_cc = (base_cc + alpha * (cc - base_cc)).clone().requires_grad_(True)
        x_mlo = (base_mlo + alpha * (mlo - base_mlo)).clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(x_cc, x_mlo)["logits"].sum()
            g_cc, g_mlo = torch.autograd.grad(logit, [x_cc, x_mlo], allow_unused=True)
        if g_cc is not None:
            total_cc += g_cc.detach()
        if g_mlo is not None:
            total_mlo += g_mlo.detach()
    attr_cc = (cc - base_cc) * total_cc / steps
    attr_mlo = (mlo - base_mlo) * total_mlo / steps
    res = {}
    if "cc" in views:
        res["cc"] = attr_cc[0].abs().sum(0).cpu().numpy()
    if "mlo" in views:
        res["mlo"] = attr_mlo[0].abs().sum(0).cpu().numpy()
    return res


def normalize_map(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def score_attribution(attr: np.ndarray, lesion: np.ndarray, breast: np.ndarray, iou_percentile: float = 95.0) -> Dict[str, float]:
    attr = np.asarray(attr, dtype=np.float64)
    lesion = lesion.astype(bool)
    breast = breast.astype(bool) | lesion
    pos = np.clip(attr, 0, None)
    if pos.sum() <= 0:
        pos = normalize_map(attr)
    masked = np.where(breast, attr, -np.inf)
    peak = np.unravel_index(int(np.argmax(masked)), attr.shape)
    pointing = float(lesion[peak])
    energy = float(pos[lesion].sum() / pos.sum()) if pos.sum() > 0 else 0.0
    inside = attr[breast]
    thr = np.percentile(inside, iou_percentile) if inside.size else np.inf
    expl = (attr >= thr) & breast & (attr > 0)
    union = (expl | lesion).sum()
    iou = float((expl & lesion).sum() / union) if union > 0 else 0.0
    lesion_fraction = float(lesion.sum() / max(1, breast.sum()))
    return {"pointing_game": pointing, "lesion_energy": energy, "iou": iou,
            "random_pointing_baseline": lesion_fraction, "lesion_fraction": lesion_fraction}


def explain_dataset(model, ds: PairedMammogramDataset, device, ig_steps: int = 32, iou_percentile: float = 95.0,
                    ig_backend: str = "torch", max_samples: Optional[int] = None, keep_maps: bool = False):
    cam = GradCAM(model)
    rows, maps_store = [], {}
    n = len(ds) if max_samples is None else min(max_samples, len(ds))
    try:
        for i in range(n):
            item = ds[i]
            row = ds.df.iloc[i]
            cc = item["cc"][None].to(device)
            mlo = item["mlo"][None].to(device)
            with torch.no_grad():
                out = model(cc, mlo)
                prob = float(torch.sigmoid(out["logits"])[0])
                att = out["attention"][0].cpu().numpy() if out["attention"] is not None else None
            cams = cam(cc, mlo)
            igs = integrated_gradients(model, cc, mlo, ig_steps, ig_backend)
            for view in cams:
                lesion = item[f"{view}_mask"][0].numpy()
                breast = item[f"{view}_breast"][0].numpy()
                has_mask = bool(item.get(f"{view}_has_mask", False))
                base = {"patient_id": row["patient_id"], "breast_id": row["breast_id"], "view": view.upper(),
                        "y_true": int(row["label"]), "y_prob": prob, "density_group": int(row["density_group"]),
                        "density_group_name": row["density_group_name"], "has_mask": has_mask}
                if att is not None:
                    base["attn_cc"], base["attn_mlo"] = float(att[0]), float(att[1])
                for method, m in (("gradcam", cams[view]), ("integrated_gradients", igs[view])):
                    rec = dict(base, method=method)
                    if has_mask:
                        rec.update(score_attribution(m, lesion, breast, iou_percentile))
                    rows.append(rec)
                    if keep_maps:
                        maps_store[(row["breast_id"], view, method)] = m
    finally:
        cam.close()
    return pd.DataFrame(rows), maps_store


def summarize_xai(df: pd.DataFrame) -> pd.DataFrame:
    scored = df[df["has_mask"]]
    recs = []
    for method in sorted(scored["method"].unique()):
        for view in ["CC", "MLO", "all"]:
            for dens in ["low", "high", "all"]:
                sub = scored[scored["method"] == method]
                if view != "all":
                    sub = sub[sub["view"] == view]
                if dens != "all":
                    sub = sub[sub["density_group_name"] == dens]
                if len(sub) == 0:
                    continue
                recs.append({"method": method, "view": view, "density_group": dens, "n": len(sub),
                             "pointing_game": sub["pointing_game"].mean(),
                             "lesion_energy": sub["lesion_energy"].mean(),
                             "iou": sub["iou"].mean(),
                             "random_pointing_baseline": sub["random_pointing_baseline"].mean()})
    return pd.DataFrame(recs)


def run_xai(cfg: dict, cohort_csv, output_dir, seed: Optional[int] = None, models: Optional[List[str]] = None,
            ig_backend: str = "torch", device_pref: str = "auto", max_samples: Optional[int] = None) -> pd.DataFrame:
    output_dir = Path(output_dir)
    xdir = ensure_dir(output_dir / "xai")
    device = get_device(device_pref)
    cohort = pd.read_csv(cohort_csv)
    pcfg = cfg["preprocess"]
    cache_dir = resolve_path(pcfg["cache_dir"]) if cfg["data"].get("cache_preprocessed", True) else None
    ds = PairedMammogramDataset(cohort, "test", pcfg, cache_dir, train=False, load_masks=True)
    seed = seed if seed is not None else cfg["seeds"][0]
    models = models or cfg["xai"].get("models", ["A", "B", "C", "D"])
    summaries = []
    for m in models:
        rd = output_dir / "runs" / f"{m}_erm_seed{seed}"
        if not (rd / "best.pt").exists():
            print(f"skip {rd.name}: no checkpoint")
            continue
        model, _ = load_trained_model(rd, device)
        df, _ = explain_dataset(model, ds, device, cfg["xai"].get("ig_steps", 32),
                                cfg["xai"].get("iou_threshold_percentile", 95), ig_backend, max_samples)
        df.insert(0, "model", m)
        df.to_csv(xdir / f"xai_scores_{m}_seed{seed}.csv", index=False)
        s = summarize_xai(df)
        s.insert(0, "model", m)
        summaries.append(s)
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    summary.to_csv(xdir / "xai_summary.csv", index=False)
    md = ["# Quantitative explainability (test set)", "", "Author: Shaiza Asghar", "",
          df_to_markdown(summary.round(3)) if len(summary) else "no results", ""]
    # Model D attention analysis
    att_rows = []
    for d in sorted((output_dir / "runs").iterdir()):
        info = parse_run_name(d.name)
        if info and info["model"] == "D" and (d / "preds_test.csv").exists():
            p = pd.read_csv(d / "preds_test.csv")
            if "attn_cc" in p.columns:
                for dens in ["low", "high", "all"]:
                    sub = p if dens == "all" else p[p["density_group_name"] == dens]
                    att_rows.append({"run": d.name, "density_group": dens, "mean_attn_cc": sub["attn_cc"].mean(),
                                     "mean_attn_mlo": sub["attn_mlo"].mean(),
                                     "share_cc_dominant": float((sub["attn_cc"] > 0.5).mean())})
    if att_rows:
        att = pd.DataFrame(att_rows)
        att.to_csv(xdir / "model_d_attention_summary.csv", index=False)
        md += ["## Model D view attention weights", "", df_to_markdown(att.round(3)), ""]
    (xdir / "xai_summary.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Grad-CAM and Integrated Gradients evaluation")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--ig-backend", default="torch", choices=["torch", "captum"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = resolve_path(args.cohort) if args.cohort else resolve_path(cfg["data"]["processed_dir"]) / "paired_cohort.csv"
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    s = run_xai(cfg, cohort, out, args.seed, args.models, args.ig_backend, args.device)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
