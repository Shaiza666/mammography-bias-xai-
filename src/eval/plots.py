"""Publication-quality figures.

* Calibration reliability curves (overall, low-density, high-density) per model.
* Subgroup performance and fairness plots with 95% CI error bars.
* Mitigation trade-off plot: density-probe AUROC vs worst-group performance / equal opportunity gap.
* Qualitative Grad-CAM / Integrated Gradients overlays with lesion-mask contours, including
  "right for the wrong reason" examples.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval.metrics import parse_run_name  # noqa: E402
from src.models.architectures import MODEL_NAMES  # noqa: E402
from src.utils import ensure_dir, load_config, resolve_path  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
COLORS = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868", "D": "#C44E52"}


def reliability_curve(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def plot_calibration(tables_dir: Path, fig_dir: Path, n_bins: int = 10) -> Optional[Path]:
    files = sorted(tables_dir.glob("pooled_preds_test_*_erm.csv"))
    if not files:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for f in files:
        model = f.stem.replace("pooled_preds_test_", "").replace("_erm", "")
        df = pd.read_csv(f)
        for ax, dens, title in zip(axes, [None, "low", "high"], ["Overall", "Low density (1-2)", "High density (3-4)"]):
            sub = df if dens is None else df[df["density_group_name"] == dens]
            if len(sub) == 0:
                continue
            xs, ys = reliability_curve(sub["y_true"].to_numpy(), sub["y_prob"].to_numpy(), n_bins)
            ax.plot(xs, ys, marker="o", ms=4, color=COLORS.get(model), label=f"{model}: {MODEL_NAMES.get(model, model)}")
            ax.set_title(title)
    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        ax.set_xlabel("Mean predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Observed fraction malignant")
    axes[-1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Calibration reliability curves (seed-averaged test predictions)")
    fig.tight_layout()
    out = fig_dir / "calibration_reliability.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _err(df, key):
    v = df[key].to_numpy(dtype=float)
    lo = df[f"{key}_ci_low"].to_numpy(dtype=float)
    hi = df[f"{key}_ci_high"].to_numpy(dtype=float)
    return v, np.vstack([np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)])


def plot_subgroups(tables_dir: Path, fig_dir: Path) -> Optional[Path]:
    f = tables_dir / "metrics_pooled_bootstrap.csv"
    if not f.exists():
        return None
    pooled = pd.read_csv(f)
    pooled = pooled[pooled["strategy"] == "erm"].sort_values("model")
    if pooled.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(pooled))
    w = 0.26
    for ax, metric, title in zip(axes, ["auroc", "sensitivity", "ece"],
                                 ["AUROC", "Sensitivity at 85%-sensitivity threshold", "Expected calibration error"]):
        for j, (dens, color) in enumerate((("overall", "#4C72B0"), ("low", "#55A868"), ("high", "#C44E52"))):
            v, e = _err(pooled, f"{dens}_{metric}")
            ax.bar(x + (j - 1) * w, v, w, yerr=e, capsize=3, color=color, label=dens)
        ax.set_xticks(x)
        ax.set_xticklabels(pooled["model"])
        ax.set_title(title)
        ax.set_xlabel("Model")
    axes[0].legend(title="subset", fontsize=8)
    fig.suptitle("Subgroup performance on the test set (95% patient-level bootstrap CI)")
    fig.tight_layout()
    out = fig_dir / "subgroup_performance.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for j, (key, label, color) in enumerate((("eo_gap", "Equal opportunity gap", "#8172B3"),
                                             ("worst_group_auroc", "Worst-group AUROC", "#CCB974"),
                                             ("worst_group_acc", "Worst-group accuracy", "#64B5CD"))):
        v, e = _err(pooled, key)
        ax.bar(x + (j - 1) * w, v, w, yerr=e, capsize=3, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n{MODEL_NAMES.get(m, '')}" for m in pooled["model"]], fontsize=8)
    ax.set_title("Fairness metrics with 95% CI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fairness_metrics.png", bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mitigation_tradeoff(tables_dir: Path, fig_dir: Path) -> Optional[Path]:
    pf, mf = tables_dir / "probe_summary.csv", tables_dir / "metrics_seed_aggregate.csv"
    if not pf.exists() or not mf.exists():
        return None
    probe = pd.read_csv(pf)
    met = pd.read_csv(mf)
    df = probe.merge(met, on=["model", "strategy"], suffixes=("_probe", ""))
    df = df[df["model"].isin(["C", "D"])]
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    markers = {"C": "o", "D": "s"}
    for _, r in df.iterrows():
        label = f"{r['model']}-{r['strategy']}"
        for ax, key, ylabel in zip(axes, ["worst_group_auroc_mean", "eo_gap_mean"],
                                   ["Worst-group AUROC", "Equal opportunity gap"]):
            ax.scatter(r["density_auroc_mean"], r[key], s=70, marker=markers.get(r["model"], "o"),
                       color=COLORS.get(r["model"]))
            ax.annotate(label, (r["density_auroc_mean"], r[key]), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
            ax.set_xlabel("Density probe AUROC (density predictability)")
            ax.set_ylabel(ylabel)
    fig.suptitle("Mitigation trade-off: density predictability vs subgroup fairness")
    fig.tight_layout()
    out = fig_dir / "mitigation_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_xai_examples(cfg: dict, cohort_csv, output_dir: Path, fig_dir: Path, seed: int, models: List[str],
                      n_examples: int = 4, device_pref: str = "auto") -> List[Path]:
    import torch

    from src.data.dataset import PairedMammogramDataset
    from src.train import load_trained_model
    from src.utils import get_device
    from src.xai.explainability import GradCAM, integrated_gradients, normalize_map

    device = get_device(device_pref)
    cohort = pd.read_csv(cohort_csv)
    pcfg = cfg["preprocess"]
    cache_dir = resolve_path(pcfg["cache_dir"]) if cfg["data"].get("cache_preprocessed", True) else None
    ds = PairedMammogramDataset(cohort, "test", pcfg, cache_dir, train=False, load_masks=True)
    outs = []
    for m in models:
        rd = output_dir / "runs" / f"{m}_erm_seed{seed}"
        if not (rd / "best.pt").exists():
            continue
        model, _ = load_trained_model(rd, device)
        wrong_file = output_dir / "counterfactuals" / f"right_for_wrong_reason_{m}_seed{seed}.csv"
        chosen: List[str] = []
        if wrong_file.exists():
            w = pd.read_csv(wrong_file)
            chosen += w["breast_id"].astype(str).tolist()[: n_examples // 2]
        mal = ds.df[(ds.df["label"] == 1)]["breast_id"].astype(str).tolist()
        for b in mal:
            if len(chosen) >= n_examples:
                break
            if b not in chosen:
                chosen.append(b)
        if not chosen:
            continue
        views = [model.view] if not model.multiview else ["cc", "mlo"]
        cam = GradCAM(model)
        fig, axes = plt.subplots(len(chosen), 1 + 2 * len(views), figsize=(3 * (1 + 2 * len(views)), 3 * len(chosen)),
                                 squeeze=False)
        try:
            for r, bid in enumerate(chosen):
                idx = int(np.where(ds.df["breast_id"].astype(str) == bid)[0][0])
                item = ds[idx]
                cc = item["cc"][None].to(device)
                mlo = item["mlo"][None].to(device)
                with torch.no_grad():
                    prob = float(torch.sigmoid(model(cc, mlo)["logits"])[0])
                cams = cam(cc, mlo)
                igs = integrated_gradients(model, cc, mlo, cfg["xai"].get("ig_steps", 32))
                col = 0
                ref_view = views[0]
                ref_img = item[ref_view][0].numpy()
                axes[r][col].imshow(ref_img, cmap="gray")
                lm = item[f"{ref_view}_mask"][0].numpy()
                if lm.any():
                    axes[r][col].contour(lm, levels=[0.5], colors="lime", linewidths=1)
                axes[r][col].set_title(f"{bid}\ny={int(item['label'])} p={prob:.2f} {ds.df.iloc[idx]['density_group_name']}",
                                       fontsize=8)
                col += 1
                for view in views:
                    img = item[view][0].numpy()
                    lm = item[f"{view}_mask"][0].numpy()
                    for name, mp in (("Grad-CAM", cams[view]), ("Int. Gradients", igs[view])):
                        ax = axes[r][col]
                        ax.imshow(img, cmap="gray")
                        ax.imshow(normalize_map(mp), cmap="jet", alpha=0.45)
                        if lm.any():
                            ax.contour(lm, levels=[0.5], colors="lime", linewidths=1)
                        ax.set_title(f"{view.upper()} {name}", fontsize=8)
                        col += 1
        finally:
            cam.close()
        for ax in axes.ravel():
            ax.axis("off")
        fig.suptitle(f"Model {m}: explanations with lesion contours (green)")
        fig.tight_layout()
        out = fig_dir / f"xai_examples_model_{m}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        outs.append(out)
    return outs


def plot_counterfactuals(output_dir: Path, fig_dir: Path) -> Optional[Path]:
    f = output_dir / "counterfactuals" / "counterfactual_summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(s))
    w = 0.27
    ax.bar(x - w, s["lesion_occlusion_drop"], w, label="lesion occlusion", color="#C44E52")
    ax.bar(x, s["control_occlusion_drop"], w, label="random tissue occlusion", color="#4C72B0")
    ax.bar(x + w, s["border_removal_abs_change"], w, label="|change| border removal", color="#55A868")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(s["model"])
    ax.set_ylabel("Mean change in malignancy probability")
    ax.set_title("Counterfactual perturbations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = fig_dir / "counterfactual_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_all_plots(cfg: dict, cohort_csv, output_dir, seed: Optional[int] = None, device_pref: str = "auto") -> List[Path]:
    output_dir = Path(output_dir)
    fig_dir = ensure_dir(output_dir / "figures")
    tables_dir = output_dir / "tables"
    seed = seed if seed is not None else cfg["seeds"][0]
    made = []
    for fn in (lambda: plot_calibration(tables_dir, fig_dir, cfg["eval"].get("ece_bins", 10)),
               lambda: plot_subgroups(tables_dir, fig_dir),
               lambda: plot_mitigation_tradeoff(tables_dir, fig_dir),
               lambda: plot_counterfactuals(output_dir, fig_dir)):
        p = fn()
        if p:
            made.append(p)
    made += plot_xai_examples(cfg, cohort_csv, output_dir, fig_dir, seed, ["A", "B", "C", "D"], device_pref=device_pref)
    if (fig_dir / "fairness_metrics.png").exists():
        made.append(fig_dir / "fairness_metrics.png")
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate figures")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = resolve_path(args.cohort) if args.cohort else resolve_path(cfg["data"]["processed_dir"]) / "paired_cohort.csv"
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    for p in make_all_plots(cfg, cohort, out, args.seed, args.device):
        print(p)


if __name__ == "__main__":
    main()
