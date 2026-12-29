"""Bias and subgroup evaluation with patient-level bootstrap confidence intervals.

* A single decision threshold per run is chosen on the validation set to reach the target
  sensitivity (85% by default) and applied unchanged to the full test set and both density subgroups.
* Metrics: AUROC, AUPRC, sensitivity, specificity, FNR, FPR, ECE, Brier score, equal opportunity
  gap |TPR_low - TPR_high| and worst-group performance.
* Worst-group performance is reported in two forms:
    - ``worst_group_auroc``: minimum AUROC over the low- and high-density subgroups;
    - ``worst_group_acc``: minimum accuracy over the four (density group x pathology) groups.
* 95% CIs come from patient-level bootstrap resampling (all breasts of a sampled patient are kept).
* Multi-seed results are aggregated as mean +/- std across seeds, plus pooled out-of-fold style
  estimates obtained by averaging predicted probabilities across seeds before bootstrapping.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.utils import ensure_dir, load_config, resolve_path, save_json

SUBGROUP_METRICS = ["auroc", "auprc", "sensitivity", "specificity", "fnr", "fpr", "ece", "brier", "accuracy"]
GLOBAL_METRICS = ["eo_gap", "worst_group_auroc", "worst_group_acc"]
RUN_RE = re.compile(r"^(?P<model>[ABCD])_(?P<strategy>erm|group_reweight|grl(?:_lam[0-9.]+)?)_seed(?P<seed>\d+)$")


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, target_sensitivity: float = 0.85) -> float:
    """Largest threshold whose validation sensitivity is at least the target (maximises specificity)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos = np.sort(y_prob[y_true == 1])
    if pos.size == 0:
        return 0.5
    # sensitivity(t) = fraction of positives with prob >= t.
    # To have sensitivity >= target, at most floor((1-target)*n_pos) positives may fall below t.
    k = int(np.floor((1.0 - target_sensitivity) * pos.size + 1e-9))
    k = min(max(k, 0), pos.size - 1)
    return float(pos[k])


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def _safe(fn, y, p) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(fn(y, p))


def subgroup_metrics(y: np.ndarray, p: np.ndarray, thr: float, n_bins: int = 10) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    pos, neg = y == 1, y == 0
    sens = float(pred[pos].mean()) if pos.any() else float("nan")
    spec = float((1 - pred[neg]).mean()) if neg.any() else float("nan")
    return {
        "auroc": _safe(roc_auc_score, y, p),
        "auprc": _safe(average_precision_score, y, p),
        "sensitivity": sens,
        "specificity": spec,
        "fnr": 1 - sens if np.isfinite(sens) else float("nan"),
        "fpr": 1 - spec if np.isfinite(spec) else float("nan"),
        "ece": expected_calibration_error(y, p, n_bins),
        "brier": float(np.mean((p - y) ** 2)) if y.size else float("nan"),
        "accuracy": float((pred == y).mean()) if y.size else float("nan"),
        "n": int(y.size),
        "n_pos": int(pos.sum()),
    }


def compute_all(df: pd.DataFrame, thr: float, n_bins: int = 10) -> Dict[str, float]:
    """Metrics for the full set ('overall'), density subgroups ('low', 'high') and fairness gaps."""
    out: Dict[str, float] = {}
    y, p = df["y_true"].to_numpy(), df["y_prob"].to_numpy()
    for k, v in subgroup_metrics(y, p, thr, n_bins).items():
        out[f"overall_{k}"] = v
    dens = df["density_group"].to_numpy().astype(int)
    for g, name in ((0, "low"), (1, "high")):
        m = dens == g
        for k, v in subgroup_metrics(y[m], p[m], thr, n_bins).items():
            out[f"{name}_{k}"] = v
    sl, sh = out["low_sensitivity"], out["high_sensitivity"]
    out["eo_gap"] = abs(sl - sh) if np.isfinite(sl) and np.isfinite(sh) else float("nan")
    al, ah = out["low_auroc"], out["high_auroc"]
    out["worst_group_auroc"] = float(np.nanmin([al, ah])) if (np.isfinite(al) or np.isfinite(ah)) else float("nan")
    pred = (p >= thr).astype(int)
    accs = []
    for g in (0, 1):
        for lab in (0, 1):
            m = (dens == g) & (y == lab)
            if m.any():
                accs.append(float((pred[m] == y[m]).mean()))
    out["worst_group_acc"] = float(min(accs)) if accs else float("nan")
    return out


def patient_bootstrap_indices(patient_ids: np.ndarray, n_boot: int, seed: int) -> List[np.ndarray]:
    """Indices of resampled rows; patients are sampled with replacement and all their rows kept."""
    patient_ids = np.asarray(patient_ids).astype(str)
    uniq, inv = np.unique(patient_ids, return_inverse=True)
    rows_by_patient = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), size=len(uniq))
        samples.append(np.concatenate([rows_by_patient[i] for i in pick]))
    return samples


def bootstrap_metrics(df: pd.DataFrame, thr: float, n_boot: int = 1000, seed: int = 123, n_bins: int = 10):
    point = compute_all(df, thr, n_bins)
    samples = patient_bootstrap_indices(df["patient_id"].to_numpy(), n_boot, seed)
    boots: Dict[str, List[float]] = {k: [] for k in point}
    for idx in samples:
        m = compute_all(df.iloc[idx], thr, n_bins)
        for k, v in m.items():
            boots[k].append(v)
    ci = {}
    for k, vals in boots.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            ci[k] = (float("nan"), float("nan"))
        else:
            ci[k] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return point, ci


def parse_run_name(name: str) -> Optional[dict]:
    m = RUN_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["seed"] = int(d["seed"])
    return d


def evaluate_run(run_dir: Path, target_sensitivity: float, n_boot: int, seed: int, n_bins: int) -> dict:
    val = pd.read_csv(run_dir / "preds_val.csv")
    test = pd.read_csv(run_dir / "preds_test.csv")
    thr = select_threshold(val["y_true"].to_numpy(), val["y_prob"].to_numpy(), target_sensitivity)
    val_sens = float((val.loc[val["y_true"] == 1, "y_prob"] >= thr).mean())
    point, ci = bootstrap_metrics(test, thr, n_boot, seed, n_bins)
    info = parse_run_name(run_dir.name) or {}
    return {"run": run_dir.name, **info, "threshold": thr, "val_sensitivity_at_threshold": val_sens,
            "target_sensitivity": target_sensitivity, "point": point,
            "ci": {k: list(v) for k, v in ci.items()}}


def pool_seeds(run_dirs: List[Path]) -> pd.DataFrame:
    """Average test probabilities across seeds (and validation probabilities for the threshold)."""
    frames_t, frames_v = [], []
    for rd in run_dirs:
        t = pd.read_csv(rd / "preds_test.csv").sort_values("breast_id").reset_index(drop=True)
        v = pd.read_csv(rd / "preds_val.csv").sort_values("breast_id").reset_index(drop=True)
        frames_t.append(t)
        frames_v.append(v)
    base_t = frames_t[0].drop(columns=["y_prob"]).copy()
    base_t["y_prob"] = np.mean([f["y_prob"].to_numpy() for f in frames_t], axis=0)
    base_v = frames_v[0].drop(columns=["y_prob"]).copy()
    base_v["y_prob"] = np.mean([f["y_prob"].to_numpy() for f in frames_v], axis=0)
    for col in ("attn_cc", "attn_mlo"):
        if col in frames_t[0].columns:
            base_t[col] = np.mean([f[col].to_numpy() for f in frames_t], axis=0)
    return base_t, base_v


def fmt(mean, std=None, ci=None) -> str:
    if mean is None or not np.isfinite(mean):
        return "n/a"
    s = f"{mean:.3f}"
    if std is not None and np.isfinite(std):
        s += f" +/- {std:.3f}"
    if ci is not None and np.isfinite(ci[0]) and np.isfinite(ci[1]):
        s += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    return s


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def evaluate_all(output_dir, target_sensitivity=0.85, n_boot=1000, seed=123, n_bins=10) -> dict:
    output_dir = Path(output_dir)
    runs_dir = output_dir / "runs"
    tables = ensure_dir(output_dir / "tables")
    run_dirs = sorted(d for d in runs_dir.iterdir() if (d / "preds_test.csv").exists() and parse_run_name(d.name))
    per_run = [evaluate_run(d, target_sensitivity, n_boot, seed, n_bins) for d in run_dirs]
    save_json(per_run, tables / "metrics_per_run.json")

    rows = []
    for r in per_run:
        row = {"run": r["run"], "model": r.get("model"), "strategy": r.get("strategy"), "seed": r.get("seed"),
               "threshold": r["threshold"], "val_sensitivity": r["val_sensitivity_at_threshold"]}
        for k, v in r["point"].items():
            row[k] = v
            lo, hi = r["ci"][k]
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
        rows.append(row)
    per_run_df = pd.DataFrame(rows)
    per_run_df.to_csv(tables / "metrics_per_run.csv", index=False)

    # aggregate across seeds per (model, strategy)
    agg_rows, pooled_rows = [], []
    groups: Dict[tuple, List[Path]] = {}
    for d in run_dirs:
        info = parse_run_name(d.name)
        groups.setdefault((info["model"], info["strategy"]), []).append(d)
    metric_keys = [f"{s}_{m}" for s in ("overall", "low", "high") for m in SUBGROUP_METRICS] + GLOBAL_METRICS
    for (model, strategy), dirs in sorted(groups.items()):
        sub = per_run_df[(per_run_df["model"] == model) & (per_run_df["strategy"] == strategy)]
        row = {"model": model, "strategy": strategy, "n_seeds": len(sub)}
        for k in metric_keys:
            row[f"{k}_mean"] = float(sub[k].mean())
            row[f"{k}_std"] = float(sub[k].std(ddof=1)) if len(sub) > 1 else 0.0
        agg_rows.append(row)

        pooled_t, pooled_v = pool_seeds(dirs)
        thr = select_threshold(pooled_v["y_true"].to_numpy(), pooled_v["y_prob"].to_numpy(), target_sensitivity)
        point, ci = bootstrap_metrics(pooled_t, thr, n_boot, seed, n_bins)
        prow = {"model": model, "strategy": strategy, "n_seeds": len(dirs), "threshold": thr}
        for k, v in point.items():
            prow[k] = v
            prow[f"{k}_ci_low"], prow[f"{k}_ci_high"] = ci[k]
        pooled_rows.append(prow)
        pooled_t.to_csv(tables / f"pooled_preds_test_{model}_{strategy}.csv", index=False)
    agg = pd.DataFrame(agg_rows)
    pooled = pd.DataFrame(pooled_rows)
    agg.to_csv(tables / "metrics_seed_aggregate.csv", index=False)
    pooled.to_csv(tables / "metrics_pooled_bootstrap.csv", index=False)

    # readable comparison tables (markdown)
    def build_table(prefix: str, metrics: List[str]) -> pd.DataFrame:
        recs = []
        for _, pr in pooled.iterrows():
            a = agg[(agg["model"] == pr["model"]) & (agg["strategy"] == pr["strategy"])].iloc[0]
            rec = {"model": pr["model"], "strategy": pr["strategy"], "seeds": int(pr["n_seeds"])}
            for m in metrics:
                k = m if m in GLOBAL_METRICS else f"{prefix}_{m}"
                rec[m] = fmt(a[f"{k}_mean"], a[f"{k}_std"], (pr[f"{k}_ci_low"], pr[f"{k}_ci_high"]))
            recs.append(rec)
        return pd.DataFrame(recs)

    md = ["# Evaluation tables", "", "Author: Shaiza Asghar", "",
          f"Threshold: chosen on the validation set for {target_sensitivity:.0%} sensitivity; "
          f"95% CIs from {n_boot} patient-level bootstrap repetitions of seed-averaged predictions. "
          "Cells show mean +/- std across seeds and [95% CI] of the pooled estimate.", ""]
    show = ["auroc", "auprc", "sensitivity", "specificity", "fnr", "fpr", "ece", "brier"]
    for prefix, title in (("overall", "Full test set"), ("low", "Low-density subgroup (categories 1-2)"),
                          ("high", "High-density subgroup (categories 3-4)")):
        t = build_table(prefix, show)
        t.to_csv(tables / f"table_{prefix}.csv", index=False)
        md += [f"## {title}", "", df_to_markdown(t), ""]
    fair = build_table("overall", ["auroc", "eo_gap", "worst_group_auroc", "worst_group_acc"])
    # add subgroup AUROCs
    extra = []
    for _, pr in pooled.iterrows():
        a = agg[(agg["model"] == pr["model"]) & (agg["strategy"] == pr["strategy"])].iloc[0]
        extra.append({
            "low_auroc": fmt(a["low_auroc_mean"], a["low_auroc_std"], (pr["low_auroc_ci_low"], pr["low_auroc_ci_high"])),
            "high_auroc": fmt(a["high_auroc_mean"], a["high_auroc_std"], (pr["high_auroc_ci_low"], pr["high_auroc_ci_high"])),
        })
    fair = pd.concat([fair, pd.DataFrame(extra)], axis=1)
    fair.to_csv(tables / "table_fairness.csv", index=False)
    md += ["## Fairness and worst-group performance", "", df_to_markdown(fair), ""]
    (tables / "tables.md").write_text("\n".join(md), encoding="utf-8")
    return {"per_run": per_run_df, "aggregate": agg, "pooled": pooled}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate runs with subgroup metrics and bootstrap CIs")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    e = cfg["eval"]
    res = evaluate_all(out, e["target_sensitivity"], args.n_boot or e["n_boot"], e.get("bootstrap_seed", 123),
                       e.get("ece_bins", 10))
    print(res["pooled"][["model", "strategy", "overall_auroc", "eo_gap", "worst_group_auroc"]].to_string(index=False))
    print(f"Tables written to {out / 'tables'}")


if __name__ == "__main__":
    main()
