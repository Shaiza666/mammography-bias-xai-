"""Ablation study tables.

1. Single-view vs multi-view and concatenation (C) vs attention fusion (D), from the ERM runs.
2. Bias-mitigation strategies (ERM, group-balanced reweighting, GRL with each lambda) for C and D,
   shown together with the linear density-probe AUROC.
3. Explainability method comparison (Grad-CAM vs Integrated Gradients) by view and density group.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eval.metrics import df_to_markdown, fmt
from src.utils import ensure_dir, load_config, resolve_path


def build_ablations(output_dir) -> None:
    output_dir = Path(output_dir)
    tables = ensure_dir(output_dir / "tables")
    md = ["# Ablation study", "", "Author: Shaiza Asghar", ""]

    agg_f, pooled_f = tables / "metrics_seed_aggregate.csv", tables / "metrics_pooled_bootstrap.csv"
    if agg_f.exists() and pooled_f.exists():
        agg, pooled = pd.read_csv(agg_f), pd.read_csv(pooled_f)
        m = agg.merge(pooled, on=["model", "strategy"], suffixes=("_agg", ""))

        def cell(r, k):
            return fmt(r[f"{k}_mean"], r[f"{k}_std"], (r[f"{k}_ci_low"], r[f"{k}_ci_high"]))

        rows = []
        for _, r in m[m["strategy"] == "erm"].sort_values("model").iterrows():
            rows.append({"model": r["model"], "views": "CC" if r["model"] == "A" else "MLO" if r["model"] == "B" else "CC+MLO",
                         "fusion": {"A": "-", "B": "-", "C": "concatenation", "D": "attention"}[r["model"]],
                         "overall AUROC": cell(r, "overall_auroc"), "low AUROC": cell(r, "low_auroc"),
                         "high AUROC": cell(r, "high_auroc"), "EO gap": cell(r, "eo_gap"),
                         "worst-group AUROC": cell(r, "worst_group_auroc"), "ECE": cell(r, "overall_ece")})
        t1 = pd.DataFrame(rows)
        t1.to_csv(tables / "ablation_views_and_fusion.csv", index=False)
        md += ["## Single-view vs multi-view, concatenation vs attention fusion (ERM)", "", df_to_markdown(t1), ""]

        probe_f = tables / "probe_summary.csv"
        probe = pd.read_csv(probe_f) if probe_f.exists() else None
        rows = []
        for _, r in m[m["model"].isin(["C", "D"])].sort_values(["model", "strategy"]).iterrows():
            rec = {"model": r["model"], "strategy": r["strategy"], "overall AUROC": cell(r, "overall_auroc"),
                   "EO gap": cell(r, "eo_gap"), "worst-group AUROC": cell(r, "worst_group_auroc"),
                   "worst-group acc": cell(r, "worst_group_acc"), "ECE": cell(r, "overall_ece"),
                   "Brier": cell(r, "overall_brier")}
            if probe is not None:
                p = probe[(probe["model"] == r["model"]) & (probe["strategy"] == r["strategy"])]
                if len(p):
                    rec["density probe AUROC"] = fmt(p.iloc[0]["density_auroc_mean"], p.iloc[0]["density_auroc_std"])
            rows.append(rec)
        t2 = pd.DataFrame(rows)
        t2.to_csv(tables / "ablation_mitigation.csv", index=False)
        md += ["## Bias-mitigation strategies for multi-view models", "", df_to_markdown(t2), ""]

    xai_f = output_dir / "xai" / "xai_summary.csv"
    if xai_f.exists():
        x = pd.read_csv(xai_f)
        x = x[(x["view"] != "all") | (x["density_group"] != "all")]
        piv = x.pivot_table(index=["model", "view", "density_group"], columns="method",
                            values=["pointing_game", "lesion_energy", "iou"]).round(3)
        piv.columns = [f"{a} ({b})" for a, b in piv.columns]
        piv = piv.reset_index()
        piv.to_csv(tables / "ablation_xai_methods.csv", index=False)
        md += ["## Explainability methods by view and density group", "", df_to_markdown(piv), ""]

    cf_f = output_dir / "counterfactuals" / "counterfactual_summary.csv"
    if cf_f.exists():
        c = pd.read_csv(cf_f).round(4)
        c.to_csv(tables / "ablation_counterfactuals.csv", index=False)
        md += ["## Counterfactual perturbations", "", df_to_markdown(c), ""]
    (tables / "ablation.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ablation tables")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    build_ablations(out)
    print(f"Ablation tables written to {out / 'tables'}")


if __name__ == "__main__":
    main()
