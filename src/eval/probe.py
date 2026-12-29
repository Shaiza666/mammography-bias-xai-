"""Linear density probe on frozen penultimate-layer features.

A logistic regression with L2 regularisation is trained to predict the breast density group
(low vs high) from the frozen features of the training split, the regularisation strength is
selected on the validation split, and the probe is evaluated on the test split. High probe AUROC
means density is easily decodable from the representation. Lower density predictability does not
by itself imply lower bias; the results are therefore reported next to task and fairness metrics.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.eval.metrics import df_to_markdown, parse_run_name, patient_bootstrap_indices
from src.utils import ensure_dir, load_config, resolve_path, save_json


def _load(run_dir: Path, split: str):
    z = np.load(run_dir / f"embeddings_{split}.npz", allow_pickle=True)
    return z["features"], z["density_group"].astype(int), z["patient_id"].astype(str)


def probe_run(run_dir: Path, C_grid=(0.001, 0.01, 0.1, 1.0), n_boot: int = 1000, seed: int = 123, max_iter: int = 2000) -> dict:
    Xtr, ytr, _ = _load(run_dir, "train")
    Xva, yva, _ = _load(run_dir, "val")
    Xte, yte, pte = _load(run_dir, "test")
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    best_C, best_score = C_grid[0], -np.inf
    for C in C_grid:
        clf = LogisticRegression(C=C, max_iter=max_iter)
        clf.fit(Xtr_s, ytr)
        if len(np.unique(yva)) > 1:
            s = roc_auc_score(yva, clf.predict_proba(Xva_s)[:, 1])
        else:
            s = accuracy_score(yva, clf.predict(Xva_s))
        if s > best_score:
            best_C, best_score = C, s
    # refit on train + val with the selected C
    Xfit = np.concatenate([Xtr_s, Xva_s])
    yfit = np.concatenate([ytr, yva])
    clf = LogisticRegression(C=best_C, max_iter=max_iter).fit(Xfit, yfit)
    prob = clf.predict_proba(Xte_s)[:, 1]
    pred = (prob >= 0.5).astype(int)

    auc = float(roc_auc_score(yte, prob)) if len(np.unique(yte)) > 1 else float("nan")
    acc = float(accuracy_score(yte, pred))
    boots_auc, boots_acc = [], []
    for idx in patient_bootstrap_indices(pte, n_boot, seed):
        if len(np.unique(yte[idx])) > 1:
            boots_auc.append(roc_auc_score(yte[idx], prob[idx]))
        boots_acc.append(accuracy_score(yte[idx], pred[idx]))

    def ci(vals):
        if not vals:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    info = parse_run_name(run_dir.name) or {}
    return {"run": run_dir.name, **info, "selected_C": best_C, "val_score": float(best_score),
            "density_auroc": auc, "density_accuracy": acc,
            "density_auroc_ci": ci(boots_auc), "density_accuracy_ci": ci(boots_acc),
            "n_test": int(len(yte)), "feature_dim": int(Xtr.shape[1])}


def run_probes(output_dir, n_boot: int = 1000, seed: int = 123, max_iter: int = 2000) -> pd.DataFrame:
    output_dir = Path(output_dir)
    tables = ensure_dir(output_dir / "tables")
    runs = sorted(d for d in (output_dir / "runs").iterdir() if (d / "embeddings_test.npz").exists() and parse_run_name(d.name))
    results = [probe_run(d, n_boot=n_boot, seed=seed, max_iter=max_iter) for d in runs]
    save_json(results, tables / "probe_per_run.json")
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.endswith("_ci")} |
                       {"density_auroc_ci_low": r["density_auroc_ci"][0], "density_auroc_ci_high": r["density_auroc_ci"][1],
                        "density_accuracy_ci_low": r["density_accuracy_ci"][0],
                        "density_accuracy_ci_high": r["density_accuracy_ci"][1]} for r in results])
    df.to_csv(tables / "probe_per_run.csv", index=False)
    agg = df.groupby(["model", "strategy"]).agg(
        n_seeds=("seed", "count"),
        density_auroc_mean=("density_auroc", "mean"), density_auroc_std=("density_auroc", "std"),
        density_accuracy_mean=("density_accuracy", "mean"), density_accuracy_std=("density_accuracy", "std"),
        density_auroc_ci_low=("density_auroc_ci_low", "mean"), density_auroc_ci_high=("density_auroc_ci_high", "mean"),
    ).reset_index()
    agg["density_auroc_std"] = agg["density_auroc_std"].fillna(0.0)
    agg["density_accuracy_std"] = agg["density_accuracy_std"].fillna(0.0)
    agg.to_csv(tables / "probe_summary.csv", index=False)
    md = ["# Linear density probe (frozen penultimate features)", "", "Author: Shaiza Asghar", "",
          "| model | strategy | seeds | density AUROC (mean +/- std) | mean per-seed 95% CI | density accuracy |",
          "|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        md.append(f"| {r['model']} | {r['strategy']} | {int(r['n_seeds'])} | {r['density_auroc_mean']:.3f} +/- "
                  f"{r['density_auroc_std']:.3f} | [{r['density_auroc_ci_low']:.3f}, {r['density_auroc_ci_high']:.3f}] | "
                  f"{r['density_accuracy_mean']:.3f} +/- {r['density_accuracy_std']:.3f} |")
    md += ["", "Interpretation note: lower density decodability does not necessarily mean lower bias; "
           "compare with subgroup performance, calibration and fairness metrics.", ""]
    (tables / "probe_table.md").write_text("\n".join(md), encoding="utf-8")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description="Linear density probe on frozen features")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    agg = run_probes(out, args.n_boot or cfg["eval"]["n_boot"], cfg["eval"].get("bootstrap_seed", 123),
                     cfg["probe"].get("max_iter", 2000))
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
