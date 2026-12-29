"""End-to-end smoke test on a tiny synthetic paired mammography dataset (CPU).

Creates synthetic breasts with CC/MLO views, lesions, lesion masks, density labels and patient
IDs, including one patient intentionally present in both official partitions to exercise leakage
detection. Then runs: audit/split -> preprocessing -> Models A/B/C/D -> ERM / group reweighting /
GRL -> metrics with 85%-sensitivity threshold and patient-level bootstrap -> linear density probe
-> Grad-CAM and Integrated Gradients scoring -> counterfactuals -> ablation tables -> figures.

Run from the project root:  python tests/smoke_test.py

Author: Shaiza Asghar
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SMOKE = ROOT / "smoke_outputs"
DATA = SMOKE / "synthetic_cbis"
H, W = 192, 144


def make_mammogram(rng, side, view, malignant, density, with_lesion=True):
    img = rng.normal(4, 2, size=(H, W)).clip(0, 12)  # noisy background
    yy, xx = np.mgrid[0:H, 0:W]
    # breast: half ellipse attached to the left edge for left breasts, right edge for right breasts
    cy = H * 0.5 + rng.uniform(-6, 6)
    ry, rx = H * 0.42, W * 0.72
    if side == "LEFT":
        ell = ((yy - cy) / ry) ** 2 + ((xx - 0) / rx) ** 2 <= 1
    else:
        ell = ((yy - cy) / ry) ** 2 + ((xx - (W - 1)) / rx) ** 2 <= 1
    base = 90 + 18 * density + rng.normal(0, 6 + 2 * density, size=(H, W))
    texture = ndimage.gaussian_filter(rng.normal(0, 1, size=(H, W)), 3) * (10 + 6 * density)
    img = np.where(ell, base + texture, img)
    mask = np.zeros((H, W), dtype=np.uint8)
    if with_lesion:
        for _ in range(200):
            ly, lx = rng.uniform(0.2, 0.8) * H, rng.uniform(0.15, 0.5) * W
            if side == "RIGHT":
                lx = W - 1 - lx
            if ell[int(ly), int(lx)]:
                break
        r = rng.uniform(6, 10)
        if malignant:
            # malignant: brighter, irregular spiculated shape
            blob = ((yy - ly) / (r * 1.1)) ** 2 + ((xx - lx) / (r * 0.8)) ** 2 <= 1
            spikes = ndimage.binary_dilation(blob, iterations=2) & (rng.rand(H, W) > 0.55)
            blob = blob | spikes
            img = img + blob * 55
        else:
            blob = ((yy - ly) / r) ** 2 + ((xx - lx) / r) ** 2 <= 1
            img = img + blob * 25
        mask[blob] = 255
    # acquisition marker near a corner (artifact)
    img[6:12, W - 14:W - 6 if side == "LEFT" else W - 6] = 250
    img = img.clip(0, 255).astype(np.uint8)
    return img, mask


def generate_dataset(seed=0):
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    rng = np.random.RandomState(seed)
    (DATA / "images").mkdir(parents=True)
    (DATA / "masks").mkdir(parents=True)
    rows = {"train": [], "test": []}
    plan = [("train", 40), ("test", 16)]
    pid = 0
    patients = {}
    for part, n in plan:
        patients[part] = []
        for _ in range(n):
            pid += 1
            patients[part].append(f"P_{pid:05d}")

    def add_patient(part, patient, unpaired=False):
        sides = ["LEFT"] if rng.rand() < 0.6 else ["RIGHT"]
        if rng.rand() < 0.25:
            sides = ["LEFT", "RIGHT"]
        for side in sides:
            density = int(rng.randint(1, 5))
            malignant = rng.rand() < 0.5
            pathology = "MALIGNANT" if malignant else ("BENIGN" if rng.rand() < 0.6 else "BENIGN_WITHOUT_CALLBACK")
            views = ["CC", "MLO"] if not unpaired else ["CC"]
            for view in views:
                img, mask = make_mammogram(rng, side, view, malignant, density)
                stem = f"{patient}_{side}_{view}"
                ip = DATA / "images" / f"{stem}.png"
                mp = DATA / "masks" / f"{stem}_mask.png"
                Image.fromarray(img).save(ip)
                Image.fromarray(mask).save(mp)
                rows[part].append({
                    "patient_id": patient, "breast_density": density, "left or right breast": side,
                    "image view": view, "abnormality id": 1, "abnormality type": "mass",
                    "mass shape": "OVAL", "mass margins": "CIRCUMSCRIBED", "assessment": 3,
                    "pathology": pathology, "subtlety": 3,
                    "image file path": str(ip.relative_to(DATA)),
                    "cropped image file path": str(mp.relative_to(DATA)),
                    "ROI mask file path": str(mp.relative_to(DATA)),
                })

    for i, p in enumerate(patients["train"]):
        add_patient("train", p, unpaired=(i == 3))
    for p in patients["test"]:
        add_patient("test", p)
    # intentional leakage: copy one training patient into the official test CSV
    leak_patient = patients["train"][0]
    for r in [r for r in rows["train"] if r["patient_id"] == leak_patient]:
        rows["test"].append(dict(r))
    pd.DataFrame(rows["train"]).to_csv(DATA / "mass_case_description_train_set.csv", index=False)
    pd.DataFrame(rows["test"]).to_csv(DATA / "mass_case_description_test_set.csv", index=False)
    return leak_patient


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    leak_patient = generate_dataset()
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    cfg["model"]["pretrained"] = False
    cfg["preprocess"]["image_size"] = [96, 64]
    cfg["preprocess"]["cache_dir"] = str(SMOKE / "cache")
    cfg["data"].update({"data_root": str(DATA), "processed_dir": str(SMOKE / "processed"), "val_fraction": 0.2})
    cfg["train"].update({"epochs": 2, "batch_size": 8, "num_workers": 0, "device": "cpu", "amp": False,
                         "output_dir": str(SMOKE), "early_stopping_patience": 5})
    cfg["eval"]["n_boot"] = 1000
    cfg["xai"]["ig_steps"] = 8
    cfg_path = SMOKE / "smoke_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    py = sys.executable
    c = ["--config", str(cfg_path)]
    run([py, "-m", "src.data.audit_and_split", *c])
    seeds = ["42", "102"]
    run([py, "-m", "src.train", *c, "--models", "A", "B", "C", "D", "--seeds", *seeds, "--strategy", "erm"])
    run([py, "-m", "src.train", *c, "--models", "C", "D", "--seeds", *seeds, "--strategy", "group_reweight"])
    run([py, "-m", "src.train", *c, "--models", "D", "--seeds", "42", "--strategy", "grl", "--lambda-adv", "0.05", "0.2", "0.5"])
    run([py, "-m", "src.train", *c, "--models", "C", "--seeds", "42", "--strategy", "grl", "--lambda-adv", "0.2"])
    run([py, "-m", "src.eval.metrics", *c])
    run([py, "-m", "src.eval.probe", *c])
    run([py, "-m", "src.xai.explainability", *c, "--seed", "42", "--device", "cpu"])
    run([py, "-m", "src.xai.counterfactuals", *c, "--seed", "42", "--device", "cpu"])
    run([py, "-m", "src.eval.ablation", *c])
    run([py, "-m", "src.eval.plots", *c, "--seed", "42", "--device", "cpu"])

    # ---------------- checks
    import json

    checks = []

    def check(cond, msg):
        checks.append((bool(cond), msg))
        print(("PASS  " if cond else "FAIL  ") + msg)

    audit = json.loads((SMOKE / "processed" / "data_audit.json").read_text())
    cohort = pd.read_csv(SMOKE / "processed" / "paired_cohort.csv")
    check(leak_patient in audit["leakage"]["overlapping_patients"], f"leakage detected for {leak_patient}")
    tr = set(cohort.loc[cohort.split == "train", "patient_id"]) | set(cohort.loc[cohort.split == "val", "patient_id"])
    te = set(cohort.loc[cohort.split == "test", "patient_id"])
    check(not (tr & te), "train/val and test patients are disjoint after leakage resolution")
    check(leak_patient in te and leak_patient not in tr, "overlapping patient removed from train, kept in test")
    check(set(cohort.split) == {"train", "val", "test"}, "train/val/test splits present")
    vp = set(cohort.loc[cohort.split == "val", "patient_id"])
    check(not (vp & set(cohort.loc[cohort.split == "train", "patient_id"])), "validation split is patient-independent")
    check(any("unpaired" in str(e.get("reason", "")) for e in audit["exclusions"]), "unpaired breast excluded and documented")
    check((SMOKE / "processed" / "DATA_AUDIT.md").exists(), "DATA_AUDIT.md written")
    check(set(cohort.label.unique()) <= {0, 1} and set(cohort.density_group.unique()) <= {0, 1}, "label/density mapping valid")

    runs = sorted(p.name for p in (SMOKE / "runs").iterdir())
    expected = [f"{m}_erm_seed{s}" for m in "ABCD" for s in seeds] + \
               [f"{m}_group_reweight_seed{s}" for m in "CD" for s in seeds] + \
               [f"D_grl_lam{l}_seed42" for l in ("0.05", "0.2", "0.5")] + ["C_grl_lam0.2_seed42"]
    check(all(e in runs for e in expected), f"all {len(expected)} training runs present")
    for e in expected:
        rd = SMOKE / "runs" / e
        ok = all((rd / f).exists() for f in ["best.pt", "preds_val.csv", "preds_test.csv", "embeddings_train.npz",
                                              "embeddings_val.npz", "embeddings_test.npz"])
        if not ok:
            check(False, f"{e} outputs complete")
    check(True, "run outputs (checkpoints, predictions, embeddings) present")
    dpred = pd.read_csv(SMOKE / "runs" / "D_erm_seed42" / "preds_test.csv")
    check({"attn_cc", "attn_mlo"} <= set(dpred.columns) and np.allclose(dpred.attn_cc + dpred.attn_mlo, 1, atol=1e-4),
          "Model D attention weights saved and normalised")
    n_test = int((cohort.split == "test").sum())
    check(all(len(pd.read_csv(SMOKE / "runs" / e / "preds_test.csv")) == n_test for e in expected),
          "every model evaluated on the same paired test cohort (breast-level)")

    per_run = pd.read_csv(SMOKE / "tables" / "metrics_per_run.csv")
    check((per_run.val_sensitivity >= 0.85 - 1e-9).all(), "validation threshold reaches >= 85% sensitivity")
    need = ["overall_auroc", "overall_auprc", "low_sensitivity", "high_specificity", "low_fnr", "high_fpr", "overall_ece",
            "overall_brier", "eo_gap", "worst_group_auroc", "overall_auroc_ci_low", "overall_auroc_ci_high"]
    check(all(k in per_run.columns for k in need), "all required metrics and bootstrap CIs present")
    check((SMOKE / "tables" / "tables.md").exists(), "comparison tables written")
    probe = pd.read_csv(SMOKE / "tables" / "probe_summary.csv")
    check(len(probe) >= 8, "density probe summary covers models and mitigation variants")
    xai = pd.read_csv(SMOKE / "xai" / "xai_summary.csv")
    check(set(xai.method) == {"gradcam", "integrated_gradients"}, "Grad-CAM and Integrated Gradients scored")
    check({"CC", "MLO"} <= set(xai.view) and {"low", "high"} <= set(xai.density_group), "XAI summarised by view and density")
    check((SMOKE / "xai" / "model_d_attention_summary.csv").exists(), "Model D attention summary written")
    cf = pd.read_csv(SMOKE / "counterfactuals" / "counterfactual_summary.csv")
    check(len(cf) == 4 and cf["lesion_occlusion_drop"].notna().all(), "counterfactual summary for Models A-D")
    check(list((SMOKE / "counterfactuals").glob("right_for_wrong_reason_*.csv")).__len__() == 4,
          "right-for-the-wrong-reason files written")
    check((SMOKE / "tables" / "ablation.md").exists(), "ablation study written")
    figs = sorted(p.name for p in (SMOKE / "figures").glob("*.png"))
    for f in ["calibration_reliability.png", "subgroup_performance.png", "fairness_metrics.png", "mitigation_tradeoff.png",
              "counterfactual_summary.png"]:
        check(f in figs, f"figure {f}")
    check(any(f.startswith("xai_examples") for f in figs), "qualitative XAI panels")

    failed = [m for ok, m in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed in {time.time() - t0:.1f}s")
    if failed:
        print("Failed:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
