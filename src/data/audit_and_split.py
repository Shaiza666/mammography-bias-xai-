"""CBIS-DDSM mass cohort construction, leakage audit and patient-independent splitting.

Steps
-----
1. Load the official mass-case description CSVs (training and test). Calcification cases are
   excluded by construction because only the mass description files are read.
2. Map pathology labels: BENIGN -> 0, BENIGN_WITHOUT_CALLBACK -> 0, MALIGNANT -> 1.
3. Map breast density: categories 1-2 -> low (0), categories 3-4 -> high (1).
4. Resolve image and ROI-mask paths for the Kaggle JPEG mirror (via dicom_info / metadata files)
   or for raw TCIA DICOM downloads.
5. Pair the CC and MLO views of the same breast (patient_id + left/right breast).
6. Audit patient overlap between the official train and test partitions and resolve leakage.
7. Carve a deterministic, patient-independent validation split out of the training partition,
   stratified by (pathology, density_group).
8. Write paired_cohort.csv, data_audit.json and DATA_AUDIT.md.

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import ensure_dir, load_config, resolve_path, save_json

PATHOLOGY_MAP = {"BENIGN": 0, "BENIGN_WITHOUT_CALLBACK": 0, "MALIGNANT": 1}
DENSITY_GROUP_MAP = {1: 0, 2: 0, 3: 1, 4: 1}
DENSITY_GROUP_NAME = {0: "low", 1: "high"}

TRAIN_CSV_NAMES = [
    "mass_case_description_train_set.csv",
    "Mass-Training Description.csv",
    "mass_case_description_train.csv",
]
TEST_CSV_NAMES = [
    "mass_case_description_test_set.csv",
    "Mass-Test Description.csv",
    "mass_case_description_test.csv",
]

UID_RE = re.compile(r"\d+(?:\.\d+){6,}")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".dcm"}


# --------------------------------------------------------------------------- helpers
def _norm_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _find_file(data_root: Path, names: List[str]) -> Optional[Path]:
    for name in names:
        hits = sorted(data_root.rglob(name))
        if hits:
            return hits[0]
    lower = {n.lower() for n in names}
    for p in sorted(data_root.rglob("*.csv")):
        if p.name.lower() in lower:
            return p
    return None


def _uids(text: str) -> List[str]:
    return [u.rstrip(".") for u in UID_RE.findall(str(text))]


class PathResolver:
    """Resolve CBIS-DDSM CSV paths to image files on disk.

    Supported layouts
    -----------------
    * Kaggle JPEG mirror (awsaf49/cbis-ddsm-breast-cancer-image-dataset): ``csv/dicom_info.csv``
      maps DICOM series folders to ``jpeg/<series>/...jpg`` files. Full mammograms are the rows
      whose ``SeriesDescription`` is ``full mammogram images``; ROI masks are ``ROI mask images``.
    * TCIA DICOM download: the CSV path points at a series directory containing ``.dcm`` files.
    * Any layout where the CSV paths exist relative to ``data_root``.
    """

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self.full_by_uid: Dict[str, str] = {}
        self.roi_by_uid: Dict[str, List[str]] = {}
        self.layout = "direct"
        self._index_jpeg_mirror()
        self._dir_cache: Dict[str, Optional[Path]] = {}

    def _index_jpeg_mirror(self) -> None:
        info_files = sorted(self.data_root.rglob("dicom_info.csv"))
        if not info_files:
            return
        info = _norm_columns(pd.read_csv(info_files[0]))
        if "image_path" not in info.columns:
            return
        self.layout = "kaggle_jpeg_mirror"
        jpeg_root = info_files[0].parent.parent
        for _, row in info.iterrows():
            raw = str(row["image_path"]).replace("\\", "/")
            rel = raw.split("CBIS-DDSM/", 1)[-1]
            candidate = jpeg_root / rel
            if not candidate.exists():
                rel_p = Path(rel)
                hits = [h for h in self.data_root.rglob(rel_p.name) if h.parent.name == rel_p.parent.name]
                if not hits:
                    continue
                candidate = hits[0]
            series_uid = Path(rel).parent.name
            desc = str(row.get("seriesdescription", "")).strip().lower()
            if desc.startswith("full mammogram"):
                self.full_by_uid[series_uid] = str(candidate)
            elif desc.startswith("roi mask"):
                self.roi_by_uid.setdefault(series_uid, []).append(str(candidate))
            elif desc.startswith("cropped"):
                continue
            else:
                self.full_by_uid.setdefault(series_uid, str(candidate))

    def _find_dir(self, series_uid: str) -> Optional[Path]:
        if series_uid in self._dir_cache:
            return self._dir_cache[series_uid]
        hits = [p for p in self.data_root.rglob(series_uid) if p.is_dir()]
        found = hits[0] if hits else None
        self._dir_cache[series_uid] = found
        return found

    @staticmethod
    def _images_in(directory: Path) -> List[Path]:
        return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    def resolve_full(self, csv_path: str) -> Optional[str]:
        uids = _uids(csv_path)
        for uid in uids:
            if uid in self.full_by_uid:
                return self.full_by_uid[uid]
        direct = self.data_root / str(csv_path).strip().replace("\\", "/")
        if direct.is_file():
            return str(direct)
        if direct.is_dir():
            files = self._images_in(direct)
            if files:
                return str(files[0])
        for uid in uids:
            d = self._find_dir(uid)
            if d is not None:
                files = self._images_in(d)
                if files:
                    return str(files[0])
        return None

    def resolve_masks(self, csv_path: str) -> List[str]:
        """Return ROI mask candidate paths for one abnormality (a mask series may hold mask + crop)."""
        uids = _uids(csv_path)
        for uid in uids:
            if uid in self.roi_by_uid:
                return sorted(self.roi_by_uid[uid])
        direct = self.data_root / str(csv_path).strip().replace("\\", "/")
        if direct.is_file():
            return [str(direct)]
        found: List[str] = []
        if direct.is_dir():
            found = [str(p) for p in self._images_in(direct)]
        if not found:
            for uid in uids:
                d = self._find_dir(uid)
                if d is not None:
                    found = [str(p) for p in self._images_in(d)]
                    break
        return found


# --------------------------------------------------------------------------- loading
def load_mass_csv(path: Path, partition: str, resolver: PathResolver, audit: dict) -> pd.DataFrame:
    raw_df = pd.read_csv(path)
    df = _norm_columns(raw_df)
    required = ["patient_id", "breast_density", "left or right breast", "image view", "pathology", "image file path"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if "abnormality type" in df.columns:
        non_mass = df["abnormality type"].astype(str).str.lower().str.strip() != "mass"
        if non_mass.any():
            audit["exclusions"].append(
                {"partition": partition, "reason": "non-mass abnormality rows in mass CSV", "count": int(non_mass.sum())}
            )
            df = df[~non_mass]
    df = df.copy()
    df["official_partition"] = partition
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["side"] = df["left or right breast"].astype(str).str.strip().str.upper().str[0]
    df["view"] = df["image view"].astype(str).str.strip().str.upper()
    df["pathology_raw"] = df["pathology"].astype(str).str.strip().str.upper()
    df["label"] = df["pathology_raw"].map(PATHOLOGY_MAP)
    df["density_raw"] = pd.to_numeric(df["breast_density"], errors="coerce")
    df["abnormality_id"] = df["abnormality id"] if "abnormality id" in df.columns else 1

    unknown_path = df["label"].isna()
    if unknown_path.any():
        audit["exclusions"].append(
            {"partition": partition, "reason": "unknown pathology label", "count": int(unknown_path.sum()),
             "values": sorted(df.loc[unknown_path, "pathology_raw"].unique().tolist())}
        )
        df = df[~unknown_path]
    bad_density = ~df["density_raw"].isin([1, 2, 3, 4])
    if bad_density.any():
        audit["inconsistent_metadata"].append(
            {"partition": partition, "issue": "missing or invalid breast density", "count": int(bad_density.sum()),
             "patients": sorted(df.loc[bad_density, "patient_id"].unique().tolist())}
        )
        df = df[~bad_density]
    bad_view = ~df["view"].isin(["CC", "MLO"])
    if bad_view.any():
        audit["exclusions"].append({"partition": partition, "reason": "unknown view (not CC/MLO)", "count": int(bad_view.sum())})
        df = df[~bad_view]
    bad_side = ~df["side"].isin(["L", "R"])
    if bad_side.any():
        audit["exclusions"].append({"partition": partition, "reason": "unknown breast side", "count": int(bad_side.sum())})
        df = df[~bad_side]

    df["density"] = df["density_raw"].astype(int)
    df["label"] = df["label"].astype(int)
    df["image_path"] = [resolver.resolve_full(p) for p in df["image file path"]]
    if "roi mask file path" in df.columns:
        df["mask_paths"] = [";".join(resolver.resolve_masks(p)) for p in df["roi mask file path"]]
    else:
        df["mask_paths"] = ""
    unresolved = df["image_path"].isna()
    if unresolved.any():
        audit["missing_annotations"].append(
            {"partition": partition, "issue": "full mammogram image file not found on disk", "count": int(unresolved.sum()),
             "rows": df.loc[unresolved, ["patient_id", "side", "view"]].astype(str).agg("_".join, axis=1).tolist()}
        )
        df = df[~unresolved]
    no_mask = df["mask_paths"].astype(str).str.len() == 0
    if no_mask.any():
        audit["missing_annotations"].append(
            {"partition": partition, "issue": "ROI mask not found (image kept; excluded from XAI scoring only)",
             "count": int(no_mask.sum())}
        )
    audit["row_counts"][partition] = {
        "rows_in_csv": int(len(raw_df)),
        "rows_after_cleaning": int(len(df)),
        "patients_after_cleaning": int(df["patient_id"].nunique()),
    }
    return df


# --------------------------------------------------------------------------- pairing
def pair_views(df: pd.DataFrame, audit: dict) -> pd.DataFrame:
    """Pair CC and MLO views of the same breast. Breasts lacking one view are excluded."""
    records = []
    for (partition, patient, side), g in df.groupby(["official_partition", "patient_id", "side"], sort=True):
        breast_id = f"{patient}_{side}"
        views = {}
        for view in ("CC", "MLO"):
            gv = g[g["view"] == view]
            if len(gv) == 0:
                continue
            paths = gv["image_path"].unique().tolist()
            if len(paths) > 1:
                audit["inconsistent_metadata"].append(
                    {"issue": "multiple distinct images for the same breast and view; first kept", "breast_id": breast_id,
                     "view": view, "partition": partition, "n_images": len(paths)}
                )
            labels = sorted(gv["label"].unique().tolist())
            if len(labels) > 1:
                audit["inconsistent_metadata"].append(
                    {"issue": "conflicting pathology across abnormalities of one breast/view; malignant assigned",
                     "breast_id": breast_id, "view": view, "partition": partition}
                )
            densities = sorted(gv["density"].unique().tolist())
            if len(densities) > 1:
                audit["inconsistent_metadata"].append(
                    {"issue": "conflicting density within one breast/view; modal value used", "breast_id": breast_id,
                     "view": view, "partition": partition}
                )
            masks = [m for m in ";".join(gv["mask_paths"].astype(str)).split(";") if m]
            views[view] = {
                "image": paths[0],
                "label": int(max(labels)),
                "density": int(gv["density"].mode().iloc[0]),
                "masks": masks,
                "n_abnormalities": int(pd.Series(gv["abnormality_id"]).nunique()),
            }
        if "CC" not in views or "MLO" not in views:
            audit["exclusions"].append(
                {"reason": "breast without both CC and MLO mass views (unpaired)", "breast_id": breast_id,
                 "partition": partition, "available_views": sorted(views.keys())}
            )
            continue
        if views["CC"]["label"] != views["MLO"]["label"]:
            audit["inconsistent_metadata"].append(
                {"issue": "pathology differs between CC and MLO of the same breast; malignant assigned",
                 "breast_id": breast_id, "partition": partition}
            )
        if views["CC"]["density"] != views["MLO"]["density"]:
            audit["inconsistent_metadata"].append(
                {"issue": "density differs between CC and MLO of the same breast; CC value used",
                 "breast_id": breast_id, "partition": partition}
            )
        density = views["CC"]["density"]
        records.append(
            {
                "patient_id": patient,
                "side": side,
                "breast_id": breast_id,
                "official_partition": partition,
                "label": int(max(views["CC"]["label"], views["MLO"]["label"])),
                "density": density,
                "density_group": DENSITY_GROUP_MAP[density],
                "density_group_name": DENSITY_GROUP_NAME[DENSITY_GROUP_MAP[density]],
                "cc_image": views["CC"]["image"],
                "mlo_image": views["MLO"]["image"],
                "cc_masks": ";".join(views["CC"]["masks"]),
                "mlo_masks": ";".join(views["MLO"]["masks"]),
                "n_abnormalities_cc": views["CC"]["n_abnormalities"],
                "n_abnormalities_mlo": views["MLO"]["n_abnormalities"],
            }
        )
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- leakage
def resolve_leakage(cohort: pd.DataFrame, policy: str, audit: dict) -> pd.DataFrame:
    train_pat = set(cohort.loc[cohort["official_partition"] == "train", "patient_id"])
    test_pat = set(cohort.loc[cohort["official_partition"] == "test", "patient_id"])
    overlap = sorted(train_pat & test_pat)
    audit["leakage"] = {
        "official_train_patients": len(train_pat),
        "official_test_patients": len(test_pat),
        "overlapping_patients": overlap,
        "n_overlapping_patients": len(overlap),
        "policy": policy,
    }
    cohort = cohort.copy()
    cohort["split"] = cohort["official_partition"]
    if overlap:
        if policy == "remove_from_train":
            drop = (cohort["official_partition"] == "train") & cohort["patient_id"].isin(overlap)
        elif policy == "remove_from_test":
            drop = (cohort["official_partition"] == "test") & cohort["patient_id"].isin(overlap)
        elif policy == "remove_from_both":
            drop = cohort["patient_id"].isin(overlap)
        else:
            raise ValueError(f"Unknown leakage policy: {policy}")
        audit["leakage"]["removed_breasts"] = cohort.loc[drop, "breast_id"].tolist()
        audit["leakage"]["action"] = f"{int(drop.sum())} breast(s) removed following policy '{policy}'"
        cohort = cohort[~drop]
    else:
        audit["leakage"]["removed_breasts"] = []
        audit["leakage"]["action"] = "no patient overlap detected; official partitions kept"
    return cohort


# --------------------------------------------------------------------------- validation split
def patient_strata(train: pd.DataFrame) -> pd.Series:
    """One stratum per patient: any malignant breast -> malignant; modal density group."""
    rows = {}
    for pid, g in train.groupby("patient_id"):
        lab = int(g["label"].max())
        dens = int(g["density_group"].mode().iloc[0])
        rows[pid] = f"{lab}_{dens}"
    return pd.Series(rows)


def make_validation_split(cohort: pd.DataFrame, val_fraction: float, seed: int, audit: dict) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold

    cohort = cohort.copy()
    train = cohort[cohort["split"] == "train"]
    strata = patient_strata(train)
    patients = strata.index.to_numpy()
    y = strata.to_numpy()
    n_splits = max(2, int(round(1.0 / val_fraction)))
    counts = pd.Series(y).value_counts()
    if counts.min() >= 2:
        n_splits = int(min(n_splits, counts.min()))
    method = f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, random_state={seed}), first fold as validation"
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, va_idx = next(sgkf.split(patients, y, groups=patients))
        val_patients = set(patients[va_idx])
    except ValueError:
        method = f"seeded per-stratum shuffle fallback (seed={seed})"
        rng = np.random.RandomState(seed)
        val_patients = set()
        for s in sorted(counts.index):
            ps = sorted(patients[y == s])
            rng.shuffle(ps)
            k = max(1, int(round(len(ps) * val_fraction)))
            val_patients.update(ps[:k])
    mask = (cohort["split"] == "train") & cohort["patient_id"].isin(val_patients)
    cohort.loc[mask, "split"] = "val"
    audit["validation_split"] = {
        "method": method,
        "stratification": "patient-level (pathology, density_group)",
        "val_fraction_target": val_fraction,
        "val_patients": len(val_patients),
    }
    return cohort


# --------------------------------------------------------------------------- reporting
def _distribution(cohort: pd.DataFrame) -> pd.DataFrame:
    tab = (
        cohort.groupby(["split", "density_group_name", "label"]).size().unstack(fill_value=0)
        .rename(columns={0: "benign", 1: "malignant"})
    )
    for c in ["benign", "malignant"]:
        if c not in tab.columns:
            tab[c] = 0
    return tab.reset_index()


def write_audit_markdown(audit: dict, cohort: pd.DataFrame, path: Path) -> None:
    L = ["# CBIS-DDSM Data Audit", "", "Author: Shaiza Asghar", "", "## Inputs", ""]
    for k, v in audit["inputs"].items():
        L.append(f"- {k}: `{v}`")
    L += ["", "## Label definitions", "",
          "- Pathology: `BENIGN` -> 0, `BENIGN_WITHOUT_CALLBACK` -> 0, `MALIGNANT` -> 1.",
          "- Breast density: categories 1-2 -> low (0); categories 3-4 -> high (1).",
          "- Only mass cases are used; calcification description files are never loaded.",
          "- A breast is the unit of analysis (`patient_id` + left/right side) and must have both CC and MLO views.",
          "- Lesion ROI masks are recorded for evaluation/explainability only; they are never used for training or cropping.",
          ""]
    L += ["## Row counts", ""]
    for part, rc in audit["row_counts"].items():
        L.append(f"- {part}: {rc['rows_in_csv']} CSV rows -> {rc['rows_after_cleaning']} rows after cleaning "
                 f"({rc['patients_after_cleaning']} patients)")
    L += ["", "## Leakage audit", ""]
    lk = audit["leakage"]
    L.append(f"- Official train patients (paired breasts): {lk['official_train_patients']}")
    L.append(f"- Official test patients (paired breasts): {lk['official_test_patients']}")
    L.append(f"- Patients present in both partitions: {lk['n_overlapping_patients']}"
             + (f" ({', '.join(lk['overlapping_patients'])})" if lk["overlapping_patients"] else ""))
    L.append(f"- Resolution: {lk['action']}")
    vs = audit["validation_split"]
    L += ["", "## Validation split", "",
          f"- Method: {vs['method']}",
          f"- Stratification: {vs['stratification']}",
          f"- Validation patients: {vs['val_patients']}"]
    chk = audit["final_split_checks"]
    L.append(f"- Patient-independent train/val/test: {chk['patient_independent']}")
    L += ["", "## Final paired cohort", "", "| split | breasts | patients |", "|---|---|---|"]
    summ = cohort.groupby("split").agg(breasts=("breast_id", "nunique"), patients=("patient_id", "nunique"))
    for s in ["train", "val", "test"]:
        if s in summ.index:
            L.append(f"| {s} | {summ.loc[s, 'breasts']} | {summ.loc[s, 'patients']} |")
    L += ["", "### Pathology x density distribution (breasts)", "",
          "| split | density group | benign | malignant |", "|---|---|---|---|"]
    for _, r in _distribution(cohort).iterrows():
        L.append(f"| {r['split']} | {r['density_group_name']} | {int(r['benign'])} | {int(r['malignant'])} |")
    L += ["", "### Density category distribution (breasts)", "",
          "| split | density 1 | density 2 | density 3 | density 4 |", "|---|---|---|---|---|"]
    dt = cohort.groupby(["split", "density"]).size().unstack(fill_value=0)
    for s, r in dt.iterrows():
        L.append(f"| {s} | " + " | ".join(str(int(r.get(d, 0))) for d in [1, 2, 3, 4]) + " |")

    def _section(title: str, items: list) -> None:
        L.extend(["", f"## {title} ({len(items)})", ""])
        if not items:
            L.append("- none")
        for it in items:
            L.append("- " + "; ".join(f"{k}: {v}" for k, v in it.items()))

    _section("Exclusions", audit["exclusions"])
    _section("Missing annotations", audit["missing_annotations"])
    _section("Inconsistent metadata", audit["inconsistent_metadata"])
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- main
def run_audit(data_root, out_dir, train_csv=None, test_csv=None, val_fraction=0.15, split_seed=42,
              leakage_policy="remove_from_train") -> Tuple[pd.DataFrame, dict]:
    data_root = Path(data_root)
    out_dir = ensure_dir(out_dir)
    train_csv = Path(train_csv) if train_csv else _find_file(data_root, TRAIN_CSV_NAMES)
    test_csv = Path(test_csv) if test_csv else _find_file(data_root, TEST_CSV_NAMES)
    if train_csv is None or test_csv is None:
        raise FileNotFoundError(
            f"Could not find mass description CSVs under {data_root}. Pass --train-csv/--test-csv explicitly."
        )
    if not train_csv.is_absolute():
        train_csv = data_root / train_csv
    if not test_csv.is_absolute():
        test_csv = data_root / test_csv

    audit: dict = {
        "inputs": {"data_root": str(data_root), "train_csv": str(train_csv), "test_csv": str(test_csv)},
        "row_counts": {}, "exclusions": [], "missing_annotations": [], "inconsistent_metadata": [],
    }
    resolver = PathResolver(data_root)
    audit["inputs"]["image_layout"] = resolver.layout
    tr = load_mass_csv(train_csv, "train", resolver, audit)
    te = load_mass_csv(test_csv, "test", resolver, audit)
    rows = pd.concat([tr, te], ignore_index=True)
    cohort = pair_views(rows, audit)
    if cohort.empty:
        raise RuntimeError("No paired CC/MLO breasts were found. Check image path resolution (see README data notes).")
    audit["paired_breasts_before_leakage"] = int(len(cohort))
    cohort = resolve_leakage(cohort, leakage_policy, audit)
    cohort = make_validation_split(cohort, val_fraction, split_seed, audit)

    sets = {s: set(cohort.loc[cohort["split"] == s, "patient_id"]) for s in ["train", "val", "test"]}
    checks = {
        "train_val_overlap": sorted(sets["train"] & sets["val"]),
        "train_test_overlap": sorted(sets["train"] & sets["test"]),
        "val_test_overlap": sorted(sets["val"] & sets["test"]),
    }
    checks["patient_independent"] = not any(checks[k] for k in ["train_val_overlap", "train_test_overlap", "val_test_overlap"])
    audit["final_split_checks"] = checks
    audit["final_counts"] = {
        s: {"breasts": int((cohort["split"] == s).sum()), "patients": len(sets[s])} for s in ["train", "val", "test"]
    }
    cohort = cohort.sort_values(["split", "patient_id", "side"]).reset_index(drop=True)
    cohort.to_csv(out_dir / "paired_cohort.csv", index=False)
    save_json(audit, out_dir / "data_audit.json")
    write_audit_markdown(audit, cohort, out_dir / "DATA_AUDIT.md")
    return cohort, audit


def main() -> None:
    ap = argparse.ArgumentParser(description="CBIS-DDSM mass cohort audit, pairing and splitting")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--train-csv", default=None)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    data_root = resolve_path(args.data_root or d["data_root"])
    out_dir = resolve_path(args.out_dir or d["processed_dir"])
    cohort, audit = run_audit(
        data_root, out_dir, args.train_csv or d.get("train_csv"), args.test_csv or d.get("test_csv"),
        d.get("val_fraction", 0.15), d.get("split_seed", 42), d.get("leakage_policy", "remove_from_train"),
    )
    print(f"Paired cohort written to {out_dir / 'paired_cohort.csv'}")
    for s, c in audit["final_counts"].items():
        print(f"  {s}: {c['breasts']} breasts, {c['patients']} patients")
    print(f"  overlapping official train/test patients: {audit['leakage']['n_overlapping_patients']} -> {audit['leakage']['action']}")
    print(f"  patient-independent splits: {audit['final_split_checks']['patient_independent']}")


if __name__ == "__main__":
    main()
