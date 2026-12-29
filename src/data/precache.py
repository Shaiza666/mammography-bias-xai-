"""Pre-cache every preprocessed mammogram view of the paired cohort before training.

The cache files use the same ``cache_key`` and layout as ``PairedMammogramDataset``, so training,
evaluation and explainability read them directly instead of decoding the large source JPEGs during
the first epoch. Files are written uncompressed (``np.savez``) for fast reads, and views whose cache
file already exists are skipped, so an interrupted run can simply be started again.

Usage (from the project root):
    python -m src.data.precache --config configs/kaggle.yaml --workers 2

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import cache_key, preprocess_image
from src.utils import load_config, resolve_path


def cache_file(cache_dir: Path, path: str, side: str, pcfg: dict) -> Path:
    return Path(cache_dir) / f"{cache_key(path, side, pcfg)}.npz"


def cache_one(path: str, side: str, pcfg: dict, cache_dir: str) -> str:
    """Preprocess one view and write its cache file unless it already exists. Returns 'cached' or 'skipped'."""
    f = cache_file(Path(cache_dir), path, side, pcfg)
    if f.exists():
        return "skipped"
    img, breast, tf = preprocess_image(path, side, pcfg)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, image=img, breast=breast.astype(np.uint8), tf=np.array(tf.to_dict(), dtype=object))
    os.replace(tmp, f)
    return "cached"


def unique_views(cohort: pd.DataFrame) -> list:
    seen, views = set(), []
    for _, row in cohort.iterrows():
        for view in ("cc", "mlo"):
            path, side = row.get(f"{view}_image"), row["side"]
            if path is None or (isinstance(path, float) and np.isnan(path)):
                continue
            item = (str(path), str(side))
            if item not in seen:
                seen.add(item)
                views.append(item)
    return views


def precache(cohort_csv, pcfg: dict, cache_dir, workers: int = 2, report_every: int = 50) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(cohort_csv)
    views = unique_views(cohort)
    total = len(views)
    todo = [(p, s) for p, s in views if not cache_file(cache_dir, p, s, pcfg).exists()]
    done = total - len(todo)
    t0 = time.time()
    print(f"Pre-caching {total} views into {cache_dir} ({done} already cached, {len(todo)} to do, "
          f"workers={workers})", flush=True)
    stats = {"cached": 0, "skipped": done, "failed": 0}
    failures = []

    def report(force: bool = False) -> None:
        if force or done % report_every == 0:
            print(f"Cached {done}/{total} views ({time.time() - t0:.0f}s)", flush=True)

    if done:
        report(force=True)
    workers = max(1, int(workers))
    if workers == 1 or len(todo) <= 1:
        for p, s in todo:
            try:
                stats[cache_one(p, s, pcfg, str(cache_dir))] += 1
            except Exception as exc:  # keep going; report at the end
                stats["failed"] += 1
                failures.append((p, repr(exc)))
            done += 1
            report()
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(cache_one, p, s, pcfg, str(cache_dir)): p for p, s in todo}
            for fut in as_completed(futures):
                try:
                    stats[fut.result()] += 1
                except Exception as exc:
                    stats["failed"] += 1
                    failures.append((futures[fut], repr(exc)))
                done += 1
                report()
    if done % report_every != 0 or not done:
        report(force=True)
    print(f"Pre-cache finished: {stats['cached']} newly cached, {stats['skipped']} already present, "
          f"{stats['failed']} failed, {time.time() - t0:.0f}s", flush=True)
    for p, err in failures[:10]:
        print(f"  FAILED {p}: {err}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} views could not be cached")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-cache preprocessed CBIS-DDSM views for fast training")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort", default=None, help="paired_cohort.csv (default: <processed_dir>/paired_cohort.csv)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report-every", type=int, default=50)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = resolve_path(args.cohort) if args.cohort else resolve_path(cfg["data"]["processed_dir"]) / "paired_cohort.csv"
    cache_dir = resolve_path(args.cache_dir or cfg["preprocess"]["cache_dir"])
    precache(cohort, cfg["preprocess"], cache_dir, args.workers, args.report_every)


if __name__ == "__main__":
    main()
