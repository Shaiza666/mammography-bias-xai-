"""Training of Models A-D across seeds, with ERM, group-balanced reweighting and GRL strategies.

Each run is stored as ``<output_dir>/runs/<run_name>/`` containing:
* ``best.pt`` - checkpoint with the best validation AUROC
* ``preds_train.csv``, ``preds_val.csv``, ``preds_test.csv`` - breast-level predictions
  (patient_id, breast_id, y_true, y_prob, density_group, and attention weights for Model D)
* ``embeddings_train.npz``, ``embeddings_val.npz``, ``embeddings_test.npz`` - penultimate features
* ``history.json`` and ``run_config.json``

Author: Shaiza Asghar
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import PairedMammogramDataset
from src.models.architectures import MODEL_VIEWS, DensityAdversaryHead, build_model
from src.utils import ensure_dir, get_device, load_config, resolve_path, save_json, set_seed


def run_name(model_id: str, strategy: str, seed: int, lambda_adv: Optional[float] = None) -> str:
    if strategy == "grl":
        return f"{model_id}_grl_lam{lambda_adv:g}_seed{seed}"
    return f"{model_id}_{strategy}_seed{seed}"


def group_weights(df: pd.DataFrame) -> Dict[int, float]:
    """Inverse-frequency weights over the four (density_group, pathology) groups, mean weight 1."""
    g = (df["density_group"].astype(int) * 2 + df["label"].astype(int)).to_numpy()
    counts = np.bincount(g, minlength=4).astype(float)
    w = np.zeros(4)
    present = counts > 0
    w[present] = len(g) / (present.sum() * counts[present])
    return {i: float(w[i]) for i in range(4)}


def make_loader(ds, batch_size, shuffle, workers, seed, pin_memory: Optional[bool] = None):
    """Build a DataLoader. ``pin_memory=None`` keeps the previous behaviour (pinned when CUDA is available)."""
    g = torch.Generator()
    g.manual_seed(seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, generator=g,
                      drop_last=False, pin_memory=bool(pin_memory))


@torch.no_grad()
def predict(model, loader, device) -> Dict[str, np.ndarray]:
    model.eval()
    probs, feats, att, idx = [], [], [], []
    for batch in loader:
        cc = batch["cc"].to(device)
        mlo = batch["mlo"].to(device)
        out = model(cc, mlo)
        probs.append(torch.sigmoid(out["logits"]).float().cpu().numpy())
        feats.append(out["features"].float().cpu().numpy())
        if out["attention"] is not None:
            att.append(out["attention"].float().cpu().numpy())
        idx.append(batch["index"].numpy())
    res = {"prob": np.concatenate(probs), "features": np.concatenate(feats), "index": np.concatenate(idx)}
    res["attention"] = np.concatenate(att) if att else None
    return res


def predictions_frame(ds: PairedMammogramDataset, res: Dict[str, np.ndarray]) -> pd.DataFrame:
    df = ds.df.iloc[res["index"]].reset_index(drop=True)
    out = pd.DataFrame({
        "patient_id": df["patient_id"].astype(str),
        "breast_id": df["breast_id"].astype(str),
        "y_true": df["label"].astype(int),
        "y_prob": res["prob"].astype(float),
        "density": df["density"].astype(int),
        "density_group": df["density_group"].astype(int),
        "density_group_name": df["density_group_name"].astype(str),
    })
    if res["attention"] is not None:
        out["attn_cc"] = res["attention"][:, 0]
        out["attn_mlo"] = res["attention"][:, 1]
    return out


def save_embeddings(ds: PairedMammogramDataset, res: Dict[str, np.ndarray], path: Path) -> None:
    df = ds.df.iloc[res["index"]].reset_index(drop=True)
    np.savez_compressed(
        path,
        features=res["features"].astype(np.float32),
        patient_id=df["patient_id"].astype(str).to_numpy(),
        breast_id=df["breast_id"].astype(str).to_numpy(),
        label=df["label"].astype(int).to_numpy(),
        density_group=df["density_group"].astype(int).to_numpy(),
    )


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def train_one(cfg: dict, cohort_csv, model_id: str, seed: int, strategy: str = "erm",
             lambda_adv: Optional[float] = None, output_dir=None, overrides: Optional[dict] = None,
             overwrite: bool = True) -> Path:
    overrides = overrides or {}
    tcfg = dict(cfg["train"])
    tcfg.update({k: v for k, v in overrides.items() if v is not None})
    model_id = model_id.upper()
    if strategy not in ("erm", "group_reweight", "grl"):
        raise ValueError(strategy)
    if strategy != "erm" and MODEL_VIEWS[model_id] != "both":
        raise ValueError("Mitigation strategies are defined for the multi-view models C and D.")
    set_seed(seed)
    device = get_device(tcfg.get("device", "auto"))
    out_root = ensure_dir(Path(output_dir or resolve_path(tcfg["output_dir"])) / "runs")
    rdir = ensure_dir(out_root / run_name(model_id, strategy, seed, lambda_adv))
    if not overwrite and (rdir / "run_config.json").exists() and (rdir / "preds_test.csv").exists():
        print(f"[skip] {rdir.name} already complete", flush=True)
        return rdir

    cohort = pd.read_csv(cohort_csv)
    pcfg = cfg["preprocess"]
    cache_dir = resolve_path(pcfg["cache_dir"]) if cfg["data"].get("cache_preprocessed", True) else None
    aug = {k: tcfg.get(k, 0.0) for k in ("horizontal_flip_prob", "rotation_degrees", "intensity_jitter")}
    ds_train = PairedMammogramDataset(cohort, "train", pcfg, cache_dir, train=True, augment_cfg=aug)
    ds_train_eval = PairedMammogramDataset(cohort, "train", pcfg, cache_dir, train=False)
    ds_val = PairedMammogramDataset(cohort, "val", pcfg, cache_dir, train=False)
    ds_test = PairedMammogramDataset(cohort, "test", pcfg, cache_dir, train=False)
    bs = int(tcfg["batch_size"])
    nw = int(tcfg.get("num_workers", 0))
    train_loader = make_loader(ds_train, bs, True, nw, seed, pin_memory=(device.type == "cuda"))

    mcfg = cfg["model"]
    model = build_model(model_id, mcfg["backbone"], bool(mcfg.get("pretrained", True)), mcfg.get("dropout", 0.3),
                        mcfg.get("attention_hidden", 128)).to(device)
    adversary = None
    params = list(model.parameters())
    if strategy == "grl":
        adversary = DensityAdversaryHead(model.feature_dim, cfg["mitigation"].get("adversary_hidden", 128),
                                         float(lambda_adv)).to(device)
        params += list(adversary.parameters())
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    epochs = int(tcfg["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    gw = group_weights(ds_train.df) if strategy == "group_reweight" else None
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ce = nn.CrossEntropyLoss()

    best_auc, best_epoch, patience = -1.0, -1, 0
    history: List[dict] = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        if adversary is not None:
            adversary.train()
        losses = []
        for batch in train_loader:
            cc = batch["cc"].to(device)
            mlo = batch["mlo"].to(device)
            y = batch["label"].to(device)
            d = batch["density_group"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(cc, mlo)
                per = bce(out["logits"], y)
                if gw is not None:
                    gid = d * 2 + y.long()
                    w = torch.tensor([gw[i] for i in range(4)], device=device, dtype=per.dtype)[gid]
                    loss = (per * w).mean()
                else:
                    loss = per.mean()
                if adversary is not None:
                    d_logits = adversary(out["features"])
                    loss = loss + ce(d_logits, d)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        sched.step()

        val_res = predict(model, make_loader(ds_val, bs, False, nw, seed, pin_memory=(device.type == "cuda")), device)
        val_auc = safe_auc(ds_val.df.iloc[val_res["index"]]["label"], val_res["prob"])
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_auroc": val_auc})
        score = val_auc if np.isfinite(val_auc) else -float(np.mean(losses))
        print(f"[{rdir.name}] epoch {epoch + 1}/{epochs} loss={np.mean(losses):.4f} val_auroc={val_auc:.4f}", flush=True)
        if score > best_auc:
            best_auc, best_epoch, patience = score, epoch + 1, 0
            torch.save({"model_state": model.state_dict(), "model_id": model_id, "strategy": strategy,
                        "lambda_adv": lambda_adv, "seed": seed, "backbone": mcfg["backbone"],
                        "dropout": mcfg.get("dropout", 0.3), "attention_hidden": mcfg.get("attention_hidden", 128),
                        "epoch": best_epoch, "val_auroc": val_auc}, rdir / "best.pt")
        else:
            patience += 1
            if patience >= int(tcfg.get("early_stopping_patience", 6)):
                print(f"[{rdir.name}] early stopping at epoch {epoch + 1}", flush=True)
                break

    ckpt = torch.load(rdir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    for split, ds in (("train", ds_train_eval), ("val", ds_val), ("test", ds_test)):
        res = predict(model, make_loader(ds, bs, False, nw, seed, pin_memory=(device.type == "cuda")), device)
        predictions_frame(ds, res).to_csv(rdir / f"preds_{split}.csv", index=False)
        save_embeddings(ds, res, rdir / f"embeddings_{split}.npz")
    save_json(history, rdir / "history.json")
    save_json({"model_id": model_id, "strategy": strategy, "lambda_adv": lambda_adv, "seed": seed,
               "best_epoch": best_epoch, "best_val_auroc": best_auc, "group_weights": gw,
               "train_seconds": time.time() - t0, "device": str(device),
               "n": {"train": len(ds_train), "val": len(ds_val), "test": len(ds_test)}},
              rdir / "run_config.json")
    return rdir


def load_trained_model(run_dir, device=None):
    device = device or get_device()
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["model_id"], ckpt["backbone"], pretrained=False, dropout=ckpt.get("dropout", 0.3),
                        attention_hidden=ckpt.get("attention_hidden", 128))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Train mammography models")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort", default=None, help="paired_cohort.csv (default: <processed_dir>/paired_cohort.csv)")
    ap.add_argument("--models", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--strategy", default="erm", choices=["erm", "group_reweight", "grl"])
    ap.add_argument("--lambda-adv", nargs="+", type=float, default=None, help="GRL weights (grl strategy)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cohort = resolve_path(args.cohort) if args.cohort else resolve_path(cfg["data"]["processed_dir"]) / "paired_cohort.csv"
    seeds = args.seeds or cfg["seeds"]
    out = resolve_path(args.output_dir or cfg["train"]["output_dir"])
    lambdas = args.lambda_adv or cfg["mitigation"]["grl_lambdas"]
    for m in args.models:
        for s in seeds:
            for lam in (lambdas if args.strategy == "grl" else [None]):
                rd = out / "runs" / run_name(m, args.strategy, s, lam)
                if args.skip_existing and (rd / "preds_test.csv").exists():
                    print(f"skip {rd.name}")
                    continue
                train_one(cfg, cohort, m, s, args.strategy, lam, out,
                          {"epochs": args.epochs, "batch_size": args.batch_size, "device": args.device},
                          overwrite=not args.skip_existing)


if __name__ == "__main__":
    main()
