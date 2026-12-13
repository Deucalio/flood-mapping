"""Train one experiment (or every LOEO fold) from a YAML config.

    python -m src.train --config configs/conventional.yaml --data-root DATA --runs-dir RUNS
    python -m src.train --config configs/loeo.yaml --fold Pakistan ...
    python -m src.train --config configs/loeo.yaml --fold all ...      # every fold, in order
    python -m src.train --config configs/smoke.yaml                    # local CPU smoke test

Each run writes to <runs-dir>/<run_name>/:
    config.yaml        the fully resolved config (exactly what was run)
    log.csv            one row per epoch: losses, validation metrics, LR, seconds
    best.pt            weights with the best validation IoU (+ config)
    last.pt            full training state, for resuming after a Colab disconnect
    test_metrics.csv   best checkpoint scored on each test partition
    per_tile_<p>.csv   per-tile counts and IoU for each test partition
    DONE               written last; a run with DONE is skipped (resume-safe)
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import Sen1Floods11Dataset, load_manifest
from src.evaluate import evaluate_loader, evaluate_partition
from src.model import MaskedBCEDiceLoss, build_model
from src.utils import REPO_ROOT, load_config, save_yaml, seed_worker, set_seed

LOG_FIELDS = ["epoch", "train_loss", "val_iou", "val_precision", "val_recall", "val_f1", "lr", "seconds"]


# ----------------------------------------------------------------------------
# Config resolution
# ----------------------------------------------------------------------------
def resolve_config(cfg: dict, fold: str | None, data_root: str | None) -> dict:
    """Fill the {fold} placeholders and command-line overrides into a copy of cfg."""
    cfg = copy.deepcopy(cfg)
    if cfg["protocol"]["name"] == "loeo":
        if not fold:
            raise ValueError("LOEO config needs --fold <Event> (or 'fold:' in the config)")
        cfg["fold"] = fold
        cfg["run_name"] = cfg["run_name"].format(fold=fold)
        cfg["protocol"]["manifest"] = cfg["protocol"]["manifest"].format(fold=fold)
    if data_root:
        cfg["data"]["data_root"] = data_root
    return cfg


def splits_path(cfg: dict) -> Path:
    path = Path(cfg["data"]["splits_dir"])
    return path if path.is_absolute() else REPO_ROOT / path


# ----------------------------------------------------------------------------
# Data loaders
# ----------------------------------------------------------------------------
def make_loaders(cfg: dict, device: torch.device):
    """Train / valid DataLoaders and the manifest of this run."""
    data_root = cfg["data"]["data_root"]
    manifest = load_manifest(splits_path(cfg) / cfg["protocol"]["manifest"], data_root,
                             drop_missing=cfg["data"]["drop_missing_tiles"])
    ids = {p: manifest.loc[manifest.partition == p, "tile_id"].tolist() for p in manifest.partition.unique()}
    for needed in ("train", "valid"):
        if not ids.get(needed):
            raise RuntimeError(f"partition '{needed}' is empty in {cfg['protocol']['manifest']} (data_root={data_root})")

    norm, tcfg = cfg["data"]["normalisation"], cfg["train"]
    train_ds = Sen1Floods11Dataset(ids["train"], data_root, norm, augment=tcfg["augment"] == "basic", seed=cfg["seed"])
    valid_ds = Sen1Floods11Dataset(ids["valid"], data_root, norm, augment=False)
    common = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], pin_memory=device.type == "cuda",
                  worker_init_fn=seed_worker, persistent_workers=tcfg["num_workers"] > 0)
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, generator=generator, **common)
    valid_loader = DataLoader(valid_ds, shuffle=False, **common)
    return train_loader, valid_loader, manifest


# ----------------------------------------------------------------------------
# One epoch of training
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, use_amp: bool, max_batches: int | None) -> float:
    model.train()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
        n += 1
    return total / max(n, 1)


# ----------------------------------------------------------------------------
# A full run
# ----------------------------------------------------------------------------
def run(cfg: dict, runs_dir: Path) -> Path:
    """Train, select the best epoch on validation IoU, then score the test partitions."""
    run_dir = runs_dir / cfg["run_name"]
    if (run_dir / "DONE").exists():
        print(f"[skip] {cfg['run_name']}: already finished ({run_dir / 'DONE'})")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, run_dir / "config.yaml")

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["train"]
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    print(f"=== {cfg['run_name']} | protocol={cfg['protocol']['name']} | device={device} | amp={use_amp}")

    train_loader, valid_loader, manifest = make_loaders(cfg, device)
    print("tiles per partition:", manifest.partition.value_counts().to_dict())

    model = build_model(cfg["model"]).to(device)
    loss_fn = MaskedBCEDiceLoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["max_epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Resume after a disconnect: restore the full state saved at the end of an epoch.
    start_epoch, best_iou, stale = 1, -math.inf, 0
    last_path, best_path, log_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "log.csv"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        start_epoch, best_iou, stale = state["epoch"] + 1, state["best_iou"], state["stale_epochs"]
        print(f"[resume] from epoch {state['epoch']} (best val IoU so far {best_iou:.4f})")
        if log_path.exists():  # drop log rows from epochs after the saved state
            log = pd.read_csv(log_path)
            log[log.epoch <= state["epoch"]].to_csv(log_path, index=False)
    elif log_path.exists():
        log_path.unlink()

    for epoch in range(start_epoch, tcfg["max_epochs"] + 1):
        if stale >= tcfg["early_stopping_patience"]:
            break
        start = time.time()
        train_loader.dataset.epoch = epoch
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, use_amp,
                                     tcfg["max_batches_per_epoch"])
        val, _ = evaluate_loader(model, valid_loader, device, tcfg["threshold"], tcfg["amp"],
                                 tcfg["max_batches_per_epoch"])
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # NaN IoU (no water anywhere in validation) counts as 0 so it never "improves".
        val_iou = 0.0 if math.isnan(val["iou"]) else val["iou"]
        improved = val_iou > best_iou
        if improved:
            best_iou, stale = val_iou, 0
            torch.save({"model_state": model.state_dict(), "config": cfg, "epoch": epoch, "val_iou": val_iou}, best_path)
        else:
            stale += 1

        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_iou": round(val["iou"], 5),
               "val_precision": round(val["precision"], 5), "val_recall": round(val["recall"], 5),
               "val_f1": round(val["f1"], 5), "lr": lr, "seconds": round(time.time() - start, 1)}
        write_header = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"epoch {epoch:3d} | loss {train_loss:.4f} | val IoU {val['iou']:.4f} | "
              f"{row['seconds']:.0f}s{' | best' if improved else ''}", flush=True)

        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                    "epoch": epoch, "best_iou": best_iou, "stale_epochs": stale}, last_path)

    # Score the best checkpoint on each test partition.
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    rows = []
    for partition in cfg["protocol"]["test_partitions"]:
        tile_ids = manifest.loc[manifest.partition == partition, "tile_id"].tolist()
        if not tile_ids:
            print(f"[warn] test partition '{partition}' has no tiles here; skipped")
            continue
        aggregate, per_tile = evaluate_partition(model, tile_ids, cfg["data"]["data_root"], cfg, device,
                                                 tcfg["max_batches_per_epoch"])
        per_tile.to_csv(run_dir / f"per_tile_{partition}.csv", index=False)
        rows.append({"run": cfg["run_name"], "protocol": cfg["protocol"]["name"], "fold": cfg.get("fold", ""),
                     "partition": partition, "best_epoch": best["epoch"], "best_val_iou": round(best["val_iou"], 5),
                     **aggregate})
        print(f"test[{partition}] IoU {aggregate['iou']:.4f} | P {aggregate['precision']:.4f} | "
              f"R {aggregate['recall']:.4f} | F1 {aggregate['f1']:.4f} | tiles {aggregate['n_tiles']}")
    pd.DataFrame(rows).to_csv(run_dir / "test_metrics.csv", index=False)

    last_path.unlink(missing_ok=True)   # finished: the resume state is no longer needed
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--fold", default=None, help="LOEO held-out event, or 'all' for every fold")
    parser.add_argument("--data-root", default=None, help="override data.data_root")
    parser.add_argument("--runs-dir", default=REPO_ROOT / "runs", type=Path, help="where run folders are written")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fold = args.fold or cfg.get("fold")
    folds = cfg["splits"]["loeo_order"] if fold == "all" else [fold]
    for f in folds:
        run(resolve_config(cfg, f, args.data_root), args.runs_dir)


if __name__ == "__main__":
    main()
