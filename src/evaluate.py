"""Evaluation: score a trained model on a partition, and summarise runs.

Scoring (used by src.train right after training):
    evaluate_partition(model, tile_ids, data_root, cfg, device) -> (aggregate, per_tile)

Summary CLI (results tables, generalisation gap, figures): see main() below.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import Sen1Floods11Dataset
from src.metrics import Counts, confusion_counts, scores, tile_iou


@torch.no_grad()
def predict_batches(model, loader, device, threshold: float, amp: bool):
    """Yield (tile_ids, probabilities (B,H,W) on CPU, labels (B,H,W)) for every batch."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        yield batch["tile_id"], torch.sigmoid(logits.float()).squeeze(1).cpu(), batch["label"]


def evaluate_loader(model, loader, device, threshold: float = 0.5, amp: bool = True, max_batches: int | None = None):
    """Aggregate and per-tile metrics over a DataLoader.

    Returns (aggregate dict, per-tile DataFrame). The aggregate sums TP/FP/FN over all
    valid pixels; the per-tile table keeps each tile's counts and IoU.
    """
    total, rows = Counts(), []
    for i, (tile_ids, probs, labels) in enumerate(predict_batches(model, loader, device, threshold, amp)):
        if max_batches is not None and i >= max_batches:
            break
        preds = probs >= threshold
        for tile_id, pred, label in zip(tile_ids, preds, labels):
            c = confusion_counts(pred, label)
            total = total + c
            rows.append({"tile_id": tile_id, "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn, "iou": tile_iou(c)})

    per_tile = pd.DataFrame(rows)
    aggregate = scores(total)
    ious = per_tile["iou"].dropna() if len(per_tile) else pd.Series(dtype=float)
    aggregate.update({
        "mean_tile_iou": float(ious.mean()) if len(ious) else float("nan"),
        "n_tiles": len(per_tile),
        "n_tiles_iou_undefined": int(per_tile["iou"].isna().sum()) if len(per_tile) else 0,
        "tp": total.tp, "fp": total.fp, "fn": total.fn, "tn": total.tn,
    })
    return aggregate, per_tile


def evaluate_partition(model, tile_ids, data_root, cfg: dict, device, max_batches: int | None = None):
    """Score `model` on the given tiles (no augmentation). See evaluate_loader."""
    dataset = Sen1Floods11Dataset(tile_ids, data_root, cfg["data"]["normalisation"], augment=False)
    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=cfg["train"]["num_workers"], pin_memory=device.type == "cuda")
    start = time.time()
    aggregate, per_tile = evaluate_loader(model, loader, device, cfg["train"]["threshold"], cfg["train"]["amp"], max_batches)
    aggregate["seconds"] = round(time.time() - start, 1)
    return aggregate, per_tile


# ============================================================================
# Summary across runs: tables, generalisation gap, figures
# ============================================================================
# Colours from the validated reference palette (dataviz skill): one blue series,
# orange for a second line, neutral inks for text and reference marks.
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
METRIC_COLS = ["iou", "precision", "recall", "f1", "mean_tile_iou", "n_tiles", "n_tiles_iou_undefined"]


def collect_runs(runs_dir: Path) -> pd.DataFrame:
    """Concatenate test_metrics.csv of every finished run (folders with DONE)."""
    frames = [pd.read_csv(d / "test_metrics.csv") for d in sorted(runs_dir.iterdir())
              if (d / "DONE").exists() and (d / "test_metrics.csv").exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def generalisation_gap(metrics: pd.DataFrame, n_events: int) -> dict | None:
    """Gap = conventional test IoU - mean IoU over the LOEO held-out events.

    Returns None until both the conventional run and at least one LOEO fold exist;
    `complete` says whether all folds are in (a partial gap is labelled as such).
    """
    conv = metrics[(metrics.protocol == "conventional") & (metrics.partition == "test")]
    loeo = metrics[(metrics.protocol == "loeo") & (metrics.partition == "test")]
    if conv.empty or loeo.empty:
        return None
    conv_iou, loeo_mean = float(conv.iou.iloc[0]), float(loeo.iou.mean())
    return {"conventional_iou": conv_iou, "loeo_mean_iou": loeo_mean, "gap": conv_iou - loeo_mean,
            "loeo_folds_done": len(loeo), "loeo_folds_total": n_events, "complete": len(loeo) == n_events,
            "loeo_std_iou": float(loeo.iou.std(ddof=1)) if len(loeo) > 1 else float("nan")}


def fmt(x, digits: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def write_summary(metrics: pd.DataFrame, gap: dict | None, out_dir: Path, figures: list[str]) -> None:
    """results/summary.md: every number is read from the run CSVs, nothing typed in."""
    lines = ["# Results summary", "",
             f"Generated by `python -m src.evaluate` on {time.strftime('%Y-%m-%d %H:%M')}. "
             "Water-class metrics; TP/FP/FN summed over all valid pixels of the test set "
             "(nodata excluded). `mean tile IoU` averages per-tile IoU over tiles where it is "
             "defined (tiles with no water in label or prediction are left out; count shown).", ""]

    def table(df: pd.DataFrame, first_col: str, first_name: str) -> list[str]:
        out = [f"| {first_name} | IoU | Precision | Recall | F1 | Mean tile IoU | Tiles (IoU undefined) | Best epoch |",
               "|---|---|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            out.append(f"| {r[first_col]} | {fmt(r.iou)} | {fmt(r.precision)} | {fmt(r.recall)} | {fmt(r.f1)} | "
                       f"{fmt(r.mean_tile_iou)} | {int(r.n_tiles)} ({int(r.n_tiles_iou_undefined)}) | {int(r.best_epoch)} |")
        return out

    conv = metrics[metrics.protocol == "conventional"] if len(metrics) else metrics
    lines += ["## (a) Conventional baseline (within-dataset)", "",
              "Official Sen1Floods11 split: tiles of the same events are in train, valid and test. "
              "`test` is the within-dataset number; `bolivia` is an event never seen in training.", ""]
    lines += table(conv, "partition", "Test set") if len(conv) else ["_Not run yet._"]

    ew = metrics[metrics.protocol == "eventwise"] if len(metrics) else metrics
    if len(ew):
        lines += ["", "## (b-i) Fixed event-wise split (test: Nigeria + Somalia)", ""] + table(ew, "partition", "Test set")

    loeo = metrics[metrics.protocol == "loeo"] if len(metrics) else metrics
    lines += ["", "## (b-ii) Leave-one-event-out (held-out event = test set)", ""]
    lines += table(loeo.sort_values("fold"), "fold", "Held-out event") if len(loeo) else ["_No folds finished yet._"]

    lines += ["", "## Generalisation gap", ""]
    if gap is None:
        lines.append("_Needs the conventional run and at least one LOEO fold._")
    else:
        status = "all folds" if gap["complete"] else f"PARTIAL: {gap['loeo_folds_done']} of {gap['loeo_folds_total']} folds"
        lines += [f"- Conventional test IoU: **{fmt(gap['conventional_iou'])}**",
                  f"- Mean LOEO held-out IoU ({status}): **{fmt(gap['loeo_mean_iou'])}** "
                  f"(std across folds {fmt(gap['loeo_std_iou'])})",
                  f"- **Gap = {fmt(gap['gap'])}** IoU points"
                  + ("" if gap["complete"] else " (provisional until every fold has run)")]
    if figures:
        lines += ["", "## Figures", ""] + [f"- `figures/{f}`" for f in figures]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# Figures (static PNGs for the slides)
# ----------------------------------------------------------------------------
def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training_curves(run_dir: Path, out_path: Path) -> None:
    """Training loss and validation IoU per epoch, as two panels (never a dual axis)."""
    import matplotlib.pyplot as plt

    log = pd.read_csv(run_dir / "log.csv")
    best = log.loc[log.val_iou.idxmax()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
    ax1.plot(log.epoch, log.train_loss, color=BLUE, linewidth=2)
    ax1.set(title="Training loss (BCE + Dice)", xlabel="Epoch")
    ax2.plot(log.epoch, log.val_iou, color=BLUE, linewidth=2)
    ax2.scatter([best.epoch], [best.val_iou], s=40, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.5)
    ax2.text(0.98, 0.04, f"best: epoch {int(best.epoch)}, IoU {best.val_iou:.3f}", transform=ax2.transAxes,
             ha="right", va="bottom", color=INK, fontsize=9)
    ax2.set(title="Validation IoU (water)", xlabel="Epoch")
    from matplotlib.ticker import MaxNLocator

    for ax in (ax1, ax2):
        _style_axes(ax)
        ax.title.set_color(INK)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(f"Run: {run_dir.name}", color=MUTED, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_loeo_bars(metrics: pd.DataFrame, gap: dict, out_path: Path) -> None:
    """Per-event LOEO IoU, sorted, with the conventional (within-dataset) IoU as a reference line."""
    import matplotlib.pyplot as plt

    loeo = metrics[(metrics.protocol == "loeo") & (metrics.partition == "test")].sort_values("iou", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    bars = ax.bar(loeo.fold, loeo.iou, color=BLUE, width=0.62, edgecolor="white", linewidth=2)
    for bar, value in zip(bars, loeo.iou):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}", ha="center", color=INK, fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    # Reference lines, labelled in the right margin so they never collide with bar labels.
    edge = ax.get_yaxis_transform()   # x in axes units, y in data units
    ax.axhline(gap["conventional_iou"], color=INK, linestyle="--", linewidth=1.2)
    # Conventional label sits above its line and the LOEO label below its own, so the two
    # never overlap even when the lines are close together.
    ax.text(1.01, gap["conventional_iou"] + 0.01, f"Conventional\n(within-dataset) {gap['conventional_iou']:.2f}",
            transform=edge, va="bottom", color=INK, fontsize=8)
    ax.axhline(gap["loeo_mean_iou"], color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(1.01, gap["loeo_mean_iou"] - 0.01, f"Mean LOEO {gap['loeo_mean_iou']:.2f}",
            transform=edge, va="top", color=MUTED, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU on held-out event", color=INK)
    title = f"Leave-one-event-out IoU per held-out event (gap = {gap['gap']:.2f})"
    if not gap["complete"]:
        title += f"  [partial: {gap['loeo_folds_done']}/{gap['loeo_folds_total']} folds]"
    ax.set_title(title, color=INK, loc="left")
    _style_axes(ax)
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def pick_example_tiles(per_tile: pd.DataFrame, n: int) -> list[str]:
    """Deterministic, stated rule: the tile with the most labelled water from each event,
    events ordered by that amount, until n tiles (then the next-wettest tiles)."""
    df = per_tile.assign(water=per_tile.tp + per_tile.fn, event=per_tile.tile_id.str.split("_").str[0])
    df = df[df.water > 0].sort_values(["water", "tile_id"], ascending=[False, True])
    firsts = df.drop_duplicates("event")
    chosen = list(firsts.tile_id[:n])
    chosen += [t for t in df.tile_id if t not in chosen][: n - len(chosen)]
    return chosen


def plot_examples(run_dir: Path, data_root: Path, out_path: Path, n: int = 8, partition: str = "test") -> list[str]:
    """Grid of example tiles: VV | ground truth | prediction, with per-tile IoU."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from src.data import NODATA, prepare_tile, read_tile
    from src.model import load_checkpoint_model

    per_tile = pd.read_csv(run_dir / f"per_tile_{partition}.csv")
    tiles = pick_example_tiles(per_tile, n)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint_model(run_dir / "best.pt", device)
    # 0 = dry, 1 = water, 2 = nodata
    cmap = ListedColormap(["#f2f2f2", BLUE, "#9a9a9a"])

    fig, axes = plt.subplots(len(tiles), 3, figsize=(7.5, 2.6 * len(tiles) + 0.4), dpi=120)
    axes = np.atleast_2d(axes)
    for row, tile_id in enumerate(tiles):
        sar, label = read_tile(data_root, tile_id)
        image, label, valid = prepare_tile(sar, label, cfg["data"]["normalisation"])
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(image)[None].to(device)))[0, 0].cpu().numpy()
        pred = np.where(valid, (prob >= cfg["train"]["threshold"]).astype(int), 2)
        truth = np.where(label == NODATA, 2, label)
        iou = per_tile.set_index("tile_id").loc[tile_id, "iou"]
        panels = [(image[0], "gray", f"{tile_id}\nVV (dB, scaled)"), (truth, cmap, "Ground truth"),
                  (pred, cmap, f"Prediction (tile IoU {iou:.2f})")]
        for col, (data, cm, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(data, cmap=cm, vmin=0, vmax=1 if cm == "gray" else 2, interpolation="nearest")
            ax.set_title(title, fontsize=8, color=INK)
            ax.axis("off")
    fig.tight_layout()
    fig.text(0.01, 0.0, f"{run_dir.name}, {partition} split. Blue = water, grey = nodata. "
             "Tiles: wettest labelled tile of each event first, then the next wettest.", fontsize=8, color=MUTED, ha="left", va="top")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return tiles


def main() -> None:
    import argparse

    from src.utils import REPO_ROOT, load_config

    parser = argparse.ArgumentParser(description="Summarise finished runs: tables, gap, figures.")
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=REPO_ROOT / "results", type=Path)
    parser.add_argument("--data-root", default=None, type=Path, help="needed for the example-tile figures")
    parser.add_argument("--n-examples", default=8, type=int)
    args = parser.parse_args()

    out_dir, fig_dir = args.out_dir, args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_events = len(load_config(REPO_ROOT / "configs" / "base.yaml")["splits"]["loeo_order"])

    metrics = collect_runs(args.runs_dir)
    if metrics.empty:
        print(f"No finished runs in {args.runs_dir}")
        return
    metrics = metrics[~metrics.run.str.startswith("smoke")]            # smoke runs are never reported
    keep = ["run", "protocol", "fold", "partition", "best_epoch", "best_val_iou", *METRIC_COLS, "tp", "fp", "fn", "tn"]
    for protocol in ("conventional", "eventwise", "loeo"):
        part = metrics[metrics.protocol == protocol]
        if len(part):
            part[keep].to_csv(out_dir / f"metrics_{protocol}.csv", index=False)

    gap = generalisation_gap(metrics, n_events)
    if gap:
        pd.DataFrame([gap]).to_csv(out_dir / "generalisation_gap.csv", index=False)

    figures = []
    for run_name in ["conventional", *sorted(metrics.loc[metrics.protocol != "conventional", "run"].unique())]:
        if (args.runs_dir / run_name / "log.csv").exists():
            name = f"training_curves_{run_name}.png"
            plot_training_curves(args.runs_dir / run_name, fig_dir / name)
            figures.append(name)
    if gap:
        plot_loeo_bars(metrics, gap, fig_dir / "loeo_iou_per_event.png")
        figures.append("loeo_iou_per_event.png")
    if args.data_root:
        for run_name in ("conventional", "loeo_Pakistan"):
            run_dir = args.runs_dir / run_name
            if (run_dir / "best.pt").exists() and (run_dir / "per_tile_test.csv").exists():
                name = f"examples_{run_name}.png"
                tiles = plot_examples(run_dir, args.data_root, fig_dir / name, args.n_examples)
                figures.append(name)
                print(f"examples for {run_name}: {', '.join(tiles)}")

    write_summary(metrics, gap, out_dir, figures)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
