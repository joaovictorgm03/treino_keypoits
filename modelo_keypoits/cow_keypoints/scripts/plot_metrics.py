"""
Geração de gráficos de análise para um checkpoint treinado.

Roda validação no mesmo split que o trainer usa e plota:
  1. PCK por keypoint nos 3 thresholds (barras agrupadas)
  2. Erro pixel médio por keypoint (barras)
  3. Boxplot do erro pixel por keypoint (mediana, quartis, outliers)
  4. Scatter de erros (Δx, Δy) por keypoint — bias vs variância
  5. Distribuição de OKS por amostra (histograma)
  6. Card-resumo das métricas globais

Uso:
    python scripts/plot_metrics.py \
        --config configs/hrnet_w32_19kpts.yaml \
        --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
        --output-dir plots/
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
import matplotlib

matplotlib.use("Agg")  # não precisa display
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augmentations import build_val_transform
from src.data.coco_dataset import CowFaceKeypointsDataset
from src.data.transforms import decode_heatmaps
from src.evaluation.metrics import aggregate_metrics
from src.models.hrnet_pose import build_model
from src.utils.kfold import make_kfold_splits


# ----------------------------------------------------------------------------
# Coleta dados
# ----------------------------------------------------------------------------

def run_validation(model, val_loader, device, image_size):
    """Roda inferência no val_loader, retorna pred, gt, vis, bboxes."""
    model.eval()
    all_pred, all_gt, all_vis, all_bbox = [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device, non_blocking=True)
            preds = model(images)
            coords, _ = decode_heatmaps(preds, image_size=image_size)
            all_pred.append(coords.cpu().numpy())
            all_gt.append(batch["keypoints_gt"].numpy())
            all_vis.append(batch["visibilities_gt"].numpy())
            all_bbox.append(batch["bbox"].numpy())
    return (
        np.concatenate(all_pred),
        np.concatenate(all_gt),
        np.concatenate(all_vis),
        np.concatenate(all_bbox),
    )


def per_kpt_pixel_error(pred, gt, vis):
    """Lista de erros pixel (norm L2) por keypoint, agrupando por kpt index."""
    K = pred.shape[1]
    errors = [[] for _ in range(K)]
    for i in range(pred.shape[0]):
        for k in range(K):
            if vis[i, k] > 0:
                d = pred[i, k] - gt[i, k]
                errors[k].append(float(np.linalg.norm(d)))
    return errors  # K listas de tamanhos variados


def per_kpt_xy_delta(pred, gt, vis):
    """Diferenças (Δx, Δy) por keypoint, em pixels do crop."""
    K = pred.shape[1]
    deltas = [[] for _ in range(K)]
    for i in range(pred.shape[0]):
        for k in range(K):
            if vis[i, k] > 0:
                d = pred[i, k] - gt[i, k]
                deltas[k].append((float(d[0]), float(d[1])))
    return deltas


def per_sample_oks(pred, gt, vis, bboxes, sigmas):
    """OKS por amostra (mesma fórmula do COCO/aggregate_metrics)."""
    sigmas = np.asarray(sigmas)
    N = pred.shape[0]
    oks_list = np.zeros(N, dtype=np.float32)
    for i in range(N):
        v = vis[i] > 0
        if not v.any():
            oks_list[i] = np.nan
            continue
        d2 = np.sum((pred[i] - gt[i]) ** 2, axis=1)
        bw, bh = bboxes[i, 2], bboxes[i, 3]
        area = max(bw * bh, 1.0)
        e = d2 / (2.0 * (sigmas ** 2) * area + 1e-9)
        oks_list[i] = float(np.exp(-e[v]).mean())
    return oks_list


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_pck_per_kpt(metrics, names, thresholds, out_path):
    K = len(names)
    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.25
    x = np.arange(K)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, t in enumerate(thresholds):
        per = metrics[f"pck@{t:.2f}_per_kpt"]
        ax.bar(x + (i - 1) * width, per, width=width, label=f"PCK@{t:.2f}", color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PCK")
    ax.set_title("PCK por keypoint (3 thresholds)")
    ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, label="95% ref.")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_error_bar(errors_per_kpt, names, out_path, image_size):
    means = [np.mean(e) if e else 0 for e in errors_per_kpt]
    stds = [np.std(e) if e else 0 for e in errors_per_kpt]
    K = len(names)
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(np.arange(K), means, yerr=stds, capsize=3, color="#9467bd", alpha=0.85)
    ax.set_xticks(np.arange(K))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Erro pixel L2 (média ± std) — espaço do crop")
    ax.set_title(f"Erro absoluto por keypoint  ·  crop {image_size[0]}×{image_size[1]}")
    ax.grid(axis="y", alpha=0.3)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                f"{m:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_error_box(errors_per_kpt, names, out_path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.boxplot(errors_per_kpt, tick_labels=names, showfliers=True,
               flierprops=dict(marker="x", markersize=3, alpha=0.5))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Erro pixel L2 (px)")
    ax.set_title("Distribuição do erro por keypoint  ·  mediana, IQR e outliers")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_xy_scatter(deltas_per_kpt, names, out_path):
    """Bias vs variância: nuvem de (Δx, Δy) por keypoint."""
    K = len(names)
    cols, rows = 5, 4   # 19 keypoints cabem em 4×5
    fig, axes = plt.subplots(rows, cols, figsize=(14, 11), sharex=True, sharey=True)
    # Faixa simétrica baseada no maior valor
    flat = [d for kpt in deltas_per_kpt for d in kpt]
    if flat:
        m = max(abs(v) for tup in flat for v in tup) * 1.1
    else:
        m = 5.0
    for k in range(rows * cols):
        ax = axes[k // cols, k % cols]
        if k < K:
            arr = np.asarray(deltas_per_kpt[k]) if deltas_per_kpt[k] else np.zeros((0, 2))
            ax.scatter(arr[:, 0], arr[:, 1], s=8, alpha=0.5, color="#d62728")
            mean = arr.mean(axis=0) if len(arr) else np.zeros(2)
            ax.plot(mean[0], mean[1], "k+", markersize=12, mew=2)
            ax.set_title(names[k], fontsize=8)
            ax.axhline(0, color="gray", lw=0.5)
            ax.axvline(0, color="gray", lw=0.5)
            ax.set_xlim(-m, m); ax.set_ylim(-m, m)
            ax.set_aspect("equal")
        else:
            ax.set_visible(False)
    fig.suptitle("Erros (Δx, Δy) por keypoint  ·  cruz preta = viés médio", fontsize=11)
    fig.text(0.5, 0.04, "Δx (px)", ha="center")
    fig.text(0.04, 0.5, "Δy (px)", va="center", rotation="vertical")
    fig.tight_layout(rect=[0.05, 0.05, 1, 0.97])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_oks_distribution(oks_per_sample, out_path):
    valid = oks_per_sample[~np.isnan(oks_per_sample)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(valid, bins=30, color="#17becf", edgecolor="white")
    ax.axvline(valid.mean(), color="red", lw=2, label=f"média = {valid.mean():.3f}")
    ax.axvline(np.median(valid), color="green", lw=2, ls="--",
               label=f"mediana = {np.median(valid):.3f}")
    ax.set_xlabel("OKS por amostra")
    ax.set_ylabel("Frequência")
    ax.set_title(f"Distribuição de OKS no conjunto de validação (N={len(valid)})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_summary_card(metrics, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axis("off")
    rows = [
        ("PCK@0.05", metrics["pck@0.05"]),
        ("PCK@0.10", metrics["pck@0.10"]),
        ("PCK@0.20", metrics["pck@0.20"]),
        ("NME (↓ é bom)", metrics["nme"]),
        ("OKS mean", metrics["oks_mean"]),
        ("OKS AP@0.50", metrics["oks_AP@0.50"]),
        ("OKS AP@0.75", metrics["oks_AP@0.75"]),
    ]
    y = 0.92
    ax.text(0.5, 0.97, "Resumo de métricas — validação",
            ha="center", fontsize=14, weight="bold")
    for label, val in rows:
        ax.text(0.10, y, label, fontsize=12)
        ax.text(0.90, y, f"{val:.4f}", fontsize=12, ha="right",
                weight="bold", color="#1f77b4")
        ax.axhline(y - 0.025, xmin=0.05, xmax=0.95, color="lightgray", lw=0.5)
        y -= 0.10
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------

def build_val_loader(cfg):
    """Reproduz a split do trainer (mesmo seed/fold-0)."""
    val_tf = build_val_transform(
        image_size=cfg["input"]["image_size"],
        mean=cfg["input"]["mean"],
        std=cfg["input"]["std"],
    )
    common = dict(
        annotations_path=cfg["dataset"]["annotations"],
        images_dir=cfg["dataset"]["images_dir"],
        category_id=cfg["dataset"]["category_id"],
        image_size=cfg["input"]["image_size"],
        heatmap_size=cfg["input"]["heatmap_size"],
        heatmap_sigma=cfg["input"]["heatmap_sigma"],
        bbox_padding=cfg["input"]["bbox_padding"],
        flip_pairs=cfg["dataset"]["flip_pairs"],
    )
    probe = CowFaceKeypointsDataset(**common, transform=None, is_train=False)
    N = len(probe)

    if cfg["validation"].get("use_kfold", True):
        folds = make_kfold_splits(
            N, n_folds=cfg["validation"]["n_folds"], seed=cfg["experiment"]["seed"]
        )
        _, val_idx = folds[0]
    else:
        rng = np.random.RandomState(cfg["experiment"]["seed"])
        idx = rng.permutation(N)
        val_idx = idx[int(0.8 * N) :]

    val_ds = CowFaceKeypointsDataset(
        **common, transform=val_tf, sample_indices=list(val_idx), is_train=False
    )
    return DataLoader(val_ds, batch_size=cfg["training"]["batch_size"],
                      shuffle=False, num_workers=2, pin_memory=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="plots")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    val_loader = build_val_loader(cfg)
    print(f"Val samples: {len(val_loader.dataset)}")

    model = build_model(cfg["model"])
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device)
    print(f"Loaded checkpoint da época {state.get('epoch')}")

    pred, gt, vis, bboxes = run_validation(
        model, val_loader, device, tuple(cfg["input"]["image_size"])
    )
    print(f"Pred shape: {pred.shape}  GT: {gt.shape}")

    # Métricas usando bboxes do crop (mesma convenção do trainer)
    bboxes_for_metric = np.zeros_like(bboxes)
    bboxes_for_metric[:, 0] = 0
    bboxes_for_metric[:, 1] = 0
    bboxes_for_metric[:, 2] = cfg["input"]["image_size"][0]
    bboxes_for_metric[:, 3] = cfg["input"]["image_size"][1]
    metrics = aggregate_metrics(
        pred=pred, gt=gt, visibilities=vis,
        bboxes=bboxes_for_metric,
        sigmas=cfg["dataset"]["sigmas"],
        pck_thresholds=cfg["validation"]["pck_thresholds"],
    )

    names = cfg["dataset"]["keypoint_names"]
    thresholds = cfg["validation"]["pck_thresholds"]

    print("\nGerando gráficos...")
    plot_summary_card(metrics, out_dir / "00_resumo.png")
    plot_pck_per_kpt(metrics, names, thresholds, out_dir / "01_pck_por_kpt.png")
    err_per_kpt = per_kpt_pixel_error(pred, gt, vis)
    plot_error_bar(err_per_kpt, names, out_dir / "02_erro_medio_por_kpt.png",
                   cfg["input"]["image_size"])
    plot_error_box(err_per_kpt, names, out_dir / "03_boxplot_erro_por_kpt.png")
    deltas = per_kpt_xy_delta(pred, gt, vis)
    plot_xy_scatter(deltas, names, out_dir / "04_scatter_xy_por_kpt.png")
    oks = per_sample_oks(pred, gt, vis, bboxes_for_metric, cfg["dataset"]["sigmas"])
    plot_oks_distribution(oks, out_dir / "05_oks_distribuicao.png")

    print(f"\n✓ 6 gráficos salvos em {out_dir.resolve()}")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
