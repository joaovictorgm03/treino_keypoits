"""
Script principal de treinamento.

Uso:
    python scripts/train.py --config configs/hrnet_w32_19kpts.yaml
    python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --fold 0
    python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --no-kfold

K-fold:
- Por padrão, treina 5 folds e reporta média ± desvio.
- --fold N treina apenas o fold N (útil para distribuir em múltiplas GPUs).
- --no-kfold faz uma única split 80/20.
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# Permite rodar diretamente sem instalar como pacote
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augmentations import build_train_transform, build_val_transform
from src.data.coco_dataset import CowFaceKeypointsDataset
from src.models.hrnet_pose import build_model
from src.training.trainer import Trainer
from src.utils.kfold import make_kfold_splits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False  # True ralenta muito
    torch.backends.cudnn.benchmark = True


def build_dataloaders(cfg, train_idx, val_idx):
    ds_cfg = cfg["dataset"]
    in_cfg = cfg["input"]
    aug_cfg = cfg["augmentation"]
    tr_cfg = cfg["training"]

    train_tf = build_train_transform(
        image_size=in_cfg["image_size"],
        mean=in_cfg["mean"],
        std=in_cfg["std"],
        aug_cfg=aug_cfg,
    )
    val_tf = build_val_transform(
        image_size=in_cfg["image_size"],
        mean=in_cfg["mean"],
        std=in_cfg["std"],
    )

    common = dict(
        annotations_path=ds_cfg["annotations"],
        images_dir=ds_cfg["images_dir"],
        category_id=ds_cfg["category_id"],
        image_size=in_cfg["image_size"],
        heatmap_size=in_cfg["heatmap_size"],
        heatmap_sigma=in_cfg["heatmap_sigma"],
        bbox_padding=in_cfg["bbox_padding"],
        flip_pairs=ds_cfg["flip_pairs"],
    )

    train_ds = CowFaceKeypointsDataset(
        **common, transform=train_tf, sample_indices=list(train_idx),
        is_train=True,
    )
    val_ds = CowFaceKeypointsDataset(
        **common, transform=val_tf, sample_indices=list(val_idx),
        is_train=False,
    )
    print(f"  Dataset: train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=tr_cfg["batch_size"],
        shuffle=True,
        num_workers=tr_cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tr_cfg["batch_size"],
        shuffle=False,
        num_workers=tr_cfg["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader


def init_wandb(cfg, fold: int):
    if not cfg["logging"].get("use_wandb", False):
        return None
    try:
        import wandb
    except ImportError:
        print("W&B não instalado, pulando logging.")
        return None
    return wandb.init(
        project=cfg["logging"]["wandb_project"],
        entity=cfg["logging"].get("wandb_entity"),
        name=f"{cfg['experiment']['name']}_fold{fold}",
        config=cfg,
        reinit=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--fold", type=int, default=None,
                        help="Treina só este fold (0..n-1). Se omitido, todos.")
    parser.add_argument("--no-kfold", action="store_true",
                        help="Single 80/20 split em vez de K-fold.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["experiment"]["seed"])

    # Conta amostras totais (carrega anotações uma vez para descobrir N)
    probe = CowFaceKeypointsDataset(
        annotations_path=cfg["dataset"]["annotations"],
        images_dir=cfg["dataset"]["images_dir"],
        category_id=cfg["dataset"]["category_id"],
        image_size=cfg["input"]["image_size"],
        heatmap_size=cfg["input"]["heatmap_size"],
        heatmap_sigma=cfg["input"]["heatmap_sigma"],
        bbox_padding=cfg["input"]["bbox_padding"],
        flip_pairs=cfg["dataset"]["flip_pairs"],
        transform=None,
        is_train=False,
    )
    N = len(probe)
    print(f"Total de amostras: {N}")

    # Define folds
    if args.no_kfold or not cfg["validation"].get("use_kfold", True):
        rng = np.random.RandomState(cfg["experiment"]["seed"])
        idx = rng.permutation(N)
        split = int(0.8 * N)
        folds = [(idx[:split], idx[split:])]
    else:
        folds = make_kfold_splits(
            N,
            n_folds=cfg["validation"]["n_folds"],
            seed=cfg["experiment"]["seed"],
        )

    fold_results = []
    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        if args.fold is not None and fold_id != args.fold:
            continue
        print(f"\n{'='*60}\nFold {fold_id}\n{'='*60}")

        train_loader, val_loader = build_dataloaders(cfg, tr_idx, va_idx)
        model = build_model(cfg["model"])
        run = init_wandb(cfg, fold_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        out_dir = (
            Path(cfg["experiment"]["output_dir"])
            / cfg["experiment"]["name"]
            / f"fold_{fold_id}"
        )
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            output_dir=str(out_dir),
            wandb_run=run,
        )
        result = trainer.fit(max_epochs=cfg["training"]["epochs"])
        fold_results.append(result["best_metric"])
        if run is not None:
            run.finish()

    if len(fold_results) > 1:
        print("\n=== Resultado K-fold ===")
        arr = np.array(fold_results)
        print(f"Métrica ({cfg['training']['early_stopping_metric']}):")
        print(f"  Média: {arr.mean():.4f}  Std: {arr.std():.4f}")
        print(f"  Folds: {arr.tolist()}")


if __name__ == "__main__":
    main()
