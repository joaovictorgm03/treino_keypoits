"""
Trainer principal: loop de treino + validação com early stopping.

Features:
- Diferentes LRs para backbone (menor) e head (maior) -> fine-tuning estável.
- Gradient clipping para estabilidade.
- Logging completo: loss, métricas PCK/NME/OKS, exemplos visuais.
- Early stopping no val_pck.
- Checkpointing best + last.
"""
from pathlib import Path
from typing import Optional
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.transforms import decode_heatmaps
from ..evaluation.metrics import aggregate_metrics
from .losses import JointsMSELoss
from .schedulers import WarmupCosineScheduler


class Trainer:
    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: str = "cuda",
        output_dir: str = "./runs/exp",
        wandb_run=None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.wandb_run = wandb_run

        self.criterion = JointsMSELoss(use_target_weight=True)

        # Optimizer com LR diferente para backbone e head
        train_cfg = cfg["training"]
        backbone_lr = train_cfg["lr"] * train_cfg.get("backbone_lr_mult", 1.0)
        param_groups = [
            {"params": model.backbone_parameters(), "lr": backbone_lr},
            {"params": model.head_parameters(), "lr": train_cfg["lr"]},
        ]
        self.optimizer = torch.optim.AdamW(
            param_groups, weight_decay=train_cfg["weight_decay"]
        )

        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=train_cfg["warmup_epochs"],
            total_epochs=train_cfg["epochs"],
            min_lr=train_cfg["min_lr"],
        )

        self.best_metric = -float("inf")
        self.epochs_no_improve = 0
        self.early_stopping_patience = train_cfg["early_stopping_patience"]
        self.early_stopping_metric = train_cfg["early_stopping_metric"]
        self.grad_clip = train_cfg.get("grad_clip_norm", 0)

        self.input_size = tuple(cfg["input"]["image_size"])
        self.pck_thresholds = cfg["validation"]["pck_thresholds"]
        self.sigmas = cfg["dataset"]["sigmas"]

    # -------------------------------------------------------------------------

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        running = 0.0
        n = 0
        t0 = time.time()
        for batch in self.train_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["target"].to(self.device, non_blocking=True)
            target_weights = batch["target_weight"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            preds = self.model(images)
            loss = self.criterion(preds, targets, target_weights)
            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
            self.optimizer.step()

            running += loss.item() * images.size(0)
            n += images.size(0)

        avg_loss = running / max(1, n)
        dt = time.time() - t0
        print(f"[ep {epoch:03d}] train_loss={avg_loss:.5f} ({dt:.1f}s)")
        return avg_loss

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        all_pred, all_gt, all_vis, all_bbox = [], [], [], []
        running_loss = 0.0
        n = 0

        for batch in self.val_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["target"].to(self.device, non_blocking=True)
            target_weights = batch["target_weight"].to(self.device, non_blocking=True)

            preds = self.model(images)
            loss = self.criterion(preds, targets, target_weights)
            running_loss += loss.item() * images.size(0)
            n += images.size(0)

            coords, _ = decode_heatmaps(preds, image_size=self.input_size)
            all_pred.append(coords.cpu().numpy())
            all_gt.append(batch["keypoints_gt"].numpy())
            all_vis.append(batch["visibilities_gt"].numpy())
            all_bbox.append(batch["bbox"].numpy())

        pred = np.concatenate(all_pred, axis=0)
        gt = np.concatenate(all_gt, axis=0)
        vis = np.concatenate(all_vis, axis=0)
        bboxes = np.concatenate(all_bbox, axis=0)

        # Para métricas, precisamos das bboxes ORIGINAIS (das anotações),
        # mas como o crop foi feito com bbox expandida, e os keypoints estão
        # no espaço do crop, usamos as próprias dimensões do crop como escala.
        # Aqui usamos bboxes do crop -> diagonal e área do crop expandido.
        bboxes_for_metric = np.zeros_like(bboxes)
        bboxes_for_metric[:, 0] = 0
        bboxes_for_metric[:, 1] = 0
        bboxes_for_metric[:, 2] = self.input_size[0]
        bboxes_for_metric[:, 3] = self.input_size[1]

        metrics = aggregate_metrics(
            pred=pred,
            gt=gt,
            visibilities=vis,
            bboxes=bboxes_for_metric,
            sigmas=self.sigmas,
            pck_thresholds=self.pck_thresholds,
        )
        # Prefixa com 'val_' para que o early_stopping_metric do YAML (ex.:
        # 'val_pck@0.05') case com as chaves emitidas. Mantém também 'val_loss'.
        metrics = {
            (k if k.startswith("val_") else f"val_{k}"): v
            for k, v in metrics.items()
        }
        metrics["val_loss"] = running_loss / max(1, n)
        return metrics

    # -------------------------------------------------------------------------

    def fit(self, max_epochs: int) -> dict:
        import json
        history = []
        for epoch in range(max_epochs):
            train_loss = self.train_one_epoch(epoch)
            metrics = self.validate()
            self.scheduler.step()

            row = {"epoch": epoch, "train_loss": train_loss, **metrics}
            history.append(row)
            self._log(row)
            # Persiste histórico a cada época (sobrescreve, mantém último estado)
            scalar_history = [
                {k: v for k, v in r.items()
                 if isinstance(v, (int, float)) and "per_kpt" not in k}
                for r in history
            ]
            (self.output_dir / "history.json").write_text(
                json.dumps(scalar_history, indent=2)
            )

            current = metrics.get(self.early_stopping_metric, -float("inf"))
            improved = current > self.best_metric
            if improved:
                self.best_metric = current
                self.epochs_no_improve = 0
                self._save_checkpoint("best.pt", epoch, metrics)
                print(f"  ✔ novo melhor {self.early_stopping_metric}={current:.4f}")
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.early_stopping_patience:
                    print(
                        f"Early stopping: sem melhora há "
                        f"{self.early_stopping_patience} epochs."
                    )
                    break

            self._save_checkpoint("last.pt", epoch, metrics)

        return {"best_metric": self.best_metric, "history": history}

    # -------------------------------------------------------------------------

    def _log(self, row: dict) -> None:
        log_str = " | ".join(
            f"{k}={v:.4f}"
            for k, v in row.items()
            if isinstance(v, (int, float)) and "per_kpt" not in k
        )
        print(f"  {log_str}")
        if self.wandb_run is not None:
            scalar = {
                k: v
                for k, v in row.items()
                if isinstance(v, (int, float)) and "per_kpt" not in k
            }
            self.wandb_run.log(scalar, step=row["epoch"])

    def _save_checkpoint(self, name: str, epoch: int, metrics: dict) -> None:
        path = self.output_dir / name
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics,
                "config": self.cfg,
            },
            path,
        )
