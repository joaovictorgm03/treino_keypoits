"""
Compara dois checkpoints (antes vs depois) lado a lado.

Uso:
    python scripts/compare_models.py \
        --config configs/hrnet_w32_19kpts.yaml \
        --baseline runs/baseline/best.pt \
        --new runs/exp/fold_0/best.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augmentations import build_val_transform
from src.data.coco_dataset import CowFaceKeypointsDataset
from src.data.transforms import decode_heatmaps
from src.models.hrnet_pose import build_model
from src.evaluation.metrics import aggregate_metrics


def evaluate(model, loader, input_size, sigmas, thresholds, device):
    model.eval()
    all_pred, all_gt, all_vis = [], [], []
    with torch.no_grad():
        for batch in loader:
            preds = model(batch["image"].to(device))
            coords, _ = decode_heatmaps(preds, image_size=input_size)
            all_pred.append(coords.cpu().numpy())
            all_gt.append(batch["keypoints_gt"].numpy())
            all_vis.append(batch["visibilities_gt"].numpy())

    pred = np.concatenate(all_pred, 0)
    gt = np.concatenate(all_gt, 0)
    vis = np.concatenate(all_vis, 0)
    bboxes = np.zeros((pred.shape[0], 4))
    bboxes[:, 2] = input_size[0]
    bboxes[:, 3] = input_size[1]
    return aggregate_metrics(pred, gt, vis, bboxes, sigmas, thresholds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_size = tuple(cfg["input"]["image_size"])

    val_tf = build_val_transform(
        cfg["input"]["image_size"], cfg["input"]["mean"], cfg["input"]["std"]
    )
    ds = CowFaceKeypointsDataset(
        annotations_path=cfg["dataset"]["annotations"],
        images_dir=cfg["dataset"]["images_dir"],
        category_id=cfg["dataset"]["category_id"],
        image_size=cfg["input"]["image_size"],
        heatmap_size=cfg["input"]["heatmap_size"],
        heatmap_sigma=cfg["input"]["heatmap_sigma"],
        bbox_padding=cfg["input"]["bbox_padding"],
        flip_pairs=cfg["dataset"]["flip_pairs"],
        transform=val_tf,
        is_train=False,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)

    results = {}
    for tag, ckpt_path in [("baseline", args.baseline), ("new", args.new)]:
        model = build_model(cfg["model"]).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        results[tag] = evaluate(
            model, loader, input_size,
            cfg["dataset"]["sigmas"],
            cfg["validation"]["pck_thresholds"],
            device,
        )

    print("\n=== Comparação ===")
    keys = [
        k for k in results["baseline"].keys()
        if "per_kpt" not in k
    ]
    print(f"{'Métrica':<25s} {'Baseline':>12s} {'Novo':>12s} {'Δ':>10s}")
    for k in keys:
        a, b = results["baseline"][k], results["new"][k]
        delta = b - a
        sign = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
        print(f"{k:<25s} {a:>12.4f} {b:>12.4f} {sign}{abs(delta):>9.4f}")


if __name__ == "__main__":
    main()
