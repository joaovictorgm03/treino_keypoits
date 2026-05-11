"""
Avalia um checkpoint em um conjunto de validação/teste.

Uso:
    python scripts/evaluate.py \
        --config configs/hrnet_w32_19kpts.yaml \
        --checkpoint runs/exp/fold_0/best.pt \
        --output-vis ./eval_vis
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
import cv2
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augmentations import build_val_transform
from src.data.coco_dataset import CowFaceKeypointsDataset
from src.data.transforms import decode_heatmaps
from src.models.hrnet_pose import build_model
from src.evaluation.metrics import aggregate_metrics
from src.evaluation.visualize import side_by_side


def denormalize(img_tensor, mean, std):
    """Reverte normalização ImageNet para visualização."""
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    arr = img_tensor.cpu().numpy() * std + mean
    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-vis", default=None,
                        help="Diretório para salvar visualizações")
    parser.add_argument("--num-vis", type=int, default=20)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg["model"])
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    print(f"Loaded checkpoint from epoch {state['epoch']}")

    # Dataset completo (todo o JSON, sem split)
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

    all_pred, all_gt, all_vis = [], [], []
    vis_saved = 0
    out_dir = Path(args.output_vis) if args.output_vis else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    input_size = tuple(cfg["input"]["image_size"])

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            preds = model(images)
            coords, _ = decode_heatmaps(preds, image_size=input_size)
            coords_np = coords.cpu().numpy()
            gt_np = batch["keypoints_gt"].numpy()
            vis_np = batch["visibilities_gt"].numpy()

            all_pred.append(coords_np)
            all_gt.append(gt_np)
            all_vis.append(vis_np)

            # Salva visualizações
            if out_dir is not None and vis_saved < args.num_vis:
                for i in range(images.size(0)):
                    if vis_saved >= args.num_vis:
                        break
                    img = denormalize(
                        images[i],
                        cfg["input"]["mean"],
                        cfg["input"]["std"],
                    )
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    canvas = side_by_side(
                        img_bgr,
                        gt_np[i],
                        coords_np[i],
                        vis_np[i],
                        skeleton=cfg["dataset"]["skeleton"],
                    )
                    fname = batch["file_name"][i].replace("/", "_")
                    cv2.imwrite(str(out_dir / f"{vis_saved:03d}_{fname}"), canvas)
                    vis_saved += 1

    pred = np.concatenate(all_pred, 0)
    gt = np.concatenate(all_gt, 0)
    vis = np.concatenate(all_vis, 0)

    bboxes = np.zeros((pred.shape[0], 4))
    bboxes[:, 2] = input_size[0]
    bboxes[:, 3] = input_size[1]

    metrics = aggregate_metrics(
        pred=pred,
        gt=gt,
        visibilities=vis,
        bboxes=bboxes,
        sigmas=cfg["dataset"]["sigmas"],
        pck_thresholds=cfg["validation"]["pck_thresholds"],
    )

    # PCK por keypoint para análise de pontos fracos
    print("\n=== Métricas globais ===")
    for k, v in metrics.items():
        if "per_kpt" in k:
            continue
        print(f"  {k}: {v:.4f}")

    print("\n=== PCK@0.05 por keypoint ===")
    per_kpt = metrics.get("pck@0.05_per_kpt", [])
    for name, val in zip(cfg["dataset"]["keypoint_names"], per_kpt):
        print(f"  {name:24s}: {val:.4f}")


if __name__ == "__main__":
    main()
