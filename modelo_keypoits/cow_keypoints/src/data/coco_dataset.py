"""
Dataset COCO Keypoints customizado para faces de vacas.

Pipeline de cada amostra:
1. Carregar imagem completa.
2. Pegar a bbox de face (do detector já existente, ou da anotação ground-truth).
3. Expandir bbox em N% para dar margem.
4. Recortar a região (cow face crop).
5. Transformar coordenadas dos keypoints para o sistema do crop.
6. Aplicar augmentation (que opera no crop).
7. Gerar heatmaps gaussianos.
8. Tratar flip horizontal trocando pares simétricos de keypoints.
"""
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import generate_target_heatmaps


class CowFaceKeypointsDataset(Dataset):
    """Dataset top-down: cada amostra é um crop de face já com bbox conhecida."""

    def __init__(
        self,
        annotations_path: str,
        images_dir: str,
        category_id: int,
        image_size: Tuple[int, int],
        heatmap_size: Tuple[int, int],
        heatmap_sigma: float,
        bbox_padding: float,
        flip_pairs: List[List[int]],
        transform=None,
        sample_indices: Optional[List[int]] = None,
        is_train: bool = True,
    ):
        self.annotations_path = annotations_path
        self.images_dir = Path(images_dir)
        self.category_id = category_id
        self.image_size = tuple(image_size)
        self.heatmap_size = tuple(heatmap_size)
        self.heatmap_sigma = heatmap_sigma
        self.bbox_padding = bbox_padding
        self.flip_pairs = flip_pairs
        self.transform = transform
        self.is_train = is_train

        self.samples = self._load_coco(annotations_path)
        if sample_indices is not None:
            self.samples = [self.samples[i] for i in sample_indices]

        self.num_keypoints = self._infer_num_kpts()

    def _load_coco(self, path: str) -> List[Dict]:
        """Lê JSON COCO e retorna lista de dicts {image, annotation}."""
        with open(path) as f:
            coco = json.load(f)

        images_by_id = {img["id"]: img for img in coco["images"]}
        samples = []
        for ann in coco["annotations"]:
            if ann["category_id"] != self.category_id:
                continue
            if ann.get("num_keypoints", 0) == 0:
                continue
            img_info = images_by_id.get(ann["image_id"])
            if img_info is None:
                continue
            samples.append({"image": img_info, "ann": ann})
        return samples

    def _infer_num_kpts(self) -> int:
        if not self.samples:
            return 0
        return len(self.samples[0]["ann"]["keypoints"]) // 3

    def __len__(self) -> int:
        return len(self.samples)

    # -------------------------------------------------------------------------
    # Lógica principal
    # -------------------------------------------------------------------------

    def _expand_bbox(
        self, bbox: List[float], img_w: int, img_h: int
    ) -> Tuple[float, float, float, float]:
        """
        Expande a bbox em `bbox_padding` e a torna QUADRADA.
        Quadrada porque vamos redimensionar para um crop quadrado e queremos
        evitar distorção de aspecto (que prejudica precisão de keypoints).
        """
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        # Lado quadrado é o maior dos dois multiplicado pelo fator de expansão
        side = max(w, h) * (1 + self.bbox_padding)
        nx = max(0, cx - side / 2)
        ny = max(0, cy - side / 2)
        nw = min(side, img_w - nx)
        nh = min(side, img_h - ny)
        return nx, ny, nw, nh

    def _apply_flip(
        self, image: np.ndarray, keypoints: np.ndarray, vis: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Flip horizontal manual com troca de pares simétricos.
        Albumentations não faz a troca; precisa ser feito aqui.
        """
        h, w = image.shape[:2]
        image = np.ascontiguousarray(image[:, ::-1])
        keypoints = keypoints.copy()
        keypoints[:, 0] = w - 1 - keypoints[:, 0]

        # Troca pares
        new_kpts = keypoints.copy()
        new_vis = vis.copy()
        for left, right in self.flip_pairs:
            new_kpts[left] = keypoints[right]
            new_kpts[right] = keypoints[left]
            new_vis[left] = vis[right]
            new_vis[right] = vis[left]
        return image, new_kpts, new_vis

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        img_info = sample["image"]
        ann = sample["ann"]

        # 1. Carregar imagem
        img_path = self.images_dir / img_info["file_name"]
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Imagem não encontrada: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        H, W = image.shape[:2]

        # 2-3. Bbox expandida
        bbox = self._expand_bbox(ann["bbox"], W, H)
        bx, by, bw, bh = [int(v) for v in bbox]

        # 4. Recortar
        crop = image[by : by + bh, bx : bx + bw].copy()

        # 5. Coordenadas dos keypoints relativas ao crop
        kpts_flat = np.array(ann["keypoints"], dtype=np.float32).reshape(-1, 3)
        keypoints = kpts_flat[:, :2].copy()
        visibilities = kpts_flat[:, 2].copy()
        keypoints[:, 0] -= bx
        keypoints[:, 1] -= by

        # 6. Flip horizontal manual (50% no treino) com troca de pares
        if self.is_train and random.random() < 0.5:
            crop, keypoints, visibilities = self._apply_flip(
                crop, keypoints, visibilities
            )

        # 7. Augmentation Albumentations (operam no crop)
        if self.transform is not None:
            transformed = self.transform(
                image=crop,
                keypoints=keypoints.tolist(),
                visibilities=visibilities.tolist(),
            )
            image_t = transformed["image"]                            # tensor CHW
            kpts_t = np.array(transformed["keypoints"], dtype=np.float32)
            vis_t = np.array(transformed["visibilities"], dtype=np.float32)
        else:
            image_t = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
            kpts_t = keypoints
            vis_t = visibilities

        # Após augmentation, alguns keypoints podem ter saído da imagem
        in_w, in_h = self.image_size
        out_of_bounds = (
            (kpts_t[:, 0] < 0)
            | (kpts_t[:, 0] >= in_w)
            | (kpts_t[:, 1] < 0)
            | (kpts_t[:, 1] >= in_h)
        )
        vis_t = np.where(out_of_bounds, 0, vis_t)

        # 8. Gerar heatmaps target
        target, target_weight = generate_target_heatmaps(
            keypoints=kpts_t,
            visibilities=vis_t,
            image_size=self.image_size,
            heatmap_size=self.heatmap_size,
            sigma=self.heatmap_sigma,
        )

        return {
            "image": image_t,                                # tensor CHW
            "target": torch.from_numpy(target),              # (K, H, W)
            "target_weight": torch.from_numpy(target_weight),# (K, 1)
            "keypoints_gt": torch.from_numpy(kpts_t),        # (K, 2) no crop
            "visibilities_gt": torch.from_numpy(vis_t),      # (K,)
            "bbox": torch.tensor(bbox, dtype=torch.float32), # bbox usada no crop
            "image_id": img_info["id"],
            "ann_id": ann["id"],
            "file_name": img_info["file_name"],
        }
