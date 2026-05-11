"""
Pipeline de inferência end-to-end:
  imagem -> detector de face -> bbox -> crop -> modelo de keypoints -> coords

O detector é injetado como callable (qualquer interface que receba imagem RGB
e retorne lista de bboxes [x, y, w, h]). Isso desacopla o pipeline do detector
específico que você já tem.
"""
from typing import Callable, List, Tuple

import cv2
import numpy as np
import torch

from ..data.transforms import decode_heatmaps, coords_crop_to_original


class KeypointInferencePipeline:
    def __init__(
        self,
        model: torch.nn.Module,
        face_detector: Callable[[np.ndarray], List[List[float]]],
        image_size: Tuple[int, int],
        mean: List[float],
        std: List[float],
        bbox_padding: float = 0.20,
        device: str = "cuda",
    ):
        self.model = model.to(device).eval()
        self.face_detector = face_detector
        self.image_size = image_size
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.bbox_padding = bbox_padding
        self.device = device

    def _expand_and_square(
        self, bbox: List[float], W: int, H: int
    ) -> Tuple[float, float, float, float]:
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * (1 + self.bbox_padding)
        nx = max(0, cx - side / 2)
        ny = max(0, cy - side / 2)
        nw = min(side, W - nx)
        nh = min(side, H - ny)
        return nx, ny, nw, nh

    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        """Resize + normalize + ToTensor."""
        crop_resized = cv2.resize(crop, self.image_size)
        crop_norm = crop_resized.astype(np.float32) / 255.0
        crop_norm = (crop_norm - self.mean) / self.std
        tensor = torch.from_numpy(crop_norm).permute(2, 0, 1).unsqueeze(0)
        return tensor

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> List[dict]:
        """
        image: HxWxC RGB.
        Retorna lista de dicts (uma por face detectada):
          {bbox, keypoints (K,2), scores (K,)}
        """
        H, W = image.shape[:2]
        bboxes = self.face_detector(image)
        results = []

        for bbox in bboxes:
            ex_bbox = self._expand_and_square(bbox, W, H)
            bx, by, bw, bh = [int(v) for v in ex_bbox]
            crop = image[by : by + bh, bx : bx + bw]
            if crop.size == 0:
                continue

            tensor = self._preprocess(crop).to(self.device)
            heatmaps = self.model(tensor)                # (1, K, H_hm, W_hm)
            coords, scores = decode_heatmaps(
                heatmaps, image_size=self.image_size
            )
            coords_np = coords[0].cpu().numpy()          # (K, 2) no espaço crop
            scores_np = scores[0].cpu().numpy()

            # Reprojeta para imagem original
            kpts_orig = coords_crop_to_original(
                coords_np, self.image_size, ex_bbox
            )
            results.append(
                {
                    "bbox": ex_bbox,
                    "keypoints": kpts_orig,
                    "scores": scores_np,
                }
            )
        return results
