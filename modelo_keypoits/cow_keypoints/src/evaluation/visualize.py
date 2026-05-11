"""Visualização: plota keypoints (GT e predição) sobre o crop da face."""
from typing import List, Optional
import numpy as np
import cv2


# Cores BGR distintas para os 19 keypoints (gerar uma vez para consistência)
def _gen_colors(n: int) -> List[tuple]:
    rng = np.random.RandomState(42)
    return [
        tuple(int(c) for c in rng.randint(50, 256, size=3)) for _ in range(n)
    ]


def draw_keypoints(
    image: np.ndarray,                   # HxWxC RGB ou BGR (uint8)
    keypoints: np.ndarray,               # (K, 2)
    visibilities: Optional[np.ndarray] = None,
    skeleton: Optional[List[List[int]]] = None,
    color: Optional[tuple] = None,
    radius: int = 3,
    thickness: int = 2,
) -> np.ndarray:
    """Desenha keypoints e (opcional) esqueleto na imagem."""
    img = image.copy()
    K = keypoints.shape[0]
    colors = _gen_colors(K)

    # Esqueleto primeiro (linhas atrás dos pontos)
    if skeleton is not None:
        for a, b in skeleton:
            if a >= K or b >= K:
                continue
            if visibilities is not None:
                if visibilities[a] == 0 or visibilities[b] == 0:
                    continue
            pt_a = tuple(int(v) for v in keypoints[a])
            pt_b = tuple(int(v) for v in keypoints[b])
            cv2.line(img, pt_a, pt_b, color or (255, 255, 255), thickness)

    # Pontos
    for k in range(K):
        if visibilities is not None and visibilities[k] == 0:
            continue
        pt = tuple(int(v) for v in keypoints[k])
        cv2.circle(img, pt, radius, color or colors[k], -1)
    return img


def side_by_side(
    image: np.ndarray,
    gt_kpts: np.ndarray,
    pred_kpts: np.ndarray,
    visibilities: np.ndarray,
    skeleton: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """Imagem side-by-side com GT à esquerda e predição à direita."""
    left = draw_keypoints(
        image, gt_kpts, visibilities, skeleton, color=(0, 255, 0)
    )
    right = draw_keypoints(
        image, pred_kpts, visibilities, skeleton, color=(0, 0, 255)
    )
    cv2.putText(
        left, "GT", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
    )
    cv2.putText(
        right, "PRED", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
    )
    return np.concatenate([left, right], axis=1)
