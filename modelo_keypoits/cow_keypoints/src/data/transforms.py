"""
Geração de heatmaps gaussianos (target) e decodificação (predição -> coords).

Por que heatmaps em vez de regressão direta?
- Supervisão DENSA: cada pixel do heatmap é um alvo, não só 19 pontos.
- Treina muito melhor com pouco dado (90 imagens no nosso caso).
- Permite incerteza espacial: o modelo aprende uma distribuição, não um número.
- É a abordagem de HRNet, Hourglass, RTMPose etc.
"""
from typing import Tuple
import numpy as np
import torch


def generate_target_heatmaps(
    keypoints: np.ndarray,           # (K, 2) em coords da imagem de entrada
    visibilities: np.ndarray,        # (K,) 0/1/2
    image_size: Tuple[int, int],     # (W, H) da imagem de entrada
    heatmap_size: Tuple[int, int],   # (W, H) do heatmap (tipicamente 1/4)
    sigma: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera heatmaps gaussianos para cada keypoint.

    Returns:
        target: (K, H_hm, W_hm) com gaussiana centrada em cada keypoint.
        target_weight: (K, 1) — 1 se keypoint visível, 0 caso contrário.
                       Usado pela loss para mascarar keypoints não anotados.
    """
    num_kpts = keypoints.shape[0]
    img_w, img_h = image_size
    hm_w, hm_h = heatmap_size

    target = np.zeros((num_kpts, hm_h, hm_w), dtype=np.float32)
    target_weight = np.zeros((num_kpts, 1), dtype=np.float32)

    # Razão entre tamanho da imagem e tamanho do heatmap
    feat_stride_x = img_w / hm_w
    feat_stride_y = img_h / hm_h

    # Tamanho do "kernel gaussiano" em pixels do heatmap.
    # Regra prática: 3*sigma cobre ~99% da gaussiana.
    tmp_size = int(sigma * 3)

    for k in range(num_kpts):
        if visibilities[k] == 0:
            # Keypoint não anotado -> peso zero (loss ignora)
            continue

        # Coordenada do keypoint no espaço do heatmap
        mu_x = keypoints[k, 0] / feat_stride_x
        mu_y = keypoints[k, 1] / feat_stride_y

        # Bounding box do kernel gaussiano (top-left e bottom-right)
        ul = [int(mu_x - tmp_size), int(mu_y - tmp_size)]
        br = [int(mu_x + tmp_size + 1), int(mu_y + tmp_size + 1)]

        # Se a gaussiana inteira está fora do heatmap, marca como inválido
        if ul[0] >= hm_w or ul[1] >= hm_h or br[0] < 0 or br[1] < 0:
            target_weight[k] = 0
            continue

        # Geração do kernel gaussiano centrado em (tmp_size, tmp_size)
        size = 2 * tmp_size + 1
        x = np.arange(0, size, 1, np.float32)
        y = x[:, np.newaxis]
        x0 = y0 = size // 2
        # Centro fracionário corrigido (offset entre pixel central e mu real)
        x_offset = mu_x - int(mu_x)
        y_offset = mu_y - int(mu_y)
        gaussian = np.exp(
            -((x - x0 - x_offset) ** 2 + (y - y0 - y_offset) ** 2)
            / (2 * sigma ** 2)
        )

        # Recortes válidos no heatmap e no kernel
        g_x = max(0, -ul[0]), min(br[0], hm_w) - ul[0]
        g_y = max(0, -ul[1]), min(br[1], hm_h) - ul[1]
        img_x = max(0, ul[0]), min(br[0], hm_w)
        img_y = max(0, ul[1]), min(br[1], hm_h)

        target[k, img_y[0]:img_y[1], img_x[0]:img_x[1]] = gaussian[
            g_y[0]:g_y[1], g_x[0]:g_x[1]
        ]
        target_weight[k] = 1.0

    return target, target_weight


def decode_heatmaps(
    heatmaps: torch.Tensor,         # (B, K, H_hm, W_hm)
    image_size: Tuple[int, int],    # (W, H) da imagem de entrada
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decodifica heatmaps em coordenadas + scores.

    Usa a técnica padrão do HRNet:
    1. Encontra o argmax em cada heatmap.
    2. Aplica refinamento sub-pixel olhando os 4 vizinhos do argmax
       (deslocamento de 0.25 px na direção do gradiente).
    3. Reescala para o espaço da imagem de entrada.

    Returns:
        coords: (B, K, 2) coordenadas no espaço da imagem.
        scores: (B, K) valor do pico (confiança).
    """
    B, K, H, W = heatmaps.shape
    img_w, img_h = image_size

    heatmaps_flat = heatmaps.reshape(B, K, -1)
    scores, idx = heatmaps_flat.max(dim=2)            # (B, K)
    coords = torch.zeros(B, K, 2, device=heatmaps.device)
    coords[..., 0] = idx % W
    coords[..., 1] = torch.div(idx, W, rounding_mode="floor")

    # Refinamento sub-pixel
    for b in range(B):
        for k in range(K):
            x, y = int(coords[b, k, 0]), int(coords[b, k, 1])
            if 1 < x < W - 1 and 1 < y < H - 1:
                hm = heatmaps[b, k]
                dx = hm[y, x + 1] - hm[y, x - 1]
                dy = hm[y + 1, x] - hm[y - 1, x]
                coords[b, k, 0] += torch.sign(dx) * 0.25
                coords[b, k, 1] += torch.sign(dy) * 0.25

    # Reescalar do espaço do heatmap para o espaço da imagem
    coords[..., 0] *= img_w / W
    coords[..., 1] *= img_h / H

    return coords, scores


def coords_crop_to_original(
    coords: np.ndarray,              # (K, 2) no espaço do crop normalizado
    crop_size: Tuple[int, int],      # (W, H) do crop alimentado ao modelo
    bbox: Tuple[float, float, float, float],  # (x, y, w, h) da bbox original
) -> np.ndarray:
    """
    Reprojeta coordenadas do espaço do crop para o espaço da imagem original.

    O crop foi feito a partir da bbox (x,y,w,h) e redimensionado para crop_size.
    Para voltar à imagem original: aplicar a transformação inversa.
    """
    cw, ch = crop_size
    bx, by, bw, bh = bbox
    out = coords.copy().astype(np.float32)
    out[:, 0] = bx + out[:, 0] * (bw / cw)
    out[:, 1] = by + out[:, 1] * (bh / ch)
    return out
