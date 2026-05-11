"""
Métricas para avaliação de keypoints.

PCK (Percentage of Correct Keypoints):
  Fração de keypoints cuja distância L2 ao GT é menor que um threshold,
  onde threshold é uma fração de uma escala de referência (geralmente
  diagonal da bbox ou tamanho do torso/cabeça).

NME (Normalized Mean Error):
  Erro médio L2 normalizado por uma escala de referência.
  Métrica padrão em landmark detection facial.

OKS (Object Keypoint Similarity):
  Métrica do COCO que pondera erro por sigma específico de cada keypoint
  e por escala do objeto. Range [0, 1], 1 = perfeito.
  É a métrica usada nos benchmarks oficiais COCO Keypoints.
"""
from typing import List, Optional
import numpy as np


def pck_per_keypoint(
    pred: np.ndarray,             # (N, K, 2)
    gt: np.ndarray,               # (N, K, 2)
    visibilities: np.ndarray,     # (N, K)
    bbox_diagonals: np.ndarray,   # (N,) diagonal da bbox de cada amostra
    thresholds: List[float],
) -> dict:
    """
    Retorna PCK por keypoint e médio, para cada threshold.
    Threshold é fração da diagonal da bbox.
    """
    N, K, _ = pred.shape
    distances = np.linalg.norm(pred - gt, axis=2)            # (N, K)
    normalized = distances / (bbox_diagonals[:, None] + 1e-6)
    mask = visibilities > 0                                  # (N, K)

    out = {}
    for thr in thresholds:
        correct = (normalized < thr) & mask
        # PCK por keypoint (média sobre amostras visíveis)
        per_kpt = np.zeros(K, dtype=np.float32)
        for k in range(K):
            valid = mask[:, k].sum()
            if valid > 0:
                per_kpt[k] = correct[:, k].sum() / valid
        # PCK global (todos os keypoints visíveis)
        total_valid = mask.sum()
        global_pck = correct.sum() / max(1, total_valid)
        out[f"pck@{thr:.2f}"] = float(global_pck)
        out[f"pck@{thr:.2f}_per_kpt"] = per_kpt.tolist()
    return out


def nme(
    pred: np.ndarray,
    gt: np.ndarray,
    visibilities: np.ndarray,
    bbox_diagonals: np.ndarray,
) -> float:
    """Erro médio normalizado pela diagonal da bbox."""
    distances = np.linalg.norm(pred - gt, axis=2)
    normalized = distances / (bbox_diagonals[:, None] + 1e-6)
    mask = visibilities > 0
    if mask.sum() == 0:
        return float("nan")
    return float(normalized[mask].mean())


def oks(
    pred: np.ndarray,             # (N, K, 2)
    gt: np.ndarray,
    visibilities: np.ndarray,
    bbox_areas: np.ndarray,       # (N,) área da bbox
    sigmas: np.ndarray,           # (K,)
) -> np.ndarray:
    """
    OKS por amostra (N,). Igual à definição COCO:
        OKS_i = sum_k exp(-d_k^2 / (2*s^2*k_k^2)) * delta(v>0) / sum delta
    onde s é escala (sqrt(area)), k_k é sigma do keypoint k.
    """
    N, K, _ = pred.shape
    distances = np.linalg.norm(pred - gt, axis=2) ** 2          # (N, K)
    s = np.sqrt(bbox_areas)                                     # (N,)
    denom = 2 * (s[:, None] ** 2) * (sigmas[None, :] ** 2) + 1e-9
    e = distances / denom                                       # (N, K)
    mask = visibilities > 0                                     # (N, K)

    oks_vals = np.zeros(N, dtype=np.float32)
    for n in range(N):
        valid = mask[n]
        if valid.sum() == 0:
            oks_vals[n] = 0.0
            continue
        oks_vals[n] = np.exp(-e[n, valid]).mean()
    return oks_vals


def aggregate_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    visibilities: np.ndarray,
    bboxes: np.ndarray,           # (N, 4) x,y,w,h
    sigmas: List[float],
    pck_thresholds: List[float],
) -> dict:
    """Calcula todas as métricas de uma vez."""
    bbox_w = bboxes[:, 2]
    bbox_h = bboxes[:, 3]
    diagonals = np.sqrt(bbox_w ** 2 + bbox_h ** 2)
    areas = bbox_w * bbox_h

    pck = pck_per_keypoint(pred, gt, visibilities, diagonals, pck_thresholds)
    nme_val = nme(pred, gt, visibilities, diagonals)
    oks_vals = oks(pred, gt, visibilities, areas, np.array(sigmas))

    return {
        **pck,
        "nme": nme_val,
        "oks_mean": float(oks_vals.mean()),
        "oks_AP@0.50": float((oks_vals >= 0.50).mean()),
        "oks_AP@0.75": float((oks_vals >= 0.75).mean()),
    }
