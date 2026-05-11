"""
K-fold cross-validation por imagem.

Para datasets pequenos (90 imagens), uma única split treino/val tem alta
variância. K-fold dá estimativas de métrica mais confiáveis e usa todos os
dados eventualmente para validação.
"""
from typing import List, Tuple
import numpy as np
from sklearn.model_selection import KFold


def make_kfold_splits(
    num_samples: int, n_folds: int, seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Retorna lista de (train_idx, val_idx) para cada fold."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    indices = np.arange(num_samples)
    return list(kf.split(indices))
