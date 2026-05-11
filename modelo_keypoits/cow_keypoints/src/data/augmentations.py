"""
Augmentations para keypoints faciais bovinos.

Usamos Albumentations porque ele transforma keypoints automaticamente junto com
a imagem (rotação, scale, perspective, etc), e suporta o formato 'xy' nativamente.

Nota sobre flip horizontal: keypoints simétricos precisam ser TROCADOS após o
flip (esq_olho <-> dir_olho). Albumentations não faz isso automaticamente —
fazemos manualmente no Dataset usando flip_pairs.
"""
from typing import List, Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_train_transform(
    image_size: Tuple[int, int],
    mean: List[float],
    std: List[float],
    aug_cfg: dict,
) -> A.Compose:
    """
    Pipeline de augmentation para treino.

    Justificativa de cada bloco está no docstring de cada grupo.
    """
    w, h = image_size

    return A.Compose(
        [
            # === Geométricos ===
            # Affine combina rotação, escala e shift em uma só transformação.
            # Cobre variações de pose (vaca olhando para baixo/lado), distância
            # da câmera, e pequenos deslocamentos do detector de face.
            A.Affine(
                rotate=(-aug_cfg["rotate_limit"], aug_cfg["rotate_limit"]),
                scale=(1 - aug_cfg["scale_limit"], 1 + aug_cfg["scale_limit"]),
                translate_percent=(
                    -aug_cfg["shift_limit"],
                    aug_cfg["shift_limit"],
                ),
                p=0.7,
                fit_output=False,
                fill=0,  # Albumentations 2.x: 'cval' renomeado para 'fill'
            ),
            # Perspective simula ângulos de câmera diferentes (curral, brete).
            # Importante para generalização entre cenários de captura.
            A.Perspective(scale=(0.02, 0.05), p=aug_cfg["perspective_p"]),

            # === Foto / iluminação ===
            # Pasto a céu aberto vs estábulo coberto = grande variação de luz.
            A.RandomBrightnessContrast(
                brightness_limit=aug_cfg["brightness_limit"],
                contrast_limit=aug_cfg["contrast_limit"],
                p=0.6,
            ),
            # CLAHE ajuda em fotos com sombras fortes (cabeça parcialmente na
            # sombra do telhado, por exemplo).
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=aug_cfg["clahe_p"]),
            # HSV cobre variação de pelagem (preto, branco, malhada, vermelha).
            A.HueSaturationValue(
                hue_shift_limit=aug_cfg["hue_shift_limit"],
                sat_shift_limit=aug_cfg["sat_shift_limit"],
                val_shift_limit=aug_cfg["val_shift_limit"],
                p=0.5,
            ),

            # === Ruído / blur ===
            # Vacas se mexem -> blur de movimento real em fotos.
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=5),
                    A.GaussianBlur(blur_limit=(3, 5)),
                ],
                p=aug_cfg["motion_blur_p"],
            ),
            # Albumentations 2.x: 'var_limit' substituído por 'std_range' (em escala 0-1).
            A.GaussNoise(std_range=(0.04, 0.20), p=aug_cfg["gauss_noise_p"]),

            # === Oclusão ===
            # Outra vaca, cerca, mão do operador podem ocluir partes da face.
            # CoarseDropout força o modelo a usar contexto global.
            # IMPORTANTE: usar `mask_fill_value=None` e atenção ao parâmetro
            # min_holes/max_holes — não queremos apagar todos os keypoints.
            # Albumentations 2.x: parâmetros consolidados em *_range.
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(int(h * 0.05), int(h * 0.15)),
                hole_width_range=(int(w * 0.05), int(w * 0.15)),
                fill=0,
                p=aug_cfg["coarse_dropout_p"],
            ),

            # === Resize final + normalização ===
            # Resize para o tamanho de entrada do modelo APÓS as transformações
            # geométricas, para preservar qualidade.
            A.Resize(height=h, width=w),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        # remove_invisible=False mantém keypoints fora da imagem com flag de
        # visibilidade=0; nós lidamos com isso na geração do heatmap.
        keypoint_params=A.KeypointParams(
            format="xy",
            remove_invisible=False,
            label_fields=["visibilities"],
        ),
    )


def build_val_transform(
    image_size: Tuple[int, int],
    mean: List[float],
    std: List[float],
) -> A.Compose:
    """Pipeline de validação: apenas resize e normalização (determinístico)."""
    w, h = image_size
    return A.Compose(
        [
            A.Resize(height=h, width=w),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        keypoint_params=A.KeypointParams(
            format="xy",
            remove_invisible=False,
            label_fields=["visibilities"],
        ),
    )
