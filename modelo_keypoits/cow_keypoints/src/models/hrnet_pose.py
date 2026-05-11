"""
HRNet-W32 com cabeça de keypoints (heatmap regression).

Usamos `timm` para carregar o backbone HRNet pré-treinado em ImageNet/COCO.
A cabeça final é um conv 1x1 que mapeia features -> K canais de heatmap.

Por que HRNet?
- Mantém alta resolução em todas as etapas (não faz downsampling agressivo).
- É a arquitetura padrão para keypoints de precisão.
- Pesos pré-treinados disponíveis e bem testados.
"""
from typing import Optional
import torch
import torch.nn as nn


class HRNetPose(nn.Module):
    """
    HRNet com cabeça de heatmap.

    Em produção real você usaria a implementação oficial do HRNet com a cabeça
    de pose já incluída (mmpose ou simple-HRNet). Aqui mantemos uma versão
    didática que pega features do timm e adiciona a cabeça.
    """

    def __init__(
        self,
        num_keypoints: int = 19,
        backbone_name: str = "hrnet_w32",
        pretrained: bool = True,
        final_conv_init: str = "normal",
    ):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("Instale timm: pip install timm") from e

        # features_only=True: retorna feature maps em várias escalas.
        # No timm 1.x, HRNet expõe reduções [2, 4, 8, 16, 32] nos indices
        # [0, 1, 2, 3, 4]. O target de heatmap é 1/4 da entrada (256 -> 64),
        # portanto usamos out_indices=(1,) para casar com a resolução do target.
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1,),
        )
        # Canais de saída do backbone na escala 1/4
        feat_channels = self.backbone.feature_info.channels()[0]

        # Cabeça simples: conv 1x1 para K canais
        self.final_layer = nn.Conv2d(feat_channels, num_keypoints, kernel_size=1)
        self._init_final_layer(final_conv_init)

    def _init_final_layer(self, mode: str) -> None:
        if mode == "xavier":
            nn.init.xavier_normal_(self.final_layer.weight)
        else:
            nn.init.normal_(self.final_layer.weight, std=0.001)
        nn.init.constant_(self.final_layer.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)[0]
        heatmaps = self.final_layer(feats)
        return heatmaps

    # ------- helpers para fine-tuning estável -------

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        return self.final_layer.parameters()


def build_model(cfg_model: dict) -> HRNetPose:
    return HRNetPose(
        num_keypoints=cfg_model["num_keypoints"],
        backbone_name=cfg_model.get("name", "hrnet_w32"),
        pretrained=cfg_model.get("pretrained", True),
        final_conv_init=cfg_model.get("final_conv_init", "normal"),
    )
