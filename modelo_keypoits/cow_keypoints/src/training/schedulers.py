"""
LR scheduler: warmup linear -> cosine annealing.

Por que warmup?
- Backbone pré-treinado é sensível a LR alto no início.
- Aquece gradualmente nos primeiros N epochs para evitar destruir os pesos.

Por que cosine?
- Suaviza a descida do LR e ajuda no fine-tuning final.
- É o schedule padrão em SimMIM, ConvNeXt, modernos.
"""
import math
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineScheduler(_LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        lrs = []
        for base_lr in self.base_lrs:
            if epoch < self.warmup_epochs:
                # Warmup linear de 0 -> base_lr
                lr = base_lr * (epoch + 1) / max(1, self.warmup_epochs)
            else:
                # Cosine annealing entre base_lr e min_lr
                progress = (epoch - self.warmup_epochs) / max(
                    1, self.total_epochs - self.warmup_epochs
                )
                cos = 0.5 * (1 + math.cos(math.pi * progress))
                lr = self.min_lr + (base_lr - self.min_lr) * cos
            lrs.append(lr)
        return lrs
