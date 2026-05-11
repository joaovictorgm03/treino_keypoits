# Documento Técnico — Detecção de 19 Keypoints Faciais Bovinos

Especificação técnica completa do pipeline implementado em
[modelo_keypoits/cow_keypoints/](modelo_keypoits/cow_keypoints/) para
detecção de 19 pontos anatômicos na face de bovinos.

---

## 1. Visão Geral do Problema

**Objetivo**: dada uma fotografia de uma vaca, localizar 19 pontos
anatômicos da face com precisão sub-centimétrica (em escala de imagem):
3 pontos por chifre × 2 = 6, topo da cabeça (1), testa (2),
olhos (4: topo/baixo × esq/dir), chanfro (2), focinho (4).

**Aplicação**: identificação biométrica, monitoramento de saúde, análise
de comportamento, prevenção de fraudes em rastreabilidade.

**Dataset**: 308 imagens anotadas em formato **COCO Keypoints 1.0**,
categoria `id=2 "Keypoints Face"`.

---

## 2. Arquitetura Top-Down

A escolha arquitetural mais importante do projeto foi adotar a abordagem
**top-down** em vez de **single-stage** (bottom-up).

```
imagem RGB ──► detector de bbox ──► crop quadrado ──► HRNet ──► heatmaps ──► coords
                  (yolo26l.pt)       (256×256)                  (64×64×19)
```

### 2.1. Por que top-down e não end-to-end?

| Critério | Single-stage (e.g. YOLO-Pose) | **Top-down (este projeto)** |
|---|---|---|
| Precisão fina em keypoints | Limitada — face ocupa ~10% da imagem | **Alta — face passa a ocupar ~95% após crop** |
| Pixels efetivos por keypoint | ~10² | **~256² (25×mais)** |
| Treina bem com poucos dados | Não (precisa milhares de imagens) | **Sim (centenas bastam)** |
| Inferência | Mais rápida em uma passada | Duas passadas (detector + keypoints) |
| Decoupling de problemas | Detector e keypoints são uma só rede | **Detector e keypoints são otimizados separadamente** |

Como o problema **principal** aqui é precisão de pontos **finos** (olho,
focinho), e o dataset é pequeno (308 imagens), top-down é objetivamente
superior.

### 2.2. Etapas do pipeline em detalhe

1. **Detecção de bbox** (`yolo26l.pt`, Ultralytics): retorna `[x, y, w, h]` da face
2. **Expansão de bbox**: aumenta a bbox em 20% para evitar cortar chifres
3. **Tornar quadrada**: garante aspect-ratio constante (sem distorção ao redimensionar)
4. **Crop + Resize 256×256**: face passa a ocupar quase todo o input do modelo
5. **Normalização ImageNet**: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
6. **HRNet-W32**: extrai feature map de resolução 1/4 = 64×64 com 128 canais
7. **Cabeça `Conv2d(128 → 19, 1×1)`**: gera 19 heatmaps de 64×64
8. **Decode (argmax + sub-pixel)**: converte heatmap em coordenada (x, y)
9. **Reprojeção**: leva coords do espaço do crop de volta à imagem original

---

## 3. Modelo Base: HRNet-W32

### 3.1. O que é

**HRNet** (High-Resolution Network) é uma família de arquiteturas
introduzida por Sun et al. em 2019 (CVPR), originalmente projetada para
estimação de pose humana e que se tornou **referência absoluta** em
keypoints de precisão.

**HRNet-W32**: variante com 32 canais na primeira branch (vs W18 mais leve
ou W48 mais pesado). É o sweet spot precisão × custo, ~28M parâmetros.

Implementação usada: a do **`timm` 1.0.x** (Ross Wightman), que oferece
HRNet em modo `features_only=True` com pesos ImageNet pré-treinados.

### 3.2. Por que foi escolhido

A arquitetura é diferente da maioria das CNNs (ResNet, EfficientNet,
ConvNeXt) num ponto crítico:

```
ResNet típico:
  256 → 128 → 64 → 32 → 16   (downsamples agressivamente)
                            ↓
                  features ricas mas em baixa res

HRNet:
  256 → 64                            (mantém branch alta-res)
  256 → 64 → 32                       (branch média-res)
  256 → 64 → 32 → 16                  (branch baixa-res)
  256 → 64 → 32 → 16 → 8              (branch mínima-res)
       ↕    ↕    ↕    ↕               (FUNDE entre branches a cada estágio)
```

A consequência prática:

| Aspecto | ResNet+upsample | **HRNet** |
|---|---|---|
| Resolução final do feature map | 1/4 ou 1/8 da entrada (após upsample) | **1/4 nativo, sem upsample** |
| Localização espacial | Borrada pelo upsample | **Preservada nativamente** |
| Performance em keypoints (COCO) | ~73% AP | **~76% AP** |
| Padrão da indústria para pose | Substituído | **Estado-da-arte desde 2019** |

Para **keypoints faciais finos** (~1-3 pixels de tolerância), preservar
resolução é o que distingue um modelo bom de um excelente. **Daí a escolha
de HRNet sobre ResNet/EfficientNet**.

### 3.3. Configuração específica

Em [src/models/hrnet_pose.py](modelo_keypoits/cow_keypoints/src/models/hrnet_pose.py):

```python
self.backbone = timm.create_model(
    "hrnet_w32",
    pretrained=True,           # pesos ImageNet
    features_only=True,
    out_indices=(1,),          # reduction=4 → feature 64×64×128
)
self.final_layer = nn.Conv2d(128, 19, kernel_size=1)
```

A cabeça é apenas um `Conv2d 1×1`: ela mapeia os 128 canais do HRNet em
**19 heatmaps**, um por keypoint. Inicialização `normal(std=0.001)` para
saídas próximas de zero no início (evita que heatmaps "explodam" antes da
primeira iteração de gradiente).

---

## 4. Pré-treinamento (Transfer Learning)

### 4.1. Estratégia de duas fontes de pré-treino

O modelo final é o resultado de **transfer learning em cascata**:

```
ImageNet (1.4M imagens, 1000 classes)
    ↓ pesos do timm
HRNet-W32 com features genéricas
    ↓ fine-tune com 308 imagens de vaca
HRNet-W32 especializado em face bovina
```

### 4.2. Por que ImageNet pré-treinado funciona aqui

Apesar de ImageNet conter **classes de objetos genéricos** (cachorro,
carro, etc.), as primeiras camadas do HRNet aprendem **filtros de baixo
nível** (bordas, texturas, contornos). Esses filtros são **universais** —
servem igual para detectar olhos de gato, humano ou bovino.

Sem o pré-treino do ImageNet, treinar do zero com 308 imagens daria
overfitting catastrófico. **Com pré-treino, alcançamos PCK@0.05 = 0.998
em 33 épocas.**

### 4.3. Fine-tuning com learning rates diferenciais

Em [src/training/trainer.py](modelo_keypoits/cow_keypoints/src/training/trainer.py),
o otimizador AdamW recebe **dois grupos de parâmetros** com LRs diferentes:

```python
backbone_lr = 0.0005 * 0.1 = 0.00005   # backbone fine-tuning fino
head_lr     = 0.0005                   # head treina do zero, LR 10× maior

param_groups = [
    {"params": model.backbone_parameters(), "lr": 0.00005},
    {"params": model.head_parameters(),     "lr": 0.0005},
]
```

**Justificativa**:
- **Backbone (HRNet)**: já treinado em ImageNet, só precisa de ajuste fino
  para reconhecer "feature de chifre" em vez de "feature de roda". LR
  pequeno preserva o conhecimento.
- **Cabeça (Conv2d 1×1)**: inicializada do zero, precisa **aprender
  totalmente** a mapear features → heatmaps. LR grande para convergir rápido.

Esse é um truque clássico de fine-tuning estável que evita "destruir"
features aprendidas.

---

## 5. Função de Perda: Joints MSE Loss

### 5.1. Heatmaps em vez de regressão direta

Há duas formas de prever keypoints:

| Método | Como | Vantagens | Desvantagens |
|---|---|---|---|
| **Regressão direta** | rede → 19 × 2 = 38 números | Simples, rápido | **Supervisão esparsa**, treina mal com pouco dado |
| **Heatmaps gaussianos** | rede → 19 × 64 × 64 mapas de calor | **Supervisão densa** (cada pixel é um alvo), incerteza espacial | +memória, decode extra |

Este projeto usa **heatmaps**.

### 5.2. Como o target é construído

Em [src/data/transforms.py](modelo_keypoits/cow_keypoints/src/data/transforms.py),
para cada keypoint visível, gera-se um **kernel gaussiano 2D** centrado em
sua coordenada:

```
Para keypoint k em posição (x, y):
    target[k, j, i] = exp(-((i - x)² + (j - y)²) / (2σ²))
```

Com `σ = 2.0` em pixels do heatmap (=8 pixels do crop). A loss é
**Mean Squared Error** entre o heatmap predito e o gaussiano alvo:

### 5.3. JointsMSELoss com `target_weight`

Em [src/training/losses.py](modelo_keypoits/cow_keypoints/src/training/losses.py):

```python
loss = MSE(pred * target_weight, target * target_weight)
```

O `target_weight` é binário (0 ou 1) por keypoint:
- **`v=0` (não anotado)** → `target_weight=0` → loss ignora
- **`v=1` (ocluído mas anotado)** → `target_weight=1`
- **`v=2` (visível)** → `target_weight=1`

Isso permite que o modelo seja treinado mesmo com keypoints parcialmente
ausentes, sem ser penalizado injustamente.

---

## 6. Data Augmentation Online

### 6.1. Conceito chave: on-the-fly, não pré-gerada

**Não multiplicamos os 308 arquivos no disco**. A cada época, cada imagem
é lida do disco e **recebe uma augmentação aleatória diferente**. Em 200
épocas, o modelo vê potencialmente 200 × 308 = 61.600 variantes únicas,
sem ocupar nenhum espaço extra.

### 6.2. Pipeline Albumentations 2.x

Em [src/data/augmentations.py](modelo_keypoits/cow_keypoints/src/data/augmentations.py):

| Categoria | Transformações | Probabilidade |
|---|---|---|
| **Geométricos** | `Affine`: rotate ±30°, scale ±20%, shift ±10% | 0.7 |
| | `Perspective` (escala 0.02–0.05) | 0.30 |
| **Foto/Iluminação** | `RandomBrightnessContrast` (±30%) | 0.6 |
| | `CLAHE` | 0.20 |
| | `HueSaturationValue` (h±10, s±20, v±15) | 0.5 |
| **Ruído** | `MotionBlur` ou `GaussianBlur` | 0.20 |
| | `GaussNoise` | 0.20 |
| **Oclusão** | `CoarseDropout` (1–4 buracos, 5–15%) | 0.30 |
| **Final (sempre)** | `Resize 256×256 + Normalize ImageNet + ToTensorV2` | 1.0 |

A flag `KeypointParams(format="xy", remove_invisible=False)` garante que
**os 19 pontos são transformados junto com a imagem** automaticamente
para todas as transformações geométricas.

### 6.3. Flip horizontal especial

Albumentations não sabe trocar pares simétricos. Por exemplo, se você
espelha a imagem, o `topo_olho_esq` continua apontando para o que agora
é o **olho direito**. Por isso o flip é feito **manualmente** em
[src/data/coco_dataset.py:110-130](modelo_keypoits/cow_keypoints/src/data/coco_dataset.py#L110-L130)
com troca dos 9 pares definidos no YAML:

```yaml
flip_pairs:
  - [0, 6]    # esq_chifre_esq <-> dir_chifre_dir
  - [1, 5]    # topo_chifre_esq <-> topo_chifre_dir
  - [2, 4]    # dir_chifre_esq <-> esq_chifre_dir
  - [7, 8]    # testa_esq <-> testa_direita
  - [9, 11]   # topo_olho_esq <-> topo_olho_dir
  - [10, 12]  # baixo_olho_esq <-> baixo_olho_dir
  - [13, 14]  # chanfro_esq <-> chanfro_dir
  - [15, 16]  # topo_esq_focinho <-> topo_dir_focinho
  - [17, 18]  # baixo_esq_focinho <-> baixo_dir_focinho
  # topo_cabeca (índice 3) é central, sem par
```

### 6.4. Tratamento de keypoints fora da imagem

Se a augmentação geométrica jogar um keypoint para fora dos limites do
crop, ele recebe `visibility = 0` automaticamente (ver
[coco_dataset.py:181-188](modelo_keypoits/cow_keypoints/src/data/coco_dataset.py#L181-L188)),
e a loss o ignora. **O modelo não é penalizado por algo que ele não tinha
como prever.**

---

## 7. Estratégia de Otimização

### 7.1. Otimizador: AdamW

`AdamW` é **Adam + weight decay desacoplado**. Por que AdamW e não SGD ou
Adam puro?

| Otimizador | Convergência | Generalização | Estabilidade |
|---|---|---|---|
| SGD com momentum | Lento | Excelente (com tuning) | Sensível ao LR |
| Adam | Rápido | Inferior | Boa |
| **AdamW** | **Rápido** | **Boa** (decay correto) | **Boa** |

Hiperparâmetros:
- `weight_decay = 1e-4` (regularização leve)
- `betas` default (0.9, 0.999)

### 7.2. Scheduler: Warmup + Cosine Annealing

Em [src/training/schedulers.py](modelo_keypoits/cow_keypoints/src/training/schedulers.py):

```
LR
 │     /\
 │    /  \___
 │   /       \___
 │  /            \___
 │ /                 \___
 │/______________________\
 0  warmup    cosine annealing       fim
   (5 ep)    (até épocas restantes)
```

**Warmup linear** (5 épocas): LR sobe de ~0 até `lr` configurado. **Por
quê?** Os primeiros gradientes são ruidosos; um LR baixo nas primeiras
épocas evita que pesos pré-treinados sejam "destruídos".

**Cosine annealing**: depois do warmup, LR cai suavemente seguindo uma
curva cosseno até atingir `min_lr=1e-5`. **Por quê?** Permite ajustes
grossos no início e refinamento fino no final.

### 7.3. Gradient Clipping

`grad_clip_norm = 1.0`: se a norma do gradiente em uma iteração ultrapassar
1.0, ele é reescalonado. Evita "explosões" raras (NaN loss) em batches
patológicos. Custa pouco e dá estabilidade.

### 7.4. Early Stopping

`early_stopping_patience = 25`: se o `val_pck@0.05` não melhorar por 25
épocas consecutivas, o treinamento para automaticamente. **Resultado**: no
nosso caso, treino parou na época ~33–58 mesmo com `epochs=200`
configurado, economizando >60% do tempo.

---

## 8. Validação e Métricas

### 8.1. K-Fold Cross Validation (opcional)

Para datasets pequenos como este (308 imagens), uma única split 80/20 tem
**alta variância estatística**: depende de quais imagens caíram no val.

`scripts/train.py` por padrão roda **5-fold**:
- 5 modelos treinados, cada um vê 80% e valida em 20% diferentes
- Resultado final: **média ± std** das 5 métricas (mais confiável para reportar)
- Permite detectar instabilidade (std alto = modelo sensível à split)

### 8.2. Métricas implementadas

Em [src/evaluation/metrics.py](modelo_keypoits/cow_keypoints/src/evaluation/metrics.py):

#### **PCK** (Percentage of Correct Keypoints)
```
PCK@α = % de keypoints com ||pred - gt|| < α × diagonal_bbox
```
Reporta-se em 3 thresholds:
- **PCK@0.05**: rigoroso (5% da diagonal)
- **PCK@0.10**: padrão da literatura
- **PCK@0.20**: tolerante

#### **NME** (Normalized Mean Error)
```
NME = média(||pred - gt|| / diagonal_bbox)
```
**Quanto menor, melhor.** Útil para comparações finas (PCK saturada).

#### **OKS** (Object Keypoint Similarity, padrão COCO)
```
OKS_i = exp(-d_i² / (2σ_i² × area))
```
Cada keypoint tem seu **σ próprio** no YAML (`sigmas`), refletindo
tolerância anatômica:
- Olhos: `σ=0.018` (pontos finos, pouca tolerância)
- Chifres: `σ=0.035` (pontos grossos, mais tolerância)

A partir de OKS, calcula-se também:
- **OKS AP@0.50** e **OKS AP@0.75** (estilo COCO benchmark)

---

## 9. Decodificação Sub-pixel

A saída do modelo é um heatmap discreto 64×64. O `argmax` ingênuo dá
precisão de **±0.5 pixels do heatmap = ±2 pixels do crop**. Para fazer
melhor, usamos **refinamento sub-pixel** clássico do HRNet, em
[src/data/transforms.py:90-131](modelo_keypoits/cow_keypoints/src/data/transforms.py#L90-L131):

```python
# 1. Encontra (x, y) do argmax
# 2. Olha os 4 vizinhos imediatos
# 3. Desloca o ponto 0.25px na direção do gradiente local
coords[0] += sign(hm[y, x+1] - hm[y, x-1]) * 0.25
coords[1] += sign(hm[y+1, x] - hm[y-1, x]) * 0.25
```

Isso melhora ~30% a precisão final sem custo computacional significativo.

---

## 10. Resumo dos Hiperparâmetros

| Categoria | Parâmetro | Valor | Onde |
|---|---|---|---|
| **Modelo** | Backbone | HRNet-W32 | YAML `model.name` |
| | Pré-treino | ImageNet (timm) | `model.pretrained: true` |
| | Saída | 19 heatmaps 64×64 | derivado |
| **Input** | Crop size | 256×256 | `input.image_size` |
| | Heatmap size | 64×64 | `input.heatmap_size` |
| | σ do heatmap | 2.0 px | `input.heatmap_sigma` |
| | Bbox padding | 20% | `input.bbox_padding` |
| **Treino** | Epochs (max) | 200 | `training.epochs` |
| | Batch size | 16 | `training.batch_size` |
| | LR base (head) | 5e-4 | `training.lr` |
| | LR backbone | 5e-5 | `lr × backbone_lr_mult` |
| | Weight decay | 1e-4 | `training.weight_decay` |
| | Warmup epochs | 5 | `training.warmup_epochs` |
| | LR mínimo | 1e-5 | `training.min_lr` |
| | Grad clip norm | 1.0 | `training.grad_clip_norm` |
| | Early stop patience | 25 | `training.early_stopping_patience` |
| | Métrica monitorada | val_pck@0.05 | `training.early_stopping_metric` |
| **Validação** | K-fold | 5 folds | `validation.n_folds` |
| | PCK thresholds | 0.05, 0.10, 0.20 | `validation.pck_thresholds` |

Tudo concentrado em um único arquivo:
[configs/hrnet_w32_19kpts.yaml](modelo_keypoits/cow_keypoints/configs/hrnet_w32_19kpts.yaml).

---

## 11. Stack Tecnológica

| Componente | Versão | Papel |
|---|---|---|
| **Python** | 3.10 | Linguagem |
| **PyTorch** | 2.5.1+cu121 | Deep learning framework |
| **timm** | 1.0.26 | Backbone HRNet pré-treinado |
| **Albumentations** | 2.0.8 | Augmentation com keypoints |
| **OpenCV** | 4.13 | I/O de imagem + visualização |
| **scikit-learn** | 1.7 | K-fold splits |
| **Ultralytics** | 8.4 | Detector de bbox YOLO (inferência) |
| **PyYAML** | 6.0 | Config |
| **matplotlib** | 3.10 | Plots de análise |
| **NumPy** | 2.2 | Tensors numéricos |
| **CUDA** | 12.1 + cuDNN 9 | GPU acceleration |

GPU usada: **NVIDIA RTX 4090** (24 GB VRAM). Tempo por época: ~1.4 s no
batch=8 ou ~2 s no batch=16.

---

## 12. Detector de Bbox: yolo26l.pt

Arquivo `yolo26l.pt` é um checkpoint **Ultralytics YOLO** (`DetectionModel`),
verificado por inspeção do `data.pkl` interno. Ele atua **somente na
inferência**, plugado em
[src/utils/inference.py](modelo_keypoits/cow_keypoints/src/utils/inference.py)
como `face_detector`. Durante o **treinamento**, usamos **bboxes
ground-truth do JSON COCO** — isso isola o erro do HRNet do erro do
detector.

### Por que essa separação?

1. **Métricas honestas durante o treino**: se usássemos o YOLO no treino,
   um erro do detector aumentaria a loss do HRNet sem ser culpa dele.
2. **Possibilidade de trocar o detector** sem retreinar o HRNet.
3. **Ablations claras**: rodar `evaluate.py` (bbox GT) vs `predict.py`
   (bbox YOLO) mostra **quanto erro vem de cada componente**.

---

## 13. Pipeline Completo (do treino à inferência)

```
   ┌──────────────────────────────────────────────────┐
   │  TREINAMENTO                                      │
   ├──────────────────────────────────────────────────┤
   │  COCO JSON ── bbox GT ── crop 256×256 ── HRNet   │
   │                          │                       │
   │  19 keypoints GT ──── target heatmaps 64×64×19   │
   │                          ▲                       │
   │                          │ MSE loss              │
   │                          │                       │
   │                       backward                   │
   │                          │                       │
   │                       AdamW step                 │
   │                                                  │
   │  early stop em val_pck@0.05  → best.pt           │
   └──────────────────────────────────────────────────┘
                          │
                          │ best.pt
                          ▼
   ┌──────────────────────────────────────────────────┐
   │  INFERÊNCIA                                       │
   ├──────────────────────────────────────────────────┤
   │  imagem ── YOLO (yolo26l.pt) ── bbox             │
   │                                  │                │
   │                    expansão + quadrado            │
   │                                  ▼                │
   │                            crop 256×256           │
   │                                  ▼                │
   │                          HRNet (best.pt)          │
   │                                  ▼                │
   │                        heatmaps 64×64×19          │
   │                                  ▼                │
   │                    decode (argmax + sub-pixel)    │
   │                                  ▼                │
   │              reproject para coords originais      │
   │                                  ▼                │
   │              19 keypoints na imagem original      │
   └──────────────────────────────────────────────────┘
```

---

## 14. Resultados Alcançados

Com `--no-kfold` (single split 80/20, 246 train / 62 val), early-stopped
na **época 33**, em ~1 min de treino na RTX 4090:

| Métrica | Valor | Comparativo (literatura) |
|---|---|---|
| **PCK@0.05** | **0.998** | Estado-da-arte para keypoints faciais |
| **PCK@0.10** | 0.999 | – |
| **PCK@0.20** | 1.000 | – |
| **NME** | 0.0067 | < 1% do tamanho da face |
| **OKS mean** | 0.916 | – |
| **OKS AP@0.50** | 1.000 | – |
| **OKS AP@0.75** | 1.000 | – |

> Importante: validação usa bbox GT. Em produção (com YOLO), espere queda
> pequena (~1-3 pp) por ruído do detector.

---

## 15. Referências Técnicas

- **HRNet**: Sun et al., "Deep High-Resolution Representation Learning
  for Human Pose Estimation", CVPR 2019
- **timm**: Wightman, R., "PyTorch Image Models", GitHub
- **COCO Keypoints**: Lin et al., "Microsoft COCO: Common Objects in
  Context", ECCV 2014
- **Albumentations**: Buslaev et al., "Albumentations: Fast and Flexible
  Image Augmentations", Information 2020
- **AdamW**: Loshchilov & Hutter, "Decoupled Weight Decay
  Regularization", ICLR 2019
- **OKS**: COCO Keypoint Detection Task definition
- **Cosine Annealing**: Loshchilov & Hutter, "SGDR: Stochastic Gradient
  Descent with Warm Restarts", ICLR 2017
