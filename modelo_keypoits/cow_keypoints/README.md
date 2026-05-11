# Cow Face Keypoints — Guia Completo de Uso

Pipeline top-down de detecção de **19 keypoints faciais bovinos**, integrado a um detector de face existente. Backbone **HRNet-W32 pré-treinado** com cabeça de heatmap.

Este documento cobre **tudo**: instalação, organização de dados, plug do seu detector de bbox, treinamento, avaliação e troubleshooting.

---

## Índice

1. [Visão Geral da Arquitetura](#1-visão-geral-da-arquitetura)
2. [Estrutura do Projeto](#2-estrutura-do-projeto)
3. [Instalação](#3-instalação)
4. [Preparação dos Dados](#4-preparação-dos-dados)
5. [Configuração do YAML](#5-configuração-do-yaml)
6. [Validação Inicial (Smoke Test)](#6-validação-inicial-smoke-test)
7. [Inspeção Visual dos Dados](#7-inspeção-visual-dos-dados-recomendado)
8. [Treinamento](#8-treinamento)
9. [Avaliação](#9-avaliação)
10. [Comparação Antes/Depois](#10-comparação-antes-x-depois)
11. [Plugando o Seu Detector de BBox](#11-plugando-o-seu-detector-de-bbox)
12. [Adicionando Novos Dados](#12-adicionando-novos-dados-no-futuro)
13. [Troubleshooting](#13-troubleshooting)
14. [FAQ](#14-faq)

---

## 1. Visão Geral da Arquitetura

```
┌──────────────┐
│  Imagem RGB  │  (qualquer resolução)
└──────┬───────┘
       │
       ▼
┌──────────────────────────────┐
│  SEU detector de face bovina │  (já existente)
│  → retorna bbox [x, y, w, h] │
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Expansão de bbox (+20%)     │  evita cortar chifres
│  + torna quadrada            │  evita distorção de aspecto
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Crop + resize 256×256       │  face passa a ocupar
│  + normalização ImageNet     │  ~95% do input do modelo
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│   HRNet-W32 (pré-treinado)   │  backbone congelável + finetune
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Heatmaps 64×64 × 19 canais  │  um heatmap gaussiano por keypoint
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Decode (argmax + subpixel)  │
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│  Reproject para coords da    │  inverte o crop+resize
│  imagem original             │
└──────────────────────────────┘
```

### Por que essa arquitetura?

- **Top-down** (detector + crop + keypoints) tem precisão muito maior que single-stage para keypoints faciais finos. Sua face ocupa ~10% da imagem original; após o crop, ocupa ~95% — pontos como `topo_olho_esq` ganham muito mais pixels efetivos.
- **Heatmaps gaussianos** treinam melhor que regressão direta com poucos dados (90 imagens). Supervisão densa (cada pixel é um alvo) em vez de esparsa (só 19×2 números).
- **HRNet-W32** mantém alta resolução em todas as etapas (não faz downsampling agressivo) — é a arquitetura padrão para keypoints de precisão.

---

## 2. Estrutura do Projeto

```
cow_keypoints/
├── configs/
│   └── hrnet_w32_19kpts.yaml         # Todos os hiperparâmetros
├── src/
│   ├── data/
│   │   ├── coco_dataset.py           # Dataset COCO + crop + flip
│   │   ├── augmentations.py          # Pipeline Albumentations
│   │   └── transforms.py             # Heatmap gen/decode/reproject
│   ├── models/
│   │   └── hrnet_pose.py             # HRNet + cabeça keypoints
│   ├── training/
│   │   ├── trainer.py                # Loop de treino + early stop
│   │   ├── losses.py                 # JointsMSELoss
│   │   └── schedulers.py             # Warmup + cosine
│   ├── evaluation/
│   │   ├── metrics.py                # PCK / NME / OKS
│   │   └── visualize.py              # Plot keypoints
│   └── utils/
│       ├── kfold.py                  # K-fold splits
│       └── inference.py              # Pipeline detector→keypoints
├── scripts/
│   ├── train.py                      # Treinamento principal
│   ├── evaluate.py                   # Avaliação completa
│   ├── compare_models.py             # Antes vs depois
│   └── smoke_test.py                 # Sanity check
├── requirements.txt
└── README.md
```

---

## 3. Instalação

### 3.1. Requisitos

- **Python ≥ 3.9** (testado em 3.10 e 3.12)
- **CUDA 11.8+ ou 12.x** (recomendado; CPU também funciona, lento)
- **GPU com ≥ 6 GB VRAM** (HRNet-W32 + batch 16 cabe em 6 GB)
- **~5 GB de disco** para dependências + checkpoints

### 3.2. Setup do ambiente

```bash
# Clone ou descompacte o projeto
unzip cow_keypoints.zip
cd cow_keypoints

# Crie um ambiente virtual
python -m venv .venv
source .venv/bin/activate              # Linux/macOS
# .venv\Scripts\activate                # Windows

# Instale dependências
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.3. Verificação

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import timm; print('timm OK')"
python -c "import albumentations; print('albumentations OK')"
```

Se aparecer `CUDA: False` mas você tem GPU, reinstale o PyTorch com a versão CUDA correta:

```bash
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 4. Preparação dos Dados

### 4.1. O que você precisa ter

```
seus_dados/
├── images/                              # ← suas imagens (.jpg/.png)
│   ├── 10524b4a-5578-435a-8fc5-1cbd422e4093.jpg
│   ├── 311f6044-4a2a-4df4-a20c-91422afa9593.jpg
│   └── ... (90 imagens no seu caso)
└── person_keypoints_default.json        # ← anotações COCO
```

### 4.2. Formato do JSON COCO

Seu JSON já está no formato correto. A estrutura é:

```json
{
  "info": {...},
  "licenses": [...],
  "categories": [
    {
      "id": 2,
      "name": "Keypoints Face",
      "keypoints": ["esq_chifre_esq", "topo_chifre_esq", "..."]
    }
  ],
  "images": [
    {
      "id": 1,
      "file_name": "10524b4a-...jpg",
      "width": 720,
      "height": 1280
    }
  ],
  "annotations": [
    {
      "image_id": 1,
      "category_id": 2,
      "bbox": [147.49, 515.47, 195.11, 505.85],
      "keypoints": [166.36, 558.13, 2, "..."],
      "num_keypoints": 19
    }
  ]
}
```

> O `file_name` em cada `image` deve corresponder a um arquivo existente em `images_dir`.

### 4.3. Convenção da flag de visibilidade

Por keypoint, o terceiro valor (`v`) significa:
- `0`: não anotado (não treina, não avalia)
- `1`: anotado mas ocluído (treina, avalia)
- `2`: visível e anotado (treina, avalia)

### 4.4. Estrutura recomendada de diretórios

```
~/datasets/cow_face/
├── images/                     # todas as imagens
├── annotations/
│   └── keypoints_v1.json       # seu JSON (renomeie como quiser)
└── README.txt                  # registre versão, data, anotador
```

---

## 5. Configuração do YAML

Abra `configs/hrnet_w32_19kpts.yaml` e ajuste **três coisas obrigatórias**:

### 5.1. Caminhos do dataset

```yaml
dataset:
  annotations: "/home/seu_usuario/datasets/cow_face/annotations/keypoints_v1.json"
  images_dir:  "/home/seu_usuario/datasets/cow_face/images"
  category_id: 2
```

> **Atenção:** `category_id` deve corresponder ao ID da categoria de keypoints no seu JSON. No seu caso é `2` (a categoria `"Keypoints Face"`). Verifique abrindo o JSON.

### 5.2. Logging Weights & Biases (opcional)

```yaml
logging:
  use_wandb: true
  wandb_project: "cow-face-keypoints"
  wandb_entity: "seu_usuario_wandb"      # ← ajustar (ou null)
```

Para usar W&B:

```bash
pip install wandb
wandb login                              # cole sua API key (https://wandb.ai/authorize)
```

Sem W&B: defina `use_wandb: false`. O treinamento ainda imprime tudo no terminal.

### 5.3. Diretório de saída

```yaml
experiment:
  name: "hrnet_w32_cow_face_v1"
  output_dir: "./runs"
```

Checkpoints vão para `./runs/<name>/fold_X/best.pt`.

### 5.4. O que NÃO precisa mexer (defaults validados)

- `flip_pairs`: já mapeados corretamente para os 9 pares simétricos.
- `sigmas`: já calibrados (olhos rigorosos, chifres tolerantes).
- `image_size`, `heatmap_size`: padrões HRNet.
- `lr`, `warmup_epochs`, `weight_decay`: hiperparâmetros validados.

> Mexer nesses parâmetros sem motivo geralmente piora o resultado. Mude depois que tiver um baseline funcionando.

---

## 6. Validação Inicial (Smoke Test)

Antes de treinar, rode o smoke test para garantir que tudo está conectado:

```bash
python scripts/smoke_test.py
```

Saída esperada:

```
============================================================
Smoke tests
============================================================
Heatmap shape: (5, 64, 64), weights: [1. 1. 1. 1. 1.]
Erro médio: 0.283 px (esperado < 4 px)
✓ Heatmap roundtrip OK

Métricas com ruído pequeno:
  pck@0.05: 1.0000
  ...
✓ Métricas OK

Flip pairs definidos:
  esq_chifre_esq            <-> dir_chifre_dir
  ...
Keypoint(s) central(is) (sem par): ['topo_cabeca']
✓ Flip pairs consistentes

Dataset construiu com 90 amostras
✓ Dataset carrega JSON corretamente

✅ Todos os smoke tests passaram
```

Se algo falhar, **não prossiga** — leia a mensagem de erro e ajuste o YAML.

---

## 7. Inspeção Visual dos Dados (Recomendado)

Antes de treinar, **sempre** inspecione amostras do seu dataset com augmentation aplicada. Isso pega bugs comuns: keypoints fora da bbox, flip horizontal trocando os pares errados, augmentation excessivo que destrói labels.

Crie `scripts/inspect_data.py`:

```python
"""Visualiza N amostras do dataset com augmentation aplicada."""
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augmentations import build_train_transform
from src.data.coco_dataset import CowFaceKeypointsDataset
from src.evaluation.visualize import draw_keypoints

cfg = yaml.safe_load(open("configs/hrnet_w32_19kpts.yaml"))
out_dir = Path("./debug_aug"); out_dir.mkdir(exist_ok=True)

tf = build_train_transform(
    image_size=cfg["input"]["image_size"],
    mean=cfg["input"]["mean"],
    std=cfg["input"]["std"],
    aug_cfg=cfg["augmentation"],
)
ds = CowFaceKeypointsDataset(
    annotations_path=cfg["dataset"]["annotations"],
    images_dir=cfg["dataset"]["images_dir"],
    category_id=cfg["dataset"]["category_id"],
    image_size=cfg["input"]["image_size"],
    heatmap_size=cfg["input"]["heatmap_size"],
    heatmap_sigma=cfg["input"]["heatmap_sigma"],
    bbox_padding=cfg["input"]["bbox_padding"],
    flip_pairs=cfg["dataset"]["flip_pairs"],
    transform=tf,
    is_train=True,
)

mean = np.array(cfg["input"]["mean"]).reshape(3, 1, 1)
std = np.array(cfg["input"]["std"]).reshape(3, 1, 1)

# Pega 12 amostras (algumas repetidas para ver variação de augmentation)
for i in range(12):
    sample = ds[i % len(ds)]
    img = sample["image"].numpy() * std + mean
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img = np.transpose(img, (1, 2, 0))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    kpts = sample["keypoints_gt"].numpy()
    vis = sample["visibilities_gt"].numpy()

    canvas = draw_keypoints(
        img_bgr, kpts, vis,
        skeleton=cfg["dataset"]["skeleton"],
    )
    cv2.imwrite(str(out_dir / f"sample_{i:02d}.jpg"), canvas)
    print(f"Salvo: sample_{i:02d}.jpg")

print(f"\n✓ Visualizações em {out_dir.resolve()}")
print("Verifique se os 19 keypoints estão alinhados corretamente nas faces!")
```

Rode e abra os arquivos em `./debug_aug/`:

```bash
python scripts/inspect_data.py
```

**O que olhar:**
- Os keypoints estão no lugar certo na face? (olho em cima do olho, focinho no focinho)
- Após flip horizontal (alguns crops vão estar espelhados), os pares ainda fazem sentido?
- A augmentation não está cortando metade da face?
- Os chifres estão dentro do crop expandido?

> Se algo estiver errado nas visualizações, **pare e corrija** antes de gastar horas treinando. Bug de label é a causa #1 de modelos que não convergem.

---

## 8. Treinamento

### 8.1. Treino padrão (K-fold completo)

```bash
python scripts/train.py --config configs/hrnet_w32_19kpts.yaml
```

Isso roda **5 folds** sequencialmente. Para 90 imagens em GPU moderna (RTX 3060+):
- ~3-5 min por época
- ~200 épocas máx (com early stopping ~80-150)
- ~2-4 horas por fold
- **~15-20 horas total para todos os 5 folds**

### 8.2. Treino rápido (single split, para validar pipeline)

```bash
python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --no-kfold
```

Faz uma split 80/20 (72 train / 18 val). Termina em ~2-3 horas. Útil para verificar que o pipeline funciona antes de gastar 20h em K-fold.

### 8.3. Treino paralelo (várias GPUs)

```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --fold 0

# Terminal 2
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --fold 1
# ...e assim por diante
```

### 8.4. O que esperar durante o treino

Saída por época:

```
[ep 042] train_loss=0.00031 (118.4s)
  epoch=42.0000 | train_loss=0.0003 | val_loss=0.0007 | pck@0.05=0.7421 | pck@0.10=0.9103 | pck@0.20=0.9712 | nme=0.0356 | oks_mean=0.7842 | oks_AP@0.50=0.9444 | oks_AP@0.75=0.6667
  ✔ novo melhor val_pck@0.05=0.7421
```

**Comportamento típico saudável:**
- Loss cai rápido nas primeiras 20 épocas, depois desacelera.
- PCK@0.10 chega a > 0.85 em ~50 épocas.
- PCK@0.05 (mais rigoroso) sobe mais devagar e tipicamente para em 0.65-0.80.
- Early stopping geralmente dispara entre épocas 80-150.

**Sinais de problema:**
- Loss não cai nas primeiras 20 épocas → ver Troubleshooting.
- val_loss sobe enquanto train_loss cai → overfitting; aumentar augmentation.
- PCK@0.20 < 0.5 mesmo com loss baixa → bug de label (provavelmente flip pairs).

### 8.5. Checkpoints salvos

```
runs/hrnet_w32_cow_face_v1/
├── fold_0/
│   ├── best.pt           # melhor val_pck@0.05
│   └── last.pt           # última época treinada
├── fold_1/
│   ├── best.pt
│   └── last.pt
└── ...
```

### 8.6. Resultado final do K-fold

Ao final, o script imprime:

```
=== Resultado K-fold ===
Métrica (val_pck@0.05):
  Média: 0.7384  Std: 0.0421
  Folds: [0.7421, 0.7012, 0.7812, 0.6905, 0.7768]
```

Use a **média** como sua estimativa real de performance, e o **std** para saber se o modelo é estável (std < 0.05 é bom; > 0.10 indica que o modelo é sensível à split).

---

## 9. Avaliação

### 9.1. Avaliação completa em um checkpoint

```bash
python scripts/evaluate.py \
    --config configs/hrnet_w32_19kpts.yaml \
    --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
    --output-vis ./eval_vis \
    --num-vis 30
```

Isso imprime:

```
=== Métricas globais ===
  pck@0.05: 0.7421
  pck@0.10: 0.9103
  pck@0.20: 0.9712
  nme: 0.0356
  oks_mean: 0.7842
  oks_AP@0.50: 0.9444
  oks_AP@0.75: 0.6667

=== PCK@0.05 por keypoint ===
  esq_chifre_esq          : 0.6111
  topo_chifre_esq         : 0.5278
  ...
  topo_olho_esq           : 0.8889
  baixo_olho_esq          : 0.8611
  ...
  topo_esq_focinho        : 0.7778
  baixo_dir_focinho       : 0.7222
```

E salva 30 visualizações em `./eval_vis/`, cada uma com **GT (verde) à esquerda** e **predição (vermelho) à direita**.

### 9.2. Como usar o PCK por keypoint

Use para identificar pontos sistematicamente difíceis. Exemplos comuns:

| Padrão observado | Provável causa | Solução |
|---|---|---|
| Chifres ruins (PCK@0.05 < 0.6) | Bbox cortando os chifres | Aumentar `bbox_padding` para 0.30 |
| Focinho ruim em todas as amostras | Sigma muito pequeno na config | Aumentar sigmas do focinho para 0.025 |
| Um lado pior que o outro (esq vs dir) | Flip pair errado | Conferir mapeamento no YAML |
| Olhos ruins | Resolução insuficiente | Aumentar `image_size` para 384×384 |

---

## 10. Comparação Antes x Depois

Quando você tiver um baseline (modelo antigo) e um novo modelo treinado:

```bash
python scripts/compare_models.py \
    --config configs/hrnet_w32_19kpts.yaml \
    --baseline runs/baseline_v0/best.pt \
    --new runs/hrnet_w32_cow_face_v1/fold_0/best.pt
```

Saída:

```
=== Comparação ===
Métrica                      Baseline         Novo          Δ
pck@0.05                      0.6128       0.7421     ↑0.1293
pck@0.10                      0.8421       0.9103     ↑0.0682
pck@0.20                      0.9521       0.9712     ↑0.0191
nme                           0.0512       0.0356     ↓0.0156
oks_mean                      0.6742       0.7842     ↑0.1100
oks_AP@0.50                   0.8333       0.9444     ↑0.1111
oks_AP@0.75                   0.4444       0.6667     ↑0.2223
```

> NME ↓ é bom (erro menor). Demais métricas, ↑ = bom.

---

## 11. Plugando o Seu Detector de BBox

Esta é a parte que conecta o pipeline com o seu detector existente.

### 11.1. Interface esperada

O pipeline de inferência (`src/utils/inference.py`) recebe um **callable** que:

- **Entrada:** imagem RGB como `np.ndarray` shape `(H, W, 3)`, dtype `uint8`.
- **Saída:** lista de bboxes no formato `[[x, y, w, h], [x, y, w, h], ...]`.
  - `x, y` = canto superior-esquerdo
  - `w, h` = largura e altura
  - Coordenadas em **pixels da imagem original**, formato float ou int.

Lista vazia `[]` se nenhuma face foi detectada.

### 11.2. Adaptadores prontos para frameworks comuns

#### 11.2.1. YOLOv8/YOLO11 (Ultralytics)

```python
from ultralytics import YOLO
import numpy as np

class YOLOv8FaceDetector:
    def __init__(self, weights_path: str, conf: float = 0.4, device: str = "cuda"):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.device = device

    def __call__(self, image_rgb: np.ndarray) -> list:
        results = self.model.predict(
            image_rgb, conf=self.conf, device=self.device, verbose=False
        )
        bboxes = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = box
                bboxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        return bboxes

# Uso
detector = YOLOv8FaceDetector("path/to/cow_face_yolov8.pt", conf=0.5)
```

#### 11.2.2. Detector PyTorch puro retornando xyxy

```python
import torch
import numpy as np

class TorchFaceDetector:
    def __init__(self, model: torch.nn.Module, device: str = "cuda", conf: float = 0.5):
        self.model = model.to(device).eval()
        self.device = device
        self.conf = conf

    @torch.no_grad()
    def __call__(self, image_rgb: np.ndarray) -> list:
        tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)
        # Saída esperada: dict com 'boxes' (N, 4) xyxy e 'scores' (N,)
        output = self.model(tensor)[0]
        boxes = output["boxes"].cpu().numpy()
        scores = output["scores"].cpu().numpy()
        keep = scores >= self.conf
        bboxes = []
        for x1, y1, x2, y2 in boxes[keep]:
            bboxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        return bboxes
```

#### 11.2.3. Detector via API/serviço HTTP

```python
import requests, cv2, numpy as np

class APIFaceDetector:
    def __init__(self, endpoint: str, api_key: str = None):
        self.endpoint = endpoint
        self.api_key = api_key

    def __call__(self, image_rgb: np.ndarray) -> list:
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = requests.post(self.endpoint, files={"image": buf.tobytes()}, headers=headers)
        r.raise_for_status()
        # Adapte ao formato de resposta da sua API
        detections = r.json()["detections"]
        return [[d["x"], d["y"], d["w"], d["h"]] for d in detections]
```

#### 11.2.4. Detector "fake" para testes (usa GT)

Útil para isolar a contribuição de erro do detector vs do modelo de keypoints:

```python
import json

class GTBBoxDetector:
    """Lê bboxes GT do JSON COCO. Usar APENAS para validação."""
    def __init__(self, coco_json_path: str, category_id: int = 2):
        with open(coco_json_path) as f:
            coco = json.load(f)
        self.bbox_by_filename = {}
        images_by_id = {im["id"]: im for im in coco["images"]}
        for ann in coco["annotations"]:
            if ann["category_id"] != category_id:
                continue
            fn = images_by_id[ann["image_id"]]["file_name"]
            self.bbox_by_filename.setdefault(fn, []).append(ann["bbox"])
        self._current_filename = None

    def set_filename(self, filename: str):
        self._current_filename = filename

    def __call__(self, image_rgb):
        return self.bbox_by_filename.get(self._current_filename, [])
```

### 11.3. Pipeline end-to-end (script de produção)

Crie `scripts/predict.py`:

```python
"""
Inferência end-to-end: detector de face → keypoints, em uma imagem.

Uso:
    python scripts/predict.py --image foto.jpg \
        --checkpoint runs/.../best.pt \
        --detector-weights path/to/your_face_detector.pt \
        --output saida.jpg
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.hrnet_pose import build_model
from src.utils.inference import KeypointInferencePipeline
from src.evaluation.visualize import draw_keypoints


# ============================================================
# AJUSTE AQUI: substitua pelo SEU detector de face bovina
# ============================================================
def build_face_detector(weights_path: str, conf: float = 0.4):
    """Exemplo com YOLOv8. Substitua se você usa outro framework."""
    from ultralytics import YOLO
    model = YOLO(weights_path)

    def detector(image_rgb: np.ndarray) -> list:
        results = model.predict(image_rgb, conf=conf, verbose=False)
        bboxes = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = box
                bboxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        return bboxes

    return detector
# ============================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--detector-weights", required=True)
    parser.add_argument("--config", default="configs/hrnet_w32_19kpts.yaml")
    parser.add_argument("--output", default="output.jpg")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Carrega modelo de keypoints
    model = build_model(cfg["model"])
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    # 2. Constrói detector de face (SEU MODELO)
    face_detector = build_face_detector(args.detector_weights, conf=args.conf)

    # 3. Pipeline integrado
    pipe = KeypointInferencePipeline(
        model=model,
        face_detector=face_detector,
        image_size=cfg["input"]["image_size"],
        mean=cfg["input"]["mean"],
        std=cfg["input"]["std"],
        bbox_padding=cfg["input"]["bbox_padding"],
        device=device,
    )

    # 4. Lê imagem e roda
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(args.image)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = pipe(image_rgb)
    print(f"Faces detectadas: {len(results)}")

    # 5. Desenha
    canvas = image_bgr.copy()
    for r in results:
        bx, by, bw, bh = r["bbox"]
        cv2.rectangle(canvas, (int(bx), int(by)),
                      (int(bx + bw), int(by + bh)), (255, 200, 0), 2)
        canvas = draw_keypoints(
            canvas, r["keypoints"],
            visibilities=np.ones(len(r["keypoints"])) * 2,
            skeleton=cfg["dataset"]["skeleton"], radius=4,
        )

    cv2.imwrite(args.output, canvas)
    print(f"✓ Resultado salvo em {args.output}")


if __name__ == "__main__":
    main()
```

Rode:

```bash
python scripts/predict.py \
    --image /caminho/para/foto.jpg \
    --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
    --detector-weights /caminho/para/seu_detector.pt \
    --output saida.jpg
```

### 11.4. Validando o detector com bboxes GT

Para isolar erros: rode primeiro com `GTBBoxDetector` (bboxes do JSON). Se métricas forem boas, o problema (quando integrar com seu detector real) vem do detector. Se forem ruins, é o modelo de keypoints.

### 11.5. Discrepância detector treino vs detector inferência

**Importante:** durante o treinamento, o pipeline usa as bboxes **GT do JSON** para fazer o crop. Em inferência, ele usa as bboxes do **seu detector**. Se as duas distribuições forem muito diferentes (ex.: seu detector dá bboxes mais apertadas), a precisão cai.

**Como mitigar:**

1. **Aumentar `bbox_padding`** para 0.25-0.30 — dá margem para variabilidade do detector.
2. **Augmentation de bbox no treino** (recomendado): adicionar jitter na bbox de treino para simular variação do detector. Edite `src/data/coco_dataset.py`, método `_expand_bbox`, adicionando após `cx, cy = ...`:

```python
# >>> JITTER DE TREINO (para robustez ao detector real) <<<
if self.is_train:
    jitter_center = 0.05 * max(w, h)
    jitter_scale = 0.10
    cx += np.random.uniform(-jitter_center, jitter_center)
    cy += np.random.uniform(-jitter_center, jitter_center)
    side = max(w, h) * (1 + self.bbox_padding)
    side *= np.random.uniform(1 - jitter_scale, 1 + jitter_scale)
else:
    side = max(w, h) * (1 + self.bbox_padding)
```

Isso simula erros do detector durante o treino e o modelo aprende a ser robusto a eles.

---

## 12. Adicionando Novos Dados no Futuro

Conforme você anota mais imagens (recomendado: chegar a 300-500 para resultados bons):

1. **Anote novas imagens** no CVAT (mesmas 19 keypoints, mesmo formato).
2. **Exporte como COCO Keypoints 1.0** do CVAT.
3. **Concatene** com seu JSON existente (mantendo IDs únicos):

```python
import json

with open("keypoints_v1.json") as f: a = json.load(f)
with open("novas_anotacoes.json") as f: b = json.load(f)

max_img_id = max(im["id"] for im in a["images"])
max_ann_id = max(ann["id"] for ann in a["annotations"])

id_map = {}
for im in b["images"]:
    new_id = im["id"] + max_img_id
    id_map[im["id"]] = new_id
    im["id"] = new_id
    a["images"].append(im)

for ann in b["annotations"]:
    ann["id"] += max_ann_id
    ann["image_id"] = id_map[ann["image_id"]]
    a["annotations"].append(ann)

with open("keypoints_v2.json", "w") as f:
    json.dump(a, f)
```

4. **Atualize o YAML** com o novo JSON e re-rode `scripts/train.py`.
5. **Compare com baseline anterior**:

```bash
python scripts/compare_models.py \
    --config configs/hrnet_w32_19kpts.yaml \
    --baseline runs/v1/best.pt \
    --new runs/v2/best.pt
```

---

## 13. Troubleshooting

### Modelo não converge (loss não cai)

Causas mais comuns:
- **Bug em `flip_pairs`** → rode `scripts/inspect_data.py` e veja se keypoints estão alinhados após flip.
- **`category_id` errado** no YAML → o dataset constrói com 0 amostras.
- **`images_dir` errado** → erro de "imagem não encontrada".
- **LR muito alto** → reduza para `1e-4`.

### Loss explode (NaN)

- Reduza `lr` para `1e-4`.
- Aumente `warmup_epochs` para 10.
- Confirme `grad_clip_norm: 1.0` no YAML.

### Out of memory (OOM)

Reduza `batch_size`:
```yaml
training:
  batch_size: 8     # ou 4
```
Ou reduza tamanho da entrada:
```yaml
input:
  image_size: [192, 192]
  heatmap_size: [48, 48]
```

### val_loss sobe enquanto train_loss cai (overfitting)

90 imagens é pouco — overfitting é esperado. Mitigações:
- Aumente probabilidades de augmentation (ver `aug_cfg` no YAML).
- Reduza `epochs` para 100.
- Aumente `weight_decay` para `1e-3`.
- **Anote mais imagens** (solução real).

### PCK@0.20 baixo (< 0.7)

Provável bug. Sequência de checagem:
1. `scripts/smoke_test.py` passou?
2. `scripts/inspect_data.py` mostra keypoints corretos?
3. `category_id` correto no YAML?
4. Detector de face cobre bem as faces? (rode com `GTBBoxDetector` e veja se PCK sobe)

### `ImportError: cannot import name 'features_only'...`

Versão antiga do `timm`:
```bash
pip install --upgrade timm
```

### Treino muito lento (> 5 min/época em GPU)

- Verifique `num_workers` (use 4-8).
- Verifique se `torch.cuda.is_available()` é `True`.
- Reduza `image_size` para 192×192.
- Considere SSD para os dados (HD mecânico = bottleneck).

---

## 14. FAQ

**Quanto tempo leva treinar do zero?**
GPU RTX 3060+: ~2-4h por fold, ~15-20h os 5 folds. CPU: não recomendado.

**Posso treinar sem GPU?**
Sim, mas será MUITO lento. Use Google Colab gratuito como alternativa.

**Quantas imagens preciso para resultado bom?**
- 90 imagens: PCK@0.10 ~ 0.85-0.90 (já útil).
- 300 imagens: PCK@0.10 ~ 0.92-0.96.
- 1000+ imagens: PCK@0.10 > 0.97.

**Posso usar isso para outras espécies?**
Sim. Anote keypoints da nova espécie em formato COCO, ajuste `keypoint_names`, `flip_pairs` e `sigmas` no YAML, e re-treine.

**O modelo final pode rodar em tempo real?**
- HRNet-W32 + face crop em GPU média: ~30-50 FPS por face.
- CPU: ~2-5 FPS.
- Para edge real-time, considere migrar para RTMPose.

**Posso exportar para ONNX/TensorRT?**
Sim:
```python
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=14)
```

**Por que não usar MMPose direto?**
MMPose é excelente, mas esconde lógica em configs YAML extensos. Para entender e estender, código PyTorch puro é melhor. Quando quiser otimização extra, migrar para MMPose mantém a mesma estrutura de dados.

**Como reportar resultados em paper/relatório?**
Reporte média ± std do K-fold, com PCK@0.05/0.10/0.20, NME e OKS AP@0.5/0.75. Mostre PCK por keypoint (alguns são notoriamente mais difíceis — chifres, focinho). Inclua ablations: com/sem augmentation, com/sem pre-treino.

---

## Licença

Defina conforme seu projeto. Backbone HRNet via `timm` é Apache 2.0.

## Contato / Contribuição

Para extensões futuras (RTMPose, mais espécies, deployment), siga a estrutura modular: troque arquivos em `src/models/` ou `src/data/` mantendo as interfaces.
