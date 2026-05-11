# Integração — Cow Keypoints (HRNet-W32 + YOLO bbox)

Documentação das modificações feitas para integrar o **dataset
`full_completed_dataset (1)`** (308 imagens, anotações COCO Keypoints) e os
**pesos do detector de bbox `yolo26l.pt`** ao programa principal de treino
de keypoints faciais bovinos em [modelo_keypoits/cow_keypoints/](modelo_keypoits/cow_keypoints/).

---

## 1. Diagnóstico inicial

Após ler [modelo_keypoits/cow_keypoints/README.md](modelo_keypoits/cow_keypoints/README.md) e
todo o código em [modelo_keypoits/cow_keypoints/src/](modelo_keypoits/cow_keypoints/src/),
o programa funciona em **arquitetura top-down**:

```
imagem -> detector de bbox -> crop -> HRNet-W32 -> heatmaps -> coords
```

- **Treinamento de keypoints** usa **bboxes GT do JSON COCO** (a categoria
  `id=2 "Keypoints Face"`). O detector de bbox **não participa do treino do
  HRNet**.
- O **`yolo26l.pt`** é um `DetectionModel` da **Ultralytics** (verificado
  inspecionando o checkpoint), que entra **na inferência** plugado em
  [modelo_keypoits/cow_keypoints/src/utils/inference.py:18](modelo_keypoits/cow_keypoints/src/utils/inference.py#L18)
  como `face_detector`.
- O dataset fornecido tem **308 imagens**, todas presentes em disco e todas
  com anotação válida de face (`category_id=2`, `num_keypoints>0`).

## 2. Estrutura final em disco

```
/home/joao/treino_keypoits/
├── .venv/                                       # ambiente virtual com torch+cu121
├── dataset/                                     # symlinks limpos (sem espaços/parênteses)
│   ├── annotations -> .../full_completed_dataset (1)/annotations
│   └── images      -> .../full_completed_dataset (1)/images
├── modelo_keypoits/
│   ├── cow_keypoints/                           # programa principal
│   ├── full_completed_dataset (1)/              # dataset original (intocado)
│   └── yolo26l.pt                               # detector YOLO (Ultralytics)
└── INTEGRACAO.md                                # este arquivo
```

A camada de symlinks `dataset/` evita o caractere `(` e o espaço no nome do
diretório original — robustez em scripts shell.

## 3. Modificações realizadas

### 3.1. Caminhos do YAML

[modelo_keypoits/cow_keypoints/configs/hrnet_w32_19kpts.yaml](modelo_keypoits/cow_keypoints/configs/hrnet_w32_19kpts.yaml)

```yaml
dataset:
  annotations: "/home/joao/treino_keypoits/dataset/annotations/person_keypoints_default.json"
  images_dir:  "/home/joao/treino_keypoits/dataset/images"
  ...
logging:
  use_wandb: false   # era true; sem wandb_entity configurado, falharia.
```

### 3.2. Compatibilidade com Albumentations 2.x

Em [modelo_keypoits/cow_keypoints/src/data/augmentations.py](modelo_keypoits/cow_keypoints/src/data/augmentations.py)
três argumentos foram renomeados na API 2.x:

| Antes (1.3.x)            | Depois (2.x)                                                    |
|--------------------------|-----------------------------------------------------------------|
| `A.Affine(..., cval=0)`  | `A.Affine(..., fill=0)`                                         |
| `A.GaussNoise(var_limit=(10,50))` | `A.GaussNoise(std_range=(0.04, 0.20))`                |
| `A.CoarseDropout(max_holes=4, max_height=…, max_width=…, min_holes=1, min_height=…, min_width=…, fill_value=0)` | `A.CoarseDropout(num_holes_range=(1,4), hole_height_range=(…,…), hole_width_range=(…,…), fill=0)` |

### 3.3. Resolução de feature do HRNet

[modelo_keypoits/cow_keypoints/src/models/hrnet_pose.py](modelo_keypoits/cow_keypoints/src/models/hrnet_pose.py)

No `timm 1.0.x`, o `feature_info` do HRNet expõe reduções `[2, 4, 8, 16, 32]`
nos índices `[0, 1, 2, 3, 4]`. O código original pegava `out_indices=(0,)`
(reduction=2 → 128×128), mas o **target de heatmap** é 1/4 da entrada
(`64×64`). A loss falhava com `RuntimeError: tensor a (16384) must match
tensor b (4096)`. Corrigido para `out_indices=(1,)`.

### 3.4. Prefixo `val_` nas métricas (bug latente)

[modelo_keypoits/cow_keypoints/src/training/trainer.py](modelo_keypoits/cow_keypoints/src/training/trainer.py)

O YAML define `early_stopping_metric: val_pck@0.05`, mas
`aggregate_metrics()` retorna `pck@0.05` (sem prefixo). Resultado: o trainer
nunca encontrava a métrica, `best_metric` ficava em `-inf`, **`best.pt`
nunca era salvo** e o early stopping não funcionava. Adicionei prefixo
`val_` nas chaves emitidas por `validate()`. Agora os logs mostram
`val_pck@0.05`, `val_nme`, etc. e o checkpoint melhor é gravado corretamente.

### 3.5. Script de inferência com YOLO

Criado [modelo_keypoits/cow_keypoints/scripts/predict.py](modelo_keypoits/cow_keypoints/scripts/predict.py)
com adaptador Ultralytics→pipeline. O `yolo26l.pt` é carregado via
`ultralytics.YOLO(weights_path)` e seus `boxes.xyxy` são convertidos para
o formato `[x, y, w, h]` esperado pelo `KeypointInferencePipeline`.

## 4. Validação executada

| Etapa                                 | Resultado                              |
|---------------------------------------|----------------------------------------|
| `python scripts/smoke_test.py`        | ✅ 4/4 testes (308 amostras carregadas) |
| Forward+backward em GPU (1 batch=4)   | ✅ heatmaps `[4,19,64,64]`, loss=0.0028 |
| Treino real 2 épocas, single-split    | ✅ `best.pt` + `last.pt` salvos         |
| PCK@0.20 após 2 épocas                | **0.989** (sanity de convergência)     |
| Tempo por época (RTX 4090, batch=8)   | ~1.4 s                                 |

## 5. Como executar o treinamento

### 5.1. Ativar ambiente

```bash
source /home/joao/treino_keypoits/.venv/bin/activate
cd /home/joao/treino_keypoits/modelo_keypoits/cow_keypoints
```

### 5.2. Treino completo (5-fold cross validation)

```bash
python scripts/train.py --config configs/hrnet_w32_19kpts.yaml
```

Estimativa em RTX 4090: ~2-3 s/época × 200 épocas × 5 folds ≈ **30-50 min total**
(early stopping costuma cortar muito antes).

Checkpoints em `runs/hrnet_w32_cow_face_v1/fold_X/{best,last}.pt`.

### 5.3. Treino rápido (single 80/20 split)

```bash
python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --no-kfold
```

### 5.4. Treino isolado por fold (paralelizar entre GPUs)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --fold 0
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --config configs/hrnet_w32_19kpts.yaml --fold 1
# …
```

## 6. Como executar a inferência (HRNet + YOLO)

```bash
source /home/joao/treino_keypoits/.venv/bin/activate
cd /home/joao/treino_keypoits/modelo_keypoits/cow_keypoints

# Imagem única
python scripts/predict.py \
    --image /caminho/para/foto.jpg \
    --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
    --detector-weights ../yolo26l.pt \
    --output predicao.jpg

# Lote (diretório inteiro)
python scripts/predict.py \
    --image-dir /home/joao/treino_keypoits/dataset/images \
    --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
    --detector-weights ../yolo26l.pt \
    --output predicoes/
```

Saída: imagem(ns) com a bbox YOLO em **azul** e os 19 keypoints em
**vermelho** + esqueleto, conforme [modelo_keypoits/cow_keypoints/src/evaluation/visualize.py](modelo_keypoits/cow_keypoints/src/evaluation/visualize.py).

## 7. Avaliação após treinar

```bash
python scripts/evaluate.py \
    --config configs/hrnet_w32_19kpts.yaml \
    --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
    --output-vis ./eval_vis \
    --num-vis 30
```

## 8. Recapitulando o papel de cada peça

| Componente                       | Quem usa                  | Quando                            |
|----------------------------------|---------------------------|-----------------------------------|
| `dataset/annotations/...json`    | `CowFaceKeypointsDataset` | Treino + avaliação                |
| `dataset/images/*.jpg`           | `CowFaceKeypointsDataset` | Treino + avaliação                |
| Bbox **GT** do JSON              | Trainer                   | Treino do HRNet (crop top-down)   |
| **`yolo26l.pt`**                 | `KeypointInferencePipeline` | **Inferência** end-to-end       |
| HRNet-W32 (timm, pré-treinado)   | `build_model`             | Backbone congelável + finetune    |
| Cabeça `Conv2d(K, 1×1)`          | `build_model`             | Saída de heatmaps `19×64×64`      |
