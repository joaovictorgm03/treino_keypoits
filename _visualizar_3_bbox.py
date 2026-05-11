"""
Para cada imagem, sobrepõe 3 retângulos:
  🔴 VERMELHO = bbox YOLO bruta (saída direta do detector)
  🟢 VERDE    = bbox com padding 20% (sem quadratizar)
  🔵 AZUL     = bbox final (padding + quadratizada) — esta é a que vai ao HRNet

Salva em /home/joao/treino_keypoits/bboxes_3_etapas/
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path("/home/joao/treino_keypoits/modelo_keypoits/cow_keypoints")))

CFG_PATH = "/home/joao/treino_keypoits/modelo_keypoits/cow_keypoints/configs/hrnet_w32_19kpts.yaml"
YOLO_W = "/home/joao/treino_keypoits/modelo_keypoits/yolo26l.pt"

cfg = yaml.safe_load(open(CFG_PATH))
padding = cfg["input"]["bbox_padding"]

IMAGES = [
    "/home/joao/treino_keypoits/4ef280b3-fadb-4227-a95a-b7f86f76ab0f.jpg",
    "/home/joao/treino_keypoits/0c481fd4-cc4f-4515-a87d-4beef856b313.jpg",
    "/home/joao/treino_keypoits/dataset/images/eeab0aae-346a-4cb2-9b8e-aebb9072e51e.jpg",
    "/home/joao/treino_keypoits/dataset/images/9d45519b-8a8d-4b30-9a2f-ca2f4381effc.jpg",
    "/home/joao/treino_keypoits/dataset/images/67d23624-b5a5-4c86-8b1a-5e7c3350c12f.jpg",
]
OUT_DIR = Path("/home/joao/treino_keypoits/bboxes_3_etapas")
OUT_DIR.mkdir(exist_ok=True)

from ultralytics import YOLO
yolo = YOLO(YOLO_W)


def expand_only_padding(bbox, W, H, pad):
    """Apenas padding, mantém retangular."""
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    new_w = w * (1 + pad)
    new_h = h * (1 + pad)
    nx = max(0, cx - new_w / 2)
    ny = max(0, cy - new_h / 2)
    nw = min(new_w, W - nx)
    nh = min(new_h, H - ny)
    return (nx, ny, nw, nh)


def expand_and_square(bbox, W, H, pad):
    """Padding + quadratizada (versão usada pelo pipeline real)."""
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + pad)
    nx = max(0, cx - side / 2)
    ny = max(0, cy - side / 2)
    nw = min(side, W - nx)
    nh = min(side, H - ny)
    return (nx, ny, nw, nh)


def draw_box(img, bbox, color, thickness=3):
    x, y, w, h = bbox
    cv2.rectangle(img, (int(x), int(y)),
                  (int(x + w), int(y + h)), color, thickness)


for path in IMAGES:
    img = cv2.imread(path)
    if img is None:
        print(f"[skip] {path}")
        continue
    H, W = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    res = yolo.predict(img_rgb, conf=0.4, verbose=False)
    raw = None
    for r in res:
        if r.boxes is not None:
            for b in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = b
                raw = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                break
        if raw is not None:
            break

    if raw is None:
        print(f"[no face] {Path(path).name}")
        continue

    pad_only = expand_only_padding(raw, W, H, padding)
    final = expand_and_square(raw, W, H, padding)

    canvas = img.copy()
    # Desenha do MAIOR para o MENOR para que o vermelho (mais interno) fique visível por cima
    draw_box(canvas, final,    (255, 200, 0),   thickness=3)   # AZUL (BGR)
    draw_box(canvas, pad_only, (0, 255, 0),     thickness=3)   # VERDE
    draw_box(canvas, raw,      (0, 0, 255),     thickness=3)   # VERMELHO

    # Calcula expansões (para legenda)
    rw, rh = raw[2], raw[3]
    fw, fh = final[2], final[3]
    delta_area = (fw * fh) / (rw * rh) - 1

    # Legenda
    overlay = canvas.copy()
    pad_text = 130
    cv2.rectangle(overlay, (5, 5), (470, 5 + pad_text), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
    cv2.putText(canvas, "VERMELHO = bbox YOLO bruta",   (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255),     2)
    cv2.putText(canvas, "VERDE    = + padding 20%",     (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0),     2)
    cv2.putText(canvas, "AZUL     = + quadratizada (final)", (12, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0),   2)
    cv2.putText(canvas, f"Crescimento total em area: +{delta_area*100:.1f}%",
                (12, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out_path = OUT_DIR / Path(path).name
    cv2.imwrite(str(out_path), canvas)
    print(f"✓ {out_path.name}  ({rw:.0f}×{rh:.0f} -> {fw:.0f}×{fh:.0f})")

print(f"\n✓ {len(IMAGES)} imagens em {OUT_DIR}")
