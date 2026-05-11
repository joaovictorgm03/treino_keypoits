"""
Inferência end-to-end: detector YOLO (yolo26l.pt) -> keypoints HRNet.

Este script usa o detector de face bovina pré-treinado (Ultralytics YOLO,
formato 'DetectionModel') que vem em ../yolo26l.pt e o pluga como
`face_detector` no `KeypointInferencePipeline` do projeto.

Uso:
    python scripts/predict.py \
        --image /caminho/para/foto.jpg \
        --checkpoint runs/hrnet_w32_cow_face_v1/fold_0/best.pt \
        --detector-weights ../yolo26l.pt \
        --output saida.jpg

Se você tem várias imagens, passe um diretório com `--image-dir` e
o script vai processar todas (.jpg/.png).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.visualize import draw_keypoints
from src.models.hrnet_pose import build_model
from src.utils.inference import KeypointInferencePipeline


# =============================================================================
# Adaptador YOLO -> interface esperada pelo pipeline (lista de [x, y, w, h])
# =============================================================================
def build_yolo_face_detector(weights_path: str, conf: float = 0.4, device: str = "cuda"):
    """
    Carrega yolo26l.pt (Ultralytics) e retorna callable
    `(image_rgb_uint8) -> list of [x, y, w, h]`.
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "Ultralytics não instalado. Rode: pip install ultralytics"
        ) from e

    model = YOLO(weights_path)

    def detector(image_rgb: np.ndarray):
        results = model.predict(
            image_rgb, conf=conf, device=device, verbose=False
        )
        bboxes = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = box
                bboxes.append(
                    [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                )
        return bboxes

    return detector
# =============================================================================


def load_keypoint_model(checkpoint_path: str, cfg: dict, device: str):
    model = build_model(cfg["model"])
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    return model


def run_one_image(pipe: KeypointInferencePipeline, image_path: Path, output: Path,
                  cfg: dict) -> int:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"[skip] não consegui ler {image_path}")
        return 0
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    detections = pipe(image_rgb)

    canvas = image_bgr.copy()
    for r in detections:
        bx, by, bw, bh = r["bbox"]
        cv2.rectangle(canvas, (int(bx), int(by)),
                      (int(bx + bw), int(by + bh)), (255, 200, 0), 2)
        canvas = draw_keypoints(
            canvas, r["keypoints"],
            visibilities=np.ones(len(r["keypoints"])) * 2,
            skeleton=cfg["dataset"]["skeleton"], radius=4,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    return len(detections)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Imagem única (.jpg/.png)")
    parser.add_argument("--image-dir", help="Diretório com imagens (.jpg/.png)")
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint do modelo de keypoints (best.pt)")
    parser.add_argument("--detector-weights", required=True,
                        help="Pesos YOLO (ex.: ../yolo26l.pt)")
    parser.add_argument("--config", default="configs/hrnet_w32_19kpts.yaml")
    parser.add_argument("--output", default="prediction.jpg",
                        help="Imagem de saída (single) ou diretório (batch)")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Informe --image ou --image-dir")

    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Modelo de keypoints
    model = load_keypoint_model(args.checkpoint, cfg, device)

    # 2. Detector YOLO
    face_detector = build_yolo_face_detector(
        args.detector_weights, conf=args.conf, device=device
    )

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

    # 4. Inferência
    if args.image:
        n = run_one_image(pipe, Path(args.image), Path(args.output), cfg)
        print(f"✓ Detectadas {n} face(s). Salvo em {args.output}")
    else:
        in_dir = Path(args.image_dir)
        out_dir = Path(args.output)
        files = sorted([p for p in in_dir.iterdir()
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        print(f"Processando {len(files)} imagens em {in_dir} -> {out_dir}")
        total = 0
        for p in files:
            n = run_one_image(pipe, p, out_dir / p.name, cfg)
            total += n
        print(f"✓ Total de faces detectadas: {total} em {len(files)} imagens.")


if __name__ == "__main__":
    main()
