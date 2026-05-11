"""Smoke test: valida lógica de heatmap/decode/métricas sem GPU/imagens."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.transforms import generate_target_heatmaps, decode_heatmaps
from src.evaluation.metrics import aggregate_metrics


def test_heatmap_roundtrip():
    """Gera heatmap a partir de coords, decodifica e checa erro pequeno."""
    img_size = (256, 256)
    hm_size = (64, 64)
    sigma = 2.0

    # 5 keypoints em posições conhecidas
    kpts = np.array(
        [[50, 50], [128, 128], [200, 100], [80, 200], [180, 180]],
        dtype=np.float32,
    )
    vis = np.array([2, 2, 2, 2, 2], dtype=np.float32)

    hm, weights = generate_target_heatmaps(kpts, vis, img_size, hm_size, sigma)
    print(f"Heatmap shape: {hm.shape}, weights: {weights.flatten()}")

    # Adicionar dim de batch e decodificar
    hm_t = torch.from_numpy(hm).unsqueeze(0)
    coords, scores = decode_heatmaps(hm_t, image_size=img_size)
    coords_np = coords[0].numpy()
    err = np.linalg.norm(coords_np - kpts, axis=1)
    print(f"Erro por keypoint: {err}")
    print(f"Erro médio: {err.mean():.3f} px (esperado < 4 px)")
    assert err.mean() < 4.0, "Roundtrip heatmap falhou"
    print("✓ Heatmap roundtrip OK")


def test_metrics():
    """Métricas com pred = gt + ruído pequeno -> PCK alto."""
    N, K = 10, 19
    rng = np.random.RandomState(0)
    gt = rng.uniform(0, 256, size=(N, K, 2)).astype(np.float32)
    pred = gt + rng.normal(0, 2, size=(N, K, 2)).astype(np.float32)
    vis = np.ones((N, K), dtype=np.float32) * 2

    bboxes = np.tile([0, 0, 256, 256], (N, 1)).astype(np.float32)
    sigmas = [0.025] * K

    m = aggregate_metrics(pred, gt, vis, bboxes, sigmas, [0.05, 0.10])
    print(f"Métricas com ruído pequeno: ")
    for k, v in m.items():
        if "per_kpt" not in k:
            print(f"  {k}: {v:.4f}")
    assert m["pck@0.10"] > 0.95, "PCK deveria ser alto com ruído pequeno"
    assert m["nme"] < 0.05, "NME deveria ser baixo"
    print("✓ Métricas OK")


def test_flip_pairs_consistency():
    """Os flip_pairs do config cobrem todos os keypoints ímpares (esq/dir)?"""
    import yaml
    cfg = yaml.safe_load(open("configs/hrnet_w32_19kpts.yaml"))
    pairs = cfg["dataset"]["flip_pairs"]
    names = cfg["dataset"]["keypoint_names"]
    print("Flip pairs definidos:")
    for a, b in pairs:
        print(f"  {names[a]:25s} <-> {names[b]:25s}")
    # Total de índices nos pares + 1 central (topo_cabeca)
    in_pairs = set()
    for a, b in pairs:
        in_pairs.add(a)
        in_pairs.add(b)
    central = set(range(len(names))) - in_pairs
    print(f"\nKeypoint(s) central(is) (sem par): {[names[i] for i in central]}")
    assert len(central) == 1 and names[list(central)[0]] == "topo_cabeca"
    print("✓ Flip pairs consistentes")


def test_dataset_loads_json():
    """Carrega o JSON real e valida estrutura."""
    import yaml
    from src.data.coco_dataset import CowFaceKeypointsDataset

    cfg = yaml.safe_load(open("configs/hrnet_w32_19kpts.yaml"))
    # Aqui não temos as imagens, então só inicializamos sem carregar
    ds = CowFaceKeypointsDataset(
        annotations_path=cfg["dataset"]["annotations"],
        images_dir="/tmp/fake",
        category_id=cfg["dataset"]["category_id"],
        image_size=cfg["input"]["image_size"],
        heatmap_size=cfg["input"]["heatmap_size"],
        heatmap_sigma=cfg["input"]["heatmap_sigma"],
        bbox_padding=cfg["input"]["bbox_padding"],
        flip_pairs=cfg["dataset"]["flip_pairs"],
        transform=None,
        is_train=False,
    )
    print(f"Dataset construiu com {len(ds)} amostras")
    print(f"num_keypoints inferido: {ds.num_keypoints}")
    assert ds.num_keypoints == 19
    print("✓ Dataset carrega JSON corretamente")


if __name__ == "__main__":
    print("="*60); print("Smoke tests"); print("="*60)
    test_heatmap_roundtrip()
    print()
    test_metrics()
    print()
    test_flip_pairs_consistency()
    print()
    test_dataset_loads_json()
    print("\n✅ Todos os smoke tests passaram")
