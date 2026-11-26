"""按类别拟合记忆库并评估：图像级 AUROC / 像素级 AUROC / F1。

用法:
    python scripts/fit_and_eval.py --cats bottle,hazelnut --out reports
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import io_utils, metrics  # noqa: E402
from src.ano.detector import Detector, DetectorConfig  # noqa: E402
from src.ano.features import FeatureSpec, TorchFeatureExtractor  # noqa: E402


def eval_category(cat: str, data_root: Path, model_root: Path, cfg: DetectorConfig, ext, spec) -> dict:
    train, tests = io_utils.list_category(data_root, cat)
    t0 = time.perf_counter()
    det = Detector.fit([s.path for s in train], ext, cfg=cfg, spec=spec)
    fit_s = time.perf_counter() - t0
    det.save(model_root / cat, meta={"category": cat, "n_train": len(train), "cores": len(det.bank)})

    labels, scores, pix_labels, pix_scores = [], [], [], []
    t0 = time.perf_counter()
    for s in tests:
        score, heat = det.score_image(s.path)
        labels.append(s.label)
        scores.append(score)
        if s.mask_path is not None and s.mask_path.exists():
            pix_labels.append(io_utils.read_mask(s.mask_path, cfg.size).reshape(-1))
            hh = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
            pix_scores.append(hh.reshape(-1))
    infer_s = time.perf_counter() - t0

    labels_a, scores_a = np.array(labels), np.array(scores)
    f1, thr = metrics.best_f1(labels_a, scores_a)
    res = {
        "category": cat,
        "n_train": len(train),
        "n_test": len(tests),
        "n_defect": int(labels_a.sum()),
        "image_auroc": round(metrics.roc_auc(labels_a, scores_a), 4),
        "best_f1": round(f1, 4),
        "best_f1_threshold": round(thr, 6),
        "fit_seconds": round(fit_s, 2),
        "infer_ms_per_image": round(1000.0 * infer_s / max(len(tests), 1), 2),
    }
    if pix_labels:
        res["pixel_auroc"] = round(metrics.pixel_auc(np.array(pix_labels), np.array(pix_scores)), 4)
        res["n_masks"] = len(pix_labels)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cats",
        default="bottle,hazelnut,screw,metal_nut,carpet,transistor,cable,pill,"
        "tile,wood,leather,grid,zipper,toothbrush,capsule",
    )
    ap.add_argument("--data", default=str(ROOT / "data" / "mvtec"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--coreset-ratio", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--backend", choices=["torch", "onnxruntime"], default="torch")
    ap.add_argument("--onnx", default=str(ROOT / "models" / "backbone.onnx"))
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    cats = [c for c in args.cats.split(",") if c.strip()]
    data_root, model_root = Path(args.data), Path(args.models)
    present = set(io_utils.available_categories(data_root))
    cats = [c for c in cats if c in present]
    if not cats:
        print(f"没有可用数据，先在 {data_root} 下准备类别目录", flush=True)
        return 2

    spec = FeatureSpec()
    if args.backend == "onnxruntime":
        from src.ano.features import OnnxFeatureExtractor

        ext = OnnxFeatureExtractor(args.onnx, spec=spec, threads=4)
    else:
        ext = TorchFeatureExtractor(spec=spec)
    cfg = DetectorConfig(size=args.size, coreset_ratio=args.coreset_ratio)
    results = []
    for cat in cats:
        r = eval_category(cat, data_root, model_root, cfg, ext, spec)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.suffix or ("_" + args.backend if args.backend != "torch" else "")
    (out_dir / f"metrics{suffix}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    def mean_of(key: str) -> float | None:
        vals = [r[key] for r in results if key in r]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "n_categories": len(results),
        "image_auroc_mean": mean_of("image_auroc"),
        "pixel_auroc_mean": mean_of("pixel_auroc"),
        "best_f1_mean": mean_of("best_f1"),
        "coreset_ratio": args.coreset_ratio,
        "patch_size": args.size,
        "backbone": "resnet18(imagenet)",
        "note": "threshold = 良品训练集分数的 99.5% 分位数",
    }
    summary["backend"] = args.backend
    (out_dir / f"summary{suffix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
