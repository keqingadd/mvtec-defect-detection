"""扫描 coreset 采样比例：精度 / 记忆库体积 / 拟合耗时 的取舍曲线。

用法:
    python scripts/sweep_coreset.py --cats bottle,screw,carpet --ratios 0.01,0.02,0.05,0.1,0.2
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

from src.ano import io_utils, memory_bank, metrics  # noqa: E402
from src.ano.detector import DetectorConfig  # noqa: E402
from src.ano.features import FeatureSpec, preprocess  # noqa: E402


def featurize(paths, ext, spec, size):
    out = []
    for p in paths:
        fm = ext(preprocess(io_utils.read_image(p), spec.input_size))
        out.append(memory_bank.embedding(fm, size=size))
    return out


def evaluate_bank(bank, test_feats, size, topk=1):
    labels, scores, pix_labels, pix_scores = [], [], [], []
    t0 = time.perf_counter()
    for s, patches in test_feats:
        patch_scores, image_score = bank.score(patches, topk=topk)
        labels.append(s.label)
        scores.append(image_score)
        if s.mask_path is not None and s.mask_path.exists():
            pix_labels.append(io_utils.read_mask(s.mask_path, size).reshape(-1))
            heat = patch_scores.reshape(size, size)
            hh = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
            pix_scores.append(hh.reshape(-1))
    infer_ms = 1000.0 * (time.perf_counter() - t0) / max(len(test_feats), 1)
    y, sc = np.array(labels), np.array(scores)
    f1, thr = metrics.best_f1(y, sc)
    res = {
        "image_auroc": round(metrics.roc_auc(y, sc), 4),
        "best_f1": round(f1, 4),
        "infer_ms_per_image": round(infer_ms, 2),
    }
    if pix_labels:
        res["pixel_auroc"] = round(metrics.pixel_auc(np.array(pix_labels), np.array(pix_scores)), 4)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="bottle,screw,carpet")
    ap.add_argument("--ratios", default="0.01,0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--data", default=str(ROOT / "data" / "mvtec"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--backend", choices=["auto", "torch", "onnxruntime"], default="auto")
    ap.add_argument("--onnx", default=str(ROOT / "models" / "backbone.onnx"))
    args = ap.parse_args()

    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    cats = [c for c in args.cats.split(",") if c.strip()]
    data_root = Path(args.data)
    present = set(io_utils.available_categories(data_root))
    cats = [c for c in cats if c in present]
    if not cats:
        print("没有可用数据", flush=True)
        return 2

    spec = FeatureSpec()
    backend = args.backend
    if backend == "auto":
        try:
            import torch  # noqa: F401

            backend = "torch"
        except Exception:
            backend = "onnxruntime"
    if backend == "torch":
        from src.ano.features import TorchFeatureExtractor

        ext = TorchFeatureExtractor(spec=spec)
    else:
        from src.ano.features import OnnxFeatureExtractor

        ext = OnnxFeatureExtractor(args.onnx, spec=spec, threads=4)
    print(f"backend={backend}", flush=True)
    cfg = DetectorConfig(size=args.size)
    rows = []
    for cat in cats:
        train, tests = io_utils.list_category(data_root, cat)
        print(f"[{cat}] train={len(train)} test={len(tests)} 提特征...", flush=True)
        t0 = time.perf_counter()
        emb = featurize([s.path for s in train], ext, spec, args.size)
        test_feats = [(s, featurize([s.path], ext, spec, args.size)[0]) for s in tests]
        print(f"[{cat}] 特征耗时 {time.perf_counter()-t0:.1f}s", flush=True)
        for ratio in ratios:
            t0 = time.perf_counter()
            bank = memory_bank.MemoryBank.build(emb, ratio=ratio)
            fit_s = time.perf_counter() - t0
            res = evaluate_bank(bank, test_feats, args.size, topk=cfg.topk)
            row = {
                "category": cat,
                "ratio": ratio,
                "cores": len(bank),
                "fit_seconds": round(fit_s, 2),
                **res,
            }
            rows.append(row)
            print("ROW " + json.dumps(row, ensure_ascii=False), flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coreset_sweep.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# coreset 比例扫描", "", "| 类别 | ratio | 记忆库 patch 数 | image AUROC | pixel AUROC | best F1 | 拟合 s | 单图 ms |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['category']} | {r['ratio']} | {r['cores']} | {r['image_auroc']} | "
            f"{r.get('pixel_auroc', '-')} | {r['best_f1']} | {r['fit_seconds']} | {r['infer_ms_per_image']} |"
        )
    (out_dir / "coreset_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("WROTE", out_dir / "coreset_sweep.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
