"""自采照片评测：用自己手机拍的良品/缺陷照片，重拟合一版记忆库并标定阈值。

目录约定（--root 下）：
    <name>/good/*.jpg      良品照片（用于拟合 + 标定）
    <name>/defect/*.jpg    缺陷照片（用于验证检出率）

做法：
  1. good 照片按 --split 分成拟合集与标定集（照片少于 8 张时不拆，阈值在拟合集上标定，并明确标注「不独立」）；
  2. 用拟合集构建 PatchCore-lite 记忆库（与 MVTec 实验同一套代码）；
  3. 在标定集上取 --quantile 分位数为阈值；
  4. 逐张打分：良品集误报率（在标定集上）、缺陷集检出率；
  5. 输出 reports/self_<name>.md / .json。

用法：
    python scripts/self_collect.py --root data/self --name bottle --split 0.7
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ano import detector as det_mod  # noqa: E402
from src.ano import features, io_utils  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def build_extractor(backend: str, threads: int):
    spec = features.FeatureSpec()
    if backend == "onnxruntime":
        onnx = ROOT / "models" / "backbone.onnx"
        if not onnx.exists():
            raise SystemExit("缺少 models/backbone.onnx，先跑 python scripts/export_onnx.py")
        return features.OnnxFeatureExtractor(onnx, spec, threads=threads), spec
    import torch  # noqa: F401  # 延迟导入，缺 torch 时报错更清楚
    return features.TorchFeatureExtractor(spec, device="cpu"), spec


def main() -> int:
    ap = argparse.ArgumentParser(description="自采照片评测（拟合 + 阈值标定 + 检出率）")
    ap.add_argument("--root", default="data/self", help="自采数据根目录")
    ap.add_argument("--name", required=True, help="子目录名，例如 bottle")
    ap.add_argument("--split", type=float, default=0.7, help="良品照片中用于拟合的比例（其余用于标定阈值）")
    ap.add_argument("--quantile", type=float, default=0.99, help="阈值取标定集分数的分位数")
    ap.add_argument("--coreset-ratio", type=float, default=0.2, help="自采数据量小，默认保留更多 coreset")
    ap.add_argument("--size", type=int, default=32, help="patch 网格边长")
    ap.add_argument("--input-size", type=int, default=256)
    ap.add_argument("--backend", default="onnxruntime", choices=["torch", "onnxruntime"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    base = Path(args.root) / args.name
    good = collect(base / "good")
    bad = collect(base / "defect")
    if len(good) < 4:
        raise SystemExit(f"良品照片太少（{len(good)} 张），至少 4 张，建议 10 张")
    if not bad:
        raise SystemExit("缺陷目录为空，至少 1 张缺陷照片")

    rng = random.Random(args.seed)
    idx = list(range(len(good)))
    rng.shuffle(idx)
    n_fit = max(3, int(round(len(good) * args.split))) if len(good) >= 8 else len(good)
    n_fit = min(n_fit, len(good) - 1) if len(good) >= 8 else n_fit
    fit_paths = [good[i] for i in idx[:n_fit]]
    cal_paths = [good[i] for i in idx[n_fit:]] or fit_paths
    independent = len(cal_paths) != len(fit_paths)

    extractor, spec = build_extractor(args.backend, args.threads)
    cfg = det_mod.DetectorConfig(
        size=args.size,
        coreset_ratio=args.coreset_ratio,
        topk=1,
        input_size=args.input_size,
        seed=args.seed,
    )
    det = det_mod.Detector.fit(fit_paths, extractor, cfg, spec)
    if len(cal_paths) >= 20:
        det.threshold = det.calibrate(cal_paths, quantile=args.quantile)
        calib_method = f"标定集 {args.quantile:.0%} 分位"
    else:
        # 样本少于 20 张时分位数极不稳定（3 张时 99% 分位≈最大值且会跳变），改用标定集最大值
        det.threshold = max(det.score_image(p)[0] for p in cal_paths) * (1.0 + 1e-6)  # 判定用 >=，留一点余量
        calib_method = "标定集最大值（样本 <20，分位数不可靠）"

    def scores(paths):
        return [float(det.score_image(p)[0]) for p in paths]

    cal_scores = scores(cal_paths)
    bad_scores = scores(bad)
    thr = float(det.threshold)
    fp = sum(1 for s in cal_scores if s >= thr) / max(1, len(cal_scores))
    tp = sum(1 for s in bad_scores if s >= thr) / max(1, len(bad_scores))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": args.name,
        "root": str(base),
        "n_good": len(good),
        "n_defect": len(bad),
        "n_fit": len(fit_paths),
        "n_calib": len(cal_paths),
        "threshold_independent": independent,
        "threshold": thr,
        "quantile": args.quantile,
        "false_positive_rate": fp,
        "recall": tp,
        "coreset_ratio": args.coreset_ratio,
        "patch_size": args.size,
        "backend": args.backend,
        "good_scores": cal_scores,
        "defect_scores": bad_scores,
        "good_files": [str(p.relative_to(base)) for p in cal_paths],
        "defect_files": [str(p.relative_to(base)) for p in bad],
        "bank_patches": int(len(det.bank.cores)),
    }
    (out / f"self_{args.name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# 自采照片评测：{args.name}",
        "",
        f"- 良品 {len(good)} 张（拟合 {len(fit_paths)} / 标定 {len(cal_paths)}），缺陷 {len(bad)} 张",
        f"- 后端 {args.backend}，patch {args.size}x{args.size}，coreset {args.coreset_ratio} → 记忆库 {payload['bank_patches']} patches",
        f"- 阈值 {thr:.4f}（{calib_method}）",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 良品误报率 | {fp:.1%}（{sum(1 for s in cal_scores if s >= thr)}/{len(cal_scores)}） | "
        + (("标定集与拟合集独立" if independent else "**同一批照片，不独立，仅作参考**")
           + ("；阈值即标定集最大值，误报率是构造性的 0，不算独立测量" if len(cal_paths) < 20 else ""))
        + " |",
        f"| 缺陷检出率 | {tp:.1%}（{sum(1 for s in bad_scores if s >= thr)}/{len(bad_scores)}） | 缺陷照片按阈值判定 |",
        f"| 良品分数 | min {min(cal_scores):.4f} / 中位 {float(np.median(cal_scores)):.4f} / max {max(cal_scores):.4f} | 分布越窄越好 |",
        f"| 缺陷分数 | min {min(bad_scores):.4f} / 中位 {float(np.median(bad_scores)):.4f} / max {max(bad_scores):.4f} | 与阈值比 |",
        "",
        "逐张明细见同名 json。",
        "",
        "> 说明：这是自采数据（手机拍摄），与 MVTec 公开集不可比；只用来说明「换一批自己拍的图，阈值能重新标定、缺陷仍能被分开」。",
        "",
    ]
    (out / f"self_{args.name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
