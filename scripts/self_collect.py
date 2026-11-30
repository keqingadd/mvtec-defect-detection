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


def _evaluate(good, bad, args, extractor, spec, seed):
    """一次随机划分：拟合记忆库 -> 标定阈值 -> 打分。"""
    rng = random.Random(seed)
    idx = list(range(len(good)))
    rng.shuffle(idx)
    if len(good) >= 8:
        n_fit = min(max(3, int(round(len(good) * args.split))), len(good) - 1)
    else:
        n_fit = len(good)
    fit_paths = [good[i] for i in idx[:n_fit]]
    cal_paths = [good[i] for i in idx[n_fit:]] or fit_paths

    cfg = det_mod.DetectorConfig(
        size=args.size,
        coreset_ratio=args.coreset_ratio,
        topk=1,
        input_size=args.input_size,
        seed=seed,
    )
    det = det_mod.Detector.fit(fit_paths, extractor, cfg, spec)
    if len(cal_paths) >= 20:
        det.threshold = det.calibrate(cal_paths, quantile=args.quantile)
        calib_method = f"标定集 {args.quantile:.0%} 分位"
    else:
        # 样本少于 20 张时分位数极不稳定（3 张时 99% 分位≈最大值且会跳变），改用标定集最大值
        det.threshold = max(det.score_image(q)[0] for q in cal_paths) * (1.0 + 1e-6)  # 判定用 >=，留余量
        calib_method = "标定集最大值（样本 <20，分位数不可靠）"

    cal_scores = [float(det.score_image(q)[0]) for q in cal_paths]
    bad_scores = [float(det.score_image(q)[0]) for q in bad]
    thr = float(det.threshold)
    return {
        "seed": seed,
        "n_fit": len(fit_paths),
        "n_calib": len(cal_paths),
        "threshold": thr,
        "calib_method": calib_method,
        "good_scores": cal_scores,
        "defect_scores": bad_scores,
        "good_hits": sum(1 for v in cal_scores if v >= thr),
        "defect_hits": sum(1 for v in bad_scores if v >= thr),
        "bank_patches": int(len(det.bank.cores)),
        "good_files": [str(q.relative_to(base_root)) for q in cal_paths],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="自采照片评测（拟合 + 阈值标定 + 检出率）")
    ap.add_argument("--root", default="data/self", help="自采数据根目录")
    ap.add_argument("--name", required=True, help="子目录名，例如 cup")
    ap.add_argument("--split", type=float, default=0.7, help="良品照片中用于拟合的比例（其余用于标定阈值）")
    ap.add_argument("--quantile", type=float, default=0.99, help="标定集 ≥20 张时阈值取的分位数")
    ap.add_argument("--coreset-ratio", type=float, default=0.2, help="自采数据量小，默认保留更多 coreset")
    ap.add_argument("--size", type=int, default=32, help="patch 网格边长")
    ap.add_argument("--input-size", type=int, default=256)
    ap.add_argument("--backend", default="onnxruntime", choices=["torch", "onnxruntime"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="第一次随机划分的种子，--splits>1 时依次 +1")
    ap.add_argument("--splits", type=int, default=1, help="重复几次随机划分（>1 时报告均值与逐次结果，更能说明稳定性）")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    base = Path(args.root) / args.name
    good = collect(base / "good")
    bad = collect(base / "defect")
    if len(good) < 4:
        raise SystemExit(f"良品照片太少（{len(good)} 张），至少 4 张，建议 10 张以上")
    if not bad:
        raise SystemExit("缺陷目录为空，至少 1 张缺陷照片")

    global base_root
    base_root = base

    extractor, spec = build_extractor(args.backend, args.threads)
    runs = [_evaluate(good, bad, args, extractor, spec, args.seed + k) for k in range(max(1, args.splits))]

    total_good = sum(r["n_calib"] for r in runs)
    total_defect = len(bad) * len(runs)
    fp_hits = sum(r["good_hits"] for r in runs)
    tp_hits = sum(r["defect_hits"] for r in runs)
    all_good_scores = [v for r in runs for v in r["good_scores"]]
    all_bad_scores = [v for r in runs for v in r["defect_scores"]]
    thresholds = [r["threshold"] for r in runs]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": args.name,
        "root": str(base),
        "n_good": len(good),
        "n_defect": len(bad),
        "splits": len(runs),
        "backend": args.backend,
        "coreset_ratio": args.coreset_ratio,
        "patch_size": args.size,
        "runs": runs,
        "aggregate": {
            "recall": tp_hits / max(1, total_defect),
            "defect_hits": tp_hits,
            "defect_total": total_defect,
            "false_positive_rate": fp_hits / max(1, total_good),
            "good_hits": fp_hits,
            "good_total": total_good,
            "threshold_mean": float(np.mean(thresholds)),
            "good_score_min": min(all_good_scores),
            "good_score_median": float(np.median(all_good_scores)),
            "good_score_max": max(all_good_scores),
            "defect_score_min": min(all_bad_scores),
            "defect_score_median": float(np.median(all_bad_scores)),
            "defect_score_max": max(all_bad_scores),
        },
    }
    payload["aggregate"]["separation"] = payload["aggregate"]["defect_score_min"] / payload["aggregate"]["good_score_max"]
    (out / f"self_{args.name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    a = payload["aggregate"]
    small = any(r["n_calib"] is not None and "<20" in r["calib_method"] for r in runs) or any(
        "<20" in r["calib_method"] for r in runs
    )
    lines = [
        f"# 自采照片评测：{args.name}",
        "",
        f"- 良品 {len(good)} 张、缺陷 {len(bad)} 张（手机拍摄，非公开数据集）",
        f"- 后端 {args.backend}，patch {args.size}x{args.size}，coreset {args.coreset_ratio} → 记忆库 {runs[0]['bank_patches']} patches",
        f"- 随机划分 {len(runs)} 次（每次良品 {runs[0]['n_fit']} 张拟合 / {runs[0]['n_calib']} 张标定，阈值取平均 {a['threshold_mean']:.4f}）",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 缺陷检出率 | **{a['recall']:.1%}**（{a['defect_hits']}/{a['defect_total']}） | {len(runs)} 次划分合计 |",
        f"| 良品误报率 | {a['false_positive_rate']:.1%}（{a['good_hits']}/{a['good_total']}） | "
        + ("阈值由标定集决定，样本 <20 张时用最大值，故这里是构造性的 0，不算独立测量" if small else "标定集与拟合集独立")
        + " |",
        f"| 良品分数 | min {a['good_score_min']:.4f} / 中位 {a['good_score_median']:.4f} / max {a['good_score_max']:.4f} | 分布越窄越好 |",
        f"| 缺陷分数 | min {a['defect_score_min']:.4f} / 中位 {a['defect_score_median']:.4f} / max {a['defect_score_max']:.4f} | 与阈值比 |",
        f"| 分离度 | {a['separation']:.2f}x | 缺陷最低分 / 良品最高分，>1.2 才算分得开 |",
        "",
    ]
    if len(runs) > 1:
        lines += [
            "逐次结果：",
            "",
            "| 划分 | 种子 | 阈值 | 缺陷检出 | 良品误报 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for k, r in enumerate(runs):
            lines.append(
                f"| {k + 1} | {r['seed']} | {r['threshold']:.4f} | {r['defect_hits']}/{len(bad)} | {r['good_hits']}/{r['n_calib']} |"
            )
        lines.append("")
    lines += [
        "逐张分数见同名 json。",
        "",
        "> 说明：自采数据（手机拍摄、同一桌面同一光源），与 MVTec 公开集指标不可比；只说明「换一批自己拍的图，阈值能重新标定、缺陷仍能被分开」。",
        "",
    ]
    (out / f"self_{args.name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
