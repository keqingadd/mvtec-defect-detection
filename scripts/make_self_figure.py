"""生成自采数据的对比图：良品/缺陷分数分布 + 热力图叠加。

输出 docs/自采数据-对比.png，README 1.2 节引用。

    python scripts/make_self_figure.py --root data/self --name cup
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import detector as det_mod  # noqa: E402
from src.ano import features, io_utils  # noqa: E402
from scripts.self_collect import IMG_EXT, build_extractor, collect  # noqa: E402


def overlay(img: np.ndarray, heat: np.ndarray, vmax: float, alpha: float = 0.55) -> np.ndarray:
    """vmax 用阈值而不是 heat.max()：否则良品图里的小噪声也会被拉满，看不出"没缺陷"。"""
    h, w = img.shape[:2]
    t = np.clip(heat / (vmax + 1e-9), 0, 1)
    t = np.asarray(Image.fromarray((t * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255.0
    # 简单 jet：蓝 -> 绿 -> 红
    r = np.clip(2.0 * t - 0.5, 0, 1)
    g = np.clip(2.0 - np.abs(2.0 * t - 1.0) * 2.0, 0, 1)
    b = np.clip(1.0 - 2.0 * t + 0.5, 0, 1)
    color = np.stack([r, g, b], axis=-1) * 255.0
    return np.clip(img.astype(np.float32) * (1 - alpha * t[..., None]) + color * (alpha * t[..., None]), 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/self")
    ap.add_argument("--name", default="cup")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/自采数据-对比.png")
    args = ap.parse_args()

    base = Path(args.root) / args.name
    good = collect(base / "good")
    bad = collect(base / "defect")
    extractor, spec = build_extractor("onnxruntime", 4)

    rng = random.Random(args.seed)
    idx = list(range(len(good)))
    rng.shuffle(idx)
    n_fit = max(3, int(round(len(good) * 0.7)))
    fit_paths, cal_paths = [good[i] for i in idx[:n_fit]], [good[i] for i in idx[n_fit:]]

    cfg = det_mod.DetectorConfig(size=32, coreset_ratio=0.2, topk=1, input_size=256, seed=args.seed)
    det = det_mod.Detector.fit(fit_paths, extractor, cfg, spec)
    det.threshold = max(det.score_image(q)[0] for q in cal_paths) * (1.0 + 1e-6)

    gs = [(q, det.score_image(q)) for q in cal_paths]
    ds = [(q, det.score_image(q)) for q in bad]
    thr = det.threshold

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 找一个中文字体，找不到就退回英文标签
    zh = None
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            zh = name
            break
        except Exception:
            continue
    if zh:
        plt.rcParams["font.family"] = zh
        plt.rcParams["axes.unicode_minus"] = False
    L = (lambda cn, en: cn) if zh else (lambda cn, en: en)

    fig = plt.figure(figsize=(15.0, 4.4), dpi=160)
    gs_ax = fig.add_subplot(1, 4, 1)
    g_scores = [v for _, (v, _) in gs]
    d_scores = [v for _, (v, _) in ds]
    gs_ax.scatter([0] * len(g_scores), g_scores, s=46, c="#2f6f9f", label=L("良品", "good"), zorder=3)
    gs_ax.scatter([1] * len(d_scores), d_scores, s=46, c="#c0392b", label=L("缺陷", "defect"), zorder=3)
    gs_ax.axhline(thr, ls="--", c="#555", lw=1.2)
    gs_ax.text(1.28, thr, f"thr={thr:.3f}", va="bottom", ha="right", fontsize=8, color="#555")
    gs_ax.set_xticks([0, 1])
    gs_ax.set_xticklabels([L("良品", "good"), L("缺陷", "defect")])
    gs_ax.set_ylabel(L("异常分", "anomaly score"))
    gs_ax.set_title(L("分数分布（12 良品 / 8 缺陷）", "score distribution"), fontsize=10)
    gs_ax.legend(loc="upper left", fontsize=8, frameon=False)
    gs_ax.grid(alpha=0.25, axis="y")

    picks = [(gs[0][0], "good"), (ds[0][0], "defect"), (ds[len(ds) // 2][0], "defect")]
    for k, (path, kind) in enumerate(picks):
        ax = fig.add_subplot(1, 4, k + 2)
        score, heat = det.score_image(path)
        img = io_utils.read_image(path)
        ax.imshow(overlay(img, heat, vmax=thr))
        ax.set_title(f"{L('良品' if kind == 'good' else '缺陷','good' if kind=='good' else 'defect')}  score={score:.3f}", fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("saved", out, out.stat().st_size, "bytes")
    print("thr", round(thr, 4), "good", [round(v, 3) for v in g_scores], "defect", [round(v, 3) for v in d_scores])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
