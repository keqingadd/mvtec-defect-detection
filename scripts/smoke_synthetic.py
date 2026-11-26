"""合成数据端到端冒烟：不用 torch、不下载数据，验证 拟合→打分→评估 链路。

CI 里跑这个，能把"预处理 + 记忆库 + 打分 + AUROC"整条链路测通。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import io_utils, metrics  # noqa: E402
from src.ano.detector import Detector, DetectorConfig  # noqa: E402


class BlockFeatureExtractor:
    """把 256x256 图切成 16x16 块的均值当作"特征图"，接口与真骨干一致。"""

    def __init__(self, grid: int = 16):
        self.grid = grid

    def __call__(self, batch: np.ndarray) -> list[np.ndarray]:
        b, c, h, w = batch.shape
        g = self.grid
        blk = batch.reshape(b, 3, g, h // g, g, w // g).mean(axis=(3, 5))
        return [blk.astype(np.float32)]


def make_dataset(tmp: Path, n_good: int = 12, n_bad: int = 8) -> tuple[list[Path], list[Path], list[int]]:
    rng = np.random.default_rng(0)
    good, bad, labels = [], [], []
    for i in range(n_good):
        img = (rng.normal(0.55, 0.03, (256, 256, 3)).clip(0, 1) * 255).astype(np.uint8)
        p = tmp / f"good_{i}.png"
        Image.fromarray(img).save(p)
        good.append(p)
    for i in range(n_bad):
        img = (rng.normal(0.55, 0.03, (256, 256, 3)).clip(0, 1) * 255).astype(np.uint8)
        y, x = rng.integers(40, 180, 2)
        img[y : y + 24, x : x + 24] = np.array([250, 20, 20], dtype=np.uint8)
        p = tmp / f"bad_{i}.png"
        Image.fromarray(img).save(p)
        bad.append(p)
    labels = [0] * n_good + [1] * n_bad  # 顺序必须与 good + bad 一致
    return good, good + bad, labels


def main() -> int:
    io_utils  # noqa: B018
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        train, tests, labels = make_dataset(tmp)
        ext = BlockFeatureExtractor()
        det = Detector.fit(train, ext, cfg=DetectorConfig(size=16, coreset_ratio=0.2, topk=1))
        scores = [det.score_image(p)[0] for p in tests]
        auc = metrics.roc_auc(np.array(labels), np.array(scores))
        print(f"合成数据 AUROC = {auc:.4f}  (记忆库 {len(det.bank)} patches, 阈值 {det.threshold:.4f})")
        assert auc >= 0.9, f"合成数据链路异常，AUROC 只有 {auc:.3f}"
        print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
