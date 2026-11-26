"""PatchCore 风格记忆库：特征 patch 池 + 贪心 coreset 采样，numpy 实现。"""
from __future__ import annotations

import numpy as np


def patchify(feature_map: np.ndarray, target_hw: int) -> np.ndarray:
    """[1, C, H, W] -> [H*W, C]，双线性上采样到 target_hw。"""
    f = feature_map[0]
    c, h, w = f.shape
    if (h, w) != (target_hw, target_hw):
        ys = np.linspace(0, h - 1, target_hw)
        xs = np.linspace(0, w - 1, target_hw)
        y0 = np.floor(ys).astype(int)
        x0 = np.floor(xs).astype(int)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        wy = (ys - y0)[:, None]
        wx = (xs - x0)[None, :]
        a = f[:, y0][:, :, x0] * (1 - wx) + f[:, y0][:, :, x1] * wx
        b = f[:, y1][:, :, x0] * (1 - wx) + f[:, y1][:, :, x1] * wx
        f = a * (1 - wy) + b * wy
    return f.reshape(c, -1).T.astype(np.float32)


def embedding(feature_maps: list[np.ndarray], size: int = 32, patch_radius: int = 1) -> np.ndarray:
    """多层特征上采样到 size x size 后拼接，再做 3x3 邻域平均（PatchCore 的局部平滑）。"""
    parts = [patchify(fm, size) for fm in feature_maps]
    x = np.concatenate(parts, axis=1)
    x = _neighbor_avg(x, size, patch_radius)
    return x


def _neighbor_avg(x: np.ndarray, size: int, radius: int) -> np.ndarray:
    if radius <= 0:
        return x
    grid = x.reshape(size, size, -1)
    acc = np.zeros_like(grid)
    cnt = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
            acc += shifted
            cnt += 1
    return (acc / cnt).reshape(size * size, -1)


def greedy_coreset(
    pool: np.ndarray,
    ratio: float,
    seed: int = 0,
    max_pool: int = 20000,
    max_cores: int | None = None,
) -> np.ndarray:
    """贪心 k-center 近似（PatchCore 的 coreset 采样）。

    先随机下采样到 max_pool 个 patch 再贪心，避免 O(n*k*d) 爆掉：
    20000 个候选 x 1000 个中心 x 384 维，单次迭代只有一次矩阵向量乘。
    相似度用余弦（召回用 max，所以比欧氏距离更省一次开方）。
    """
    rng = np.random.default_rng(seed)
    x = l2_normalize(pool.astype(np.float32))
    n = x.shape[0]
    if n > max_pool:
        x = x[np.sort(rng.choice(n, size=max_pool, replace=False))]
    n = x.shape[0]
    k = max(1, int(round(n * ratio)))
    if max_cores:
        k = min(k, max_cores)
    if k >= n:
        return x
    first = int(rng.integers(n))
    chosen = [first]
    sims = x @ x[first]
    for _ in range(k - 1):
        i = int(np.argmin(sims))
        chosen.append(i)
        np.maximum(sims, x @ x[i], out=sims)
    return x[np.array(chosen)]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


class MemoryBank:
    """训练集 good 样本的 patch 特征记忆库，按类别存。"""

    def __init__(self, cores: np.ndarray):
        self.cores = l2_normalize(cores.astype(np.float32))

    def __len__(self) -> int:
        return int(self.cores.shape[0])

    @staticmethod
    def build(
        embeds: list[np.ndarray],
        ratio: float = 0.05,
        seed: int = 0,
        max_pool: int = 20000,
        max_cores: int | None = 2000,
    ) -> "MemoryBank":
        pool = np.concatenate(embeds, axis=0)
        cores = greedy_coreset(pool, ratio, seed=seed, max_pool=max_pool, max_cores=max_cores)
        return MemoryBank(cores)

    def score(self, patches: np.ndarray, topk: int = 1) -> tuple[np.ndarray, float]:
        """返回每个 patch 的异常分（1 - 最大余弦相似度），以及图像级分数。"""
        p = l2_normalize(patches.astype(np.float32))
        sim = p @ self.cores.T  # [N, M]
        s = 1.0 - sim.max(axis=1)
        if topk <= 1:
            image_score = float(s.max())
        else:
            k = min(topk, s.shape[0])
            image_score = float(np.sort(s)[-k:].mean())
        return s, image_score
