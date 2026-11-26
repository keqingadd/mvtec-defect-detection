"""PatchCore-lite 异常检测器：记忆库 + 打分 + 热力图。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import io_utils, memory_bank
from .features import FeatureSpec, preprocess


class Extractor(Protocol):
    def __call__(self, batch: np.ndarray) -> list[np.ndarray]: ...


@dataclass
class DetectorConfig:
    size: int = 32  # 记忆库 patch 网格边长
    coreset_ratio: float = 0.05
    topk: int = 1
    input_size: int = 256
    seed: int = 0


@dataclass
class Detector:
    bank: memory_bank.MemoryBank
    extractor: Extractor
    cfg: DetectorConfig = field(default_factory=DetectorConfig)
    spec: FeatureSpec = field(default_factory=FeatureSpec)
    threshold: float = 0.0  # 由 fit 阶段在 good 样本上定

    @classmethod
    def fit(
        cls,
        train_paths: list[Path],
        extractor: Extractor,
        cfg: DetectorConfig | None = None,
        spec: FeatureSpec | None = None,
    ) -> "Detector":
        cfg = cfg or DetectorConfig()
        spec = spec or FeatureSpec()
        embeds = []
        for p in train_paths:
            fm = extractor(preprocess(io_utils.read_image(p), spec.input_size))
            embeds.append(memory_bank.embedding(fm, size=cfg.size))
        bank = memory_bank.MemoryBank.build(embeds, ratio=cfg.coreset_ratio, seed=cfg.seed)
        det = cls(bank=bank, extractor=extractor, cfg=cfg, spec=spec)
        det.threshold = det.calibrate([p for p in train_paths])
        return det

    def score_image(self, path: Path) -> tuple[float, np.ndarray]:
        img = io_utils.read_image(path)
        fm = self.extractor(preprocess(img, self.spec.input_size))
        patches = memory_bank.embedding(fm, size=self.cfg.size)
        s, image_score = self.bank.score(patches, topk=self.cfg.topk)
        heat = s.reshape(self.cfg.size, self.cfg.size)
        return image_score, heat

    def calibrate(self, paths: list[Path], quantile: float = 0.995) -> float:
        scores = [self.score_image(p)[0] for p in paths]
        return float(np.quantile(scores, quantile))

    def predict(self, path: Path) -> dict:
        score, heat = self.score_image(path)
        return {
            "score": score,
            "threshold": self.threshold,
            "is_defect": bool(score >= self.threshold),
            "heatmap": heat,
        }

    def save(self, out_dir: Path, meta: dict | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "cores.npy", self.bank.cores)
        np.savez(
            out_dir / "config.npz",
            size=self.cfg.size,
            coreset_ratio=self.cfg.coreset_ratio,
            topk=self.cfg.topk,
            input_size=self.cfg.input_size,
            threshold=self.threshold,
        )
        if meta:
            import json

            (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path, extractor: Extractor, spec: FeatureSpec | None = None) -> "Detector":
        spec = spec or FeatureSpec()
        cores = np.load(in_dir / "cores.npy")
        z = np.load(in_dir / "config.npz")
        cfg = DetectorConfig(
            size=int(z["size"]),
            coreset_ratio=float(z["coreset_ratio"]),
            topk=int(z["topk"]),
            input_size=int(z["input_size"]),
        )
        det = cls(bank=memory_bank.MemoryBank(cores), extractor=extractor, cfg=cfg, spec=spec)
        det.threshold = float(z["threshold"])
        return det
