import numpy as np
import pytest
from PIL import Image

from src.ano.detector import Detector, DetectorConfig


class ConstExtractor:
    """可控假骨干：特征图直接由图像均值决定，便于断言。"""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def __call__(self, batch: np.ndarray) -> list[np.ndarray]:
        b, _, h, w = batch.shape
        mean = batch.reshape(b, 3, -1).mean(axis=2)[:, :, None, None]
        fm = np.repeat(np.repeat(mean, 8, axis=2), 8, axis=3) * self.scale
        return [fm.astype(np.float32)]


def _save(path, value):
    Image.fromarray(np.full((64, 64, 3), value, dtype=np.uint8)).save(path)
    return path


def test_fit_predict_save_load(tmp_path):
    train = [_save(tmp_path / f"g{i}.png", 120 + i) for i in range(6)]
    test = _save(tmp_path / "t.png", 200)
    det = Detector.fit(train, ConstExtractor(), cfg=DetectorConfig(size=8, coreset_ratio=0.5))
    res = det.predict(test)
    assert res["score"] >= 0.0
    assert "heatmap" in res and res["heatmap"].shape == (8, 8)

    det.save(tmp_path / "model")
    loaded = Detector.load(tmp_path / "model", ConstExtractor())
    assert pytest.approx(loaded.threshold) == det.threshold
    assert len(loaded.bank) == len(det.bank)
    assert pytest.approx(loaded.predict(test)["score"]) == res["score"]


def test_threshold_separates_good_and_defect(tmp_path):
    train = [_save(tmp_path / f"g{i}.png", 118 + i) for i in range(8)]
    good = _save(tmp_path / "good.png", 120)
    bad = _save(tmp_path / "bad.png", 250)
    det = Detector.fit(train, ConstExtractor(), cfg=DetectorConfig(size=8, coreset_ratio=1.0))
    assert det.predict(bad)["score"] >= det.predict(good)["score"]
