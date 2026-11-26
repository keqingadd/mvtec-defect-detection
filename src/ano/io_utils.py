"""MVTec AD 子集目录读写：类别 -> (train good, test 按缺陷, ground_truth mask)。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Sample:
    path: Path
    label: int  # 0 = good, 1 = defect
    defect: str  # "good" 或缺陷名
    mask_path: Path | None = None


def list_category(root: Path, cat: str) -> tuple[list[Sample], list[Sample]]:
    base = root / cat
    train = sorted(p for p in (base / "train" / "good").glob("*") if p.suffix.lower() in IMG_EXTS)
    if not train:
        raise FileNotFoundError(f"没有训练图: {base / 'train' / 'good'}")
    train_samples = [Sample(p, 0, "good") for p in train]

    test_dir = base / "test"
    tests: list[Sample] = []
    for d in sorted(test_dir.iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            mask = None
            if d.name != "good":
                cand = base / "ground_truth" / d.name / f"{p.stem}_mask.png"
                mask = cand if cand.exists() else None
            tests.append(Sample(p, 0 if d.name == "good" else 1, d.name, mask))
    return train_samples, tests


def read_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_mask(path: Path, size: int) -> np.ndarray:
    m = Image.open(path).convert("L")
    if m.size != (size, size):
        m = m.resize((size, size), Image.NEAREST)
    return (np.asarray(m, dtype=np.uint8) > 0).astype(np.uint8)


def available_categories(root: Path) -> list[str]:
    """数据集目录下的类别（看 train/good 是否存在）。"""
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "train" / "good").is_dir())


def trained_categories(models_root: Path) -> list[str]:
    """模型目录下已训练好的类别（看 cores.npy 是否存在）。"""
    if not models_root.exists():
        return []
    return sorted(p.name for p in models_root.iterdir() if (p / "cores.npy").exists())
