"""预训练骨干特征提取：torch 与 onnxruntime 两条路径输出完全一致的张量。

约定：输入 RGB 图像 resize 到 256x256、ImageNet 归一化、NCHW float32；
输出为骨干在多层上的特征图列表 [B, C, H, W]，PatchCore 取 layer2+layer3 后上采样对齐。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 256


@dataclass
class FeatureSpec:
    backbone: str = "resnet18"
    input_size: int = INPUT_SIZE
    layers: Sequence[str] = ("layer2", "layer3")


def preprocess(image_rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """uint8 HWC RGB -> float32 NCHW 归一化张量（双线性 resize，numpy 实现，不依赖 torch）。"""
    img = image_rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    if (h, w) != (size, size):
        # 最近邻+双线性混合太重，直接双线性
        ys = np.linspace(0, h - 1, size)
        xs = np.linspace(0, w - 1, size)
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        wy = (ys - y0).astype(np.float32)[:, None, None]
        wx = (xs - x0).astype(np.float32)[None, :, None]
        top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
        bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
        img = top * (1 - wy) + bot * wy
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)


class TorchFeatureExtractor:
    """torch 前向，输出多层特征图。"""

    def __init__(self, spec: FeatureSpec | None = None, device: str = "cpu", weights: str = "DEFAULT"):
        import torch
        from torch import nn
        from torchvision import models

        self.spec = spec or FeatureSpec()
        self.torch = torch
        self.weights = weights
        backbone = models.resnet18(weights=weights)
        backbone.eval()
        self.backbone = backbone
        self.device = device
        self._out: dict[str, "torch.Tensor"] = {}
        for name in self.spec.layers:
            mod = dict(backbone.named_modules())[name]
            mod.register_forward_hook(self._hook(name))
        self._nn = nn

    def _hook(self, name: str):
        def fn(_m, _i, out):
            self._out[name] = out
        return fn

    def __call__(self, batch: np.ndarray) -> list[np.ndarray]:
        t = self.torch.from_numpy(batch).to(self.device)
        with self.torch.no_grad():
            self.backbone(t)
        return [self._out[name].cpu().numpy() for name in self.spec.layers]


class OnnxFeatureExtractor:
    """onnxruntime 前向，接口与 TorchFeatureExtractor 一致。"""

    def __init__(self, model_path: str, spec: FeatureSpec | None = None, threads: int = 0):
        import onnxruntime as ort

        self.spec = spec or FeatureSpec()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def __call__(self, batch: np.ndarray) -> list[np.ndarray]:
        return self.sess.run(self.output_names, {self.input_name: batch})
