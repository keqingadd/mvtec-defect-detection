"""导出骨干为 ONNX（输入 1x3x256x256，输出 layer2/layer3 两张特征图），并做数值一致性校验。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano.features import FeatureSpec, TorchFeatureExtractor, preprocess  # noqa: E402


class TwoLayerWrapper:  # 占位，实际在函数里用 torch.nn.Module 动态构建
    pass


def build_wrapper(backbone, layers: list[str]):
    import torch
    from torch import nn

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.layers = layers
            self.captured: dict[str, object] = {}
            for name in layers:
                dict(backbone.named_modules())[name].register_forward_hook(self._hook(name))

        def _hook(self, name):
            def fn(_m, _i, out):
                self.captured[name] = out
            return fn

        def forward(self, x):
            self.captured = {}
            self.backbone(x)
            return tuple(self.captured[n] for n in self.layers)

    return Wrapper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "models" / "backbone.onnx"))
    ap.add_argument("--input-size", type=int, default=256)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    import torch

    spec = FeatureSpec(input_size=args.input_size)
    ext = TorchFeatureExtractor(spec=spec)
    wrapper = build_wrapper(ext.backbone, list(spec.layers)).eval()
    dummy = torch.randn(1, 3, args.input_size, args.input_size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        ref = [t.numpy() for t in wrapper(dummy)]

    if not args.check_only:
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            input_names=["image"],
            output_names=list(spec.layers),
            opset_version=args.opset,
            do_constant_folding=True,
            dynamic_axes={"image": {0: "batch"}, spec.layers[0]: {0: "batch"}, spec.layers[1]: {0: "batch"}},
            dynamo=False,  # 用 legacy TorchScript 导出，避免额外依赖 onnxscript
        )
        print(f"exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run([o.name for o in sess.get_outputs()], {sess.get_inputs()[0].name: dummy.numpy()})
    for name, a, b in zip(spec.layers, ref, got):
        max_abs = float(np.abs(a - b).max())
        rel = max_abs / max(float(np.abs(a).max()), 1e-8)
        print(f"{name}: torch{a.shape} onnx{b.shape} max_abs_diff={max_abs:.2e} rel={rel:.2e}")
    print("PARITY_OK" if all(np.allclose(a, b, atol=1e-3) for a, b in zip(ref, got)) else "PARITY_FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
