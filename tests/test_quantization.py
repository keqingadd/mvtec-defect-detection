"""INT8 量化链路的回归测试：不依赖 MVTec 数据与 torch。

用 onnx.helper 现造一个小 CNN（Conv+Relu+Conv+GlobalAveragePool），
走 scripts/quantize_and_bench.py 里的 quantize_dynamic / quantize_static，
断言：产物存在、体积变小、onnxruntime 能跑、输出形状一致、数值不致于崩。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import quantize_and_bench as qb  # noqa: E402


def _tiny_cnn(path: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w1 = numpy_helper.from_array(rng.standard_normal((8, 3, 3, 3), dtype=np.float32) * 0.2, "w1")
    w2 = numpy_helper.from_array(rng.standard_normal((16, 8, 3, 3), dtype=np.float32) * 0.2, "w2")
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 256, 256])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 16, 1, 1])],
        initializer=[
            w1,
            w2,
            numpy_helper.from_array(np.zeros(8, dtype=np.float32), "b1"),
            numpy_helper.from_array(np.zeros(16, dtype=np.float32), "b2"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _run(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: x})[0]


def test_workdir_is_ascii_and_writable():
    d = qb._workdir()
    try:
        assert d.is_dir()
        assert all(ord(c) < 128 for c in str(d)), str(d)
        (d / "probe.txt").write_text("ok", encoding="utf-8")
    finally:
        import shutil

        shutil.rmtree(d, ignore_errors=True)


def test_quantize_dynamic_shrinks_and_runs(tmp_path):
    src = _tiny_cnn(tmp_path / "tiny.onnx")
    dst = tmp_path / "tiny_int8.onnx"
    qb.quantize_dynamic(src, dst)
    assert dst.exists()
    assert dst.stat().st_size < src.stat().st_size

    x = np.random.default_rng(1).standard_normal((1, 3, 256, 256), dtype=np.float32)
    y32, y8 = _run(src, x), _run(dst, x)
    assert y8.shape == y32.shape
    assert np.isfinite(y8).all()


def test_quantize_static_shrinks_and_runs(tmp_path):
    src = _tiny_cnn(tmp_path / "tiny.onnx")
    dst = tmp_path / "tiny_static.onnx"
    x = np.random.default_rng(2).random((1, 3, 256, 256), dtype=np.float32)
    calib = [tmp_path / f"calib_{i}.png" for i in range(2)]
    # quantize_static 要读真实图片，用 numpy 存成 png 走一遍 preprocess
    from PIL import Image

    for p in calib:
        Image.fromarray((np.random.default_rng(3).random((64, 64, 3)) * 255).astype(np.uint8)).save(p)
    qb.quantize_static(src, dst, calib)
    assert dst.exists()
    assert dst.stat().st_size < src.stat().st_size
    y8 = _run(dst, x)
    assert y8.shape == (1, 16, 1, 1)
    assert np.isfinite(y8).all()
