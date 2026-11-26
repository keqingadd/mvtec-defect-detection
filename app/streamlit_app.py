"""缺陷检测交互界面：上传或挑选一张图，看异常分与热力图，并对比两种推理后端耗时。

启动:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import io_utils  # noqa: E402
from src.ano.detector import Detector  # noqa: E402
from src.ano.features import FeatureSpec, OnnxFeatureExtractor, TorchFeatureExtractor  # noqa: E402

MODELS = ROOT / "models"
DATA = ROOT / "data" / "mvtec"


@st.cache_resource(show_spinner=False)
def load_detector(cat: str, backend: str):
    spec = FeatureSpec()
    if backend == "onnxruntime":
        ext = OnnxFeatureExtractor(str(MODELS / "backbone.onnx"), spec=spec, threads=4)
    else:
        ext = TorchFeatureExtractor(spec=spec)
    return Detector.load(MODELS / cat, extractor=ext, spec=spec)


def overlay(img: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h = np.asarray(Image.fromarray(heat.astype(np.float32), mode="F").resize((img.shape[1], img.shape[0]), Image.BILINEAR))
    h = (h - h.min()) / max(float(h.max() - h.min()), 1e-8)
    cmap = np.stack([np.clip(1.6 * h, 0, 1), np.clip(1.6 * (1 - np.abs(h - 0.55) * 2), 0, 1), np.clip(1.6 * (1 - h), 0, 1)], axis=-1)
    base = img.astype(np.float32) / 255.0
    out = base * (1 - alpha * h[..., None]) + cmap * alpha * h[..., None]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def sample_files(cat_root: Path, limit_per_kind: int = 3) -> list[Path]:
    """测试集里挑几个样例：良品各类缺陷各取前几张。"""
    out: list[Path] = []
    for sub in sorted((cat_root / "test").iterdir()):
        if sub.is_dir():
            out.extend(sorted(sub.glob("*"))[:limit_per_kind])
    return out


def main() -> None:
    st.set_page_config(page_title="MVTec 缺陷检测", layout="wide")
    st.title("工业表面缺陷检测（PatchCore-lite + ONNX）")

    cats = io_utils.trained_categories(MODELS)
    if not cats:
        st.error("还没有训练好的模型，请先运行：python scripts/fit_and_eval.py --cats bottle")
        return

    with st.sidebar:
        st.header("设置")
        cat = st.selectbox("类别", cats)
        backend = st.radio("推理后端", ["torch", "onnxruntime"], horizontal=True)
        alpha = st.slider("热力图透明度", 0.1, 1.0, 0.45, 0.05)
        st.caption("上传图片，或从该类别测试集里挑一张。")

    det = load_detector(cat, backend)

    col1, col2 = st.columns([1, 1])
    with col1:
        up = st.file_uploader("上传图片", type=["png", "jpg", "jpeg", "bmp"])
        pick = None
        if up is None and (DATA / cat / "test").exists():
            samples = sample_files(DATA / cat, limit_per_kind=3)
            pick = (
                st.selectbox(
                    "或选择测试集样例",
                    samples,
                    format_func=lambda p: f"{p.parent.name}/{p.name}",
                )
                if samples
                else None
            )

    img_path = None
    if up is not None:
        tmp = ROOT / "_upload.png"
        tmp.write_bytes(up.getvalue())
        img_path = tmp
    elif pick:
        img_path = pick

    if img_path is None:
        st.info("先给一张图。")
        return

    img = io_utils.read_image(Path(img_path))
    t0 = time.perf_counter()
    res = det.predict(Path(img_path))
    dt = (time.perf_counter() - t0) * 1000.0

    with col2:
        st.metric("异常分", f"{res['score']:.4f}", f"阈值 {res['threshold']:.4f}")
        if res["is_defect"]:
            st.success("判定：异常（疑似缺陷）")
        else:
            st.info("判定：正常")
        st.caption(f"后端 {backend} · 单图 {dt:.1f} ms · 记忆库 {len(det.bank)} patches · {Path(img_path).parent.name}")

    c1, c2 = st.columns(2)
    c1.image(img, caption="原图", use_container_width=True)
    c2.image(overlay(img, res["heatmap"], alpha), caption="异常热力图", use_container_width=True)

    with st.expander("原始分数 / 配置"):
        st.write({"score": res["score"], "threshold": res["threshold"], "is_defect": res["is_defect"]})
        st.json({"patch_size": det.cfg.size, "coreset_ratio": det.cfg.coreset_ratio, "topk": det.cfg.topk})


if __name__ == "__main__":
    main()
