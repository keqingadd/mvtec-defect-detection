"""INT8 量化 + 端侧部署对照表：FP32 onnxruntime / INT8 dynamic / INT8 static。

一条命令复现对照表（体积、AUROC、F1、单帧延迟、峰值内存）：

    python scripts/quantize_and_bench.py

三类默认（bottle / hazelnut / screw），只量化骨干 backbone.onnx；
patch 嵌入与记忆库打分是共用 numpy 实现，不在量化范围内（README 已注明）。

实现要点：
  * 每个配置在**独立子进程**里评测，RSS 峰值才干净（同进程里前一个模型的内存不会污染后一个）；
  * 精度评测复用已保存的记忆库 models/<cat>/cores.npy，不重新拟合，所以差异只来自骨干；
  * 延迟走 det.score_image：读图 -> 预处理 -> 骨干 -> patch 嵌入 -> 记忆库打分，含预处理。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import io_utils, metrics  # noqa: E402

DEFAULT_CATS = "bottle,hazelnut,screw"


# ---------------------------------------------------------------- 量化


def _workdir() -> Path:
    """量化在 ASCII 临时目录里做再挪回：onnx 的 shape_inference_path 写不进去非 ASCII 路径
    （本机仓库路径含"求职资料"，会静默失败并报 FileNotFoundError: fp32-inferred.onnx）。

    优先用系统 TEMP；若它本身含非 ASCII 字符（本机 TEMP 被指到 D:\\求职资料\\_tmp），
    退到 C:\\Windows\\Temp 或用户 AppData 下的 Temp，都没有就明确报错，不做静默降级。
    """
    import os
    import tempfile

    candidates = [
        Path(tempfile.gettempdir()),
        Path("C:/Windows/Temp"),
        Path(os.environ.get("LOCALAPPDATA", "C:/")) / "Temp",
    ]
    for base in candidates:
        if not base.exists():
            continue
        if any(ord(c) > 127 for c in str(base)):
            continue
        try:
            tmp = Path(tempfile.mkdtemp(prefix="dsh_quant_", dir=str(base)))
        except OSError:
            continue
        # onnxruntime 内部还会自己 tempfile.mkdtemp("ort.quant.*")，而它读的是 TMP/TEMP，
        # 所以这里把三个变量一起指到 ASCII 目录，否则中间文件仍然落在非 ASCII 路径下写不进去。
        for var in ("TMP", "TEMP", "TMPDIR"):
            os.environ[var] = str(base)
        tempfile.tempdir = str(base)
        return tmp
    raise RuntimeError(
        "找不到可写的 ASCII 临时目录（onnx 量化无法在非 ASCII 路径下工作）："
        f"试过 {[str(p) for p in candidates]}"
    )


def quantize_dynamic(src: Path, dst: Path) -> Path:
    import shutil

    from onnxruntime.quantization import QuantType, quantize_dynamic as _qd

    tmp = _workdir()
    try:
        work_src, work_dst = tmp / "fp32.onnx", tmp / "int8.onnx"
        shutil.copy2(src, work_src)
        _qd(str(work_src), str(work_dst), weight_type=QuantType.QInt8)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(work_dst), str(dst))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


class _CalibReader:
    """静态量化的校准数据：良品图 -> 归一化张量。"""

    def __init__(self, paths: list[Path], input_name: str):
        from src.ano.features import preprocess

        self._data = [preprocess(io_utils.read_image(p), 256) for p in paths]
        self._input = input_name
        self._i = -1

    def get_next(self):
        self._i += 1
        if self._i >= len(self._data):
            return None
        return {self._input: self._data[self._i]}

    def rewind(self):
        self._i = -1


def quantize_static(src: Path, dst: Path, calib_paths: list[Path], method: str = "minmax") -> Path:
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static as _qs,
    )

    import shutil

    mdl = onnx.load(str(src))
    input_name = mdl.graph.input[0].name
    dst.parent.mkdir(parents=True, exist_ok=True);
    tmp = _workdir()
    work_src, work_dst = tmp / "fp32.onnx", tmp / "int8_static.onnx"
    shutil.copy2(src, work_src);
    _qs(
        str(work_src),
        str(work_dst),
        _CalibReader(calib_paths, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax if method == "minmax" else CalibrationMethod.Entropy,
    )
    shutil.move(str(work_dst), str(dst))
    shutil.rmtree(tmp, ignore_errors=True)
    return dst


def build_models(cats: list[str], model_root: Path, data_root: Path, configs: list[str],
                 calib_per_cat: int, force: bool) -> tuple[dict[str, Path], dict]:
    fp32 = model_root / "backbone.onnx"
    if not fp32.exists():
        raise SystemExit(f"缺少 {fp32}，先跑 python scripts/export_onnx.py")
    paths = {"fp32": fp32}
    notes: dict[str, str] = {}

    if "int8_dynamic" in configs:
        dst = model_root / "backbone_int8_dynamic.onnx"
        if force or not dst.exists() or dst.stat().st_mtime < fp32.stat().st_mtime:
            t0 = time.perf_counter()
            quantize_dynamic(fp32, dst)
            notes["int8_dynamic"] = f"quantize_dynamic 耗时 {time.perf_counter() - t0:.1f}s"
        paths["int8_dynamic"] = dst

    if "int8_static" in configs:
        dst = model_root / "backbone_int8_static.onnx"
        calib: list[Path] = []
        for cat in cats:
            good = sorted((data_root / cat / "train" / "good").glob("*.png"))
            calib.extend(good[: max(1, calib_per_cat // max(len(cats), 1))])
        if not calib:
            notes["int8_static"] = "未生成：没有校准图"
        elif force or not dst.exists() or dst.stat().st_mtime < fp32.stat().st_mtime:
            t0 = time.perf_counter()
            try:
                quantize_static(fp32, dst, calib)
                notes["int8_static"] = f"quantize_static(MinMax) 校准 {len(calib)} 张，耗时 {time.perf_counter() - t0:.1f}s"
                paths["int8_static"] = dst
            except Exception as exc:  # noqa: BLE001 - 静态量化失败要如实记录，不能中断整张表
                notes["int8_static"] = f"未生成：{type(exc).__name__}: {exc}"
        else:
            paths["int8_static"] = dst
    return paths, notes


# ---------------------------------------------------------------- 评测（子进程）


def peak_rss_mb() -> float | None:
    try:
        import psutil

        m = psutil.Process().memory_info()
        return round(max(m.rss, getattr(m, "peak_wset", 0)) / 1048576.0, 1)
    except Exception:  # noqa: BLE001
        return None


def eval_config(config: str, model_path: Path, cats: list[str], data_root: Path, model_root: Path,
                threads: int, iters: int, warmup: int) -> dict:
    from src.ano.detector import Detector
    from src.ano.features import FeatureSpec, OnnxFeatureExtractor

    spec = FeatureSpec()
    ext = OnnxFeatureExtractor(str(model_path), spec=spec, threads=threads)
    rss = peak_rss_mb()

    # 只比骨干前向：量化对模型本身的加速会被预处理/记忆库打分稀释，两个口径都报
    blob = np.random.default_rng(0).standard_normal((1, 3, 256, 256), dtype=np.float32)
    for _ in range(warmup + 1):
        ext(blob)
    bt = []
    for _ in range(max(iters, 10)):
        t = time.perf_counter()
        ext(blob)
        bt.append((time.perf_counter() - t) * 1000.0)
    backbone_ms = round(statistics.median(bt), 2)
    rows = []
    for cat in cats:
        det = Detector.load(model_root / cat, ext, spec=spec)
        _, tests = io_utils.list_category(data_root, cat)

        labels, scores, pix_l, pix_s = [], [], [], []
        t0 = time.perf_counter()
        for s in tests:
            score, heat = det.score_image(s.path)
            labels.append(s.label)
            scores.append(score)
            if s.mask_path is not None and s.mask_path.exists():
                pix_l.append(io_utils.read_mask(s.mask_path, det.cfg.size).reshape(-1))
                hh = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
                pix_s.append(hh.reshape(-1))
        infer_s = time.perf_counter() - t0
        rss = max(filter(None, [rss, peak_rss_mb()]), default=None)

        y, sc = np.array(labels), np.array(scores)
        f1, thr = metrics.best_f1(y, sc)
        row = {
            "category": cat,
            "n_test": len(tests),
            "image_auroc": round(metrics.roc_auc(y, sc), 4),
            "best_f1": round(f1, 4),
            "infer_ms_per_image": round(1000.0 * infer_s / max(len(tests), 1), 2),
        }
        if pix_l:
            row["pixel_auroc"] = round(metrics.pixel_auc(np.array(pix_l), np.array(pix_s)), 4)

        # 单帧延迟：循环测同一批图，去掉 warmup，含读图+预处理
        ts = []
        for i in range(warmup + iters):
            s = tests[i % len(tests)]
            t = time.perf_counter()
            det.score_image(s.path)
            dt = (time.perf_counter() - t) * 1000.0
            if i >= warmup:
                ts.append(dt)
        row["latency_ms_p50"] = round(statistics.median(ts), 2)
        row["latency_ms_p95"] = round(sorted(ts)[max(0, int(round(0.95 * (len(ts) - 1))))], 2)
        rows.append(row)
        print(f"[{config}] {cat} image_auroc={row['image_auroc']} p50={row['latency_ms_p50']}ms", flush=True)

    return {
        "config": config,
        "model": model_path.name,
        "size_mb": round(model_path.stat().st_size / 1048576.0, 2),
        "threads": threads,
        "backbone_ms_p50": backbone_ms,
        "peak_rss_mb": rss,
        "categories": rows,
    }


def mean_of(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return round(float(np.mean(vals)), 4) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default=DEFAULT_CATS)
    ap.add_argument("--data", default=str(ROOT / "data" / "mvtec"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--configs", default="fp32,int8_dynamic,int8_static")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--calib-per-cat", type=int, default=50)
    ap.add_argument("--json", default=str(ROOT / "reports" / "quantization.json"))
    ap.add_argument("--md", default=str(ROOT / "reports" / "量化对照表.md"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--worker", default="")  # 内部用
    args = ap.parse_args()

    data_root, model_root = Path(args.data), Path(args.models)
    present = set(io_utils.available_categories(data_root))
    trained = {p.name for p in model_root.iterdir() if (p / "cores.npy").exists()}
    if args.cats.strip() == "all":
        cats = sorted(c for c in present if c in trained)
    else:
        cats = [c.strip() for c in args.cats.split(",") if c.strip()]
        cats = [c for c in cats if c in present and c in trained]
    if not cats:
        print(f"没有既下载数据又拟合过记忆库的类别，检查 {data_root} / {model_root}", flush=True)
        return 2

    if args.worker:
        cfg, model_path = args.worker.split("=", 1)
        res = eval_config(cfg, Path(model_path), cats, data_root, model_root,
                          args.threads, args.iters, args.warmup)
        print("RESULT " + json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    paths, notes = build_models(cats, model_root, data_root, configs, args.calib_per_cat, args.force)
    for k, v in notes.items():
        print(f"[build] {k}: {v}", flush=True)

    env_note = {"python": sys.version.split()[0], "platform": sys.platform, "threads": args.threads,
                "latency": "单帧含读图+预处理+骨干+patch嵌入+记忆库打分，warmup=%d iters=%d" % (args.warmup, args.iters),
                "memory": "子进程 RSS 峰值（psutil peak_wset / rss 取大者），含 Python 与 onnxruntime 基础开销"}
    results = []
    for cfg in configs:
        if cfg not in paths:
            print(f"[skip] {cfg}: {notes.get(cfg, '模型不可用')}", flush=True)
            continue
        env = {"PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", f"{cfg}={paths[cfg]}", "--cats", ",".join(cats),
             "--data", str(data_root), "--models", str(model_root), "--threads", str(args.threads),
             "--iters", str(args.iters), "--warmup", str(args.warmup)],
            capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, **env},
        )
        res = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                res = json.loads(line[len("RESULT "):])
        if res is None:
            print(f"[fail] {cfg}: {proc.stdout[-500:]}{proc.stderr[-800:]}", flush=True)
            continue
        res["note"] = notes.get(cfg, "")
        results.append(res)

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"environment": env_note, "categories": cats, "results": results}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 表格与 markdown
    def f4(v):
        return "—" if v is None else f"{v:.4f}"

    def f2(v):
        return "—" if v is None else f"{v:.2f}"

    head = ("| 配置 | 体积 MB | image AUROC | pixel AUROC | best F1 | 骨干 p50 ms | "
            "单帧 p50 ms | 单帧 p95 ms | 峰值内存 MB |")
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [head, sep]
    print("\n" + head + "\n" + sep, flush=True)
    fp32 = next((r for r in results if r["config"] == "fp32"), None)
    for r in results:
        m = {
            "image_auroc": mean_of(r["categories"], "image_auroc"),
            "pixel_auroc": mean_of(r["categories"], "pixel_auroc"),
            "f1": mean_of(r["categories"], "best_f1"),
            "p50": mean_of(r["categories"], "latency_ms_p50"),
            "p95": mean_of(r["categories"], "latency_ms_p95"),
        }
        r["mean"] = m
        extra = ""
        if fp32 and r is not fp32 and fp32.get("size_mb"):
            extra = f" ({fp32['size_mb'] / r['size_mb']:.2f}x)"
        line = (f"| {r['config']} | {r['size_mb']:.2f}{extra} | {f4(m['image_auroc'])} | {f4(m['pixel_auroc'])} | "
                f"{f4(m['f1'])} | {f2(r.get('backbone_ms_p50'))} | {f2(m['p50'])} | {f2(m['p95'])} | "
                f"{f2(r['peak_rss_mb'])} |")
        lines.append(line)
        print(line, flush=True)

    # 逐类：image / pixel 两张表，带相对 fp32 的差值（掉点最多的类一眼能看出来）
    def per_table(key: str, title: str) -> list[str]:
        cols = [r["config"] for r in results]
        out = ["", f"### {title}", "", "| 类别 | " + " | ".join(cols) + " | 相对 fp32 |",
               "|---|" + "---|" * (len(cols) + 1)]
        for i, cat in enumerate(cats):
            vals = [r["categories"][i].get(key) for r in results]
            delta = ""
            if fp32 and vals[0] is not None:
                d = [v - vals[0] for v in vals[1:] if v is not None]
                if d:
                    delta = " / ".join(f"{x:+.4f}" for x in d)
            out.append(f"| {cat} | " + " | ".join(f4(v) for v in vals) + f" | {delta} |")
        return out

    lines.extend(per_table("image_auroc", "逐类 image AUROC"))
    lines.extend(per_table("pixel_auroc", "逐类 pixel AUROC"))

    md = Path(args.md)
    md.write_text(
        "\n".join([
            "# INT8 量化对照表",
            "",
            f"- 类别：{', '.join(cats)}",
            f"- 线程：{args.threads}",
            f"- 环境：Python {env_note['python']} / {env_note['platform']} / onnxruntime "
            f"{__import__('onnxruntime').__version__}",
            f"- 延迟口径：{env_note['latency']}",
            f"- 内存口径：{env_note['memory']}",
            "",
            "## 配置对照（各类别均值）",
            "",
            *lines[: 2 + len(results)],
            "",
            *lines[2 + len(results):],
            "",
            "## 构建记录",
            "",
            *( [f"- {k}：{v}" for k, v in notes.items()] or ["- 均复用已有模型文件"] ),
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {out} 和 {md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
