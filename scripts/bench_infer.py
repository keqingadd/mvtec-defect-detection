"""推理性能对比：PyTorch vs ONNX Runtime。

两种口径：
  backbone —— 只比骨干前向（同一个 1x3x256x256 输入，输出 layer2/layer3）
  pipeline —— 完整单图链路（读图→预处理→骨干→patch 嵌入→记忆库打分）

用法:
    python scripts/bench_infer.py --iters 30 --json reports/bench.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ano import memory_bank  # noqa: E402
from src.ano.features import FeatureSpec, OnnxFeatureExtractor, TorchFeatureExtractor, preprocess  # noqa: E402


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round((q / 100.0) * (len(s) - 1)))))
    return s[k]


def bench_backbone(ext, batches: dict[int, np.ndarray], iters: int, warmup: int) -> dict:
    out = {}
    for bs, batch in batches.items():
        for _ in range(warmup):
            ext(batch)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            ext(batch)
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[bs] = {
            "latency_ms_p50": round(statistics.median(ts), 2),
            "latency_ms_p95": round(pct(ts, 95), 2),
            "throughput_img_s": round(bs * 1000.0 / statistics.median(ts), 2),
        }
    return out


def bench_pipeline(feature_fn, bank, image: np.ndarray, size: int, iters: int, warmup: int) -> dict:
    ts = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        patches = memory_bank.embedding(feature_fn(preprocess(image, 256)), size=size)
        bank.score(patches)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            ts.append(dt)
    return {
        "latency_ms_p50": round(statistics.median(ts), 2),
        "latency_ms_p95": round(pct(ts, 95), 2),
        "latency_ms_mean": round(statistics.mean(ts), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(ROOT / "models" / "backbone.onnx"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", default="")
    ap.add_argument("--threads", default="1,4,8")
    ap.add_argument("--batch", default="1,4,8")
    args = ap.parse_args()

    import torch

    spec = FeatureSpec()
    rng = np.random.default_rng(0)
    batches = {int(b): rng.standard_normal((int(b), 3, 256, 256), dtype=np.float32) for b in args.batch.split(",")}
    report: dict = {"iterations": args.iters, "warmup": args.warmup, "input": "1x3x256x256", "runs": []}

    for nt in [int(t) for t in args.threads.split(",")]:
        torch.set_num_threads(nt)
        t_ext = TorchFeatureExtractor(spec=spec, weights=None)
        o_ext = OnnxFeatureExtractor(args.onnx, spec=spec, threads=nt)
        t_res = bench_backbone(t_ext, batches, args.iters, args.warmup)
        o_res = bench_backbone(o_ext, batches, args.iters, args.warmup)

        run = {"threads": nt, "torch": t_res, "onnxruntime": o_res, "speedup": {}}
        for bs in batches:
            run["speedup"][bs] = round(t_res[bs]["latency_ms_p50"] / o_res[bs]["latency_ms_p50"], 2)
        report["runs"].append(run)
        print(f"[threads={nt}] torch p50 bs1={t_res[1]['latency_ms_p50']}ms  ort p50 bs1={o_res[1]['latency_ms_p50']}ms  "
              f"speedup bs1={run['speedup'][1]}x bs8={run['speedup'][8]}x", flush=True)

    # 端到端单图链路（bs=1）
    img = (rng.random((900, 900, 3)) * 255).astype(np.uint8)
    # 端到端链路用随机记忆库即可，维度必须与真实骨干一致（resnet18 layer2+layer3 = 128+256）
    feat_dim = 384
    bank = memory_bank.MemoryBank(rng.standard_normal((2000, feat_dim), dtype=np.float32))
    torch.set_num_threads(4)
    report["pipeline_threads"] = 4
    report["pipeline"] = {
        "torch": bench_pipeline(TorchFeatureExtractor(spec=spec, weights=None), bank, img, 32, args.iters, args.warmup),
        "onnxruntime": bench_pipeline(OnnxFeatureExtractor(args.onnx, spec=spec, threads=4), bank, img, 32, args.iters, args.warmup),
    }
    print("pipeline torch p50=" + str(report["pipeline"]["torch"]["latency_ms_p50"]) +
          "ms  ort p50=" + str(report["pipeline"]["onnxruntime"]["latency_ms_p50"]) + "ms", flush=True)

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
