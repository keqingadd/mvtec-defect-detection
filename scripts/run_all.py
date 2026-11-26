"""一条命令跑完：下数据（可选）→ 拟合+评估 → 导出 ONNX → 推理性能对比。

用法:
    python scripts/run_all.py                       # 用已有数据，跑默认 15 个类别（缺数据的类会自动跳过）
    python scripts/run_all.py --fetch --cats bottle # 先下数据
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(args: list[str]) -> int:
    print("\n>>> " + " ".join(args), flush=True)
    proc = subprocess.run([PY, *args], cwd=ROOT)
    if proc.returncode != 0:
        print(f"!! 命令失败 exit={proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="bottle,hazelnut,screw,metal_nut,carpet,transistor,cable,pill")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    if args.fetch:
        if run(["scripts/fetch_data.py", "--cats", args.cats, "--out", "data/mvtec"]) != 0:
            return 1
    if run(["scripts/fit_and_eval.py", "--cats", args.cats]) != 0:
        return 1
    if run(["scripts/export_onnx.py"]) != 0:
        return 1
    if not args.skip_bench:
        if run(["scripts/bench_infer.py", "--iters", "20", "--json", "reports/bench.json"]) != 0:
            return 1
    print("\n全部完成。界面: streamlit run app/streamlit_app.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
