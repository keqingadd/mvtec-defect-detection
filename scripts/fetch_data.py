"""下载 MVTec AD 子集（走 hf-mirror.com 上的公开镜像 foersben/mvtec-ad）。

只下指定类别，断点续传（按文件大小比对），并发下载。
用法:
    python scripts/fetch_data.py --cats bottle,hazelnut,screw --out data/mvtec
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "foersben/mvtec-ad"
DEFAULT_CATS = ["bottle", "hazelnut", "screw", "metal_nut", "carpet"]


def _get(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mvtec-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"GET {url} failed: {last}")


def list_files(cat: str) -> list[dict]:
    url = f"{ENDPOINT}/api/datasets/{REPO}/tree/main/{cat}?recursive=true"
    entries = json.loads(_get(url))
    return [e for e in entries if e.get("type") == "file"]


def download_one(path: str, size: int, out: Path) -> tuple[str, str]:
    dst = out / path
    if dst.exists() and dst.stat().st_size == size:
        return path, "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ENDPOINT}/datasets/{REPO}/resolve/main/{path}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=90) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    return path, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default=",".join(DEFAULT_CATS))
    ap.add_argument("--out", default="data/mvtec")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    out = Path(args.out)
    total = 0
    for cat in cats:
        files = list_files(cat)
        nbytes = sum(f.get("size", 0) for f in files)
        print(f"[{cat}] {len(files)} files, {nbytes / 1e6:.1f} MB", flush=True)
        done = ok = skip = err = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(download_one, f["path"], f.get("size", -1), out): f for f in files}
            for fut in as_completed(futs):
                done += 1
                try:
                    _, state = fut.result()
                    ok += state == "ok"
                    skip += state == "skip"
                except Exception as exc:  # noqa: BLE001
                    err += 1
                    print(f"  ! {exc}", flush=True)
                if done % 50 == 0 or done == len(files):
                    print(f"  {done}/{len(files)} ok={ok} skip={skip} err={err}", flush=True)
        total += len(files)
        if err:
            print(f"[{cat}] {err} 个文件失败，可重跑本脚本续传", flush=True)
    print(f"DONE cats={cats} files={total} -> {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
