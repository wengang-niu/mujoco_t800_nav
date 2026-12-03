"""ch5 DAgger 回灌：合并 dagger 样本到基础数据 → 重训。

一次迭代的用法：
  1. python collect.py --ckpt <旧ckpt> --out_dir dagger_data --n_episodes N   # 采集
  2. python dagger.py --base out_50k --dagger dagger_data --out runs/dagger_v1  # 合并+重训
  3. 用新的 ckpt 回到第 1 步，继续下一轮（DAgger 循环）
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
CH3 = ROOT.parent / "ch3"
PY = "/home/root123/software/miniforge3/envs/t800/bin/python"


def merge(base_dir, dagger_dir):
    """把 dagger 帧拷进 base 帧目录，样本累计合并到 base_dir/samples_dagger.jsonl。返回合并后样本路径。

    累计：若 samples_dagger.jsonl 已存在（上一轮合并结果），以它为 base 继续追加，实现多轮聚合。
    """
    base_frames = base_dir / "frames"
    dagger_frames = dagger_dir / "frames"
    if dagger_frames.exists():
        for f in dagger_frames.glob("*.png"):
            dst = base_frames / f.name
            if not dst.exists():
                shutil.copy2(f, dst)

    # 累计：优先用上一轮合并结果
    merged_path = base_dir / "samples_dagger.jsonl"
    base_path = merged_path if merged_path.exists() else base_dir / "samples.jsonl"
    base_samples = [l for l in base_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dagger_samples = [l for l in (dagger_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    merged_path.write_text("\n".join(base_samples + dagger_samples) + "\n", encoding="utf-8")
    print(f"合并：累计 {len(base_samples)} + dagger {len(dagger_samples)} = {len(base_samples) + len(dagger_samples)}")
    return merged_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=pathlib.Path, default=pathlib.Path("../ch2/out_50k").resolve())
    ap.add_argument("--dagger", type=pathlib.Path, default=ROOT / "dagger_data")
    ap.add_argument("--out", type=pathlib.Path, default=CH3 / "runs" / "dagger_v1")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--resume", type=pathlib.Path, default=CH3 / "runs" / "v3" / "ckpt_step1000.pt")
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()

    merged = merge(args.base, args.dagger)

    cmd = [
        PY, "-u", str(CH3 / "train_sft_v2.py"),
        "--samples", str(merged),
        "--img_root", str(args.base),
        "--out", str(args.out),
        "--batch_size", str(args.batch_size),
        "--epochs", str(args.epochs),
    ]
    if args.resume:
        cmd += ["--resume", str(args.resume)]
    if args.max_steps:
        cmd += ["--max_steps", str(args.max_steps)]
    print("重训命令：", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
