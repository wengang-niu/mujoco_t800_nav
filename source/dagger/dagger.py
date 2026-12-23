"""DAgger 回灌：合并 dagger 样本到基础数据 → 用 train.py 重训（支持热启动）。

一次迭代的用法（DAgger 循环，多轮重复）：
  1. python source/dagger/collect.py --ckpt <旧ckpt> --out_dir data/dagger_data --n_episodes N    # 采集
  2. python source/dagger/dagger.py --base data/out_50k --dagger data/dagger_data \
       --out data/runs/dagger --resume model/vlm/sft/ckpt_step1000.pt --max_steps 2000   # 合并+重训
  3. 用新 ckpt 回到第 1 步，继续下一轮
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from common.paths import ROOT, DATA_DIR, RUNS_DIR

SOURCE = ROOT / "source"                                              # 代码目录
TRAIN_SCRIPT = SOURCE / "sft" / "train.py"                            # 重训入口
PY = sys.executable                                                   # 用当前环境的 python（须为 t800）


def merge(base_dir, dagger_dir):
    """把 dagger 帧拷进 base 帧目录，样本累计合并到 base_dir/samples_dagger.jsonl。返回合并后样本路径。

    累计：若 samples_dagger.jsonl 已存在（上一轮合并结果），以它为 base 继续追加，实现多轮聚合。
    """
    base_frames = base_dir / "frames"
    dagger_frames = dagger_dir / "frames"
    if dagger_frames.exists():
        for f in dagger_frames.glob("*.png"):
            dst = base_frames / f.name
            if dst.exists():
                if dst.stat().st_size != f.stat().st_size:
                    print(f"警告：帧 {f.name} 已存在且大小不同（跨轮同名，疑似旧 bug 残留），保留旧帧")
                continue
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
    ap.add_argument("--base", type=pathlib.Path, default=DATA_DIR / "out_50k")
    ap.add_argument("--dagger", type=pathlib.Path, default=DATA_DIR / "dagger_data")
    ap.add_argument("--out", type=pathlib.Path, default=RUNS_DIR / "dagger")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--resume", type=pathlib.Path, default=ROOT / "model" / "vlm" / "sft" / "ckpt_step1000.pt")
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()

    if "t800" not in sys.executable:   # 训练环境必须是 t800（含全部依赖）
        print(f"警告：当前 python 是 {sys.executable}，建议用 conda 的 t800 环境运行")

    merged = merge(args.base, args.dagger)

    cmd = [
        PY, "-u", str(TRAIN_SCRIPT),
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
