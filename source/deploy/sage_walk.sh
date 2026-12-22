#!/usr/bin/env bash
# 交互行走：SAGE 杂货超市场景 + T800 MNN 行走策略（键盘控制）
#
# 键位：上 前进 / 下 后退 / 左 左转 / 右 右转 / 空格急停 / R 复位
#
# 用法：
#   bash source/deploy/sage_walk.sh                 # 用已转换好的场景
#   bash source/deploy/sage_walk.sh --rebuild       # 场景缺失时给出转换命令提示
set -e
cd "$(dirname "$0")/../.."                            # 回到工程根（脚本在 source/deploy/）

SCENE=mujoco/nav/sage_walk/sage_walk.xml
PY=/home/root123/software/miniforge3/envs/t800/bin/python   # t800 环境（mujoco 4.0.0 + MNN 运行时）

if [ ! -f "$SCENE" ]; then
  echo "未找到场景 $SCENE。请先下载 SAGE-10k 场景 zip 并解包，然后转换："
  echo "  python source/data_gen/sage_to_mjcf.py --scene_dir <解包目录> --out mujoco/nav/sage_walk --name sage_walk"
  echo "（当前用的是 grocery_store 场景：scenes/20251213_200348_layout_e46f2e23.zip，12×8m）"
  exit 1
fi

exec "$PY" source/deploy/walk_viewer.py --xml "$SCENE" --base_pos 0 0
