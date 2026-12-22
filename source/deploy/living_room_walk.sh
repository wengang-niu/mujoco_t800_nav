#!/usr/bin/env bash
# 客厅遥控行走：procthor train_6395 大宅的 LivingRoom（已封 4 开口）+ T800 MNN 行走策略
#
# 键位：上 前进 / 下 后退 / 左 左转 / 右 右转 / 空格急停 / R 复位
#
# 用法：bash source/deploy/living_room_walk.sh
set -e
cd "$(dirname "$0")/../.."                            # 回到工程根（脚本在 source/deploy/）

SCENE=/tmp/molmo/vln_house.xml                        # 客厅 VLN 场景（机器人 + 大宅 + 封口，非入库）
SPAWN="11.13 13.21"                                   # 客厅中心最大空地（空地半径 4.95m，已实测）
PY=/home/root123/software/miniforge3/envs/t800/bin/python   # t800 环境（mujoco 4.0.0 + MNN 运行时）

if [ ! -f "$SCENE" ]; then
  echo "未找到场景 $SCENE（/tmp/molmo/ 下的临时资产，重启机器后需重新生成）。"
  echo "重建方法见 doc/tutorial.md 的 MolmoSpaces 集成一节。"
  exit 1
fi

exec "$PY" source/deploy/walk_viewer.py --xml "$SCENE" --base_pos $SPAWN
