"""NavWalker：Walker（物理 + MNN 行走策略）+ nav 场景（随机物体 + 头部相机 + 朝向控制）。

复用 walker.py 的物理/策略步进，叠加 vln_env 的物体摆放/相机投影/可见性。
注意：本文件用真实物理步进（mj_step），不是 vln_env 的瞬移渲染。
另提供闭环执行器 run_policy（closed_loop/可视化/录屏共用）与 walk_distance。
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from data_gen.vln_env import (SHAPES, SHAPE_RADIUS, OBJ_NAMES,
                              quat_to_rot, yaw_to_quat, ROBOT_BASE_Z)
from common.config import load_config
from deploy.walker import Walker
from deploy.controller import waypoint_to_command
from common.paths import NAV_XML


class NavWalker(Walker):
    """nav 场景里的可走路机器人：物理步进 + 物体摆放 + 头部相机。"""

    def __init__(self, width=512, height=384, model_path=NAV_XML, has_objects=True):
        cfg = load_config()
        nav_cfg = dataclasses.replace(cfg, model_path=model_path)   # 用导航场景替换纯机器人模型（房间版传 vln_house 等）
        super().__init__(nav_cfg)                                # 加载 nav 模型 + MNN 策略

        self.W, self.H = width, height
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.fovy = np.deg2rad(self.model.camera("head").fovy[0])   # head 相机竖直视场角（度→弧度）

        # 候选 geom id + home 位置（has_objects=False 时场景无 obj 物体——房间真实家具目标模式）
        self.obj_geoms = {}                                      # obj_i -> {shape: geom_id}
        self.geom_home = {}                                      # geom_id -> 原始局部 pos
        if has_objects:
            for n in OBJ_NAMES:
                gmap = {}
                for shp in SHAPES:
                    g = self.model.geom(f"{n}_{shp}")            # 命名式查 geom（名字错抛 KeyError）
                    gid = g.id
                    gmap[shp] = gid
                    self.geom_home[gid] = g.pos.copy()
                self.obj_geoms[n] = gmap
        self.obj_shape = [None] * 4                               # 每物体当前形状/激活 geom
        self.obj_active_geom = [-1] * 4
        # 射线只测 group 0（地板/墙/物体），排除机器人自身 visual(group2)/collision(group3)
        self._geomgroup = np.array([[1], [0], [0], [0], [0], [0]], dtype=np.uint8)

    # ---- 摆放 ----
    def reset_episode(self, objects, robot_xy_yaw):
        """重置到新 episode。objects = [(x, y, shape, color_rgb) x4]；robot_xy_yaw = (x, y, yaw)。"""
        self._objects = objects
        mujoco.mj_resetData(self.model, self.data)
        for i, (x, y, shp, col) in enumerate(objects):
            self.place_object(i, x, y)
            self.set_object(i, shp, col)
        x, y, yaw = robot_xy_yaw
        self.data.qpos[0:2] = [x, y]
        self.data.qpos[2] = ROBOT_BASE_Z
        self.data.qpos[3:7] = yaw_to_quat(yaw)
        self.data.qpos[self.qadr] = self.cfg.default_q             # 关节默认站姿
        self.data.qvel[:] = 0.0                                    # 速度清零站稳起步
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(len(self.active_idx))
        self.history = [self._obs() for _ in range(self.cfg.history)]

    def is_fallen(self):
        return self.data.qpos[2] < 0.85                            # 高度掉下 0.85 视为摔倒

    def recover_if_fallen(self):
        """摔倒兜底：原地重站（保留当前位置和朝向）。返回是否发生了重站。"""
        if self.data.qpos[2] < 0.85:
            x, y, yaw = self.robot_pose()
            self.reset_episode(self._objects, (x, y, yaw))
            return True
        return False

    def place_object(self, i, x, y):
        q = self.data.joint(f"{OBJ_NAMES[i]}_fj").qpos            # 该物体 freejoint 的 qpos（live 视图）
        q[:3] = [x, y, 0.0]                                       # body 原点 z=0，几何体各自向上偏移
        q[3:] = [1.0, 0.0, 0.0, 0.0]                              # 单位四元数

    def set_object(self, i, shape, color_rgb):
        """物体 i 设形状与颜色。隐藏候选 geom 用「透明+group1+保持 home 位置」。

        不能用 z=-100 隐藏：候选 geom 有质量（0.5），物理步进时质量失衡会把 freejoint body
        拉下地板（物体坠落 bug，见教程 §5.5）。射线只测 group0，所以 group1 天然被跳过。
        """
        n = OBJ_NAMES[i]
        for shp, gid in self.obj_geoms[n].items():
            if shp == shape:                                       # 选中：恢复 home + 上色
                self.model.geom_pos[gid] = self.geom_home[gid]
                self.model.geom_group[gid] = 0
                self.model.geom_contype[gid] = 0
                self.model.geom_rgba[gid][:3] = color_rgb
                self.model.geom_rgba[gid][3] = 1.0
                self.obj_active_geom[i] = gid
            else:                                                  # 隐藏：透明 + group1 + 原位
                self.model.geom_pos[gid] = self.geom_home[gid]
                self.model.geom_group[gid] = 1
                self.model.geom_contype[gid] = 0
                self.model.geom_rgba[gid][3] = 0.0
        self.obj_shape[i] = shape

    # ---- 读取 ----
    def robot_pose(self):
        """机器人基座位姿 (x, y, yaw)。yaw 从朝向四元数反解（与 mj_step 后状态同步）。"""
        R = quat_to_rot(self.data.qpos[3:7])
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw

    def object_xy(self, i):
        q = self.data.joint(f"{OBJ_NAMES[i]}_fj").qpos            # freejoint qpos（live 视图）
        return float(q[0]), float(q[1])

    # ---- 渲染与投影 ----
    def render(self):
        self.renderer.update_scene(self.data, camera="head")
        return self.renderer.render()                              # (H, W, 3) uint8

    def _cam_frame(self):
        xpos = self.data.camera("head").xpos.copy()
        R = self.data.camera("head").xmat.reshape(3, 3)           # 列主序：R[:,j]=相机第 j 轴在世界系
        return xpos, R

    def project(self, p_world):
        """世界点 → 像素 (u, v)；相机后（深度<=0）返回 None。针孔模型，fovy 已转弧度。"""
        xpos, R = self._cam_frame()
        pc = R.T @ (np.asarray(p_world) - xpos)                    # 相机系：x 右、y 上、z 朝后
        z = -pc[2]                                                 # 深度 = 前向
        if z <= 1e-6:
            return None
        f = (self.H / 2.0) / np.tan(self.fovy / 2.0)               # 焦距（像素）
        u = self.W / 2.0 + f * pc[0] / z
        v = self.H / 2.0 - f * pc[1] / z
        return float(u), float(v)

    def target_visible(self, i, min_px_radius=2.0):
        """目标 i 是否可见：视野内 + 无遮挡 + 投影尺寸足够（与 NavEnv 同款判据）。"""
        xpos, R = self._cam_frame()
        tx, ty = self.object_xy(i)
        tcenter = np.array([tx, ty, 0.15])                         # 目标中心 ≈ 水平中心 + 半高
        uv = self.project(tcenter)
        if uv is None:
            return False
        u, v = uv
        if not (0 <= u < self.W and 0 <= v < self.H):              # 视野内
            return False
        vec = tcenter - xpos                                       # 无遮挡：射线首命中 = 目标 geom
        dist = float(np.linalg.norm(vec))
        vec = (vec / dist).reshape(3, 1)
        geomid = np.zeros((1, 1), dtype=np.int32)
        mujoco.mj_ray(self.model, self.data, xpos.reshape(3, 1), vec,
                      self._geomgroup, True, -1, geomid)
        if int(geomid[0, 0]) != self.obj_active_geom[i]:
            return False
        lateral = R[:, 0]                                          # 投影尺寸：半径沿相机右轴 → 像素
        side = tcenter + lateral * SHAPE_RADIUS[self.obj_shape[i]]
        uv2 = self.project(side)
        px_r = abs(uv2[0] - u) if uv2 is not None else 0.0
        return px_r >= min_px_radius

    # ---- 行走辅助 ----
    def walk_distance(self, dist, vx=0.3):
        """直线前进直到位移 >= dist 米（250 步上限兜底）。"""
        start = np.array(self.robot_pose()[:2])
        for _ in range(250):
            self.step([vx, 0.0, 0.0])
            if np.linalg.norm(np.array(self.robot_pose()[:2]) - start) >= dist:
                return

    # ---- 通用闭环执行器（closed_loop / 可视化 / 录屏共用）----
    def run_policy(self, predict_fn, instruction, target_xy, timeout=80, step_per_decision=30,
                   frame_interval=0.3, frame_yaw=0.4, per_step_cb=None, per_decision_cb=None):
        """跑一个完整 episode 的决策闭环，返回 (success, dist, mode_seq, timeout_flag, frames)。

        流程：3 帧起手（前进 0.3m 采帧，匹配训练帧间距）→ 决策循环 {预测 → 速度指令 →
              物理步进 ×step_per_decision（search 后 1/3 暂停防摔）→ 每 0.3m/0.4rad 滚动采帧}
              → mode=stop 或超时结束。
        predict_fn(frames3, instr) -> (goal, wp(5,4), mode_id)；per_step_cb(walker, si) 每物理步回调
        （录屏/viewer 用）；per_decision_cb(walker, d, mode, goal, wp) 每决策回调（画轨迹用）。
        """
        frames = [self.render()]
        for _ in range(2):                                         # 3 帧起手
            self.walk_distance(0.3)
            frames.append(self.render())

        mode_seq = []
        last_pos = np.array(self.robot_pose()[:2])                 # 采帧基准（位移/转向阈值）
        last_yaw = self.robot_pose()[2]
        for d in range(timeout):
            goal, wp, mode_id = predict_fn(frames[-3:], instruction)   # 模型预测
            mode = ["move", "search", "stop"][mode_id]
            mode_seq.append(mode)
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1], "sin": wp[0, 2], "cos": wp[0, 3]}
            cmd = waypoint_to_command(wp0, mode)
            for si in range(step_per_decision):
                if mode == "search" and si >= 20:                  # search 后 1/3 步暂停，稳定姿态
                    wcmd = [0.0, 0.0, 0.0]
                else:
                    wcmd = cmd
                self.step(wcmd)
                if per_step_cb is not None:
                    per_step_cb(self, si)
                if self.recover_if_fallen():                       # 摔倒重站后重置 3 帧（不用旧帧）
                    frames = [self.render() for _ in range(3)]
                    last_pos = np.array(self.robot_pose()[:2])
                    last_yaw = self.robot_pose()[2]
                    break
                pos = np.array(self.robot_pose()[:2])
                yaw = self.robot_pose()[2]
                dyaw = abs((yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)   # 最小转角差
                if (np.linalg.norm(pos - last_pos) >= frame_interval) or (dyaw >= frame_yaw):
                    frames.append(self.render())                   # 滚动 3 帧缓冲
                    if len(frames) > 3:
                        frames.pop(0)
                    last_pos = pos
                    last_yaw = yaw
            if per_decision_cb is not None:
                per_decision_cb(self, d, mode, goal, wp)
            if mode == "stop":
                break

        rx, ry, _ = self.robot_pose()
        dist = float(np.hypot(rx - target_xy[0], ry - target_xy[1]))
        success = (mode_seq[-1] == "stop")                         # 最后决策是 stop
        timeout_flag = (d >= timeout - 1)
        return success, dist, mode_seq, timeout_flag, frames
