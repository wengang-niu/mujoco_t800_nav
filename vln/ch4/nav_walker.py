"""ch4 NavWalker：Walker（物理 + MNN 行走策略）+ nav 场景（随机物体 + 头部相机 + 朝向控制）。

复用 source/walker.py 的物理/策略步进，叠加 ch2 NavEnv 的物体摆放/相机投影/可见性。
注意：本文件用真实物理步进（mj_step），不是 ch2 的瞬移渲染。
"""
from __future__ import annotations

import pathlib
import dataclasses
import sys

import mujoco
import numpy as np
from PIL import Image

# 复用 ch2 的场景常量与 source 的 Walker
_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_ch2))

from vln_env import (SHAPES, COLORS, SHAPE_RADIUS, OBJ_NAMES,
                     quat_to_rot, yaw_to_quat, ROBOT_BASE_Z)
from config import load_config
from walker import Walker

NAV_XML = _ch2 / "scene" / "nav_v1.xml"


class NavWalker(Walker):
    """nav_v1 场景里的可走路机器人：物理步进 + 物体摆放 + 头部相机。"""

    def __init__(self, width=512, height=384):
        cfg = load_config()
        nav_cfg = dataclasses.replace(cfg, model_path=NAV_XML)
        super().__init__(nav_cfg)                      # 加载 nav 模型 + MNN 策略

        self.W, self.H = width, height
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.camid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head")
        self.fovy = np.deg2rad(self.model.cam_fovy[self.camid])

        # 物体 freejoint qpos 下标 + 候选 geom id + home 位置
        self.obj_fj_qadr = [self.model.joint(f"{n}_fj").qposadr[0] for n in OBJ_NAMES]
        self.obj_geoms = {}
        self.geom_home = {}
        for i, n in enumerate(OBJ_NAMES):
            gmap = {}
            for shp in SHAPES:
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_{shp}")
                gmap[shp] = gid
                self.geom_home[gid] = self.model.geom_pos[gid].copy()
            self.obj_geoms[n] = gmap
        self.obj_shape = [None] * 4
        self.obj_active_geom = [-1] * 4
        self._geomgroup = np.array([[1], [0], [0], [0], [0], [0]], dtype=np.uint8)

    # ---- 摆放 ----
    def reset_episode(self, objects, robot_xy_yaw):
        """objects = [(x, y, shape, color_rgb) x4]；robot_xy_yaw = (x, y, yaw)。"""
        self._objects = objects
        mujoco.mj_resetData(self.model, self.data)
        for i, (x, y, shp, col) in enumerate(objects):
            self.place_object(i, x, y)
            self.set_object(i, shp, col)
        x, y, yaw = robot_xy_yaw
        self.data.qpos[0:2] = [x, y]
        self.data.qpos[2] = ROBOT_BASE_Z
        self.data.qpos[3:7] = yaw_to_quat(yaw)
        self.data.qpos[self.qadr] = self.cfg.default_q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(len(self.active_idx))
        self.history = [self._obs() for _ in range(self.cfg.history)]

    def is_fallen(self):
        return self.data.qpos[2] < 0.85

    def recover_if_fallen(self):
        """摔倒兜底：高度 <0.85 时原地重站（保留当前位置和朝向）。"""
        if self.data.qpos[2] < 0.85:
            x, y, yaw = self.robot_pose()
            self.reset_episode(self._objects, (x, y, yaw))
            return True
        return False

    def place_object(self, i, x, y):
        adr = self.obj_fj_qadr[i]
        self.data.qpos[adr:adr + 3] = [x, y, 0.0]
        self.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    def set_object(self, i, shape, color_rgb):
        n = OBJ_NAMES[i]
        for shp, gid in self.obj_geoms[n].items():
            if shp == shape:
                self.model.geom_pos[gid] = self.geom_home[gid]
                self.model.geom_group[gid] = 0
                self.model.geom_contype[gid] = 0
                self.model.geom_rgba[gid][:3] = color_rgb
                self.model.geom_rgba[gid][3] = 1.0
                self.obj_active_geom[i] = gid
            else:
                # 隐藏：透明 + 移到 group1（射线只测 group0 跳过）+ 保持 home 位置（避免 z=-100 质量失衡拉下 body）
                self.model.geom_pos[gid] = self.geom_home[gid]
                self.model.geom_group[gid] = 1
                self.model.geom_contype[gid] = 0
                self.model.geom_rgba[gid][3] = 0.0
        self.obj_shape[i] = shape

    # ---- 读取 ----
    def robot_pose(self):
        R = quat_to_rot(self.data.qpos[3:7])
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw

    def object_xy(self, i):
        adr = self.obj_fj_qadr[i]
        return float(self.data.qpos[adr]), float(self.data.qpos[adr + 1])

    # ---- 渲染与投影 ----
    def render(self):
        self.renderer.update_scene(self.data, camera="head")
        return self.renderer.render()  # (H, W, 3) uint8

    def _cam_frame(self):
        xpos = self.data.cam_xpos[self.camid].copy()
        R = self.data.cam_xmat[self.camid].reshape(3, 3)
        return xpos, R

    def project(self, p_world):
        xpos, R = self._cam_frame()
        pc = R.T @ (np.asarray(p_world) - xpos)
        z = -pc[2]
        if z <= 1e-6:
            return None
        f = (self.H / 2.0) / np.tan(self.fovy / 2.0)
        u = self.W / 2.0 + f * pc[0] / z
        v = self.H / 2.0 - f * pc[1] / z
        return float(u), float(v)

    def target_visible(self, i, min_px_radius=2.0):
        """目标 i 当前相机观测是否可见（视野内 + 无遮挡 + 投影尺寸足够）。与 NavEnv 同款判据。"""
        xpos, R = self._cam_frame()
        tx, ty = self.object_xy(i)
        tcenter = np.array([tx, ty, 0.15])
        uv = self.project(tcenter)
        if uv is None:
            return False
        u, v = uv
        if not (0 <= u < self.W and 0 <= v < self.H):
            return False
        vec = tcenter - xpos
        dist = float(np.linalg.norm(vec))
        vec = (vec / dist).reshape(3, 1)
        geomid = np.zeros((1, 1), dtype=np.int32)
        mujoco.mj_ray(self.model, self.data, xpos.reshape(3, 1), vec,
                      self._geomgroup, True, -1, geomid)
        if int(geomid[0, 0]) != self.obj_active_geom[i]:
            return False
        lateral = R[:, 0]
        side = tcenter + lateral * SHAPE_RADIUS[self.obj_shape[i]]
        uv2 = self.project(side)
        px_r = abs(uv2[0] - u) if uv2 is not None else 0.0
        return px_r >= min_px_radius
