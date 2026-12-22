"""VLN 环境封装：加载 nav 场景、摆放机器人/物体、离屏渲染、相机投影与可见性判据。

只做瞬移渲染（teleport-render，sim-only），不驱动步态、不加载行走策略。
数据流：设 qpos → mj_forward → renderer.render()。
物理步进版（真走）见 deploy/nav_walker.py。
"""
from __future__ import annotations

import numpy as np
import mujoco
from PIL import Image

from common.paths import NAV_XML

SCENE_PATH = NAV_XML   # 导航场景（mujoco/nav/nav.xml），路径唯一来源在 paths.py

# 形状（geom 后缀）与中文名
SHAPES = ["box", "tetra", "sphere", "cyl"]
SHAPE_CN = {"box": "正方体", "tetra": "三角锥", "sphere": "圆球", "cyl": "圆柱"}
# 颜色名 → rgb
COLORS = {
    "红": (0.86, 0.16, 0.16),
    "蓝": (0.20, 0.35, 0.86),
    "橙": (0.94, 0.55, 0.12),
    "绿": (0.16, 0.71, 0.27),
}
# 各形状水平半径（用于间距/碰撞，约等于外接圆半径）
SHAPE_RADIUS = {"box": 0.17, "tetra": 0.14, "sphere": 0.12, "cyl": 0.11}

# 机器人默认站姿（25 关节，来自 config/t800.yaml control.default_q，只读不依赖 config.py）
DEFAULT_Q = np.array([
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,   # J00-J05 左腿
    -0.06, 0.0, 0.0, 0.12, -0.06, 0.0,   # J06-J11 右腿
    0.0,                                  # J12 躯干
    0.0, 0.15, 0.0, -0.25, 0.0,          # J13-J17 左臂
    0.0, -0.15, 0.0, -0.25, 0.0,         # J18-J22 右臂
    0.0, 0.0,                             # J23-J24 头
])
ROBOT_JOINT_QADR = 7      # 机器人 25 关节起始 qpos 下标（freejoint 占 0:7）
ROBOT_BASE_Z = 1.02       # 浮基高度（config reset.base_z）
OBJ_NAMES = ["obj_0", "obj_1", "obj_2", "obj_3"]


def yaw_to_quat(yaw):
    """绕 z 轴的 yaw → MuJoCo 四元数 (w,x,y,z)。"""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_to_rot(q):
    """四元数 (w,x,y,z) → 3×3 旋转矩阵（与 source/walker.py:quat_to_rot 一致）。"""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


class NavEnv:
    """nav 场景的读写封装。机器人 + 4 物体（4 形状候选 geom，运行时隐藏 3 个）。"""

    def __init__(self, width: int = 512, height: int = 384, scene_path: pathlib.Path = SCENE_PATH,
                 has_objects: bool = True):
        # 512×384：32 的倍数，匹配 Qwen3-VL 的 patch16×merge2=32px 网格，避免处理器缩放
        self.W, self.H = width, height                                       # 出图分辨率（像素）
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))           # 编译场景 XML → 静态模型（绝对路径）
        self.data = mujoco.MjData(self.model)                                # 基于模型建运行时状态
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)   # 离屏渲染器
        # head 相机竖直视场角：cam_fovy 单位是「度」，转弧度后投影里的 tan() 才能直接用
        self.fovy = np.deg2rad(self.model.camera("head").fovy[0])

        # 候选 geom id、home 位置（供显示/隐藏）；has_objects=False 时场景无 obj 物体（家具目标模式）
        self.obj_geoms = {}     # obj_i -> {shape: geom_id}
        self.geom_home = {}     # geom_id -> 原始局部 pos（3,）
        if has_objects:
            for n in OBJ_NAMES:
                gmap = {}
                for shp in SHAPES:
                    g = self.model.geom(f"{n}_{shp}")   # 命名式查 geom（名字错抛 KeyError）
                    gid = g.id
                    gmap[shp] = gid
                    self.geom_home[gid] = g.pos.copy()
                self.obj_geoms[n] = gmap

        # 每物体当前形状/激活 geom
        self.obj_shape = [None] * 4
        self.obj_active_geom = [-1] * 4

        # 只对 group 0（地板/墙/物体）做射线，排除机器人自身的 visual(group2)/collision(group3)
        self._geomgroup = np.array([[1], [0], [0], [0], [0], [0]], dtype=np.uint8)

        # 预热一次渲染（避免冷启动首帧偏暗）
        self._reset_robot_pose(0.0, 0.0, 0.0)
        self.forward()
        self.renderer.update_scene(self.data, camera="head")
        self.renderer.render()

    # ---- 摆放 ----
    def _reset_robot_pose(self, x, y, yaw):
        """机器人瞬移到 (x, y, yaw)：freejoint 写 qpos + 默认站姿 + 速度清零。"""
        d = self.data                                           # 状态句柄（本地简写）
        d.qpos[0:2] = [x, y]                                   # 浮基水平位置 (x,y)
        d.qpos[2] = ROBOT_BASE_Z                               # 浮基高度 z
        d.qpos[3:7] = yaw_to_quat(yaw)                         # 浮基朝向四元数 (w,x,y,z)
        d.qpos[ROBOT_JOINT_QADR:ROBOT_JOINT_QADR + 25] = DEFAULT_Q   # 25 关节回默认站姿
        d.qvel[:] = 0.0                                        # 所有速度清零

    def set_robot(self, x, y, yaw):
        self._reset_robot_pose(x, y, yaw)                      # 对外统一摆放入口

    def place_object(self, i, x, y):
        """物体 i 放到 (x,y)，body 原点在 z=0（几何体各自向上偏移，落在同一地板基准）。"""
        q = self.data.joint(f"{OBJ_NAMES[i]}_fj").qpos          # 该物体 freejoint 的 qpos（长度 7 live 视图）
        q[:3] = [x, y, 0.0]                                     # 写位置 (x, y, z=0)
        q[3:] = [1.0, 0.0, 0.0, 0.0]                            # 单位四元数（无旋转）

    def set_object(self, i, shape, color_rgb):
        """物体 i 设定形状与颜色：激活对应 geom，其余隐藏到 z=-100。

        z=-100 隐藏只适用于瞬移渲染（无 mj_step，质量失衡无影响）；物理步进必须用
        nav_walker 的「透明+group1」方案（见教程 §5.5 物体坠落 bug）。
        """
        n = OBJ_NAMES[i]
        for shp, gid in self.obj_geoms[n].items():
            if shp == shape:
                self.model.geom_pos[gid] = self.geom_home[gid]
                self.model.geom_rgba[gid][:3] = color_rgb
                self.model.geom_rgba[gid][3] = 1.0
                self.obj_active_geom[i] = gid
            else:
                self.model.geom_pos[gid] = np.array([0.0, 0.0, -100.0])   # 隐藏候选形状
        self.obj_shape[i] = shape

    def forward(self):
        mujoco.mj_forward(self.model, self.data)   # 前向算派生量（相机位姿等）

    # ---- 读取 ----
    def object_xy(self, i):
        """物体 i 的当前水平位置 (x, y)。"""
        q = self.data.joint(f"{OBJ_NAMES[i]}_fj").qpos          # freejoint qpos（live 视图）
        return float(q[0]), float(q[1])                         # (x, y)

    # ---- 渲染 ----
    def render(self):
        self.renderer.update_scene(self.data, camera="head")
        return self.renderer.render()   # (H, W, 3) uint8

    def save_frame(self, path):
        """渲染当前帧并存 PNG。"""
        img = self.render()
        Image.fromarray(img).save(path)

    # ---- 相机投影与可见性 ----
    def _cam_frame(self):
        """相机位姿：光心位置 xpos + 旋转矩阵 R（列主序：R[:,j]=相机第 j 轴在世界系）。"""
        xpos = self.data.camera("head").xpos.copy()
        R = self.data.camera("head").xmat.reshape(3, 3)
        return xpos, R

    def project(self, p_world):
        """世界点 → 像素 (u, v)；相机后（深度<=0）返回 None。

        针孔模型：f = (H/2)/tan(fovy/2)（fovy 已转弧度）；u 中心 + f*x/z，v 中心 - f*y/z。
        """
        xpos, R = self._cam_frame()
        pc = R.T @ (np.asarray(p_world) - xpos)   # 相机系：x 右、y 上、z 朝后
        z = -pc[2]                                 # 深度 = 前向
        if z <= 1e-6:
            return None
        f = (self.H / 2.0) / np.tan(self.fovy / 2.0)
        u = self.W / 2.0 + f * pc[0] / z
        v = self.H / 2.0 - f * pc[1] / z
        return float(u), float(v)

    def target_visible(self, i, min_px_radius=2.0):
        """物体 i 在当前相机观测中是否可见（视野内 + 无遮挡 + 投影尺寸足够）。

        无遮挡判据：从相机光心到物体中心的射线，首个命中 geom 就是该物体的激活 geom。
        （射线只测 group 0，即地板/墙/物体，不把机器人自身身体算作遮挡。）
        """
        xpos, R = self._cam_frame()
        tx, ty = self.object_xy(i)
        # 物体中心取水平中心 + 约半高（中心在 z≈0.12~0.18）
        tcenter = np.array([tx, ty, 0.15])
        uv = self.project(tcenter)
        if uv is None:
            return False
        u, v = uv
        if not (0 <= u < self.W and 0 <= v < self.H):
            return False

        # 射线遮挡：从光心到物体中心
        vec = tcenter - xpos
        dist = float(np.linalg.norm(vec))
        vec = (vec / dist).reshape(3, 1)
        geomid = np.zeros((1, 1), dtype=np.int32)
        mujoco.mj_ray(self.model, self.data, xpos.reshape(3, 1), vec,
                      self._geomgroup, True, -1, geomid)
        hit = int(geomid[0, 0])
        if hit != self.obj_active_geom[i]:
            return False
        # 投影尺寸（物体半径沿相机右轴方向 → 像素 u 方向偏移），用于报告与判据
        lateral = R[:, 0]  # 相机右轴（世界系）
        side = tcenter + lateral * SHAPE_RADIUS[self.obj_shape[i]]
        uv2 = self.project(side)
        px_r = abs(uv2[0] - u) if uv2 is not None else 0.0
        return px_r >= min_px_radius

    def point_visible(self, p_world):
        """点目标可见性（家具目标模式）：视野内 + 无遮挡（射线能到达点附近 0.3m 内）。

        场景无 obj 物体时使用；射线仍只测 group 0（家具视觉），墙在 group 3 不参与——
        单房间内影响小（记录：跨房间目标会误判可见）。
        """
        uv = self.project(p_world)
        if uv is None:
            return False
        u, v = uv
        if not (0 <= u < self.W and 0 <= v < self.H):
            return False
        xpos, _ = self._cam_frame()
        target = np.asarray(p_world, dtype=np.float64)
        vec = target - xpos
        dist = float(np.linalg.norm(vec))
        vec = (vec / dist).reshape(3, 1)
        geomid = np.zeros((1, 1), dtype=np.int32)
        hit_dist = mujoco.mj_ray(self.model, self.data, xpos.reshape(3, 1), vec,
                                 self._geomgroup, True, -1, geomid)
        return hit_dist < 0 or hit_dist >= dist - 0.3   # 没被近处遮挡（或直到目标点附近）
