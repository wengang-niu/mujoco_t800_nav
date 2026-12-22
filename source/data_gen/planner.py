"""占据网格 + A*：可通行性检查与专家路径规划。

场地 16×12m（墙 x=±8, y=±6），网格分辨率 0.1m。障碍 = 墙（内缩 inflate）+ 物体圆（半径+inflate）。
A* 用 8 连通、欧氏距离代价；无解返回 None（上层据此拒绝采样）。
"""
from __future__ import annotations

import heapq
import numpy as np


class GridPlanner:
    """占据网格 + A* 规划器。0.1m 分辨率，障碍=墙（内缩 inflate）+ 物体圆（半径+inflate）。"""

    def __init__(self, xlim=(-8.0, 8.0), ylim=(-6.0, 6.0), res=0.1, inflate=0.5):
        self.xlim, self.ylim, self.res, self.inflate = xlim, ylim, res, inflate
        self.nx = int(round((xlim[1] - xlim[0]) / res))  # 160 格（x 向）
        self.ny = int(round((ylim[1] - ylim[0]) / res))  # 120 格（y 向）
        self.static_grid = None   # 外部场景占用栅格（from_occupancy 设置；None=矩形场地模式）

    def to_grid(self, x, y):
        """世界坐标 → 格坐标 (cx, cy)。"""
        cx = int(round((x - self.xlim[0]) / self.res))
        cy = int(round((y - self.ylim[0]) / self.res))
        return cx, cy

    def to_world(self, cx, cy):
        """格坐标 → 世界坐标（格中心）。"""
        x = self.xlim[0] + (cx + 0.5) * self.res
        y = self.ylim[0] + (cy + 0.5) * self.res
        return x, y

    @classmethod
    def from_occupancy(cls, grid, xlim, ylim, res=0.1, inflate=0.5):
        """从外部场景占用栅格建规划器（房间域）：grid=(ny,nx) uint8（1=blocked）。

        栅格已含墙/家具，build_grid 时直接拷贝 + 叠加动态物体圆。
        """
        p = cls(xlim=xlim, ylim=ylim, res=res, inflate=inflate)
        assert grid.shape == (p.ny, p.nx), f"grid 形状 {grid.shape} != {(p.ny, p.nx)}"
        p.static_grid = grid
        return p

    def build_grid(self, objects):
        """objects = [(x, y, radius)]，返回 1=blocked 的 (ny, nx) 网格。

        有 static_grid（房间域）：拷贝静态栅格 + 物体圆膨胀；
        否则（矩形场地）：墙内缩 inflate + 物体圆膨胀。
        """
        if self.static_grid is not None:
            grid = self.static_grid.copy()
            for (ox, oy, r) in objects:                          # 物体圆（含膨胀）
                R = r + self.inflate
                for cy in range(self.ny):
                    for cx in range(self.nx):
                        if grid[cy, cx]:
                            continue
                        x, y = self.to_world(cx, cy)
                        if (x - ox) ** 2 + (y - oy) ** 2 <= R ** 2:
                            grid[cy, cx] = 1
            return grid
        grid = np.zeros((self.ny, self.nx), dtype=np.uint8)
        infl = self.inflate
        xlo, xhi = self.xlim[0] + infl, self.xlim[1] - infl   # 墙内缩边界
        ylo, yhi = self.ylim[0] + infl, self.ylim[1] - infl
        for cy in range(self.ny):
            for cx in range(self.nx):
                x, y = self.to_world(cx, cy)
                if not (xlo <= x <= xhi and ylo <= y <= yhi):
                    grid[cy, cx] = 1                          # 墙附近不可通行
        for (ox, oy, r) in objects:                          # 物体圆
            R = r + infl
            for cy in range(self.ny):
                for cx in range(self.nx):
                    if grid[cy, cx]:
                        continue
                    x, y = self.to_world(cx, cy)
                    if (x - ox) ** 2 + (y - oy) ** 2 <= R ** 2:
                        grid[cy, cx] = 1
        return grid

    def _in_bounds(self, cx, cy):
        return 0 <= cx < self.nx and 0 <= cy < self.ny   # 格坐标是否在网格内

    def astar(self, grid, start_xy, goal_xy):
        """从 start 到 goal 的 8 连通 A*（欧氏启发，可采纳）。返回世界坐标路径 list[(x,y)]（含首尾），无解返回 None。"""
        s = self.to_grid(*start_xy)
        g = self.to_grid(*goal_xy)
        if not self._in_bounds(*s) or not self._in_bounds(*g):
            return None
        if grid[s[1], s[0]] or grid[g[1], g[0]]:             # 起终点被占据（目标圆在上游已放开）
            return None

        def h(cx, cy):
            return np.hypot(cx - g[0], cy - g[1])            # 欧氏距离启发（8 连通下可采纳）

        open_set = [(h(*s), 0, s)]                           # (f, g, node)；g 作 tie-break
        came = {s: None}                                     # 回溯父节点
        gcost = {s: 0.0}
        goal_reached = None
        while open_set:
            _, _, cur = heapq.heappop(open_set)
            if cur == g:
                goal_reached = cur
                break
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]:   # 8 连通邻域
                nb = (cur[0] + dx, cur[1] + dy)
                if not self._in_bounds(*nb) or grid[nb[1], nb[0]]:
                    continue
                step = np.hypot(dx, dy)                      # 直线/对角步长
                ng = gcost[cur] + step
                if nb not in gcost or ng < gcost[nb]:        # 首次到达或更优
                    gcost[nb] = ng
                    came[nb] = cur
                    heapq.heappush(open_set, (ng + h(*nb), ng, nb))
        if goal_reached is None:
            return None
        path = []                                            # 回溯到起点
        cur = goal_reached
        while cur is not None:
            path.append(self.to_world(*cur))
            cur = came[cur]
        path.reverse()
        return path


def resample_path(path, spacing=0.3):
    """把 A* 折线按弧长 spacing 重采样，返回 [(x, y, yaw)]，yaw=切线方向。

    spacing 可以是常量，或 callable(remaining_arc)->float（弧长到终点剩余量决定间距，用于末端加密）。
    """
    if len(path) < 2:
        return []
    pts = [np.array(p) for p in path]
    cum = [0.0]                                              # 折线累计弧长
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + float(np.linalg.norm(b - a)))
    total = cum[-1]
    out = []
    s = 0.0
    while s <= total + 1e-9:
        step = spacing(total - s) if callable(spacing) else spacing
        step = max(step, 1e-3)                               # 防 0 步长死循环
        idx = 0                                              # 定位 s 所在折线段
        while idx < len(cum) - 2 and cum[idx + 1] < s:
            idx += 1
        t = (s - cum[idx]) / max(cum[idx + 1] - cum[idx], 1e-9)   # 段内插值比例
        p = pts[idx] + t * (pts[idx + 1] - pts[idx])
        yaw = np.arctan2(pts[idx + 1][1] - pts[idx][1], pts[idx + 1][0] - pts[idx][0])   # 切线方向
        out.append((float(p[0]), float(p[1]), float(yaw)))
        s += step
    return out
