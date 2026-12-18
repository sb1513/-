"""跨本体策略迁移仿真环境（轻量数字孪生）。

三种本体共享同一套观察空间与 5 个动作索引，但动力学、动作语义与物理约束不同：
  - wheeled   四轮小车：差速转向（left/right 原地旋转），存在打滑隐藏物理
  - bike      两轮平衡车：前进/转向会累积"倾斜度 lean"，超过阈值即摔倒失败，需周期性 wait 回正
  - quadruped 六足机器人：全向本体（left/right 直接横向平移），无转向
观察（29 维）：
  - 5x5 本体坐标系障碍物占据栅格（25）
  - 目标在体坐标系下的相对偏移 (forward, right)（2）
  - 归一化欧氏距离（1）
  - 归一化倾斜度 lean（1，仅 bike 非零，使策略能感知平衡状态）
"""
import numpy as np

ACTIONS = ["forward", "backward", "left", "right", "wait"]
N_ACTIONS = 5
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # N, E, S, W
PATCH_R = 2
OBS_DIM = (2 * PATCH_R + 1) ** 2 + 4

MAP = [
    "#########",
    "#S......#",
    "#.#.##..#",
    "#.#.....#",
    "#.##.#..#",
    "#....#..#",
    "#.#..#..#",
    "#...#..G#",
    "#########",
]
SIZE = len(MAP)

EMBODIMENTS = {
    "wheeled": dict(kind="differential", slip=0.08, view_noise=0.0, budget=120, max_lean=None),
    "bike": dict(kind="balancing", slip=0.05, view_noise=0.05, budget=180, max_lean=0.9),
    "quadruped": dict(kind="holonomic", slip=0.00, view_noise=0.10, budget=120, max_lean=None),
}


def _parse_map():
    walls = np.zeros((SIZE, SIZE), dtype=np.float32)
    start = goal = None
    for y, row in enumerate(MAP):
        if len(row) != SIZE:
            raise ValueError(f"MAP 行长度错误: row {y} = {len(row)}")
        for x, ch in enumerate(row):
            if ch == "#":
                walls[y, x] = 1.0
            elif ch == "S":
                start = (x, y)
            elif ch == "G":
                goal = (x, y)
    return walls, start, goal


WALLS, START, GOAL = _parse_map()


class EmbodimentEnv:
    def __init__(self, embodiment="wheeled", seed=0, slip_scale=1.0, random_start=False):
        if embodiment not in EMBODIMENTS:
            raise ValueError(f"unknown embodiment: {embodiment}")
        self.embodiment = embodiment
        self.cfg = EMBODIMENTS[embodiment]
        self.walls = WALLS.copy()
        self.rng = np.random.default_rng(seed)
        self.slip_scale = float(slip_scale)
        self.random_start = random_start
        self.free_cells = np.argwhere(self.walls < 0.5)
        self.reset()

    # ---------- core ----------
    def reset(self):
        self.steps = 0
        self.lean = 0.0
        self.fell = False
        if self.random_start:
            idx = self.rng.integers(len(self.free_cells))
            y, x = self.free_cells[idx]
            if (x, y) == GOAL:
                x, y = START
            self.x, self.y = int(x), int(y)
        else:
            self.x, self.y = START
        self.heading = 0
        return self._obs()

    def _wall(self, x, y):
        return not (0 <= x < SIZE and 0 <= y < SIZE) or self.walls[y, x] > 0.5

    def _dist(self, x, y):
        return float(np.hypot(x - GOAL[0], y - GOAL[1]))

    def _obs(self):
        f = DIRS[self.heading]
        r = (-f[1], f[0])
        patch = np.zeros((2 * PATCH_R + 1, 2 * PATCH_R + 1), dtype=np.float32)
        for i in range(-PATCH_R, PATCH_R + 1):
            for j in range(-PATCH_R, PATCH_R + 1):
                wx = self.x + i * f[0] + j * r[0]
                wy = self.y + i * f[1] + j * r[1]
                patch[i + PATCH_R, j + PATCH_R] = 1.0 if self._wall(wx, wy) else 0.0
        dx = GOAL[0] - self.x
        dy = GOAL[1] - self.y
        df = (dx * f[0] + dy * f[1]) / SIZE
        dr = (dx * r[0] + dy * r[1]) / SIZE
        n = self.cfg["view_noise"]
        if n > 0:
            noise = self.rng.normal(0.0, n, size=2)
            df += noise[0]
            dr += noise[1]
        dist = np.hypot(dx, dy) / SIZE
        max_lean = self.cfg.get("max_lean")
        lean_norm = float(self.lean) / max_lean if max_lean else 0.0
        return np.concatenate([patch.ravel(), np.array([df, dr, dist, lean_norm], dtype=np.float32)]).astype(np.float32)

    def _move(self, dx, dy):
        """尝试移动，返回是否发生碰撞。"""
        nx, ny = self.x + dx, self.y + dy
        if self._wall(nx, ny):
            return True
        self.x, self.y = nx, ny
        return False

    def step(self, action):
        action = int(action)
        if not (0 <= action < N_ACTIONS):
            raise ValueError(f"bad action {action}")
        self.steps += 1
        cfg = self.cfg
        kind = cfg["kind"]
        label = ACTIONS[action]
        prev_dist = self._dist(self.x, self.y)
        prev_lean = self.lean

        # 隐藏物理：按本体配置附带动作失败（打滑，意图位移被取消）
        slip_prob = cfg["slip"] * self.slip_scale
        slipped = self.rng.random() < slip_prob
        translational = label in ("forward", "backward") or kind == "holonomic"

        collided = False
        if slipped and translational:
            collided = True  # 打滑：本次位移未发生
        elif kind == "differential":
            if label == "forward":
                f = DIRS[self.heading]
                collided = self._move(f[0], f[1])
            elif label == "backward":
                f = DIRS[self.heading]
                collided = self._move(-f[0], -f[1])
            elif label == "left":
                self.heading = (self.heading - 1) % 4
            elif label == "right":
                self.heading = (self.heading + 1) % 4
            # wait: no-op
        elif kind == "balancing":
            if label == "forward":
                f = DIRS[self.heading]
                collided = self._move(f[0], f[1])
                self.lean += 0.16
            elif label == "backward":
                f = DIRS[self.heading]
                collided = self._move(-f[0], -f[1])
                self.lean += 0.10
            elif label == "left":
                self.heading = (self.heading - 1) % 4
                self.lean += 0.10
            elif label == "right":
                self.heading = (self.heading + 1) % 4
                self.lean += 0.10
            else:  # wait 回正
                self.lean = max(0.0, self.lean - 0.30)
            if self.lean > cfg["max_lean"]:
                self.fell = True
        elif kind == "holonomic":
            f = DIRS[self.heading]
            r = (-f[1], f[0])
            if label == "forward":
                collided = self._move(f[0], f[1])
            elif label == "backward":
                collided = self._move(-f[0], -f[1])
            elif label == "left":
                collided = self._move(-r[0], -r[1])
            elif label == "right":
                collided = self._move(r[0], r[1])
            # wait: no-op

        new_dist = self._dist(self.x, self.y)
        reward = 0.12 * (prev_dist - new_dist) - 0.02
        if collided:
            reward -= 0.05
        # 平衡奖励塑形：bike 的 wait 回正获得正激励，接近摔倒时继续倾斜受惩罚
        if kind == "balancing" and prev_lean > 0.01:
            lean_delta = prev_lean - self.lean
            if lean_delta > 0:
                reward += min(0.08 * lean_delta, 0.04)
            if self.lean > cfg["max_lean"] * 0.6:
                reward -= 0.03
        # 第一刀：lean 极低时 wait 是空耗，轻量惩罚逼策略移动（减半+收紧阈值，避免误伤微调）
        if kind == "balancing" and label == "wait" and self.lean < cfg["max_lean"] * 0.15:
            reward -= 0.02
        done = False
        success = False
        if (self.x, self.y) == GOAL:
            reward += 2.0
            done = True
            success = True
        if self.fell:
            reward -= 1.0
            done = True
        if self.steps >= cfg["budget"]:
            # 第二刀：超时惩罚按剩余距离加权，离目标越远超时亏越多
            reward -= 0.5 + 1.5 * (new_dist / SIZE)
            done = True
        info = dict(success=success, fell=self.fell, collided=bool(collided), dist=new_dist, steps=self.steps)
        return self._obs(), float(reward), done, info


if __name__ == "__main__":
    for emb in EMBODIMENTS:
        e = EmbodimentEnv(emb, seed=1)
        o = e.reset()
        total = 0.0
        for t in range(20):
            o, r, d, info = e.step(e.rng.integers(N_ACTIONS))
            total += r
            if d:
                break
        print(emb, "obs", o.shape, "total_reward", round(total, 2), "steps", e.steps)
