"""Stepping-stone terrains.

Every stone is an axis-aligned rectangle in the ground plane, stored with its
halfspace form {x : A x <= b}.  The benchmark terrain follows the stepping-stone
course of Deits and Tedrake (2014): an initial and a goal platform, a bridge of
narrow stones between them (any of which may be missing) and a wide lateral
detour along the top.  All lengths scale with ``scale``; the lateral distance
between the feet is a separate parameter because it is set by the robot's hips.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SteppingStone:
    center: np.ndarray
    width: float
    height: float
    name: str = ""
    z: float = 0.0                      # top surface height (used for 3D terrains)
    A: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float)
        half = np.array([self.width, self.height]) / 2
        self.A = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        self.b = np.concatenate([half, half]) + self.A @ self.center

    @property
    def lower(self):
        return self.center - np.array([self.width, self.height]) / 2

    @property
    def upper(self):
        return self.center + np.array([self.width, self.height]) / 2

    def contains(self, p, tol=1e-6):
        return bool(np.all(self.A @ np.asarray(p, float) <= self.b + tol))


class Terrain:
    """A list of stepping stones with named start and goal stones."""

    def __init__(self, stones, start="initial", goal="goal"):
        self.stones = list(stones)
        self.start_name, self.goal_name = start, goal

    @classmethod
    def bridge(cls, bridge, scale=1.0):
        """Benchmark course: ``bridge`` lists which of the bridge stones exist."""
        bridge = [bool(v) for v in bridge]
        s = scale
        stones = [SteppingStone([0.0, 0.0], 1.0 * s, 1.0 * s, "initial")]
        w = 0.2 * s
        first = stones[0].center + np.array([0.5 * s + 1.5 * w, -0.5 * s + 0.25 * s])
        for i in np.flatnonzero(bridge):
            stones.append(SteppingStone(first + np.array([2 * w * i, 0.0]), w, 0.5 * s, f"bridge_{i}"))
        goal_c = stones[0].center + np.array([1.0 * s + (2 * len(bridge) + 1) * w, 0.0])
        stones.append(SteppingStone(goal_c, 1.0 * s, 1.0 * s, "goal"))
        h, clear = 0.4 * s, 0.1 * s
        c2g = goal_c - stones[0].center
        lat_c = stones[0].center + c2g / 2 + np.array([0.0, (1.0 * s + h) / 2 + clear])
        stones.append(SteppingStone(lat_c, 1.0 * s + c2g[0], h, "lateral"))
        return cls(stones)

    @classmethod
    def g1_course(cls, bridge, stone_len=0.26, stone_w=0.30, gap=0.08, platform=0.6, clear=0.06,
                  lateral_w=0.30):
        """Stepping-stone course sized for the Unitree G1 foot (sole about 0.18 m x 0.07 m).

        Same layout as ``bridge``: initial and goal platforms, a bridge of stones in the
        lower half and a lateral detour along the top, but every stone is long enough
        that the whole sole fits on it.
        """
        bridge = [bool(v) for v in bridge]
        P = platform
        stones = [SteppingStone([0.0, 0.0], P, P, "initial")]
        pitch = stone_len + gap
        x0 = P / 2 + gap + stone_len / 2
        for i in np.flatnonzero(bridge):
            stones.append(SteppingStone([x0 + i * pitch, -stone_w / 2], stone_len, stone_w, f"bridge_{i}"))
        goal_x = P / 2 + gap + len(bridge) * pitch + P / 2
        stones.append(SteppingStone([goal_x, 0.0], P, P, "goal"))
        lat_y = P / 2 + clear + lateral_w / 2
        stones.append(SteppingStone([goal_x / 2, lat_y], goal_x + P, lateral_w, "lateral"))
        return cls(stones)

    def support_fraction(self, p, sole):
        """Share of the sole rectangle (x_back, x_front, half_width around the foot
        point p) that lies on a stone; stones do not overlap."""
        xb, xf, hw = sole
        lo = np.array([p[0] - xb, p[1] - hw]); hi = np.array([p[0] + xf, p[1] + hw])
        area = 0.0
        for st in self.stones:
            d = np.minimum(hi, st.upper) - np.maximum(lo, st.lower)
            if np.all(d > 0):
                area += d[0] * d[1]
        return area / ((xb + xf) * 2 * hw)

    @classmethod
    def random_field(cls, n_stones, length, width, stone_size=(0.18, 0.3), seed=0,
                     platform=0.6, heights=0.0):
        """Random stepping-stone field between two platforms (for extensions)."""
        rng = np.random.default_rng(seed)
        stones = [SteppingStone([0.0, 0.0], platform, platform, "initial")]
        x0, x1 = platform / 2 + 0.05, length - platform / 2 - 0.05
        for i in range(n_stones):
            c = [rng.uniform(x0, x1), rng.uniform(-width / 2, width / 2)]
            sx, sy = rng.uniform(*stone_size, size=2)
            z = rng.uniform(0, heights) if heights else 0.0
            stones.append(SteppingStone(c, sx, sy, f"stone_{i}", z=z))
        stones.append(SteppingStone([length, 0.0], platform, platform, "goal"))
        return cls(stones)

    def __len__(self):
        return len(self.stones)

    def __getitem__(self, i):
        return self.stones[i]

    def by_name(self, name):
        for s in self.stones:
            if s.name == name:
                return s
        raise KeyError(name)

    @property
    def start(self):
        return self.by_name(self.start_name)

    @property
    def goal(self):
        return self.by_name(self.goal_name)

    def bounds(self):
        lo = np.min([s.lower for s in self.stones], axis=0)
        hi = np.max([s.upper for s in self.stones], axis=0)
        return lo, hi

    def big_m(self):
        """Smallest M that leaves an unselected stone's constraints inactive for any
        point of the terrain's bounding box: M_k = max over the box of a_k x - b_k."""
        lo, hi = self.bounds()
        corners = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
        m = np.zeros(4)
        for s in self.stones:
            m = np.maximum(m, np.max(corners @ s.A.T - s.b, axis=0))
        return m
