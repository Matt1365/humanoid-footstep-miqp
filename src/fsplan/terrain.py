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

    def __init__(self, stones, start="initial", goal="goal", obstacles=None):
        self.stones = list(stones)
        self.start_name, self.goal_name = start, goal
        # obstacles: boxes the feet may not stand on but must clear, (center xy, size xy, top z)
        self.obstacles = list(obstacles or [])

    def height_at(self, p):
        """Top height of whatever is under the point p (stones and obstacles), or None."""
        best = None
        for st in self.stones:
            if np.all(st.lower <= p) and np.all(p <= st.upper):
                best = st.z if best is None else max(best, st.z)
        for c, size, ztop in self.obstacles:
            if np.all(np.abs(np.asarray(p) - c) <= np.asarray(size) / 2):
                best = ztop if best is None else max(best, ztop)
        return best

    # ---------------------------------------------------------------- stage 3 terrains
    @classmethod
    def height_bridge(cls, heights=(0.05, 0.10, 0.03, 0.07), lateral_z=0.0):
        """G1 course with the bridge stones at different heights."""
        t = cls.g1_course([1] * len(heights))
        for st, z in zip([s for s in t.stones if s.name.startswith("bridge")], heights):
            st.z = float(z)
        t.by_name("lateral").z = float(lateral_z)
        return t

    @classmethod
    def stairs(cls, n_up=3, n_down=3, rise=0.07, tread=0.30, width=0.70, platform=0.6, landing=0.6):
        """Platform, n_up steps up, a landing, n_down steps down, goal platform."""
        stones = [SteppingStone([0.0, 0.0], platform, width, "initial")]
        x = platform / 2
        for i in range(n_up):
            stones.append(SteppingStone([x + tread / 2, 0.0], tread, width, f"up_{i}"))
            stones[-1].z = rise * (i + 1)
            x += tread
        stones.append(SteppingStone([x + landing / 2, 0.0], landing, width, "landing"))
        stones[-1].z = rise * n_up
        x += landing
        for i in range(n_down):
            stones.append(SteppingStone([x + tread / 2, 0.0], tread, width, f"down_{i}"))
            stones[-1].z = rise * (n_up - i - 1)
            x += tread
        stones[-1].z = max(stones[-1].z, 0.0)
        stones.append(SteppingStone([x + platform / 2, 0.0], platform, width, "goal"))
        return cls(stones)

    @classmethod
    def turn(cls, radius=1.2, n=3, stone=0.36, platform=0.6):
        """Quarter-circle course to the left: the stones lie on an arc of the given radius,
        and the goal platform is reached facing +y, so the robot has to turn by 90 degrees."""
        stones = [SteppingStone([-0.2, 0.0], platform, platform, "initial")]
        for i in range(n):
            ph = (i + 1) * np.pi / 2 / (n + 1)
            stones.append(SteppingStone([radius * np.sin(ph), radius * (1 - np.cos(ph))], stone, stone, f"arc_{i}"))
        stones.append(SteppingStone([radius + 0.05, radius + 0.25], platform, platform, "goal"))
        return cls(stones)

    @classmethod
    def slalom(cls, offsets=(0.15, 0.4, 0.4, 0.15), pitch=0.42, stone=(0.36, 0.5), platform=0.6):
        """S-shaped course: the stones swing to the left and back to the right, so the robot
        has to turn left and then right while it walks forward."""
        stones = [SteppingStone([0.0, 0.0], platform, platform, "initial")]
        x = platform / 2 + 0.06 + stone[0] / 2
        for i, y in enumerate(offsets):
            stones.append(SteppingStone([x + i * pitch, y], stone[0], stone[1], f"slalom_{i}"))
        stones.append(SteppingStone([x + (len(offsets) - 1) * pitch + stone[0] / 2 + 0.06 + platform / 2, 0.0],
                                    platform, platform, "goal"))
        return cls(stones)

    @classmethod
    def hurdle(cls, before=1.2, after=1.2, bar=0.06, bar_h=0.10, width=0.7):
        """Flat ground with a bar across the path that the robot must step over."""
        a = SteppingStone([before / 2 - 0.3, 0.0], before, width, "initial")
        x_bar = a.upper[0] + bar / 2
        b = SteppingStone([a.upper[0] + bar + after / 2, 0.0], after, width, "ground_b")
        g = SteppingStone([b.upper[0] + 0.3, 0.0], 0.6, width, "goal")
        g.center = g.center  # goal is a separate stone at the end of the ground
        return cls([a, b, g], obstacles=[(np.array([x_bar, 0.0]), np.array([bar, width]), bar_h)])

    @classmethod
    def random_heights(cls, n_stones=10, length=1.4, width=0.9, seed=3, zmax=0.10, platform=0.6):
        """Random stepping stones at random heights between two platforms."""
        rng = np.random.default_rng(seed)
        stones = [SteppingStone([0.0, 0.0], platform, platform, "initial")]
        x0 = platform / 2 + 0.05
        placed = []
        tries = 0
        while len(placed) < n_stones and tries < 5000:
            tries += 1
            w, h = rng.uniform(0.24, 0.34), rng.uniform(0.24, 0.34)
            c = np.array([rng.uniform(x0 + w / 2, x0 + length - w / 2), rng.uniform(-width / 2, width / 2)])
            lo, hi = c - [w / 2 + 0.04, h / 2 + 0.04], c + [w / 2 + 0.04, h / 2 + 0.04]
            if any(np.all(hi > p.lower) and np.all(lo < p.upper) for p in placed):
                continue
            st = SteppingStone(c, w, h, f"stone_{len(placed)}")
            st.z = float(np.round(rng.uniform(0.0, zmax), 3))
            placed.append(st)
        stones += sorted(placed, key=lambda s: s.center[0])
        stones.append(SteppingStone([x0 + length + 0.05 + platform / 2, 0.0], platform, platform, "goal"))
        return cls(stones)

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

    def support_fraction_rotated(self, p, yaw, sole, n=(24, 10)):
        """Share of a turned sole that lies on a stone, by sampling the sole on a grid."""
        xb, xf, hw = sole
        u = np.linspace(-xb, xf, n[0]); v = np.linspace(-hw, hw, n[1])
        U, V = np.meshgrid(u, v)
        c, s_ = np.cos(yaw), np.sin(yaw)
        X = p[0] + c * U - s_ * V; Y = p[1] + s_ * U + c * V
        pts = np.column_stack([X.ravel(), Y.ravel()])
        on = np.zeros(len(pts), bool)
        for st in self.stones:
            on |= np.all((pts >= st.lower - 1e-6) & (pts <= st.upper + 1e-6), axis=1)
        return float(on.mean())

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
