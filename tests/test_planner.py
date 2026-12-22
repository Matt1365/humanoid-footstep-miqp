import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fsplan import Terrain, plan_footsteps  # noqa: E402
from fsplan.walking import Gait, walking_motion, zmp_tracking  # noqa: E402


@pytest.fixture(scope="module")
def plan_a():
    ter = Terrain.bridge([1, 1, 1, 1])
    return ter, plan_footsteps(ter, 8, 0.8)


@pytest.fixture(scope="module")
def plan_b():
    ter = Terrain.bridge([1, 1, 1, 0])
    return ter, plan_footsteps(ter, 8, 0.8)


def test_terrain_halfspaces():
    ter = Terrain.bridge([1, 0, 1])
    for s in ter.stones:
        assert s.contains(s.center)
        assert not s.contains(s.upper + 1e-3)
    assert len(ter) == 2 + 2 + 1


def test_big_m_is_sufficient():
    ter = Terrain.bridge([1, 1, 1, 0])
    M = ter.big_m()
    lo, hi = ter.bounds()
    for x in np.random.default_rng(0).uniform(lo, hi, size=(200, 2)):
        for s in ter.stones:
            assert np.all(s.A @ x <= s.b + M + 1e-9)


def test_full_bridge_goes_straight(plan_a):
    ter, p = plan_a
    assert all(n.startswith("bridge") for n in p.route(ter) if n not in ("initial", "goal"))
    assert np.isclose(p.cost, 4.159, atol=0.01)


def test_missing_stone_forces_detour(plan_b):
    ter, p = plan_b
    assert "lateral" in p.route(ter)
    assert p.cost > 5.0


@pytest.mark.parametrize("which", ["plan_a", "plan_b"])
def test_feet_on_stones_and_reach(which, request):
    ter, p = request.getfixturevalue(which)
    for arr, st in ((p.left, p.stone_left), (p.right, p.stone_right)):
        for x, i in zip(arr, st):
            assert ter[i].contains(x, tol=1e-3)
    assert np.all(np.abs(p.left - p.right) <= 0.4 + 1e-3)
    # only one foot moves per step, and the feet alternate
    for t in range(p.n_steps):
        moving = p.moving_foot(t)
        still = p.right if moving == "L" else p.left
        assert np.linalg.norm(still[t + 1] - still[t]) < 1e-3


def test_width_band_prevents_crossing():
    ter = Terrain.bridge([1, 1, 1, 0], scale=0.6)
    p = plan_footsteps(ter, 10, 0.48, 0.2, min_width=0.12, max_width=0.36)
    dy = p.left[:, 1] - p.right[:, 1]
    assert dy.min() >= 0.12 - 1e-3 and dy.max() <= 0.36 + 1e-3


def test_zmp_tracking_follows_reference():
    dt = 0.01
    t = np.arange(0, 6, dt)
    s = np.clip((t - 1) / 0.3, 0, 1)
    ref = 0.1 * s ** 3 * (10 - 15 * s + 6 * s ** 2)
    x, p = zmp_tracking(ref, 0.66, dt)
    assert np.abs(p - ref).max() < 5e-3
    assert abs(x[-1] - 0.1) < 1e-3


def test_walking_motion_ends_at_goal(plan_a):
    ter, p = plan_a
    m = walking_motion(p, Gait(dt=0.02))
    assert np.allclose(m.foot_L[-1, :2], p.left[-1], atol=2e-3)
    assert np.allclose(m.foot_R[-1, :2], p.right[-1], atol=2e-3)
    assert np.linalg.norm(m.com[-1] - (p.left[-1] + p.right[-1]) / 2) < 0.02


def test_sole_constraint_keeps_whole_sole_on_stones():
    from fsplan.humanoid import G1_SOLE
    ter = Terrain.g1_course([1, 1, 1, 1])
    p = plan_footsteps(ter, 12, 0.64, 0.2, min_width=0.12, max_width=0.36, sole=G1_SOLE, solver="clarabel")
    for x in np.vstack([p.left, p.right]):
        assert ter.support_fraction(x, G1_SOLE) > 0.999


def test_support_fraction():
    ter = Terrain.g1_course([1, 1, 1, 1])
    sole = (0.06, 0.13, 0.035)
    assert np.isclose(ter.support_fraction([0.0, 0.0], sole), 1.0)
    # foot point on the front edge of the platform: only the 6 cm behind it are supported
    assert np.isclose(ter.support_fraction([0.3, 0.2], sole), 0.06 / 0.19)
