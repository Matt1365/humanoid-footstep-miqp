import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fsplan import SteppingStone, Terrain, plan_footsteps_3d  # noqa: E402
from fsplan.humanoid import G1_SOLE  # noqa: E402
from fsplan.walking3d import walking_motion_3d  # noqa: E402


def test_stairs_plan_respects_heights_and_soles():
    ter = Terrain.stairs()
    p = plan_footsteps_3d(ter, 16, G1_SOLE, time_limit=120)
    assert np.all(np.abs(p.left[:, 2] - p.right[:, 2]) <= 0.12 + 1e-6)
    for arr, yaw in ((p.left, p.yaw_left), (p.right, p.yaw_right)):
        for x, th in zip(arr, yaw):
            assert ter.support_fraction_rotated(x, th, G1_SOLE) > 0.999
    # the foot height is the height of the stone it stands on
    for arr, st in ((p.left, p.stone_left), (p.right, p.stone_right)):
        assert np.allclose(arr[:, 2], [ter[i].z for i in st])


def test_yaw_on_open_ground_reaches_the_goal_heading():
    ter = Terrain([SteppingStone([0.5, 0.0], 2.0, 1.2, "initial"), SteppingStone([1.0, 1.2], 1.2, 1.2, "goal")])
    p = plan_footsteps_3d(ter, 8, G1_SOLE, yaw_range=(-0.2, np.pi / 2 + 0.2), n_yaw=4, goal_yaw=np.pi / 2,
                          time_limit=120)
    assert np.isclose(p.yaw_left[-1], np.pi / 2) and np.isclose(p.yaw_right[-1], np.pi / 2)
    assert np.all(np.abs(np.diff(p.yaw_left)) <= 0.45 + 1e-6)
    for arr, yaw in ((p.left, p.yaw_left), (p.right, p.yaw_right)):
        for x, th in zip(arr, yaw):
            assert ter.support_fraction_rotated(x, th, G1_SOLE) > 0.999


def test_swing_foot_clears_the_bar():
    ter = Terrain.hurdle()
    p = plan_footsteps_3d(ter, 10, G1_SOLE, time_limit=120)
    m = walking_motion_3d(p, ter, G1_SOLE)
    clr = m.clearance[np.isfinite(m.clearance)]
    assert clr.min() >= 0.05 - 1e-6
