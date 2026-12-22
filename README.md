# Footstep planning on stepping stones and whole-body walking of a humanoid

Footstep planning for a legged robot as a mixed-integer quadratic program (MIQP), solved to global
optimality with branch and bound, and turned into a full walking motion of a Unitree G1 humanoid model in
MuJoCo: ZMP reference, centre-of-mass trajectory from the linear inverted pendulum, swing-foot paths and
joint angles from inverse kinematics.

![G1 walking the plan of terrain B](media/g1_walk_terrain_B.gif)

The full report (31 pages, theory, literature, results) is in
[report/footstep_planning_report.pdf](report/footstep_planning_report.pdf).

## What the project does

1. Plans footsteps on a stepping-stone course with binary variables that assign every foot to one stone
   (big-M formulation) and continuous foot positions, after Deits and Tedrake (2014).
2. Studies the planner: step span, solve time against horizon, the one-stone-per-foot constraint and the
   big-M constant.
3. Shows that the usual square reach model lets the feet cross, which a biped cannot walk, and replaces it
   with a stance-width band.
4. Builds the walking motion and solves the inverse kinematics of the 35-DoF G1, then checks foot placement,
   foot tilt against the ankle limits, the ZMP against the stance foot, and the multibody CoM against the
   pendulum.

## Main results

| Case | Route | Cost (m²) | Solve time (s) | Stances with left foot not left of right |
|---|---|---|---|---|
| Course, terrain A (full bridge) | bridge | 4.16 | 1.1 | 0 |
| Course, terrain B (last stone missing) | lateral stone | 5.67 | 1.1 | 5 |
| Robot scale, square reach, B | lateral stone | 1.66 | 6.9 | 6 |
| Robot scale, stance-width band, B | bridge, lateral, bridge | 1.37 | 2.3 | 0 |

- The bridge needs a step span of at least 0.60 m; at 0.55 m the plan detours, below that no plan exists.
- On terrain B the solve time grows by a factor of 2.2 to 2.8 per added step (40 s at 12 steps).
- Without the sum-to-one constraint, two footholds end in the gap. A big-M constant 100 times larger
  than needed makes branch and bound fail.
- Walking the band plans, the G1 keeps foot position errors below 0.3 mm, the ZMP stays within 1 mm of
  the stance foot centre in single support, and the CoM of the full model follows the pendulum to within
  0.1 mm.

| Plans on the reference course | Square reach against stance-width band |
|---|---|
| ![](figures/plans_course.png) | ![](figures/plans_robot_reach_models.png) |

| Walking motion, terrain B | Solve time against problem size |
|---|---|
| ![](figures/walking_B.png) | ![](figures/solve_time_scaling.png) |

![G1 walking terrain A at two instants](media/g1_overview_terrain_A.png)

## Formulation

For steps t = 0..N, left and right foot positions p_L[t], p_R[t] and binaries d[t, i] (foot on stone i):

```
min   sum_t |p_L[t+1] - p_L[t]|^2 + |p_R[t+1] - p_R[t]|^2
s.t.  start and goal stances fixed
      |p_L,x - p_R,x| <= s/2,  w_min <= p_L,y - p_R,y <= w_max      (reach, stance-width band)
      one foot moves per step, feet alternate (binary f: left first)
      sum_i d[t, i] = 1                                              (one stone per foot)
      A_i p[t] <= b_i + (1 - d[t, i]) M                              (big-M)
```

M is computed per constraint row from the terrain bounding box, which is the smallest valid value.

## Repository

```
src/fsplan/        terrain.py, planner.py (MIQP), walking.py (LIPM, ZMP, swing), humanoid.py (G1 scene, IK)
scripts/           run_experiments.py, render_walk.py, make_figures.py
tests/             pytest tests of planner and walking motion
results/           plans, experiments and walking data (JSON, NPZ)
figures/, media/   figures, MP4 and GIF of the G1
report/            report PDF and the scripts that build it
third_party/       Unitree G1 model (MuJoCo Menagerie, BSD-3-Clause)
```

## Run

```
pip install -r requirements.txt
python scripts/run_experiments.py               # about 5 min
MUJOCO_GL=egl python scripts/render_walk.py     # about 8 min, MUJOCO_GL=glfw on a desktop
python scripts/make_figures.py
pytest -q
```

Tools: Drake (MathematicalProgram, MixedIntegerBranchAndBound with OSQP), MuJoCo, NumPy, SciPy,
Matplotlib.

## Next steps

- Dynamic simulation with a whole-body controller and contact forces
- Convex hull formulation compared with big-M
- Random stone fields and stones at different heights
- Foot yaw with piecewise-linear sine and cosine, so the robot can turn

## References

- R. Deits, R. Tedrake, Footstep planning on uneven terrain with mixed-integer convex optimization,
  IEEE-RAS Humanoids 2014. doi:10.1109/HUMANOIDS.2014.7041373
- S. Kajita et al., Biped walking pattern generation by using preview control of zero-moment point,
  ICRA 2003. doi:10.1109/ROBOT.2003.1241826
- E. Todorov, T. Erez, Y. Tassa, MuJoCo: a physics engine for model-based control, IROS 2012.
  doi:10.1109/IROS.2012.6386109

## Licence

MIT for the code in this repository, see LICENSE. The G1 model keeps its own BSD-3-Clause licence, see NOTICE.

Mahdi Asqarian, Bremen
