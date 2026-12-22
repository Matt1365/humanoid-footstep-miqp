# Footstep planning on stepping stones and whole-body walking of a humanoid

Footstep planning for a legged robot as a mixed-integer quadratic program (MIQP), solved to global
optimality with branch and bound, and turned into a full walking motion of a Unitree G1 humanoid model in
MuJoCo: ZMP reference, centre-of-mass trajectory from the linear inverted pendulum, swing-foot paths and
joint angles from inverse kinematics.

![G1 walking the plan of terrain B](media/g1_walk_terrain_B.gif)

The full report (46 pages, theory, literature, results) is in
[report/footstep_planning_report.pdf](report/footstep_planning_report.pdf).

## What the project does

1. Plans footsteps on a stepping-stone course with binary variables that assign every foot to one stone
   (big-M formulation) and continuous foot positions, after Deits and Tedrake (2014).
2. Studies the planner: step span, solve time against horizon, the one-stone-per-foot constraint and the
   big-M constant.
3. Shows that the usual square reach model lets the feet cross, which a biped cannot walk, and replaces it
   with a stance-width band.
4. Constrains the whole sole of the G1 foot, not only a foot point, to the stones, on a course sized
   for the G1 (stage 2).
5. Builds the walking motion and solves the inverse kinematics of the 35-DoF G1, then checks foot placement,
   foot tilt against the ankle limits, the ZMP against the stance foot, and the multibody CoM against the
   pendulum.

## Stages

The project grows in stages, each a separate commit:

| Stage | Content |
|---|---|
| 1 | MIQP planner with a point foot, planner study, stance-width band, LIPM walking and G1 inverse kinematics |
| 2 | Whole sole on the stone: sole constraint, course sized for the G1, sole support checked for every foothold |
| 3 | Stones at different heights, stairs, a bar to step over, a 90 degree turn, a slalom and a random field |
| 4 (next) | Dynamic simulation in MuJoCo with a whole-body controller and push tests |

## Stage 3: heights, stairs, obstacles and turns

![G1 on the stairs](media/stage3_stairs.gif)

The planner is extended while it stays a mixed-integer quadratic program:

- Heights: the height of a foothold is z = sum_i d_i z_i, linear in the stone binaries, with a step-height
  limit of 12 cm between the feet.
- Foot yaw: cos and sin of the yaw are interpolated piecewise linearly with one binary per segment. The sole
  corners p + R(yaw) c_k are linear in (p, cos, sin), so the turned sole stays on the stone with linear
  constraints; the corners are enlarged by 1/cos(half segment) because the chords lie inside the unit circle.
- Reach: the right foot lies in two discs fixed to the left foot frame. A rotated box would need
  R(yaw)^T (p_R - p_L), which is bilinear; a disc only needs R(yaw) d, which is linear. The discs shrink with the
  height difference of the feet.
- Solver: SCIP (branch and cut). Drake's branch and bound ran out of memory on the same problems.

The walking motion follows the terrain: the CoM height is referred to the lower support, the trailing heel may
lift (toe pivot), the swing foot lifts, moves and sets down and clears every edge and the bar by at least 5 cm.

| Turn by 90 degrees | Step over a 10 cm bar |
|---|---|
| ![](media/stage3_turn.gif) | ![](media/stage3_hurdle.gif) |

![Stage 3 plans](figures/stage3_plans.png)

![Foot paths from the side](figures/stage3_profiles.png)

## Stage 2: the whole sole on the stone

With a point foot the optimiser puts the foot point right at the stone edge, because short steps are
cheap. Measured with the real G1 sole (about 0.18 m x 0.06 m), 16 of 22 footholds of the stage 1 plans
were only partly supported, the worst with 18 % of the sole on the stone.

Stage 2 constrains every corner of the sole to the selected stone. For row r of stone i this is one linear
inequality with the support function of the sole, so the problem stays an MIQP:

```
A_i,r p + h_i,r <= b_i,r + (1 - d[t, i]) M_r,     h_i,r = max over sole corners c_k of A_i,r c_k
```

The course is rebuilt at G1 size (bridge stones 0.26 m x 0.30 m), M is enlarged by the sole offset, and
the relaxations are solved with Clarabel instead of OSQP, whose tolerance left soles a few millimetres
over the edge.

| Plan | Soles partly off a stone | Lowest support |
|---|---|---|
| Stage 1, terrain A / B | 16 of 22 / 14 of 22 | 18 % / 18 % |
| Point foot on the G1 course, A / B | 20 of 26 / 24 of 34 | 34 % / 16 % |
| Sole constraint, A / B | 0 of 26 / 0 of 34 | 100 % / 100 % |

| Soles: point foot against sole constraint | Sole support of every foothold |
|---|---|
| ![](figures/phase2_soles_on_g1_course.png) | ![](figures/phase2_support_fraction.png) |

The report (chapter 6.5) compares every error and quality measure of stage 1 and stage 2 and explains
the causes.

## Stage 1 results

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
- Walking the stage 2 plans, the G1 keeps foot position errors of about 1 mm or less, the ZMP stays
  within a few millimetres of the stance foot in single support, and the CoM of the full model follows the
  pendulum to within 0.1 mm.

| Plans on the reference course | Square reach against stance-width band |
|---|---|
| ![](figures/plans_course.png) | ![](figures/plans_robot_reach_models.png) |

| Walking motion, terrain B (stage 2 plan) | Solve time against problem size |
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
src/fsplan/        terrain.py, planner.py (MIQP, stages 1-2), planner3d.py (heights, yaw, SCIP), walking.py,
                   walking3d.py (terrain-following walk), humanoid.py (G1 scene, IK)
scripts/           run_experiments.py, run_phase2.py, run_phase3.py, render_walk.py, render_walk3.py,
                   make_figures.py, make_figures3.py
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
python scripts/run_phase2.py                    # about 2 min
python scripts/run_phase3.py                    # about 30 min (includes a 20 min yaw run)
MUJOCO_GL=egl python scripts/render_walk3.py    # about 25 min
python scripts/make_figures3.py
MUJOCO_GL=egl python scripts/render_walk.py     # about 8 min, MUJOCO_GL=glfw on a desktop
python scripts/make_figures.py
pytest -q
```

Tools: Drake (MathematicalProgram, MixedIntegerBranchAndBound with OSQP and Clarabel), SCIP, MuJoCo, NumPy, SciPy,
Matplotlib.

## Later stages

- Turned stones and a combined course
- Convex hull formulation compared with big-M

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
