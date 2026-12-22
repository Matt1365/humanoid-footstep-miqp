"""Build the report on footstep planning and humanoid walking: report/thesis/report.json for render_thesis.js.

Usage:
    python report/thesis/build_report.py
    node report/thesis/render_thesis.js report/thesis/report.json report/word/footstep_planning_report.docx
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
from core import Doc   # noqa: E402
from refs import REFS  # noqa: E402


def J(name):
    return json.load(open(os.path.join(RES, name)))


def zmp_in_foot(name):
    z = np.load(os.path.join(RES, f"walk_{name}.npz"))
    d = []
    for k, s in enumerate(z["support"]):
        if s in "LR":
            f = z["foot_L"] if s == "L" else z["foot_R"]
            d.append(np.abs(z["zmp"][k] - f[k, :2]))
    return np.array(d).max(axis=0)


def f2(x):
    return f"{x:.2f}"


def build(doc, P, E, W, P2):
    cA, cB = P["course_A"], P["course_B"]
    rA, rB = P["robot_A"], P["robot_B"]
    sA, sB = P["robot_square_A"], P["robot_square_B"]
    sw = E["step_span_sweep"]
    sc = E["scaling"]
    scB = {r["n_steps"]: r for r in sc if r["terrain"] == "B"}
    scA = {r["n_steps"]: r for r in sc if r["terrain"] == "A"}
    ns = E["no_sum_to_one"]
    bm = E["big_m"]
    wA, wB = W["A"], W["B"]
    zA, zB = zmp_in_foot("A"), zmp_in_foot("B")
    first_bridge = min(r["step_span"] for r in sw if r.get("uses_bridge"))
    first_feas = min(r["step_span"] for r in sw if r["feasible"])
    growth = [scB[n + 1]["solve_time_s"] / scB[n]["solve_time_s"] for n in range(8, 12)]

    # ------------------------------------------------------------------ 1
    doc.chapter("1 Introduction")
    doc.h2("1.1 Motivation")
    doc.p("A legged robot is useful where wheels are not: on stairs, on rubble, on stepping stones across a stream, "
          "on a construction site where only some surfaces are safe to stand on. On such terrain the question is no "
          "longer only how to move the body, but where each foot may be placed. A footstep planner answers that "
          "question before the walking controller starts, and every later layer of the locomotion system, the "
          "centre-of-mass trajectory, the swing-foot paths and the joint motion, is built on its output. If the "
          "planner places a foot on an edge or in a gap, no controller can recover the step.")
    doc.p("Footstep planning is hard because it mixes two kinds of decisions. The position of a foot is a "
          "continuous quantity, but the choice of the surface it stands on is discrete: the foot is either on stone "
          "3 or on stone 4, not in between. Search-based planners discretise the positions and search a graph of "
          "possible steps {R:chestnutt}. Deits and Tedrake {R:deits14} instead wrote the whole problem as a single "
          "mixed-integer convex program, in which binary variables select the surface of each step and the foot "
          "positions stay continuous. The problem can then be solved to global optimality with branch and bound, "
          "and the same formulation was later used on the Atlas humanoid {R:atlas}.")
    doc.p("Most published examples of this formulation stop at the footstep plan: a set of dots on a map. Whether "
          "the plan can actually be walked by a real humanoid, with its own hip width, leg length and joint limits, "
          "is usually left open. This project closes that gap. It implements the mixed-integer planner, studies its "
          "behaviour systematically, and then turns the plans into a complete walking motion of a Unitree G1 "
          "humanoid model in MuJoCo {R:mujoco, menagerie}, so that each plan is checked by the kinematics of a real "
          "robot.")
    doc.h2("1.2 Objectives")
    doc.numbered([
        "Implement the mixed-integer quadratic program (MIQP) of footstep planning on stepping stones with Drake "
        "{R:drake} and solve it to global optimality with branch and bound.",
        "Study the planner: the effect of the step length limit, the growth of the solve time with the planning "
        "horizon, the role of the one-stone-per-foot constraint and the sensitivity to the big-M constant.",
        "Show where the simple kinematic model of the planner is not valid for a biped, and replace it by a model "
        "that a humanoid can execute.",
        "Constrain the whole sole of the foot, not only a foot point, to the stones, on a course sized for the G1.",
        "Extend planner and walking to stones at different heights, stairs, an obstacle to step over, a turn and a "
        "slalom, with foot yaw, while the problem stays a mixed-integer quadratic program.",
        "Turn each plan into a walking motion: a zero-moment-point (ZMP) reference, a centre-of-mass trajectory from "
        "the linear inverted pendulum, swing-foot paths and the joint angles of the G1 from inverse kinematics.",
        "Check the motion quantitatively: foot placement error, foot orientation against the ankle limits, the "
        "centre of mass of the full multibody model against the pendulum model, and the ZMP against the support "
        "foot.",
    ])
    doc.h2("1.3 Contributions")
    doc.p("Beyond a reimplementation of the known formulation, the project adds the following:")
    doc.bullets([
        "A complete pipeline from the stepping-stone map to a rendered 3D walk of a 35 degree-of-freedom humanoid, "
        "with every stage checked by numbers, not only by eye.",
        "A comparison of two kinematic reach models. The symmetric square model commonly used with this formulation "
        f"lets the feet cross each other: on terrain B at robot scale, {sB['crossings']} of the "
        f"{sB['setup']['n_steps'] + 1} stances of the optimal plan have the left foot not to the left of the right "
        "foot, which no biped can walk. A stance-width band removes all crossings and changes the optimal route.",
        "A systematic study of the planner: feasibility as a function of the step length limit, solve time against "
        "the number of binary variables, the effect of removing the sum-to-one constraint, and the numerical "
        "failure of branch and bound when the big-M constant is chosen far too large.",
        "A sole constraint written with the support function of the foot polygon, which keeps the whole sole of "
        "the G1 on the stones. With a point foot, up to three quarters of the planned soles hang partly over a stone "
        "edge; with the constraint none does.",
        "A stage 3 formulation with stone heights, foot yaw and a reach region of two discs fixed to the left foot, "
        "in which the turned sole and the reach stay linear, solved with SCIP where Drake's branch and bound runs "
        "out of memory; and a walking motion with terrain-following CoM height, heel-off and swing paths that clear "
        "every edge by 5 cm.",
        "Two errors of an earlier implementation of the formulation were found and corrected: the surface and "
        "sum-to-one constraints were not applied to the final step, and the step cost of the right foot used the "
        "position of the left foot.",
    ])
    doc.h2("1.4 Stages of the project")
    doc.p("The project is built in stages, and each stage is a separate version of the repository, so that the "
          "improvement of the plans and of the walking can be followed step by step. Stage 1 is the planner and its "
          "study with a point foot, together with the walking pipeline. Stage 2, added in this version of the "
          "report, constrains the whole sole of the G1 to the stones. Stage 3 adds stones at different heights, "
          "stairs, an obstacle to step over, turns and side steps. A dynamic simulation with a feedback controller "
          "follows as stage 4.")
    doc.h2("1.5 Structure of the report")
    doc.p("Chapter 2 reviews the literature on footstep planning and walking pattern generation. Chapter 3 gives the "
          "theory: the mixed-integer formulation, branch and bound, the linear inverted pendulum and the inverse "
          "kinematics. Chapter 4 describes the implementation, the terrains and the tools. Chapter 5 presents the "
          "planner study of stage 1, Chapter 6 the sole constraint of stage 2, and Chapter 7 the walking motion of "
          "the G1, and Chapter 8 the extension to heights, stairs, obstacles and turns of stage 3. Chapter 9 "
          "discusses the results and their limits, and Chapter 10 concludes and lists the next "
          "stages.")

    # ------------------------------------------------------------------ 2
    doc.chapter("2 Literature review")
    doc.h2("2.1 Search-based footstep planning")
    doc.p("Early footstep planners for humanoids treated the problem as a graph search. Each node is a stance of the "
          "robot, and each edge is one step from a finite set of allowed displacements. Chestnutt et al. "
          "{R:chestnutt} planned footsteps for the Honda ASIMO with an A* search over such a step set, with costs for "
          "step length, terrain and turning. Search planners handle complex terrain and arbitrary cost functions, "
          "but their result depends on the discretisation of the step set, and the optimality they guarantee is "
          "only optimality on that discrete graph. Fine discretisations increase the branching factor quickly.")
    doc.h2("2.2 Mixed-integer convex footstep planning")
    doc.p("Deits and Tedrake {R:deits14} removed the discretisation of the positions. They first find a small number "
          "of large convex regions of safe terrain, for example with the IRIS algorithm {R:iris}, and then write the "
          "footstep problem as a mixed-integer convex program. A binary variable assigns each footstep to one convex "
          "region, the footstep positions are continuous, the reachability of one foot from the other is a convex "
          "set, and the cost is a convex quadratic function of the step lengths. Foot orientation enters through a "
          "piecewise-linear approximation of sine and cosine, again with binary variables. The resulting problem is "
          "solved to global optimality by branch and bound with a commercial solver in about a second for typical "
          "plans. The approach was used in the DARPA Robotics Challenge on the Atlas robot {R:atlas}.")
    doc.p("Mixed-integer programs need a formulation of the logical constraint that a foot lies inside the region "
          "selected by its binary variable. The simplest is the big-M formulation, in which the constraints of every "
          "region are relaxed by a large constant M unless the binary variable of that region is one. Vielma "
          "{R:vielma} reviews the alternatives, such as the convex hull formulation, which gives tighter continuous "
          "relaxations at the price of more variables. The quality of the relaxation decides how many nodes branch "
          "and bound must explore, so the formulation matters as much as the solver.")
    doc.h2("2.3 Branch and bound")
    doc.p("Branch and bound goes back to Land and Doig {R:landdoig}. The continuous relaxation of the problem, in "
          "which the binary variables may take any value between 0 and 1, is solved first. Its cost is a lower bound "
          "on the optimal cost. If a binary variable is fractional, the problem is split into two subproblems with "
          "that variable fixed to 0 and 1, and the procedure is repeated. Any integer-feasible solution gives an "
          "upper bound, and subproblems whose lower bound exceeds the best upper bound are pruned. For a mixed-integer "
          "quadratic program each relaxation is a convex quadratic program. Drake provides a branch-and-bound "
          "implementation that solves the relaxations with any of its quadratic programming solvers, for example "
          "OSQP {R:osqp}, which is used in this project.")
    doc.h2("2.4 Walking pattern generation")
    doc.p("A footstep plan says where the feet go, not how the body moves. The standard tool for the second question "
          "is the zero-moment point (ZMP), the point on the ground about which the horizontal moments of the contact "
          "forces vanish {R:vuko}. As long as the ZMP stays inside the support polygon of the feet, the feet do not "
          "tip. Kajita et al. {R:kajita01} showed that a humanoid whose centre of mass is kept at a constant height "
          "behaves like a linear inverted pendulum, and that its ZMP is then a linear function of the centre-of-mass "
          "position and acceleration. In the cart-table form of the model, Kajita et al. {R:kajita03} computed the "
          "centre-of-mass trajectory by preview control: a linear-quadratic controller that looks ahead along the "
          "planned ZMP reference.")
    doc.p("Wieber {R:wieber} reformulated preview control as linear model predictive control with the ZMP "
          "constraints written explicitly, which makes the walking robust to strong pushes. Herdt et al. {R:herdt} "
          "went one step further and let the model predictive controller choose the footstep positions themselves, "
          "on flat ground. Englsberger et al. {R:dcm} based walking control on the divergent component of motion, "
          "the unstable part of the pendulum dynamics, which gives a clean way to plan and stabilise the "
          "centre-of-mass motion in 3D. All of these methods need footsteps as input or choose them only on "
          "unconstrained flat ground, which is why the mixed-integer planner remains the first layer on rough terrain.")
    doc.h2("2.5 Whole-body motion and simulation")
    doc.p("The last layer maps the centre-of-mass and foot trajectories to joint angles. With more joints than tasks "
          "the problem is redundant, and near singular configurations, such as a stretched knee, the plain "
          "pseudo-inverse of the Jacobian gives very large joint velocities. The damped least-squares method of "
          "Nakamura and Hanafusa {R:nakamura} and Wampler {R:wampler} adds a small damping term that keeps the joint "
          "steps bounded at the cost of a small task error. MuJoCo {R:mujoco} provides the kinematics, Jacobians "
          "and rendering of articulated bodies, and the MuJoCo Menagerie {R:menagerie} provides a curated model of "
          "the Unitree G1 humanoid with its meshes, masses and joint limits.")
    doc.h2("2.6 Gap addressed by this work")
    doc.p("The mixed-integer planner is usually demonstrated with its own simplified kinematic constraints, and the "
          "walking pattern generators are usually demonstrated on flat ground with given footsteps. Few open "
          "examples connect the two and test the plans against the kinematics of a specific humanoid. This project "
          "makes that connection and uses it to show that the reach model of the planner matters: a model that is "
          "convenient for the optimisation can produce plans that a biped cannot walk.")

    # ------------------------------------------------------------------ 3
    doc.chapter("3 Theory")
    doc.h2("3.1 Problem statement")
    doc.p("The terrain consists of n stepping stones. Stone i is a convex polygon in the ground plane, written as a "
          "set of linear inequalities:")
    doc.eq("Sᵢ = { p ∈ ℝ² : Aᵢ p ≤ bᵢ },   i = 1, …, n", "stone")
    doc.p("For the rectangular stones used here, Aᵢ has four rows, one per edge. The robot starts with both feet on "
          "the initial stone and must end with both feet on the goal stone after N steps. The positions of the left "
          "and right foot after step t are p_L[t] and p_R[t] in ℝ², for t = 0, …, N. In each step only one foot "
          "moves, and the feet alternate. Which foot moves first is itself a decision.")
    doc.h2("3.2 Mixed-integer formulation")
    doc.p("Binary variables d_L[t, i] and d_R[t, i] equal 1 if the left or right foot stands on stone i after step "
          "t. A further binary variable f equals 1 if the left foot moves first. The planner solves")
    doc.eq("min  Σₜ ( ‖p_L[t+1] − p_L[t]‖² + ‖p_R[t+1] − p_R[t]‖² )", "cost")
    doc.p("subject to the following constraints. The start and goal positions are fixed:")
    doc.eq("p_L[0] = c_start,  p_R[0] = c_start − (0, δ),  p_L[N] = c_goal,  p_R[N] = c_goal − (0, δ)", "bc")
    doc.p("where c is the centre of a stone and δ the lateral foot offset. The kinematic reach between the feet is a "
          "box of half-width s/2, where s is the step span:")
    doc.eq("|p_L,x[t] − p_R,x[t]| ≤ s/2,   |p_L,y[t] − p_R,y[t]| ≤ s/2", "reach_sq")
    doc.p("Only one foot moves per step. With m(t) = f for even t and m(t) = 1 − f for odd t, the moving foot may "
          "travel at most s in each direction, and the other foot must stay where it is:")
    doc.eq("|p_L[t+1] − p_L[t]| ≤ s m(t),   |p_R[t+1] − p_R[t]| ≤ s (1 − m(t))", "alt")
    doc.p("These products of a constant and a binary variable are linear. Each foot is on exactly one stone:")
    doc.eq("Σᵢ d_L[t, i] = 1,   Σᵢ d_R[t, i] = 1,   t = 0, …, N", "sum1")
    doc.p("and the foot lies inside the stone selected by its binary variable, written with a big-M relaxation:")
    doc.eq("Aᵢ p_L[t] ≤ bᵢ + (1 − d_L[t, i]) M,   Aᵢ p_R[t] ≤ bᵢ + (1 − d_R[t, i]) M", "bigm")
    doc.p("All constraints are linear and the cost is convex quadratic, so the problem is a mixed-integer quadratic "
          "program with 2(N + 1)n + 1 binary variables and 4(N + 1) continuous variables. Note that both "
          "{E:sum1} and {E:bigm} must hold for every t from 0 to N, including the final stance; an implementation "
          "that loops only to N − 1 leaves the last stance unconstrained.")
    doc.h2("3.3 Choice of the big-M constant")
    doc.p("For {E:bigm} to be correct, M must be large enough that the relaxed constraint of every stone is inactive "
          "whenever its binary variable is zero, for every foot position that can occur. Since all feet lie inside "
          "the bounding box B of the terrain, it is sufficient to choose, for each row r of the constraints,")
    doc.eq("M_r = max over i and over p ∈ B of ( A_i,r p − b_i,r )", "mchoice")
    doc.p("which is the smallest valid constant. A larger M is still correct in exact arithmetic, but it weakens the "
          "continuous relaxation: with d = 0.5 a foot may be far outside the stone, so the lower bounds become "
          "weaker and branch and bound explores more nodes. A very large M also makes the relaxations badly scaled, "
          "which can defeat the numerical tolerances of the quadratic programming solver. Both effects are tested "
          "in Section 5.5.")
    doc.h2("3.4 A reach model for a biped")
    doc.p("The square reach {E:reach_sq} is symmetric in y: it allows the left foot to be to the right of the right "
          "foot. For a point robot or a robot with omnidirectional legs this may be acceptable, but a humanoid "
          "cannot cross its legs while standing, and a plan that requires it cannot be walked. This project "
          "therefore replaces the lateral part of {E:reach_sq} by a stance-width band:")
    doc.eq("w_min ≤ p_L,y[t] − p_R,y[t] ≤ w_max", "band")
    doc.p("The lower bound keeps the left foot at least w_min to the left of the right foot, which also prevents the "
          "feet from colliding. The upper bound limits the stance width. Both bounds are linear, so the problem "
          "class does not change. The band is valid for a robot walking in the positive x direction without "
          "turning; with foot rotation it must be written in the frame of the stance foot.")
    doc.h2("3.5 Branch and bound for the MIQP")
    doc.p("The relaxation of the MIQP, with 0 ≤ d ≤ 1, is a convex quadratic program. Branch and bound solves it at "
          "the root node, chooses a fractional binary variable, and creates two child nodes. A node is pruned when "
          "its relaxation is infeasible, when its lower bound exceeds the cost of the best integer solution found so "
          "far, or when its solution is already integer. The search ends when no open node remains, and the best "
          "integer solution is then globally optimal. In the worst case the number of nodes grows exponentially "
          "with the number of binaries; in practice it depends on how tight the relaxations are.")
    doc.h2("3.6 Linear inverted pendulum and ZMP")
    doc.p("If the centre of mass (CoM) of the robot is kept at a constant height z_c and the angular momentum about "
          "the CoM is neglected, the horizontal dynamics of the CoM decouple into two identical linear systems "
          "{R:kajita01}. For the x axis,")
    doc.eq("ẍ = (g / z_c) (x − p)", "lipm")
    doc.p("where p is the ZMP. Solved for p, this gives the cart-table relation")
    doc.eq("p = x − (z_c / g) ẍ", "carttable")
    doc.p("With the CoM jerk u as input and the state X = (x, ẋ, ẍ), the model is discretised exactly with sample "
          "time Δt:")
    doc.eq("X[k+1] = A X[k] + B u[k],   p[k] = C X[k]", "disc")
    doc.eq("A = [1 Δt Δt²/2; 0 1 Δt; 0 0 1],   B = (Δt³/6, Δt²/2, Δt),   C = (1, 0, −z_c/g)", "abc")
    doc.h2("3.7 ZMP tracking over the full horizon")
    doc.p("Preview control {R:kajita03} computes u by a linear-quadratic regulator with a finite preview of the "
          "ZMP reference. Since the whole footstep plan is known in advance, this project solves the tracking "
          "problem over the complete walk at once:")
    doc.eq("min over u  Σₖ (p[k] − p_ref[k])² + r Σₖ u[k]² + w_T ‖X[T] − (p_ref[T], 0, 0)‖²", "track")
    doc.p("The state at every sample is a linear function of the initial state and the inputs, so {E:track} is a "
          "linear least-squares problem in u. Its solution is the limit of preview control for an infinitely long "
          "preview, and it does not depend on the tuning of the preview gains. The terminal term brings the robot "
          "to rest above the midpoint of the feet at the end of the walk. Here r = 10⁻⁶ and w_T = 10³.")
    doc.p("The ZMP reference is built from the plan. During single support it lies at the stance foot. During "
          "double support it moves from the previous stance foot to the next one along the quintic blend")
    doc.eq("σ(s) = 10 s³ − 15 s⁴ + 6 s⁵,   0 ≤ s ≤ 1", "quintic")
    doc.p("which has zero velocity and acceleration at both ends. Before the first and after the last step the ZMP "
          "rests at the midpoint between the feet.")
    doc.h2("3.8 Swing-foot trajectories")
    doc.p("A swinging foot moves from its old position a to its new position b during the single-support time T_s. "
          "Its horizontal position follows the same quintic blend and its height a half sine:")
    doc.eq("p_xy(s) = a + σ(s) (b − a),   z(s) = z₀ + h sin(π s),   s = t / T_s", "swing")
    doc.p("with clearance h. Steps shorter than 1 cm in the plan are not executed as steps; they are only a shift of "
          "the weight.")
    doc.h2("3.9 Inverse kinematics with damped least squares")
    doc.p("The joint configuration q of the G1 at each sample is found by inverse kinematics. The tasks are the "
          "horizontal CoM position from the pendulum, the pelvis height and an upright pelvis, the positions of "
          "both feet, and flat feet. Stacking the task errors e and their Jacobians J with respect to the leg "
          "and waist joints, each iteration applies the damped least-squares step {R:nakamura, wampler}")
    doc.eq("Δq = Jᵀ (J Jᵀ + λ I)⁻¹ e", "dls")
    doc.p("with λ = 10⁻⁴, followed by clipping to the joint limits of the model. Each sample starts from the "
          "solution of the previous one, so a few iterations are enough. The orientation task of a foot that is in "
          "the air is weighted by 0.05 instead of 1. This lets the swinging foot roll slightly when the leg is spread "
          "wide, which a sole that must stay parallel to the ground could not do within the ankle roll range of the "
          "G1 (±15°). The foot is flat again when it lands. The CoM task uses the Jacobian of the subtree mass "
          "centre of the whole robot, so the CoM of the full multibody model, not of a single body, follows the "
          "pendulum.")

    # ------------------------------------------------------------------ 4
    doc.chapter("4 Implementation and tools")
    doc.h2("4.1 Software")
    doc.table([["Component", "Tool", "Use"],
               ["Optimisation", "Drake 1.59 {R:drake}", "MathematicalProgram, MixedIntegerBranchAndBound"],
               ["QP relaxations", "OSQP {R:osqp}, Clarabel {R:clarabel}", "solvers of the branch-and-bound nodes"],
               ["Kinematics, rendering", "MuJoCo 3 {R:mujoco}", "Jacobians, subtree CoM, offscreen rendering"],
               ["Robot model", "Unitree G1 {R:menagerie}", "35 degrees of freedom, 33.3 kg"],
               ["Numerics", "NumPy, SciPy", "pendulum tracking, analysis"],
               ["Figures, video", "Matplotlib, imageio, FFmpeg", "plots, MP4 and GIF"],
               ["Tests", "pytest", "11 tests, also run in continuous integration"]],
              "Software used in the project.", "tools", widths=[2300, 2900, 3870])
    doc.p("The code is a small Python package, fsplan, with four modules: terrain (stones and terrains), planner "
          "(the MIQP), walking (timing, ZMP reference, pendulum, swing feet) and humanoid (the MuJoCo scene of the "
          "G1 and the inverse kinematics). Three scripts produce the results: run_experiments.py for the planner "
          "study, render_walk.py for the walking motion and the video, and make_figures.py for the figures of this "
          "report. All results are written to JSON and NumPy files, and every number in this report is read from "
          "those files.")
    doc.h2("4.2 Terrains")
    doc.p("The benchmark terrain follows the stepping-stone course of Deits and Tedrake {R:deits14}: an initial "
          "platform, a bridge of four narrow stones, a goal platform, and a long lateral stone along the top that "
          "allows a detour. At the reference scale the platforms are 1 m × 1 m, the bridge stones 0.2 m × 0.5 m with "
          "0.2 m gaps, and the lateral stone 3.8 m × 0.4 m. Terrain A has the complete bridge. In terrain B the last "
          "bridge stone is missing, so the gap in front of the goal is 0.6 m wide. Terrain A has seven stones and "
          "terrain B six.")
    doc.table([["Setup", "Scale", "Steps N", "Step span s (m)", "Foot offset δ (m)", "Reach model"],
               ["course", "1.0", str(cA["setup"]["n_steps"]), f2(cA["setup"]["step_span"]), "0.20", "square {E:reach_sq}"],
               ["robot, square", "0.6", str(sA["setup"]["n_steps"]), f2(sA["setup"]["step_span"]), "0.20", "square {E:reach_sq}"],
               ["robot", "0.6", str(rA["setup"]["n_steps"]), f2(rA["setup"]["step_span"]), "0.20",
                f"band {f2(rA['setup']['min_width'])} to {f2(rA['setup']['max_width'])} m"]],
              "Planner setups. The robot setups scale the terrain to the size of the G1, whose leg is about 0.6 m "
              "long.", "setups", widths=[1600, 900, 1000, 1700, 1700, 2170])
    doc.h2("4.3 Settings of the walking motion")
    doc.table([["Parameter", "Value"],
               ["single-support time per step", "0.70 s"],
               ["double-support time", "0.25 s"],
               ["standing before / after the walk", "1.0 s / 1.5 s"],
               ["swing clearance h", "0.07 m"],
               ["CoM height z_c of the pendulum", "0.66 m"],
               ["pelvis height in the IK", "0.72 m"],
               ["sample time Δt", "0.01 s"],
               ["tracking weights r, w_T", "10⁻⁶, 10³"],
               ["IK damping λ, swing-foot orientation weight", "10⁻⁴, 0.05"],
               ["video", "1280 × 720 pixels, about 33 frames per second"]],
              "Settings of the walking motion and the inverse kinematics.", "gait", widths=[5000, 4070])
    doc.h2("4.4 Corrections to an earlier implementation")
    doc.p("An earlier implementation of the formulation, written before this project, applied the surface constraint "
          "{E:bigm} and the sum-to-one constraint {E:sum1} only for t = 0 to N − 1, so the final stance was not tied "
          "to any stone; it was saved only by the fixed goal positions. It also computed the step cost of the right "
          "foot from the positions of the left foot, so the right foot steps were not penalised at all. Both errors "
          "change the optimal plans. They are corrected in the planner of this project, and unit tests check that "
          "every foot position lies on the stone its binary variable selects and that only one foot moves per step.")
    doc.h2("4.5 Verification")
    doc.p("Eleven tests check the package: the halfspace form of the stones, the validity of the big-M constant on "
          "random points, the route and cost on terrain A, the detour on terrain B, the stone membership and reach "
          "of every foot position, the alternation of the feet, the stance-width band, the ZMP tracking of a known "
          "reference, the final state of the walking motion, the share of the sole on a stone, and that every sole of a "
          "plan with the sole constraint lies fully on a stone. The tolerance of the geometric checks is 1 mm, "
          "which is larger than the tolerance of the relaxations solved by OSQP.")

    # ------------------------------------------------------------------ 5
    doc.chapter("5 Stage 1: planner study")
    doc.h2("5.1 Plans on the reference course")
    doc.fig("figures/plans_course.png",
            "Optimal footstep plans on the reference course. Numbers give the step after which the foot stands there. "
            "Left: with the full bridge the feet cross it stone by stone. Right: with the last bridge stone missing "
            "the gap of 0.6 m cannot be crossed with a step span of 0.8 m, and the plan detours over the lateral "
            "stone.", "plans_course")
    doc.p(f"{{F:plans_course}} shows the optimal plans of the course setup. On terrain A the left foot steps on "
          f"every second bridge stone and the right foot on the others, at a cost of {cA['cost']:.2f} m². The solve "
          f"took {cA['solve_time_s']:.1f} s with {cA['n_binaries']} binary variables. On terrain B the route over the "
          "bridge would need one foot on the third bridge stone and the other on the goal platform, at least 0.6 m "
          "apart in x, while the reach constraint {E:reach_sq} allows only s/2 = 0.4 m, so the optimal plan walks over the lateral stone. Its cost is "
          f"{cB['cost']:.2f} m², {100 * (cB['cost'] / cA['cost'] - 1):.0f} % higher than on terrain A, and it was "
          f"found in {cB['solve_time_s']:.1f} s. The detour is found without any heuristic: branch and bound proves "
          "that no cheaper assignment of stones exists.")
    doc.h2("5.2 Effect of the step span")
    doc.fig("figures/step_span_sweep.png",
            f"Optimal cost on terrain A with {sw[0]['n_steps']} steps as a function of the step span. Grey bars mark "
            "spans for which no plan exists.", "span")
    doc.p(f"The step span s is the main robot parameter of the planner. {{F:span}} varies it on terrain A with a "
          f"horizon of {sw[0]['n_steps']} steps. Below {first_feas:.2f} m no plan exists: the robot cannot reach the "
          f"goal in {sw[0]['n_steps']} steps. At {first_feas:.2f} m a plan exists but it uses the lateral stone, "
          f"because the bridge stones are too far apart. From {first_bridge:.2f} m on the plan crosses the bridge, "
          "and the cost then falls only slowly with s, since the bridge stones fix the step positions. The jump "
          "between 0.55 and 0.60 m is a change of the route, the kind of discrete decision that a continuous "
          "optimiser alone could not make.")
    doc.h2("5.3 Solve time and problem size")
    doc.fig("figures/solve_time_scaling.png",
            "Solve time of branch and bound against the number of binary variables, for horizons N = 6 to 12. Open "
            "markers: no plan exists for that horizon.", "scaling")
    doc.p("{F:scaling} shows the solve time as the horizon grows. For N = 6 and 7 the problem is infeasible, and "
          "branch and bound proves this in about 10 ms because the root relaxation is already infeasible. On "
          f"terrain B the time grows from {scB[8]['solve_time_s']:.1f} s at N = 8 to {scB[12]['solve_time_s']:.1f} s "
          f"at N = 12, a factor of {min(growth):.1f} to {max(growth):.1f} per added step, which is the exponential "
          "growth expected from branch and bound. On terrain A it grows only from "
          f"{scA[8]['solve_time_s']:.1f} s to {max(r['solve_time_s'] for r in scA.values() if r['feasible']):.1f} s. "
          "The difference is the quality of the relaxation: on terrain A the straight route over the bridge is also "
          "nearly optimal for the relaxed problem, while on terrain B the relaxation can place a fraction of a foot "
          "in the gap and the solver has to branch much more to prove that the detour is optimal. For on-line "
          "replanning, the horizon and the number of regions therefore have to be kept small, or a tighter "
          "formulation has to be used.")
    doc.h2("5.4 Role of the one-stone-per-foot constraint")
    doc.fig("figures/no_sum_to_one.png",
            "Plans on terrain B with and without the sum-to-one constraint {E:sum1}. Without it, a foot is placed in "
            "the gap.", "nosum")
    doc.p("{F:nosum} removes the sum-to-one constraint. The big-M constraints alone only say that a foot must be "
          "inside every stone whose binary variable is one; if all binaries of a step are zero, the foot is "
          f"unconstrained. The optimiser uses this immediately: the cost falls from {cB['cost']:.2f} to "
          f"{ns['cost']:.2f} m², and {ns['feet_off_stones']} foot positions end in the gap. The constraint is "
          "therefore not a convenience but what makes the disjunction a disjunction.")
    doc.h2("5.5 Sensitivity to the big-M constant")
    rows = [["Factor on the smallest M", "M (m)", "Result", "Cost (m²)", "Solve time (s)"]]
    for r in bm:
        rows.append([f"{r['factor']:g}", ", ".join(f"{m:g}" for m in r["M"]),
                     "optimal" if r["solved"] else "solver failure",
                     f"{r['cost']:.3f}" if r["solved"] else "none", f"{r['solve_time_s']:.2f}"])
    doc.table(rows, "Terrain B, course setup, with the big-M constant scaled up from the smallest valid value "
                    "{E:mchoice}.", "bigm", widths=[2100, 2200, 1700, 1400, 1670])
    doc.p(f"{{T:bigm}} scales the big-M constant. With the smallest valid value from {{E:mchoice}} the problem is "
          f"solved in {bm[0]['solve_time_s']:.2f} s. Ten times this value almost doubles the time to "
          f"{bm[2]['solve_time_s']:.2f} s, because the weaker relaxations need more branching. With a factor of 100 "
          "the branch-and-bound procedure stops with an error: a relaxation was returned as neither optimal nor "
          "infeasible, because the relaxed constraints are badly scaled for the first-order QP solver. The small "
          "differences in the optimal cost between the solved cases, below 0.2 %, come from the tolerances of OSQP. "
          "The result supports the rule of computing M from the terrain bounds instead of picking a round large "
          "number.")
    doc.h2("5.6 Reach model and foot crossing")
    doc.fig("figures/plans_robot_reach_models.png",
            "Plans at robot scale with the square reach model (top) and the stance-width band (bottom). Orange "
            "circles mark stances in which the left foot is not to the left of the right foot.", "reach")
    doc.p("When the terrain is scaled to the size of the G1, the square reach model gives a plan on terrain B that "
          f"no humanoid can walk ({{F:reach}}, top right). In {sB['crossings']} of the {sB['setup']['n_steps'] + 1} "
          "stances the left foot is level with or to the right of the right foot: the feet cross while moving onto "
          "the lateral stone and back. In a first walking test with this plan the inverse kinematics could not "
          "follow the feet, with task errors of up to 0.21 m. On terrain A the square model happens to give a valid "
          "plan, because the straight route never needs a crossing.")
    doc.p(f"With the band {{E:band}}, w_min = {f2(rB['setup']['min_width'])} m and w_max = "
          f"{f2(rB['setup']['max_width'])} m, the crossings disappear ({{F:reach}}, bottom). The optimal route on "
          "terrain B also changes: instead of putting both feet on the lateral stone, the robot keeps its right foot "
          "on the bridge stones and only its left foot uses the lateral stone, a wide-stance walk along the gap. "
          f"The cost rises from {sB['cost']:.2f} to {rB['cost']:.2f} m², but the solve time falls from "
          f"{sB['solve_time_s']:.1f} to {rB['solve_time_s']:.1f} s, because the band removes many infeasible "
          "assignments from the search. With an upper bound of s/2 = 0.24 m instead of 0.36 m, terrain B had no "
          "solution up to N = 14: the robot must spread its feet to pass the gap.")
    # ------------------------------------------------------------------ 6 (stage 2)
    s1A, s1B = P2["stage1_A"], P2["stage1_B"]
    ptA, ptB = P2["point_A"], P2["point_B"]
    soA, soB = P2["sole_A"], P2["sole_B"]
    osq = P2["sole_A_osqp"]
    doc.chapter("6 Stage 2: the whole sole on the stone")
    doc.h2("6.1 The problem of the point foot")
    doc.p("In the first stage the planner, like the original formulation {R:deits14}, treated the foot as a point: "
          "a foothold was valid as soon as the reference point of the foot lay on a stone. The cost {E:cost} rewards "
          "short steps, so the optimiser pushes this point as close to the stone edge as it can. A real foot is not a "
          "point. The sole of the G1 is about 0.18 m long and 0.06 m wide, and the reference point used here, the "
          "foot frame of the model at the ankle, lies 0.05 m from its heel and 0.12 m from its toe. In the rendered "
          "walks of stage 1 a large part of the sole therefore hung over the edge of the stones, which a robot "
          "cannot stand on.")
    doc.p("To measure this, every planned foothold is scored by the share of the sole area that lies on a stone. "
          f"For the stage 1 plans at robot scale, {s1A['n_partial']} of {len(s1A['support'])} footholds on terrain A "
          f"and {s1B['n_partial']} of {len(s1B['support'])} on terrain B are only partly supported, and the worst "
          f"has only {100 * s1A['support_min']:.0f} % of its sole on the stone ({{F:support}}). The geometric checks "
          "of stage 1 did not see this, because they tested the foot point, not the sole. A second, independent "
          "cause is the terrain itself: scaled by 0.6, the bridge stones are 0.12 m long in the walking direction, "
          "shorter than the sole, so no foothold on them can be fully supported, whatever the planner does.")
    doc.h2("6.2 Formulation with the sole")
    doc.p("Let the sole be a convex polygon with corners c_k relative to the foot point; for the G1 it is the "
          "rectangle from 0.06 m behind to 0.13 m ahead of the foot point and 0.035 m to each side, which includes "
          "a margin of 5 mm around the contact points of the model. The whole sole lies on a convex stone if and "
          "only if every corner does. For each row r of the stone description {E:stone} this is one linear "
          "inequality with the support function of the sole:")
    doc.eq("A_i,r p + h_i,r ≤ b_i,r + (1 − d[t, i]) M_r,   h_i,r = max over k of A_i,r c_k", "sole")
    doc.p("The constraint replaces {E:bigm}. Since h is a constant, the problem stays a mixed-integer quadratic "
          "program with the same number of variables. For the axis-aligned rectangles used here it is the same as "
          "shrinking each stone by the extent of the sole, but the support-function form holds for any convex stone "
          "and any convex sole. The big-M constant must grow by the largest h, because the relaxed constraint must "
          "still be inactive for a foot point anywhere in the terrain box; with the old M the relaxations became "
          "inconsistent and branch and bound stopped with a numerical error.")
    doc.h2("6.3 A course sized for the G1")
    doc.p("The second change is the terrain. The G1 course keeps the layout of the benchmark, but every stone is "
          "large enough for the sole: platforms of 0.6 m × 0.6 m, bridge stones of 0.26 m × 0.30 m with gaps of "
          "0.08 m, and a lateral stone 0.30 m wide, 0.06 m beside the platforms. Each bridge stone then leaves a "
          "window of 0.07 m in x in which the foot point may lie with the whole sole supported. The step span is "
          "raised to 0.64 m, so that the feet may be up to 0.32 m apart in x, which the G1 legs reach in the "
          "inverse kinematics. With the last bridge stone missing, the gap in front of the goal is 0.42 m, and "
          "with the sole on the stones on both sides the feet would have to be 0.61 m apart, so terrain B again "
          "forces the detour. The horizon is 12 steps on terrain A and 16 steps on terrain B; with 14 steps no "
          "plan exists on B.")
    doc.p("A third change concerns the solver of the relaxations. With OSQP, a first-order method with moderate "
          f"accuracy, the plan on terrain A left {osq['n_partial']} soles with a few millimetres off the stone "
          f"(lowest support {100 * osq['support_min']:.1f} %), because the constraints are met only to the solver "
          "tolerance. Clarabel, an interior-point solver also available in Drake, meets them to machine precision "
          f"at a similar solve time ({soA['solve_time_s']:.1f} s against {osq['solve_time_s']:.1f} s), and is used "
          "for all plans of stage 2.")
    doc.h2("6.4 Results")
    doc.fig("figures/phase2_support_fraction.png",
            "Share of the G1 sole on a stone for every planned foothold: stage 1 plans, point-foot plans on the G1 "
            "course, and plans with the sole constraint {E:sole}.", "support")
    doc.fig("figures/phase2_soles_on_g1_course.png",
            "Plans on the G1 course drawn with the true sole. Top: point foot. Bottom: whole sole constrained to "
            "the stone.", "soles")
    doc.p("{F:support} and {F:soles} compare three cases. A larger terrain alone does not help: with a point foot "
          f"on the G1 course, {ptA['n_partial']} of {len(ptA['support'])} soles on terrain A and {ptB['n_partial']} "
          f"of {len(ptB['support'])} on terrain B are partly off the stones, the worst with only "
          f"{100 * ptB['support_min']:.0f} % support. On terrain B the point-foot plan even keeps the right foot on "
          "the edges of the bridge stones, with most of the sole over the gap between the bridge and the lateral "
          "stone. It is cheaper than any valid plan only because it is invalid.")
    doc.p(f"With the sole constraint every one of the {len(soA['support'])} and {len(soB['support'])} footholds has "
          "its whole sole on a stone. On terrain A the route is the same, and the soles now sit fully on the bridge "
          f"stones; the cost rises from {ptA['cost']:.2f} to {soA['cost']:.2f} m², by "
          f"{100 * (soA['cost'] / ptA['cost'] - 1):.0f} %, which is the price of not standing on edges. On terrain "
          "B the route changes completely: no valid stance on the bridge stones fits the stance-width band, so the "
          "robot crosses with both feet on the lateral stone, side-stepping up to it and back down to the goal, at "
          f"a cost of {soB['cost']:.2f} m². The solve times are {soA['solve_time_s']:.1f} s and "
          f"{soB['solve_time_s']:.0f} s; the longer horizon on B, with {soB['n_binaries']} binary variables, is "
          "what makes the second one slow.")

    doc.h2("6.5 Comparison of all errors of stages 1 and 2")
    w1 = json.load(open(os.path.join(RES, "stage1_walking.json")))
    doc.p("This section collects every error that was found during the two stages, what caused it, how it was "
          "removed, and how each quality measure of the plans and the walking motion changed. {T:errors} lists the "
          "errors, {T:metrics} the measures. Stage 1 values are for the plans at robot scale with the stance-width "
          "band, stage 2 values for the G1 course with the sole constraint.")
    doc.table([["Error", "Seen as", "Cause", "Removed by", "Stage"],
               ["feet cross", f"{sB['crossings']} of 11 stances crossed, IK error up to 0.21 m",
                "square reach is symmetric in y", "stance-width band {E:band}", "1"],
               ["swing foot cannot stay flat", "IK stops at the ankle roll limit, residual 0.13",
                "wide stance needs more than 15° of ankle roll", "low weight on swing-foot orientation", "1"],
               ["last stance free, wrong step cost", "plans differ from the formulation",
                "loop to N − 1, left foot used in right cost", "corrected loops and cost, tests", "1"],
               ["sole over the edge", f"{s1A['n_partial']} of {len(s1A['support'])} soles partly off, worst "
                f"{100 * s1A['support_min']:.0f} %", "point foot, cost pulls the foot to the edge",
                "sole constraint {E:sole}", "2"],
               ["stones shorter than the sole", "0.12 m stones, 0.18 m sole", "benchmark scaled by 0.6",
                "course sized for the G1", "2"],
               ["branch and bound fails", "relaxation neither optimal nor infeasible",
                "big-M not enlarged by the sole offset", "M_r plus largest h_r", "2"],
               ["sole a few mm over the edge", f"{osq['n_partial']} soles at {100 * osq['support_min']:.1f} %",
                "tolerance of the first-order QP solver", "Clarabel for the relaxations", "2"]],
              "Errors found in stages 1 and 2, their cause and their removal.", "errors",
              widths=[1700, 2100, 2000, 2000, 700])
    def mm(x):
        return f"{1000 * x:.2f}"
    rows = [["Measure", "Stage 1, A", "Stage 2, A", "Stage 1, B", "Stage 2, B"],
            ["route", "bridge", "bridge", "bridge, lateral, bridge", "lateral"],
            ["soles partly off a stone", f"{s1A['n_partial']} of {len(s1A['support'])}",
             f"{soA['n_partial']} of {len(soA['support'])}", f"{s1B['n_partial']} of {len(s1B['support'])}",
             f"{soB['n_partial']} of {len(soB['support'])}"],
            ["lowest sole support (%)", f"{100 * s1A['support_min']:.0f}", f"{100 * soA['support_min']:.0f}",
             f"{100 * s1B['support_min']:.0f}", f"{100 * soB['support_min']:.0f}"],
            ["plan cost (m²)", f"{s1A['cost']:.2f}", f"{soA['cost']:.2f}", f"{s1B['cost']:.2f}", f"{soB['cost']:.2f}"],
            ["steps, solve time (s)", f"{s1A['n_steps']}, {s1A['solve_time_s']:.1f}",
             f"{soA['n_steps']}, {soA['solve_time_s']:.1f}", f"{s1B['n_steps']}, {s1B['solve_time_s']:.1f}",
             f"{soB['n_steps']}, {soB['solve_time_s']:.1f}"],
            ["walk duration (s)", f"{w1['A']['duration_s']:.2f}", f"{wA['duration_s']:.2f}",
             f"{w1['B']['duration_s']:.2f}", f"{wB['duration_s']:.2f}"],
            ["foot position error (mm)", mm(w1["A"]["foot_pos_err_max"]), mm(wA["foot_pos_err_max"]),
             mm(w1["B"]["foot_pos_err_max"]), mm(wB["foot_pos_err_max"])],
            ["swing-foot tilt (°)", f"{w1['A']['swing_foot_tilt_max_deg']:.1f}", f"{wA['swing_foot_tilt_max_deg']:.1f}",
             f"{w1['B']['swing_foot_tilt_max_deg']:.1f}", f"{wB['swing_foot_tilt_max_deg']:.1f}"],
            ["ZMP tracking error (mm)", mm(w1["A"]["zmp_tracking_max"]), mm(wA["zmp_tracking_max"]),
             mm(w1["B"]["zmp_tracking_max"]), mm(wB["zmp_tracking_max"])],
            ["multibody CoM minus LIPM (mm)", f"{1000 * w1['A']['com_multibody_vs_lipm_max']:.3f}",
             f"{1000 * wA['com_multibody_vs_lipm_max']:.3f}", f"{1000 * w1['B']['com_multibody_vs_lipm_max']:.3f}",
             f"{1000 * wB['com_multibody_vs_lipm_max']:.3f}"]]
    doc.table(rows, "Quality measures of the plans and walks of stages 1 and 2 (largest values over the walk).",
              "metrics", widths=[2800, 1550, 1550, 1600, 1570])
    doc.p("The decisive change is in the support of the sole: from at most a third of the soles fully supported "
          "to all of them. Everything else follows from the stricter constraint. The plans cost more, by "
          f"{100 * (soA['cost'] / s1A['cost'] - 1):.0f} % on terrain A, because the course is longer and the "
          "steps can no longer end at stone edges, and the walks are longer for the same reason. On terrain B the "
          "valid route needs 16 steps instead of 10, which raises the solve time from seconds to about 40 s.")
    doc.p("The foot position error of the inverse kinematics grows from about 0.2 to 0.3 mm to about 0.6 to 1.1 mm. "
          "The cause is the longer steps of the G1 course: the feet are up to 0.32 m apart instead of 0.24 m, so "
          "the swing foot moves faster and the leg works closer to full extension, and the fixed number of "
          "iterations per sample leaves a slightly larger residual. At about 1 mm it is far below any relevant "
          "length. The swing-foot tilt falls on terrain B from 7.7° to 4.6°, because the stage 2 route has no "
          "stance as wide as the 0.36 m of stage 1, and rises on terrain A from 0.7° to 2.1° with the longer steps; "
          "both stay well inside the 15° ankle range. The ZMP tracking error and the difference between the "
          "multibody CoM and the pendulum are practically unchanged, since they depend on the gait timing, not on "
          "the footholds. In short, stage 2 removes the one error that made the walks physically invalid and "
          "leaves every other measure at the same level.")

    # ------------------------------------------------------------------ 7 walking
    doc.chapter("7 Walking motion of the G1")
    doc.h2("7.1 Centre of mass and ZMP")
    doc.fig("figures/walking_A.png",
            "Walking motion on terrain A of the G1 course. Top: soles, ZMP reference, ZMP of the planned CoM path "
            "and the CoM. Bottom: the same quantities over time; shaded intervals are single support of the left "
            "(red) and right (blue) foot.", "walkA")
    doc.fig("figures/walking_B.png", "Walking motion on terrain B of the G1 course, as in the previous figure.",
            "walkB")
    doc.p(f"{{F:walkA}} and {{F:walkB}} show the walking motions for the stage 2 plans. The walks take "
          f"{wA['duration_s']:.2f} s and {wB['duration_s']:.2f} s. The CoM follows the ZMP reference with the "
          "typical smooth sway of pendulum walking: it moves towards the stance foot during single support but never "
          "reaches it, and it anticipates each shift of the ZMP before it happens, since the tracking problem "
          "{E:track} knows the whole future. The ZMP of the computed CoM path differs from the reference by at most "
          f"{1000 * wA['zmp_tracking_max']:.1f} mm on terrain A and {1000 * wB['zmp_tracking_max']:.1f} mm on "
          "terrain B, mostly during the fast shifts of double support. During single support it stays within "
          f"{1000 * zA.max():.1f} mm and {1000 * zB.max():.1f} mm of the foot point of the stance foot, well inside "
          "the sole. On terrain B the long side steps onto and off the lateral stone are visible as large lateral "
          "excursions of the CoM.")
    doc.h2("7.2 Whole-body motion")
    doc.fig("media/g1_overview_terrain_A.png",
            "Unitree G1 model walking the plan of terrain A, at two instants. Red and blue pads show the planned "
            "soles of the left and right foot.", "g1A")
    doc.fig("media/g1_overview_terrain_B.png",
            "Unitree G1 model walking the plan of terrain B over the lateral stone.", "g1B")
    doc.fig("media/g1_top_terrain_B.png", "Top view (orthographic) of the final stance on terrain B with all "
            "planned soles.", "g1top", width=480)
    doc.fig("figures/kinematic_checks.png",
            "Checks of the whole-body motion: foot position error of the inverse kinematics, foot tilt, and the "
            "distance between the CoM of the full G1 model and the CoM of the pendulum.", "checks")
    doc.p(f"{{F:g1A}} to {{F:g1top}} show the G1 model on the two terrains; the complete walks are available as "
          "videos in the online repository. The pads in the renders are drawn with the size of the sole, so it can "
          "be seen directly that every foot stands fully on a stone. {F:checks} quantifies the motion. The "
          f"largest foot position error of the inverse kinematics is {1000 * wA['foot_pos_err_max']:.2f} mm on "
          f"terrain A and {1000 * wB['foot_pos_err_max']:.2f} mm on terrain B, so every foot lands where the "
          "planner put it. The soles of the stance feet stay flat to within "
          f"{max(wA['stance_foot_tilt_max_deg'], wB['stance_foot_tilt_max_deg']):.1e}°. The swinging foot tilts by "
          f"at most {wA['swing_foot_tilt_max_deg']:.1f}° on terrain A and {wB['swing_foot_tilt_max_deg']:.1f}° on "
          "terrain B. In stage 1, with a stance up to 0.36 m wide on the scaled course, a flat-foot constraint in "
          "the air required more than the 15° of ankle roll that the G1 provides, and the inverse kinematics had "
          "stopped at the joint limit; the reduced weight on the swing-foot orientation (Section 3.9) solved this.")
    doc.p(f"The CoM of the full multibody model follows the pendulum CoM to within "
          f"{1000 * wA['com_multibody_vs_lipm_max']:.3f} mm on terrain A and "
          f"{1000 * wB['com_multibody_vs_lipm_max']:.3f} mm on terrain B, and its height stays between "
          f"{wB['com_height_range'][0]:.3f} and {wB['com_height_range'][1]:.3f} m, close to the 0.66 m assumed by the "
          "pendulum. The height varies by about 1.5 cm because the swing leg and the arm swing move mass up and "
          "down. At the level of the kinematics the pendulum model is therefore a consistent description of this "
          "motion.")

    # ------------------------------------------------------------------ 8 stage 3
    P3 = J("phase3.json")
    W3 = J("walking3.json")
    pl3 = P3["plans"]
    sv = P3["solvers"]
    doc.chapter("8 Stage 3: heights, stairs, obstacles and turns")
    doc.h2("8.1 Aim of the stage")
    doc.p("Stages 1 and 2 plan on a flat course on which the robot walks straight ahead. A humanoid is built for "
          "terrain that is not like this: it has to step up and down, climb stairs, step over things that lie in its "
          "way, and turn to the left and to the right. Stage 3 extends the planner and the walking motion to all of "
          "these cases while keeping the two results of the earlier stages: the problem stays a mixed-integer "
          "quadratic program that is solved to global optimality, and the whole sole stays on a stone.")
    doc.h2("8.2 Formulation")
    doc.p("Heights. Every stone i now has a top height z_i. Because exactly one stone binary of a foot is one, the "
          "height of a foothold is a linear function of the binaries, and the height difference between the two "
          "feet can be limited with two linear inequalities:")
    doc.eq("z_L[t] = Σᵢ d_L[t, i] zᵢ,   z_R[t] = Σᵢ d_R[t, i] zᵢ,   |z_L[t] − z_R[t]| ≤ Δz_max", "height")
    doc.p("with Δz_max = 0.12 m for the G1. A small cost w_z (z[t+1] − z[t])² is added for each foot, so that among "
          "plans of equal length the one with less climbing is preferred.")
    doc.p("Foot yaw. Each foot gets a yaw angle θ. Following Deits and Tedrake {R:deits14}, cos θ and sin θ are "
          "replaced by variables c and s that follow a piecewise-linear interpolation on K segments of the yaw "
          "range, selected by one binary per segment:")
    doc.eq("y_k = 1  ⇒  φ_k ≤ θ ≤ φ_(k+1),  c = cos φ_k + (θ − φ_k) Δcos_k / Δφ,  s = sin φ_k + (θ − φ_k) Δsin_k / Δφ", "pwl")
    doc.p("written with big-M constants like {E:bigm}. The key observation is that the sole corners of a turned "
          "foot, p + R(θ) c_k, are linear in (p, c, s), since the corner offsets c_k are constants. The sole "
          "constraint {E:sole} therefore stays linear when the foot turns. The chords of the interpolation lie "
          "inside the unit circle, so the modelled rotation shrinks the sole by up to cos(Δφ/2); the corners are "
          "enlarged by the inverse factor, which keeps the true, turned sole inside the stone:")
    doc.eq("c_k := c_k / cos(Δφ / 2)", "chord")
    doc.p("Reach with turned feet. The box and band of {E:reach_sq} and {E:band} cannot simply be turned with the "
          "left foot, because R(θ_L)ᵀ (p_R − p_L) is bilinear. A disc, however, is invariant to rotation: the "
          "condition that p_R lies in a disc of radius r centred at p_L + R(θ_L) d contains only R(θ_L) d, which is "
          "linear in (c_L, s_L). The reach region of the right foot is the intersection of two such discs, whose "
          "centres lie on the lateral axis of the left foot so that the lens between them spans the stance widths "
          "from w_min to w_max; each disc is replaced by an inscribed regular polygon with 16 sides:")
    doc.eq("u_jᵀ (p_R − p_L − R(θ_L) d_m) + β v ≤ r cos(π/16),   v ≥ |z_L − z_R|,   d_1 = (0, −w_min − r),  d_2 = (0, −w_max + r)", "lens")
    doc.p("with r = 0.6 m, w_min = 0.12 m and w_max = 0.36 m. The lens allows a forward offset of up to 0.36 m "
          "between the feet at a stance width of 0.24 m and less at the extreme widths, which is closer to the reach "
          "of real legs than the box of the earlier stages. The term β v shrinks both discs when the feet stand at "
          "different heights: a foot on a higher or lower stone cannot be as far ahead or behind, because the "
          "trailing ankle reaches its limit. Since v only has a lower bound, the optimiser sets it to |z_L − z_R|, "
          "and the constraint stays linear; β = 0.3 is used. Finally, the turn of a foot per step is limited to "
          "0.45 rad, the feet may differ by at most 0.35 rad, and a cost on yaw changes is added. With yaw disabled, "
          "c and s are constants and the formulation reduces to stage 2 with heights.")
    doc.h2("8.3 Solver")
    doc.p("The branch-and-bound implementation of Drake, which solved stages 1 and 2, did not cope with the new "
          "problems. On the first stage 3 terrain it used the whole memory of the computer (8 GB) before it found a "
          "plan. In the comparison of {F:solvers}, with 3 GB of memory and 3000 nodes, it ran out of memory on the "
          "height bridge after 48 s, and on the stairs it refused the problem because its convexity check of the "
          "quadratic height cost failed numerically. The main reason is the weaker relaxation: the lens constraints and the height terms give many fractional "
          "solutions, and a plain branch and bound must store and explore all of them.")
    doc.fig("figures/stage3_solvers.png", "Solve times of Drake's branch and bound and of SCIP on the same problems. "
            "Hatched bars: stopped at 3000 nodes without a plan.", "solvers")
    doc.p("Stage 3 therefore uses SCIP {R:scip}, a branch-and-cut solver that adds cutting planes, presolve and "
          "primal heuristics to branch and bound. The same model, written once more through its Python interface, "
          f"is solved in {sv['height_bridge_scip']['time']:.0f} s on the height bridge and "
          f"{sv['stairs_scip']['time']:.0f} s on the stairs. On the flat stage 2 course both solvers find the "
          f"optimum, Drake in {sv['stage2_A_drake']['time']:.1f} s and SCIP in {sv['stage2_A_scip']['time']:.1f} s "
          "(with the lens reach model of stage 3, so the costs differ slightly). Plans are accepted at a relative optimality gap of "
          "10⁻⁴, or 0.5 % for problems with yaw, where the extra binaries make the proof of optimality long.")
    doc.h2("8.4 Walking motion on three-dimensional terrain")
    doc.p("The walking motion of Chapter 7 is extended in five points:")
    doc.bullets([
        "The ZMP reference stays at the foot point of the stance foot. With the reference at the centre of the sole, "
        "3.5 cm further forward, the CoM moved further over the front foot and the trailing foot reached the ankle "
        "limit more often (toe error 53 against 47 mm on the stairs in an earlier version).",
        "The CoM height is referred to the lower of the two supports, where a swinging foot counts with the lower of "
        "its two stones, looked ahead by 0.4 s and smoothed with a Gaussian of 0.3 s. With the CoM kept at a fixed "
        "height above the stance foot instead, the leg that was still on the lower stone had to reach further than "
        "its length and the inverse kinematics failed.",
        "The swing foot first lifts, then moves, then sets down: the horizontal motion and the turn take place "
        "between 15 % and 85 % of the swing time. Its height is the blend between the two stone heights plus a lift "
        "h sin(πs). The lift is the smallest value, but at least 7 cm, for which every sole corner clears the "
        "terrain under it by a clearance that grows from zero at lift-off to 5 cm at s = 0.2 and falls back to zero "
        "at touch-down.",
        "The pelvis turns with the mean yaw of the feet, and the feet are given their planned yaw in the inverse "
        "kinematics.",
        "In the double support before a swing the trailing foot may lift its heel: the inverse kinematics then holds "
        "the toe, the front edge of the sole, at its place instead of the ankle, with a low weight on the foot "
        "orientation and on the pelvis height. Without heel-off the trailing foot tilted by up to 13° while it "
        "should have been flat.",
        "The inverse kinematics limits each joint step to 0.15 rad, uses a damping that grows with the squared "
        "error (Levenberg-Marquardt), and starts from a stand with the CoM above the foot points, moved to the "
        "start of the motion in ten steps; without these the iteration left the region of its linearisation at "
        "the almost straight legs and diverged.",
    ])
    doc.p("Since the CoM now moves vertically, the ZMP of the constant-height model {E:carttable} is no longer exact. "
          "The ZMP on the stance surface at height z_s is")
    doc.eq("p = x − (z − z_s) ẍ / (z̈ + g)", "zmp3d")
    doc.p("and is evaluated along every walk to measure the error of the model.")
    doc.h2("8.5 Test terrains")
    doc.table([["Terrain", "Content", "Steps", "Yaw"],
               ["height bridge", "G1 course with bridge stones at 5, 10, 3 and 7 cm", "14", "no"],
               ["stairs", "3 steps up of 7 cm, landing, 3 steps down; treads 0.30 m", "16", "no"],
               ["bar", "flat ground with a bar 6 cm wide and 10 cm high across the path", "10", "no"],
               ["turn", "three stones on a quarter circle of 1.2 m radius, goal facing +y", "12", "0 to 90°"],
               ["slalom", "four stones swinging 0.4 m to the left and back", "14", "no (and ±40°)"],
               ["random", "stones of 0.24 to 0.34 m at random places and heights up to 10 cm", "16", "no"]],
              "Terrains of stage 3.", "terrains3", widths=[1500, 5000, 900, 1670])
    doc.h2("8.6 Results")
    doc.fig("figures/stage3_plans.png", "Plans of stage 3 drawn with the true, turned sole. Stone colour and labels: "
            "height in cm; the brown bar on the third terrain is the obstacle.", "plans3")
    rows = [["Terrain", "Cost", "Solve time (s)", "Gap", "Lowest sole support (%)", "Largest height difference of the feet (cm)"]]
    for name in ("height_bridge", "stairs", "hurdle", "turn", "slalom", "random"):
        e = pl3[name]
        rows.append([name.replace("_", " ").replace("hurdle", "bar"), f"{e['cost']:.2f}", f"{e['solve_time_s']:.1f}",
                     f"{100 * e['gap']:.2f} %", f"{100 * e['support_min']:.0f}", f"{100 * e['dz_feet_max']:.0f}"])
    doc.table(rows, "Plans of stage 3 (SCIP).", "plans3t", widths=[1500, 1000, 1400, 1100, 2000, 2070])
    doc.p("{F:plans3} and {T:plans3t} show the plans. Every sole of every plan lies completely on a stone, also "
          "on the turn, where the feet are turned. On the height bridge the planner keeps the crossing straight but "
          "never lets the feet differ by more than the 12 cm limit; on the stairs it puts one foot on each tread and "
          "climbs alternately; at the bar it places the rear foot as close to the bar as the sole allows and steps "
          "over it in one move. On the turn both feet turn by 90° in steps of up to 26° while they cross the three "
          "stones of the arc. On the slalom the robot side-steps to the left and back. On the random field it picks "
          f"{len(pl3['random']['route']) - 2} of the stones, a route that no simple rule would give.")
    sl = P3["yaw"].get("slalom_with_yaw")
    if sl:
        doc.p(f"On the slalom the plan with yaw ({sl['cost']:.3f}, after {sl['solve_time_s']:.0f} s with a gap of "
              f"{100 * sl['gap']:.0f} %) is not better than the plan without yaw ({pl3['slalom']['cost']:.3f}, "
              f"{pl3['slalom']['solve_time_s']:.1f} s): where the path only moves sideways, turning the feet brings "
              "nothing, while the extra binaries make the problem hundreds of times harder. Yaw is therefore used "
              "only where the goal itself is turned. On the turn, the chord compensation {E:chord} costs "
              "1 % in plan cost; without it the turned soles stood out of the stones by up to 2 % of their area.")
    doc.fig("figures/stage3_profiles.png", "Side view of the foot paths on the stairs, the height bridge and the bar, "
            "with the terrain under the left foot and the CoM height.", "profiles3")
    doc.fig("figures/stage3_turn_yaw.png", "Yaw of the feet on the turn: per step of the plan (left) and over the "
            "walk, with the pelvis yaw (right).", "yaw3")
    rows = [["Terrain", "Walk (s)", "Stance foot error (mm)", "Swing foot error (mm)", "Smallest clearance (cm)",
             "ZMP with vertical CoM motion (mm)", "CoM model error (mm)"]]
    for name in ("height_bridge", "stairs", "hurdle", "turn", "slalom", "random"):
        w = W3[name]
        rows.append([name.replace("_", " ").replace("hurdle", "bar"), f"{w['duration_s']:.1f}",
                     f"{1000 * w['foot_err_stance_max']:.2f}", f"{1000 * w['foot_err_swing_max']:.1f}",
                     f"{100 * w['swing_clearance_min']:.1f}", f"{1000 * w['zmp3d_vs_ref_max']:.1f}",
                     f"{1000 * w['com_multibody_vs_lipm_max']:.2f}"])
    doc.table(rows, "Walking motions of stage 3: largest errors over each walk.", "walk3t",
              widths=[1300, 900, 1400, 1400, 1400, 1500, 1170])
    doc.p("{F:profiles3} shows the foot paths from the side. The swing feet rise over every riser of the stairs and "
          "over the bar with at least the required 5 cm, and the CoM height moves smoothly with the terrain. "
          "{T:walk3t} lists the checks of all six walks. On the bar, the turn, the slalom and the random field every "
          "stance foot is placed exactly and stays flat. On the stairs and the height bridge the trailing foot, in "
          "the heel-off phase before it steps down, cannot keep its toe exactly in place: the G1 ankle bends at most "
          "50° towards the toes, and with a stride of about 0.3 m onto a lower stone the toe slides by up to about "
          "1.3 cm. The swing foot follows its path to within about one centimetre; the largest errors occur when the "
          "rear foot is lifted high behind the body. The ZMP computed with the vertical motion of the CoM, {E:zmp3d}, "
          "stays within a few centimetres of the reference, so the constant-height model remains a good description "
          "when the CoM height is smoothed as described.")
    for name in ("stairs", "hurdle", "turn"):
        doc.fig(f"media/stage3_{name}.png", f"G1 model on the {name.replace('hurdle', 'bar')} course at two instants.",
                f"g1_{name}")
    doc.h2("8.7 Errors found in stage 3")
    doc.table([["Error", "Cause", "Removed by"],
               ["Drake's branch and bound used all memory", "weak relaxation, plain branch and bound",
                "SCIP branch and cut"],
               ["courses without a plan", "course longer than the horizon allows", "shorter courses, longer horizon"],
               ["turned sole 2 % off the stone", "chords of the cos/sin interpolation", "corner enlargement {E:chord}"],
               ["inverse kinematics diverged at the start", "large first step at almost straight legs",
                "step limit, warm start in ten steps"],
               ["rear leg too short when stepping up", "CoM height referred to the stance foot",
                "CoM referred to the lower support"],
               ["toe catches the riser", "foot moves forward while it lifts", "lift, move, set down"],
               ["very high lift at the start of a swing", "full clearance required at lift-off",
                "clearance grows from zero"],
               ["trailing foot tilted by 13°", "flat foot far behind on a higher stone", "heel-off with toe pivot"],
               ["trailing ankle at its limit when stepping down", "long stride with a height difference",
                "lens shrinks with the height difference {E:lens}"],
               ["IK jumped away at unreachable targets", "constant small damping", "damping grows with the error"],
               ["sole on a shared edge counted on the higher stone", "corner exactly on the boundary",
                "corners 3 mm inside for the terrain query"]],
              "Errors found while building stage 3, their cause and their removal.", "errors3",
              widths=[3000, 3000, 3070])

    # ------------------------------------------------------------------ 8
    doc.chapter("9 Discussion")
    doc.h2("9.1 What the results show")
    doc.p("The mixed-integer planner does what the formulation promises: it finds globally optimal footstep plans, "
          "including discrete changes of route such as the detours of terrain B, in seconds for horizons of 8 to 12 "
          "steps. The study also shows its sensitivities. The solve time grows exponentially with the horizon when "
          "the relaxation is weak, the sum-to-one constraint is essential, and the big-M constant must be computed, "
          "not guessed.")
    doc.p("The two most important findings for a real robot are about the model of the foot and the legs. The "
          "square reach model lets the feet cross, and the point foot lets the sole hang over the edge. Both are "
          "convenient for the optimisation and both produce plans that look reasonable as dots on a map but cannot "
          "be walked. Each is fixed by linear constraints that do not change the class of the problem: the "
          "stance-width band {E:band} and the sole constraint {E:sole}. The general lesson is that the planner must "
          "be tested with the geometry and kinematics of the robot it plans for, with checks that measure the right "
          "quantity: the stage 1 checks measured the foot point and passed, while the sole was half off the stone.")
    doc.p("Stage 3 shows how far the linear formulation reaches. Heights, a step-height limit, turned soles and a "
          "rotation-aware reach all stay linear with the right choice of variables: the height is a weighted sum of "
          "binaries, the sole corners are linear in (p, cos, sin), and a disc, unlike a box, does not need the "
          "inverse rotation. The cost moves to the solver: the same model that SCIP solves in seconds exhausts "
          "Drake's plain branch and bound. Yaw is the most expensive ingredient, and the slalom shows that it should "
          "only be switched on where the goal is turned. On the walking side, most of the work went into the cases "
          "where the legs come close to their limits: stepping up with the rear foot still low, and stepping down "
          "with the rear foot high and far behind.")
    doc.h2("9.2 Limitations")
    doc.bullets([
        "The walking motion is kinematic. The ZMP condition is satisfied for the pendulum model and the multibody "
        "CoM follows the pendulum, but the motion has not yet been run in a dynamic simulation with contact forces, "
        "joint torque limits and a feedback controller.",
        "The pendulum assumes a constant CoM height and no angular momentum about the CoM. The swing of the arms "
        "and legs creates angular momentum that would shift the true ZMP, typically by a few centimetres.",
        "The stones are axis-aligned rectangles; turned stones would need the sole constraint in the stone frame.",
        "On the stairs and the height bridge the toe of the trailing foot slides by up to about 1.3 cm in the "
        "heel-off phase, because the G1 ankle reaches its range; a planned heel rise or a shorter stride when "
        "stepping down would remove it.",
        "Plans with yaw are accepted at an optimality gap of 0.5 %, and the slalom with yaw was not solved to "
        "optimality in 20 minutes.",
        "The stance-width band of stages 1 and 2 is written in world coordinates; stage 3 replaces it by the "
        "lens fixed to the left foot.",
        "The branch-and-bound implementation of Drake is slower than commercial mixed-integer solvers; the absolute "
        "solve times are therefore conservative, while the trends are general.",
    ])

    # ------------------------------------------------------------------ 9
    doc.chapter("10 Conclusions and future work")
    doc.h2("10.1 Conclusions")
    doc.numbered([
        f"The MIQP footstep planner finds globally optimal plans on the stepping-stone course in about "
        f"{cA['solve_time_s']:.0f} s and chooses the detour by itself when a stone is missing.",
        f"The bridge needs a step span of at least {first_bridge:.2f} m at the reference scale; below it the plan "
        "detours or does not exist.",
        f"On the harder terrain the solve time grows by a factor of {min(growth):.1f} to {max(growth):.1f} per added "
        "step, so horizon length is the main cost driver.",
        "Without the sum-to-one constraint the optimiser places feet in the gap; with a big-M constant 100 times "
        "too large branch and bound fails numerically.",
        f"The square reach model gives {sB['crossings']} crossed stances on terrain B at robot scale; a stance-width "
        "band removes them.",
        f"With a point foot, up to {s1A['n_partial']} of {len(s1A['support'])} soles hang partly over a stone edge, "
        f"the worst with {100 * s1A['support_min']:.0f} % support. The sole constraint, a course sized for the G1 "
        "and an interior-point solver for the relaxations give 100 % support for every foothold.",
        "The G1 walks both plans with foot position errors of about 1 mm or less, the ZMP stays within a few "
        "millimetres of the stance foot point during single support, and the multibody CoM follows the pendulum "
        "CoM to within 0.1 mm.",
        "With heights, yaw and the rotation-aware lens, the planner handles stairs, a bar, a 90° turn, a slalom and "
        "a random field with the whole sole on a stone in every foothold; SCIP solves these problems in 2 to 20 s, "
        "where Drake's branch and bound finds no plan.",
        "The swing feet clear every edge and the bar by at least 5 cm, and the stance feet are placed exactly on "
        "four of the six stage 3 terrains; on stairs and the height bridge the trailing toe slides by about 1 cm "
        "when stepping down, at the limit of the G1 ankle.",
    ], instance=2)
    doc.h2("10.2 Future work")
    doc.p("The project continues in stages, each a separate version of the repository:")
    doc.bullets([
        "Stage 4: dynamic simulation of the walk in MuJoCo with a whole-body controller, based on inverse dynamics "
        "with contact forces and feedback on the divergent component of motion {R:dcm}, so that the ZMP is measured "
        "from contact forces and the walk can be tested against pushes and model errors.",
        "Later stages: turned stones, a combined course with stairs, turns and obstacles, the convex hull "
        "formulation {R:vielma} compared with big-M, and a planned heel rise for steps down.",
    ])


def appendix(doc):
    doc.chapter("Appendix A Reproduction")
    doc.p("All results of this report are reproduced from the repository with the following commands.")
    doc.code(["pip install -r requirements.txt",
              "python scripts/run_experiments.py        # plans and planner study, about 5 min",
              "python scripts/run_phase2.py             # sole support, stage 2, about 2 min",
              "MUJOCO_GL=egl python scripts/render_walk.py   # walking motion, IK, video, about 10 min",
              "python scripts/make_figures.py           # figures of stages 1 and 2",
              "python scripts/run_phase3.py             # stage 3 plans and solvers, about 30 min",
              "MUJOCO_GL=egl python scripts/render_walk3.py  # stage 3 walks and media, about 25 min",
              "python scripts/make_figures3.py          # stage 3 figures",
              "pytest -q"])
    doc.p("The G1 model is taken from the MuJoCo Menagerie under its BSD-3-Clause licence; unused hand meshes were "
          "removed. On a desktop MUJOCO_GL=glfw can be used instead of egl.")
    doc.chapter("Appendix B Planner code")
    doc.p("The constraint section of src/fsplan/planner.py.")
    src = open(os.path.join(ROOT, "src", "fsplan", "planner.py")).read()
    a = src.index("    half = step_span / 2")
    b = src.index("    t0 = time.perf_counter()")
    doc.code(src[a:b].rstrip().split("\n"))


def main():
    P, E, W, P2 = J("plans.json"), J("experiments.json"), J("walking.json"), J("phase2.json")
    doc = Doc(REFS)
    build(doc, P, E, W, P2)
    refs = doc.resolve()
    doc.chapter("References")
    doc.blocks.append({"type": "refs", "items": refs})
    tail = Doc(REFS)
    appendix(tail)
    tail.resolve()
    doc.blocks += tail.blocks
    cA, cB = P["course_A"], P["course_B"]
    abstract = [
        "A legged robot on rough terrain has to decide where each foot may be placed before it can plan how its "
        "body moves. This report implements footstep planning on stepping stones as a mixed-integer quadratic "
        "program after Deits and Tedrake, in which binary variables assign each footstep to a stone and the foot "
        "positions remain continuous, and solves it to global optimality with branch and bound in Drake. The plans "
        "are then turned into a complete walking motion of a Unitree G1 humanoid model: a zero-moment-point "
        "reference, a centre-of-mass trajectory from the linear inverted pendulum tracked over the full horizon, "
        "swing-foot paths, and joint angles from damped least-squares inverse kinematics in MuJoCo.",
        f"On the reference course the planner crosses the full bridge at a cost of {cA['cost']:.2f} m² and detours "
        f"over the lateral stone when a bridge stone is missing ({cB['cost']:.2f} m²), in about one second. A study "
        "of the planner shows that the bridge needs a step span of at least 0.60 m, that the solve time on the "
        "harder terrain grows by a factor of 2.2 to 2.8 per added step, that without the one-stone-per-foot "
        "constraint the optimiser places feet in the gap, and that a big-M constant 100 times larger than needed "
        "makes branch and bound fail numerically.",
        "Two findings matter for a real robot. First, the symmetric square reach model often used with this "
        "formulation produces, at robot scale, a plan in which the feet cross in 6 of 11 stances; a linear "
        "stance-width band removes all crossings. Second, a point foot lets the optimiser put the foot at the very "
        "edge of a stone: up to three quarters of the planned G1 soles hang partly over an edge. A sole constraint "
        "written with the support function of the foot polygon, a course sized for the G1 and an interior-point "
        "solver for the relaxations give full support for every foothold.",
        "In a third stage the formulation is extended to stones at different heights, stairs, a bar to step over, "
        "a 90° turn, a slalom and a random field. Heights, foot yaw with a piecewise-linear cosine and sine, the "
        "turned sole and a reach region of two discs fixed to the left foot all stay linear. SCIP solves these "
        "problems in 2 to 20 s, where Drake's branch and bound finds no plan. The walking motion follows the "
        "terrain, lets the trailing heel lift and guides the swing foot over every edge with at least 5 cm of "
        "clearance. Across all walks the stance feet are placed to within about 1 mm, apart from a toe slip of "
        "about 1 cm when stepping down, at the limit of the G1 ankle.",
    ]
    content = {
        "kind": "Project report",
        "title": "Footstep planning on stepping stones and uneven terrain with mixed-integer optimisation and "
                 "whole-body walking of a humanoid robot",
        "subtitle": "Mixed-integer quadratic footstep planning, linear inverted pendulum walking and inverse "
                    "kinematics of the Unitree G1",
        "author": "Mahdi Asqarian",
        "location": "Bremen, Germany",
        "date": "December 2026",
        "running_head": "Footstep planning and humanoid walking",
        "abstract": abstract,
        "keywords": "footstep planning; stairs; uneven terrain; foot sole constraint; mixed-integer quadratic programming; branch and bound; big-M; humanoid "
                    "robot; zero-moment point; linear inverted pendulum; inverse kinematics; Unitree G1; MuJoCo; Drake",
        "nomenclature": [
            ["A_i, b_i", "halfspace description of stone i"], ["B", "bounding box of the terrain"],
            ["c", "centre of a stone"], ["c_k", "corners of the sole relative to the foot point"], ["d_L, d_R", "binary stone assignment of the left and right foot"],
            ["e", "task error of the inverse kinematics"], ["f", "binary: left foot moves first"],
            ["g", "gravitational acceleration, 9.81 m/s²"], ["h_i,r", "support function of the sole for row r of stone i"], ["h", "swing-foot clearance"],
            ["J", "task Jacobian"], ["M", "big-M constant"], ["N", "number of steps"],
            ["n", "number of stones"], ["p", "zero-moment point"], ["p_L, p_R", "left and right foot position"],
            ["q", "joint configuration"], ["r, w_T", "weights of the ZMP tracking problem"],
            ["s", "step span; normalised time in a phase"], ["T_s", "single-support time"],
            ["u", "centre-of-mass jerk"], ["w_min, w_max", "bounds of the stance width"],
            ["x", "horizontal centre-of-mass position"], ["X", "pendulum state (x, ẋ, ẍ)"],
            ["z_c", "centre-of-mass height"], ["δ", "lateral foot offset at start and goal"],
            ["λ", "damping of the inverse kinematics"], ["σ", "quintic blend"],
            ["CoM", "centre of mass"], ["IK", "inverse kinematics"], ["LIPM", "linear inverted pendulum model"],
            ["MIQP", "mixed-integer quadratic program"], ["QP", "quadratic program"], ["ZMP", "zero-moment point"],
        ],
        "blocks": doc.blocks,
    }
    json.dump(content, open(os.path.join(HERE, "report.json"), "w"), ensure_ascii=False, indent=0)
    words = sum(len(b.get("text", "").split()) for b in doc.blocks if isinstance(b.get("text"), str))
    words += sum(len(" ".join(b.get("items", [])).split()) for b in doc.blocks if b["type"] in ("bullets", "numbered"))
    print("blocks", len(doc.blocks), "figures", sum(b["type"] == "fig" for b in doc.blocks),
          "tables", sum(b["type"] == "table" for b in doc.blocks), "words ~", words)


if __name__ == "__main__":
    main()
