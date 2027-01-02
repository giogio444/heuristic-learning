# Motion retargeting with controller feedback

[Overview](../README.md) · [中文](../README.zh-CN.md) · [English demo](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4) · [中文演示](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) · [Results](../evidence/retargeting.csv)

A close match to human landmarks can ask more of a waist joint than the controller can deliver. Pivot Lite measures the hip-to-shoulder direction in the pelvis frame, clips the lean to [−0.40, 0.45] radians and assigns [75% to the pelvis](../compact/pivot_lite.py#L22). Damped least-squares inverse kinematics solves the remaining posture. Contact normals drive a collision correction. Only the correction is smoothed, which preserves fast limb motion.

The coding agent used simulation feedback during development. Running the [retargeter](PivotLite.py) requires no controller rollout. The implementation returns a reference trajectory.

The current G1 solver evaluates cross products only for marker–hinge pairs on the same ancestor chain. It still solves the full joint system. The [measured version](../evidence/release/compact/pivot_lite.py) is preserved byte for byte for the published results. The compact check compares both current implementations against it.

## Produce a reference

Use an environment with [EMR 0.2.10](https://github.com/Beat-in-our-hearts/EMR/releases/tag/v0.2.10), its evaluation modules and G1 assets, NumPy, SciPy and MuJoCo. Follow EMR's asset setup and set `EMR_ASSETS_DIR` accordingly. The G1 check used MuJoCo 3.17.0.

```bash
# EMR_ROOT points to the local EMR checkout.
export PYTHONPATH="$EMR_ROOT/src:$PYTHONPATH"
python pivot/check.py --compact
```

The example constructs a ten-frame motion in memory and checks exact equality with the readable code, finite coordinates and unit quaternions. It does not run SONIC.

```python
from emr.eval.robot_model import MjRobotModel
from compact.pivot_lite import solve
from pivot.check import Pose

robot = MjRobotModel("unitree_g1")
reference = solve(robot, Pose(robot))
print(reference.shape)  # (10, 36)
```

For another motion supply an EMR-compatible 30 Hz SOMA clip with at least three frames. Each G1 row contains xyz, a wxyz quaternion, and 29 joint positions. [The H2 adaptation](../adapt/pivot_lite_h2.py) uses the H2 model with 31 joints. These are simulated references, not physical robot commands.

## Score a rollout

Use identical SOMA inputs for Pivot Lite and EMR with self-collision handling enabled. Retarget each clip once and simulate each reference once with the same frozen controller. The G1 replay uses a 43-DoF scene including fingers. SONIC sees ten reference times spanning zero to 0.9 seconds ahead. For H2 use TRACE for both methods.

Save each already synchronized replay as an NPZ in meters, with z up. Scale the human landmarks to the robot before export. Preserve every sample, including those after failure.

| NPZ keys | Shape | Meaning |
|---|---|---|
| `human30`, `reference30`, `execution30` | (N,12,3) | Scaled demonstration, reference and execution sampled at 30 Hz |
| `reference50`, `execution50` | (M,12,3) | Reference and execution at 50 Hz after initial alignment |
| `root_reference`, `root_execution` | (M,3) | Root translations at 50 Hz |
| `root_angle_error` | (M,) | Root rotation error angle in radians |
| `max_penetration` | (M,) | Largest self-penetration depth in meters per executed frame |

Landmarks are left and right hips, knees, ankles, shoulders, elbows and wrists, in that order. Each pair is left first.

```bash
python evaluation/retargeting.py replay.npz
```

The evaluator aligns hip midpoints when comparing the reference or execution to the human. Tracking error compares executed and reference landmarks after subtracting their own root translation. All three are mean Euclidean distances in millimeters. A clip fails when pelvis, wrist or ankle height error exceeds 0.25 m or root rotation error exceeds 1 radian at any sample. Self-penetration is the fraction of frames exceeding 10 mm. Average per-clip errors and percentages with equal weight across all clips.

| Robot · split | Method | Complete | Retarget (mm) | Track (mm) | Imitation (mm) | Penetration |
|---|---|---:|---:|---:|---:|---:|
| G1 · new | EMR | 51/52 | 69.12 | 38.62 | 89.42 | 0.288% |
| G1 · new | Pivot Lite | 51/52 | 65.21 | 34.80 | 79.99 | 0.000% |
| G1 · seen | EMR | 935/945 | 70.22 | 40.74 | 92.69 | 0.045% |
| G1 · seen | Pivot Lite | 933/945 | 64.19 | 35.77 | 80.48 | 0.169% |
| H2 · transfer | EMR | 150/197 | 94.25 | 79.67 | 131.58 | 0.472% |
| H2 · transfer | Pivot Lite | 146/197 | 80.94 | 71.54 | 116.89 | 0.336% |

Of the 52 new motions, 47 came from one 100STYLE performer. H2 used a single adaptation round and previously evaluated motions. Pivot Lite completed fewer motions on H2. The [30-motion ablation](../evidence/pelvis-30.json) changes only the pelvis fraction from 0 to 0.75. The [jump](../evidence/jump.json) is a separate whole-system comparison.

For runtime, warm up both methods on the same machine and divide CPU time by 8,460 input frames from 47 100STYLE windows. Retargeting took 0.613 vs. 1.844 ms/frame for EMR. Conversion, retargeting and simulation together took 7.267 vs. 8.350 ms/frame. The 105-line count excludes shared libraries and the controller. Raw clips, controller weights and the simulator integration are external.
