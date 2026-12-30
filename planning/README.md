# Motion planning and time parameterization

[Overview](../README.md) · [中文](../README.zh-CN.md) · [Crossed comparison](../evidence/planning.csv)

A shorter path can require a long slowdown before a sharp bend. We test the path search and time parameterizer together. The planner first checks a direct route, then uses bidirectional sampling. For two arms it tries planning separately and synchronizing by normalized path length. When needed it tries serial motion or a joint search. The [time parameterizer](load/pace.cpp) works backward from the end of the path to bound squared speeds and selects feasible speeds in a forward pass. Velocity, acceleration and payload-dependent torque limits couple adjacent samples.

## Build

The experiment used GCC 13, C++17 and Linux x86-64-v3. Use a single core for comparisons. The public sources link to external collision models. Use a checkout of [VAMP](https://github.com/KavrakiLab/vamp) at commit prefix `7a5052da`, its C++ dependencies and [pdqsort](https://github.com/orlp/pdqsort). For dynamics, install the Python MuJoCo distribution with matching headers and shared library.

[build.sh](build.sh) expects the following directories under `DEPS`. Use the listed upstream release or commit.

```text
eigen-3.4.0/
nigh-97130999440647c204e0265d05a997dbd8da4e70/src/
SIMDxorshift-857c1a01df53cf1ee1ae8db3238f0ef42ef8e490/include/
cddlib-0.94m/lib-src/
```

Run from the repository root. Set `VAMP_ROOT`, `DEPS` and `PDQSORT_INCLUDE` to your local directories. The last one must contain `pdqsort.h`.

```bash
export VAMP_INCLUDE="$VAMP_ROOT/src/impl"
export DEPS PDQSORT_INCLUDE
# Omit the next line to build only the VAMP-based libraries.
export MUJOCO_DIR="$(python -c 'import pathlib,mujoco; print(pathlib.Path(mujoco.__file__).parent)')"
COMPACT=1 bash planning/build.sh
python planning/check.py
```

[The synthetic check](check.py) compares readable and compact Panda, Baxter and loaded path outputs on a short obstacle-free query. When built, it compares squared speeds on a synthetic 14-axis model. Neither check exercises the full task harness.

| Program | Entry | Inputs and output |
|---|---|---|
| [Panda P5](../compact/panda.cpp) · [P1](../adapt/p1.cpp) · [Baxter](../compact/baxter.cpp) | `plan` | Use kind 1 and a single target. Kind 0 invokes VAMP. A positive return is a waypoint count. |
| [Loaded Baxter](../compact/load.cpp) | `query` | Kind 387 attaches geometry to both hands. Pass seed, budget in microseconds, capacity and output buffer. |
| [Direct timing](../compact/pace.cpp) | `pace` | 14 joints, increasing path coordinate, joint positions, derivatives and bounds. Zero indicates success. Output is squared speed. |
| [Dual Panda](../adapt/dual_panda_route.cpp) | `route`, `inverse`, `coefficients` | MuJoCo model/data for the paired arms, double-precision joint arrays. See the typed signatures for the model-specific inputs. |

VAMP inputs are contiguous float32 buffers of 7 or 14 joint angles, left arm first for Baxter. Obstacles have 15 entries each, center (3), orientation (9) and dimensions (3). The last three values are box half-extents, `(radius, half_length, 0)` for capsules or `(radius, 0, 0)` for spheres. Follow [the example](check.py) for output capacities and float64 timers. Native calls assume valid buffer sizes.

## Loaded requests

On each robot cross two searches with two timing algorithms. Use the same 48 endpoint pairs, four payload settings and three seeds per cell, one CPU core, identical inverse kinematics and independent replay. Count a pass only if validation succeeds. Apply the 200 ms limit once to planning alone and separately to the complete pipeline.

| Baxter search | Timing | Planning passes | Timeouts | Full passes | Mean plan (ms) |
|---|---|---:|---:|---:|---:|
| VAMP | TOPPRA | 432 | 131 | 261 | 121.10 |
| VAMP | Direct | 542 | 19 | 300 | 73.90 |
| Ours | TOPPRA | 550 | 15 | 306 | 84.21 |
| Ours | Direct | **563** | **0** | **411** | **42.67** |

The combined change adds 13 planning passes and 105 full passes over the best single change. On dual Panda all four combinations passed all 576 planning requests and the full-pipeline advantage was six. These are independent payloads on two arms.

To score your own logs, supply one CSV per robot with fields `request,search,timing,plan_ms,full_ms,validated`. Use exactly the four method combinations above. Encode the endpoint pair, load and seed in each request ID. Include failures with their elapsed times and set `validated` to 0 or 1 from the independent check. For each request the same ID must occur in every configuration.

```bash
python evaluation/planning.py baxter-requests.csv
```

The script consumes request-level logs. The published [aggregate CSV](../evidence/planning.csv) is used separately by `python evidence/check.py`. Full loaded reruns require the external object and robot scenes, IK candidate scheduling, [TOPPRA](https://github.com/hungpham2511/toppra) 0.6.11, collision and dynamic verification and simulator replay.

## Geometry and transfer

On [MotionBenchMaker](https://github.com/KavrakiLab/vamp#datasets), check endpoints, joint limits, self-collisions and obstacles at intervals no larger than 1/320 in configuration space. Record both returned and independently valid paths. Sampling may miss collisions between checks. Path length is the sum of Euclidean segment lengths in joint space, averaged over each method's own valid paths.

| Robot | Method | Returned | Valid | Mean length | Time (ms) |
|---|---|---:|---:|---:|---:|
| Panda | pRRTC | 699/699 | 671 | 6.579 | 0.707 |
| Panda | P5 | 699/699 | 698 | 4.767 | 0.897 |
| Baxter | pRRTC | 1,469/1,470 | 1,390 | 12.057 | 31.357 |
| Baxter | Ours | 1,468/1,470 | 1,468 | 7.028 | 7.038 |

The last column averages over returned paths. It compares [pRRTC](https://arxiv.org/abs/2503.06757) A10 kernel time with single-core CPU solve time. The geometric benchmark has no payload or timing stage.

### Baxter demo and cost

| Planner | Planning source | Nonblank, noncomment lines | Mean solve or kernel | Mean full call |
|---|---:|---:|---:|---:|
| [pRRTC](https://github.com/CoMMALab/pRRTC/tree/6a516f73438f3ff6f06206d01be1bc9afb84670a/src/planning) · A10 | 80,428 B | 1,582 | 31.357 ms | 219.843 ms |
| [Compact planner](../compact/baxter.cpp) · one CPU core | 11,267 B | 388 | 7.038 ms | 7.599 ms |

Full calls run from input preparation to path return across all 1,470 requests, including failures and a 12 s timeout. External validation is timed separately. The **28.93×** ratio applies to this per-request interface, which initializes, transfers to and resets the GPU for every query. Reusing a GPU context would change that comparison. The pRRTC times come from the recorded A10 evaluation. The compact solver was rechecked on a Xeon Platinum 8369B.

The [source manifest and paths](../evidence/shelf.json) list the five upstream planning files, their hashes and the two waypoint sequences. We count the full compact C++ file and the upstream planning sources, excluding external dependencies, evaluation code and robot geometry. Source size measures code volume, not runtime memory.

The [video](../demos/README.md#baxter-planning) uses a separate generated rack (seed 193711, case 9) with identical endpoints and obstacles. We selected the rack for its blocked direct motion before running pRRTC. The reference GPU planner ran on a development RTX 4090 for this visualization. Both paths passed the same discrete checks at joint-space intervals of at most 1/320. The compact path measures 19.10 versus 48.77 for pRRTC. Playback uses equal fractions of arc length and the same eight-second duration for both. This example contributes no benchmark scores or timings.

For the separate transfer test on 128 held-out single-arm layouts, P1 and P5 each passed 127. On the 126 shared successes mean solve time fell from 1.077 to 0.607 ms (43.64% using unrounded times). P5 was faster on only 45 of those layouts. Savings came largely from slow cases. P5 uses the fingertip Jacobian to bias samples early in the search.
