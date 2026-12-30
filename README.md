# Heuristic Learning

**English** · [简体中文](README.zh-CN.md)　/　[Evaluation](docs/evaluation.md) · [Compact code](compact/) · [Demos](demos/) · [MIT](LICENSE)

A humanoid can imitate a person more faithfully when its **reference pose is less faithful**. In 15 of 30 development clips, moving part of the forward lean from the waist to the pelvis made the reference worse, yet the robot tracked it more closely and ended up closer to the human.

This is the kind of feedback we use to change a program. In [Jiayi Weng’s Heuristic Learning](https://trinkle23897.github.io/learning-beyond-gradients/), a coding agent studies execution traces, proposes a rule and tests the edit on the same inputs. Here we use downstream behavior to **optimize modules together**, then ask **which parts a small program can replace**. The agent runs during development. The released solvers run without an LLM.

| [Camera motion · 35 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) | [G1 motion retargeting · 24 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) |
|:---:|:---:|
| [![Two estimates of the same camera trajectory against ground truth](demos/camera.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) | [![A G1 landing the same jump under two different references](demos/pivot.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) |
| 758 lines on two CPU cores vs. WildPose, a 1.045B-parameter model | 3,679 bytes of retargeting code, with the same SONIC controller |

The silent videos use Chinese captions. [English viewing notes and sources](demos/README.md) explain the individual examples and the aggregate results.

## Four experiments

| Task | What changed | Result on the stated evaluation |
|---|---|---|
| [Camera motion](camera/) | Compare overlapping reconstructions to detect drift caused by moving foregrounds. | On 17 indoor sequences, **6.95 vs. 10.56 mm** mean ATE and **6.42×** inference speed versus WildPose on one A10 plus four CPU cores. |
| [Motion retargeting](pivot/) | Let the pelvis share a forward bend the waist cannot track. | On 52 new G1 clips, **9.9% lower tracking error** than EMR. Both completed 51 clips. One round of edits transferred the solver to H2. |
| [Motion planning](planning/) | Cross two path searches with two ways to assign speeds under load. | On Baxter, **411/576** requests passed within 200 ms including validation and replay, versus **306/576** for the best single change. |
| [Multi-object tracking](tracking/) | Keep the detector. Use nearby tracks to resolve identities after missed detections. | On 45 SportsMOT validation clips, the 119-line GapReturn replaced a 20.77M-parameter association model. HOTA was **77.992 vs. 77.859** and IDF1 fell by **3.234 points**. |

Robotics results come from simulation. The camera comparison reuses previously evaluated sequences. Tracking results depend on appearance features and access to future frames. See [evaluation scope](docs/evaluation.md) for the split, hardware and failure rules.

## Start with the evidence

```bash
git clone https://github.com/giogio444/heuristic-learning.git
cd heuristic-learning
python evidence/check.py
```

Only the Python standard library is needed. The check verifies both MP4s and all **13 measured source files**, then recomputes comparisons from the released records. For example, the 17 per-sequence times give 20.4 minutes on two CPU cores and 131.4 minutes for WildPose. This runs no models.

To exercise the vision code with synthetic inputs, use a fresh Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python tracking/check.py
python camera/check.py --compact
python evaluation/test_metrics.py
```

## Read the code and rerun a task

| Experiment | Readable entry | Measured implementation | Run and evaluate |
|---|---|---|---|
| Camera | [Sparse reconstruction](camera/hz604/sparse.py) | [hz604](compact/hz604.py) | [Camera protocol](camera/README.md) |
| Retargeting | [Pivot Lite](pivot/PivotLite.py) | [G1](compact/pivot_lite.py) · [H2](adapt/pivot_lite_h2.py) | [Replay metrics](pivot/README.md) |
| Planning | [Panda](planning/panda/timed.cpp) · [Baxter](planning/baxter/cpu.cpp) · [Payload](planning/load/) | [P5](compact/panda.cpp) · [P1](adapt/p1.cpp) · [Baxter](compact/baxter.cpp) · [Route](compact/load.cpp) · [Timing](compact/pace.cpp) · [Dual Panda](adapt/dual_panda_route.cpp) | [Build and score](planning/README.md) |
| Tracking | [Four association policies](tracking/) | [Online](compact/gap_return.py) · [Offline](compact/box_offline.py) · [Online + appearance](compact/centerline.py) · [Offline + appearance](compact/appearance_offline.py) | [MOT export](tracking/README.md) |

`python tools/measure.py` rebuilds ten compact implementations in memory on CPython 3.12 and checks byte equality. Three [adaptations](adapt/) are supplied directly. The [evaluation scripts](evaluation/) work with prepared inputs. Full reruns also require the datasets and external components listed in each task guide.

## Attribution

The exploration procedure builds on Jiayi Weng’s [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) and [revised exploration policy](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md). The two additions studied here are joint optimization across modules and incremental replacement of complex components.

Original code is available under the [MIT License](LICENSE). [Third-party credits](docs/credits.md) cover data, models, dependencies and video material. No pretrained weights or raw datasets are included.
