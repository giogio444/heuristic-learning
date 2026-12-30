# Heuristic Learning

**English** · [简体中文](README.zh-CN.md)　/　[Skill](skills/heuristic-learning/SKILL.en.md) · [Evaluation](docs/evaluation.md) · [Compact code](compact/) · [Demos](demos/) · [MIT](LICENSE)

We used [Jiayi Weng’s Heuristic Learning](https://trinkle23897.github.io/learning-beyond-gradients/) to build compact programs for **monocular camera motion recovery, humanoid motion retargeting, robot arm motion planning and multi-object tracking**. They achieved strong results across all four tasks.

On 17 indoor videos, our 758-line camera motion solver ran on two CPU cores at **6.42× the inference speed** of WildPose, a 1.045-billion-parameter model running on an A10 GPU and four CPU cores. Its mean trajectory error was **34.25% lower**.

| [Camera motion · 35 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4) | [G1 motion retargeting · 24 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4) |
|:---:|:---:|
| [![Two estimates of the same camera trajectory against ground truth](demos/camera.en.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4) | [![A G1 landing the same jump under two different references](demos/pivot.en.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4) |
| 758 lines on two CPU cores vs. WildPose, a 1.045B-parameter model | 3,679 bytes of retargeting code, with the same SONIC controller |

Select a preview to open the English video. [Viewing notes](demos/README.md) explain each scene and the aggregate results.

## The skill and our two extensions

Our [Heuristic Learning skill](skills/heuristic-learning/SKILL.md) builds on Jiayi Weng’s [revised ImageNet exploration policy](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md) from [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). His policy already tests how two edits interact and prunes rules after a gain. We kept its five experiment prompts and added two for systems with multiple components.

**1. Joint optimization across modules.** Use the final outcome to revise both the programs and the information they exchange. No gradients need to pass between them. On [G1](pivot/), we kept the controller fixed and shifted part of the forward lean from the waist to the pelvis. In [15 of 30 development clips](evidence/pelvis-30.json), the reference pose became less accurate, yet the robot tracked it better and moved closer to the human demonstration. On [Baxter](planning/), we could change both path search and timing. Testing all four combinations showed that changing both yielded [105 more on-time completions](evidence/planning.csv) than the best single change.

**2. Replace complex modules one decision at a time.** Keep the inputs fixed, give one decision to a simple rule and replay the cases where the rule and the original module disagree. In [GapReturn](tracking/), we kept the detector and replaced the network that assigns identities. On SportsMOT, HOTA barely changed while IDF1 fell by 3.234 points. Replaying the identity switches tells us which decisions still need work.

[Read the skill in English](skills/heuristic-learning/SKILL.en.md) or install it by pasting this line into [Codex](https://github.com/openai/skills#installing-a-skill).

```text
$skill-installer install https://github.com/giogio444/heuristic-learning/tree/main/skills/heuristic-learning
```

After installation, restart Codex and try it on a specific failure.

> $heuristic-learning The reference pose is closer to the demonstration, but the robot tracks it less accurately. What is the smallest replay experiment that would tell us which rule to change?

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

Only the Python standard library is needed. The check verifies all four video files and all **13 measured source files**, then recomputes comparisons from the released records. For example, the 17 per-sequence times give 20.4 minutes on two CPU cores and 131.4 minutes for WildPose. This runs no models.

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

## License and credits

Original code is available under the [MIT License](LICENSE). [Third-party credits](docs/credits.md) cover data, models, dependencies and video material. No pretrained weights or raw datasets are included.
