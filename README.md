# [Applications and Extensions of Heuristic Learning](https://arxiv.org/abs/2612.48653)

**Jiachen Zeng · Xiaoxiao Long** &nbsp; · &nbsp; Nanjing University

**[arXiv:2612.48653](https://arxiv.org/abs/2612.48653)** · **[PDF](https://arxiv.org/pdf/2612.48653)** · [BibTeX](#citation) &nbsp; · &nbsp; [Skill](skills/heuristic-learning/SKILL.en.md) · [Compact code](compact/) · [Evaluation](docs/evaluation.md) · [Demos](demos/README.md) · [简体中文](README.zh-CN.md)

Can a small program match a learned model or make a robot easier to control? We extend [Jiayi Weng’s Heuristic Learning](https://trinkle23897.github.io/learning-beyond-gradients/) to optimize programs together and replace complex modules one decision at a time.

<table>
<tr>
<td width="50%" valign="top">

**Camera motion** · [35.2 s · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4)

https://github.com/user-attachments/assets/1e0978a7-a263-471e-a645-88520f58ace6

Two CPU cores vs. WildPose (1.045B parameters)

</td>
<td width="50%" valign="top">

**G1 retargeting** · [23.8 s · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4)

https://github.com/user-attachments/assets/1b81b71b-1369-4c31-8100-6668c38b7154

One jump, two references, the same controller

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Baxter planning** · [28 s · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/planning.en.mp4)

https://github.com/user-attachments/assets/dc6ecf95-88f4-447b-a933-ff9549bbdce5

Move both hands down a shelf. Compare with pRRTC.

</td>
<td width="50%" valign="top">

**Multi-object tracking** · [29 s · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/tracking.en.mp4)

https://github.com/user-attachments/assets/46223ab1-2a0e-477f-a91f-3c493ef18ac7

Can 119 lines follow a dancer through a crossing?

</td>
</tr>
</table>

[Full-width videos, timestamps and sources](demos/README.md) · Click MP4 for a direct copy.

## Results at a glance

| Task | Baseline | Our program | Result · baseline → ours | Speedup |
|---|---|---|---|---|
| [Camera motion](camera/)<br>17 indoor videos | WildPose · 1.045B params<br>A10 + 4 CPU cores | [758 lines](evidence/release/compact/hz604.py)<br>2 CPU cores | Mean ATE **−34.25%**<br>10.56 → 6.95 mm | **6.42×**<br>Inference |
| [Retargeting](pivot/)<br>G1 · 52 new clips | EMR<br>3,627 lines | [Pivot Lite](evidence/release/compact/pivot_lite.py)<br>105 lines | Tracking error **−9.9%**<br>38.62 → 34.80 mm | **3.01×**<br>Retargeting |
| [Arm planning](planning/#geometry-and-transfer)<br>Baxter · 1,470 requests | pRRTC · 1,582 lines<br>A10 GPU | [388 lines](compact/baxter.cpp)<br>1 CPU core | **+78** valid paths<br>1,390 → 1,468 | **28.93×**<br>Full call per request |
| [Multi-object tracking](tracking/)<br>SportsMOT · 45 videos | TDLP-bbox · 20.77M params<br>A10 GPU | [GapReturn](evidence/release/compact/gap_return.py)<br>119 lines · 1 CPU thread | HOTA **+0.133**<br>77.859 → 77.992<br>IDF1 −3.234 | **≈149×**<br>Association |

Speedups cover the named stage. With the detector fixed, association time fell from **22.595 to 0.152 ms/frame**. On Baxter, full calls averaged 219.843 and 7.599 ms. This comparison includes pRRTC’s per-request GPU setup, transfers and reset. [Timing and source counts](planning/#geometry-and-transfer) give the breakdown. Both G1 methods completed **51/52** clips with the same SONIC controller. One revision adapted Pivot Lite to H2.

Both robot studies ran in simulation. The camera re-evaluation includes one video used for diagnosis. [Evaluation details](docs/evaluation.md) · [Full results and Skill (PDF)](docs/Heuristic-Learning-EN.pdf)

**[Tracking update](tracking/#tracking-update).** Compared with the paper version, the 121-line GapReturn cut online association time by **5.6–7.9%** and mean per-frame peak allocation by **4.1–5.3%** across the three splits (84 clips). On the 39 clips with appearance features, offline association took **7.5–13.0%** less time and reduced peak memory allocation per clip by **30.1–30.5%**. All **916,645** output rows matched the paper programs exactly.

## The skill and our two extensions

Our [Heuristic Learning skill](skills/heuristic-learning/SKILL.md) builds on Jiayi Weng’s [revised ImageNet exploration policy](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md) from [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). His policy already tests how two edits interact and prunes rules after a gain. We kept its five experiment prompts and added two for systems with multiple components.

**1. Joint optimization across modules.** Use the final outcome to revise both the programs and the information they exchange. No gradients need to pass between them. On [G1](pivot/), we kept the controller fixed and shifted part of the forward lean from the waist to the pelvis. In [15 of 30 development clips](evidence/pelvis-30.json), the reference pose became less accurate, yet the robot tracked it better and moved closer to the human demonstration. On [Baxter](planning/), we could change both path search and timing. In a separate test under load, 411 of 576 trials finished within 200 ms, up from 261 with VAMP + TOPPRA and [306 with the best single change](evidence/planning.csv).

**2. Replace complex modules one decision at a time.** Keep the inputs fixed, give one decision to a simple rule and replay the cases where the rule and the original module disagree. In [GapReturn](tracking/), we kept the detector and replaced the network that assigns identities. On SportsMOT, HOTA barely changed while IDF1 fell by 3.234 points. Replaying the identity switches tells us which decisions still need work.

[Read the skill in English](skills/heuristic-learning/SKILL.en.md) or install it by pasting this line into [Codex](https://github.com/openai/skills#installing-a-skill).

```text
$skill-installer install https://github.com/giogio444/heuristic-learning/tree/main/skills/heuristic-learning
```

After installation, restart Codex and try it on a specific failure.

> $heuristic-learning The reference pose is closer to the demonstration, but the robot tracks it less accurately. What is the smallest replay experiment that would tell us which rule to change?

## Start with the evidence

```bash
git clone https://github.com/giogio444/heuristic-learning.git
cd heuristic-learning
python evidence/check.py
```

Only the Python standard library is needed. The check verifies all eight video files and all **13 measured source files**, then recomputes comparisons from the released records. For example, the 17 per-sequence times give 20.4 minutes on two CPU cores and 131.4 minutes for WildPose. This runs no models.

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
| Camera | [Sparse reconstruction](camera/hz604/sparse.py) | [hz604](evidence/release/compact/hz604.py) | [Camera protocol](camera/README.md) |
| Retargeting | [Pivot Lite](pivot/PivotLite.py) | [G1](evidence/release/compact/pivot_lite.py) · [H2](adapt/pivot_lite_h2.py) | [Replay metrics](pivot/README.md) |
| Planning | [Panda](planning/panda/timed.cpp) · [Baxter](planning/baxter/cpu.cpp) · [Payload](planning/load/) | [P5](compact/panda.cpp) · [P1](adapt/p1.cpp) · [Baxter](compact/baxter.cpp) · [Route](compact/load.cpp) · [Timing](compact/pace.cpp) · [Dual Panda](adapt/dual_panda_route.cpp) | [Build and score](planning/README.md) |
| Tracking | [Four association policies](tracking/) | [Online](evidence/release/compact/gap_return.py) · [Offline](compact/box_offline.py) · [Online + appearance](compact/centerline.py) · [Offline + appearance](evidence/release/compact/appearance_offline.py) | [MOT export](tracking/README.md) |

`python tools/measure.py` rebuilds ten compact implementations in memory on CPython 3.12 and checks byte equality. Three [adaptations](adapt/) are supplied directly. The [evaluation scripts](evaluation/) work with prepared inputs. Full reruns also require the datasets and external components listed in each task guide.

## Citation

```bibtex
@misc{zeng2026applicationsextensionsheuristiclearning,
  title         = {Applications and Extensions of Heuristic Learning: Joint Optimization and Incremental Module Replacement in Robotics and Computer Vision},
  author        = {Jiachen Zeng and Xiaoxiao Long},
  year          = {2026},
  eprint        = {2612.48653},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.48653}
}
```

## License and credits

Original code is available under the [MIT License](LICENSE). [Third-party credits](docs/credits.md) cover data, models, dependencies and video material. No pretrained weights or raw datasets are included.
