# [启发式学习的应用与扩展](https://arxiv.org/abs/2612.48653)

**Jiachen Zeng · Xiaoxiao Long** &nbsp; · &nbsp; 南京大学

**[arXiv:2612.48653](https://arxiv.org/abs/2612.48653)** · **[论文 PDF](https://arxiv.org/pdf/2612.48653)** · [BibTeX](#引用) &nbsp; · &nbsp; [启发式学习 Skill](skills/heuristic-learning/SKILL.md) · [极简源码](compact/) · [评测说明](docs/evaluation.md) · [演示视频](demos/README.zh-CN.md) · [English](README.md)

一小段程序能否媲美神经网络，或让机器人更容易跟上人的动作？我们在四项任务中验证了[翁家翌提出的启发式学习](https://trinkle23897.github.io/learning-beyond-gradients/)，并将它扩展到跨模块联合优化和复杂模块的逐步替换。

<table>
<tr>
<td width="50%" valign="top">

**单目相机运动恢复** · [35.2 秒 · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4)

https://github.com/user-attachments/assets/4b09dbbf-41c7-4487-a835-1d7afeae2897

双核 CPU 对比 10.45 亿参数的 WildPose

</td>
<td width="50%" valign="top">

**G1 动作重定向** · [23.8 秒 · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4)

https://github.com/user-attachments/assets/e58bdbe7-356d-4416-87c3-0d5bcfb70d54

同一次跳跃，两条参考轨迹，共用一个控制器

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Baxter 双臂规划** · [28 秒 · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/planning.mp4)

https://github.com/user-attachments/assets/24cdba97-75a2-4b18-8cd3-442cf5811a46

让双臂绕开隔板伸到下一层，和 pRRTC 同场对比

</td>
<td width="50%" valign="top">

**多目标跟踪** · [29 秒 · MP4](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/tracking.mp4)

https://github.com/user-attachments/assets/f6695bb4-5404-4493-b091-3d66de38598b

舞者交叉后，119 行代码还能认出同一个人吗？

</td>
</tr>
</table>

[单栏大画面、分镜时间和数据来源](demos/README.zh-CN.md) · 点击 MP4 可打开原文件。

## 四项任务的主要结果

| 任务 | 对比基线 | 我们的程序 | 核心指标 · 基线 → 我们 | 加速比 |
|---|---|---|---|---|
| [相机运动恢复](camera/)<br>17 段室内视频 | WildPose · 10.45 亿参数<br>A10 + 4 核 CPU | [758 行](evidence/release/compact/hz604.py)<br>双核 CPU | 平均轨迹误差 **−34.25%**<br>10.56 → 6.95 mm | **6.42×**<br>推理 |
| [动作重定向](pivot/)<br>G1 · 52 段新动作 | EMR<br>3,627 行 | [Pivot Lite](evidence/release/compact/pivot_lite.py)<br>105 行 | 跟踪误差 **−9.9%**<br>38.62 → 34.80 mm | **3.01×**<br>重定向 |
| [双臂规划](planning/#geometry-and-transfer)<br>Baxter · 1,470 条 | pRRTC · 1,582 行<br>A10 GPU | [388 行](compact/baxter.cpp)<br>单核 CPU | 通过复核 **+78 条**<br>1,390 → 1,468 | **28.93×**<br>逐题完整调用 |
| [多目标跟踪](tracking/)<br>SportsMOT · 45 段 | TDLP-bbox · 2,077 万参数<br>A10 GPU | [GapReturn](evidence/release/compact/gap_return.py)<br>119 行 · CPU 单线程 | HOTA **+0.133**<br>77.859 → 77.992<br>IDF1 −3.234 | **约 149×**<br>身份关联 |

加速比只计算表中标明的阶段。固定检测器后，身份关联耗时从每帧 **22.595 ms 降到 0.152 ms**。Baxter 的逐题完整调用从 219.843 降至 7.599 ms。pRRTC 每题初始化、传输并重置 GPU，这部分包含在完整调用中。[分项计时与源码统计](planning/#geometry-and-transfer)另列。G1 两种方法使用同一个 SONIC 控制器，均完成 **51/52** 段动作。Pivot Lite 只改写一轮就适配了 H2。

两项机器人实验均在仿真中完成。相机评测包含一段开发时用过的视频。[评测说明](docs/evaluation.md) · [完整结果与 Skill（论文 PDF）](docs/Heuristic-Learning-EN.pdf)

**[跟踪算法更新](tracking/#tracking-update)**　与论文版本相比，121 行的 GapReturn 在三组共 84 段视频上的在线关联耗时下降 **5.6–7.9%**，每帧临时分配峰值平均下降 **4.1–5.3%**。在提供外观特征的 39 段视频上，离线关联耗时下降 **7.5–13.0%**，临时内存分配峰值下降 **30.1–30.5%**。两项改进共输出 **916,645** 行结果，全部与论文程序逐行一致。

## 启发式学习 Skill 的两点拓展

我们的 [Skill](skills/heuristic-learning/SKILL.md) 以翁家翌在 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 中公开的 [ImageNet 修订版探索策略](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md) 为基础。翁家翌已提出交叉检验两项改动的相互影响，并在成绩提高后尝试删减旧规则。我们保留了原有的五种实验建议，针对多模块系统补充了两种。

**1. 跨模块联合优化。** 用系统最终表现决定怎样改写不同类型的程序，以及它们之间传递什么信息。模块之间无需传递梯度。在 [G1](pivot/) 上，我们固定控制器，让骨盆分担一部分腰部前倾。[30 段开发动作中有 15 段](evidence/pelvis-30.json)的参考姿态与人体示范偏差增大，机器人却更容易跟上，最终动作也更接近示范。另一次 [Baxter 带载实验](planning/) 允许同时改动路径搜索和配速。576 次试验中，联合优化后有 411 次在 200 ms 内完成规划、复核与回放，比 VAMP + TOPPRA 多 150 次，比最佳单项改写[多 105 次](evidence/planning.csv)。

**2. 用简单规则逐步替换复杂模块。** 固定输入，先让一条简单规则接手一个决定，再回放新旧方法意见不同的样本，判断哪些能力仍需保留。[GapReturn](tracking/) 保留了检测器，把判断目标身份的工作从关联网络交给了 119 行程序。在 SportsMOT 上，综合跟踪得分 HOTA 几乎没变，衡量身份保持能力的 IDF1 却下降了 3.234 分。回放球员身份互换的片段，就能看出简单规则在哪些情况下还不够用。

把下面这行发给 [Codex](https://github.com/openai/skills#installing-a-skill) 即可安装。

```text
$skill-installer install https://github.com/giogio444/heuristic-learning/tree/main/skills/heuristic-learning
```

安装后重启 Codex，可以从一个具体的失败开始。

> $heuristic-learning 参考姿态更像人了，机器人却更难跟上。设计一个最小回放实验，判断下一步该改哪条规则。

## 先核对结果

```bash
git clone https://github.com/giogio444/heuristic-learning.git
cd heuristic-learning
python evidence/check.py
```

第一步只需 Python 标准库。脚本核验四支视频的中英文版本和 **13 份实测源码**，再从随附记录重算结果。例如，逐段累加 17 段视频的推理用时，双核 CPU 为 20.4 分钟，WildPose 为 131.4 分钟。核算过程不加载模型。

在新的 Python 3.12 环境中运行以下命令，可以用合成输入检查视觉程序，并测试四个评测入口。

```bash
python -m pip install -r requirements.txt
python tracking/check.py
python camera/check.py --compact
python evaluation/test_metrics.py
```

## 最终代码与评测方法

| 任务 | 可读版 | 实测版 | 怎么评测 |
|---|---|---|---|
| 相机 | [稀疏重建](camera/hz604/sparse.py) | [hz604](evidence/release/compact/hz604.py) | [轨迹评测](camera/README.md) · 每段做一次相似变换对齐，计算三维相机中心误差的均方根，再对视频等权平均。 |
| 重定向 | [Pivot Lite](pivot/PivotLite.py) | [G1](evidence/release/compact/pivot_lite.py) · [H2](adapt/pivot_lite_h2.py) | [回放评测](pivot/README.md) · 固定控制器，分别比较参考与人体、执行与参考、执行与人体。失败动作也纳入误差统计。 |
| 规划 | [Panda](planning/panda/timed.cpp) · [Baxter](planning/baxter/cpu.cpp) · [带载](planning/load/) | [P5](compact/panda.cpp) · [P1](adapt/p1.cpp) · [Baxter](compact/baxter.cpp) · [路径](compact/load.cpp) · [配速](compact/pace.cpp) · [双 Panda](adapt/dual_panda_route.cpp) | [编译和计分](planning/README.md) · 固定单核 CPU 和相同请求，分别统计规划阶段和计入复核回放的全流程达标数。 |
| 跟踪 | [四种关联策略](tracking/) | [纯框在线](evidence/release/compact/gap_return.py) · [纯框离线](compact/box_offline.py) · [外观在线](compact/centerline.py) · [外观离线](evidence/release/compact/appearance_offline.py) | [导出和计分](tracking/README.md) · 同组共用检测和允许的外观特征，分别报告 HOTA、AssA 与 IDF1。 |

`python tools/measure.py` 在 CPython 3.12 中重建 10 份极简源码并逐字节核对。[另 3 份跨本体实现](adapt/)直接保留了实测文件。[评测脚本](evaluation/)读取预处理后的输入。完整复跑需要自行准备对应数据、控制器、模型和场景，具体依赖见各任务页面。

## 引用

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

## 来源与许可

原创代码采用 [MIT 许可](LICENSE)。第三方数据、模型、依赖和视频素材见[来源说明](docs/credits.md)。仓库不附模型权重或原始数据集。
