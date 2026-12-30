# 启发式学习

[English](README.md) · **简体中文**　/　[启发式学习 Skill](skills/heuristic-learning/SKILL.md) · [评测说明](docs/evaluation.md) · [极简源码](compact/) · [演示视频](demos/README.zh-CN.md) · [MIT 许可](LICENSE)

我们用[翁家翌提出的启发式学习](https://trinkle23897.github.io/learning-beyond-gradients/)开发了一组简洁的程序，在**单目相机运动恢复、人形机器人动作重定向、机械臂运动规划和多目标跟踪**四项任务上都取得了有竞争力的结果。

以相机运动恢复为例，在 17 段室内视频上，我们的 758 行程序仅用双核 CPU，推理速度就达到了 WildPose（10.45 亿参数，单张 A10 GPU 加四核 CPU）的 **6.42 倍**，平均轨迹误差低 **34.25%**。

| [单目相机运动恢复 · 35 秒](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) | [G1 动作重定向 · 24 秒](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) |
|:---:|:---:|
| [![两种相机轨迹估计与真值对比](demos/camera.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) | [![同一控制器跟踪两条不同的跳跃参考轨迹](demos/pivot.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) |
| 双核 CPU 上的 758 行代码，与 10.45 亿参数的 WildPose 对比 | 同一个 SONIC 控制器，重定向程序只有 3,679 字节 |

点击画面打开中文版视频。[演示说明](demos/README.zh-CN.md)列出了每个镜头的片段来源和统计范围。

## 启发式学习 Skill 的两点拓展

我们的 [Skill](skills/heuristic-learning/SKILL.md) 以翁家翌在 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 中公开的 [ImageNet 修订版探索策略](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md) 为基础。翁家翌已提出交叉检验两项改动的相互影响，并在成绩提高后尝试删减旧规则。我们保留了原有的五种实验建议，针对多模块系统补充了两种。

**1. 跨模块联合优化。** 用系统最终表现决定怎样改写不同类型的程序，以及它们之间传递什么信息。模块之间无需传递梯度。在 [G1](pivot/) 上，我们固定控制器，让骨盆分担一部分腰部前倾。[30 段开发动作中有 15 段](evidence/pelvis-30.json)的参考姿态与人体示范偏差增大，机器人却更容易跟上，最终动作也更接近示范。在 [Baxter](planning/) 上，路径搜索和配速都可以改。交叉测试四种组合后，联合改写在 200 ms 内完成了 411 次规划、复核与回放，比最佳单项改写[多 105 次](evidence/planning.csv)。

**2. 用简单规则逐步替换复杂模块。** 固定输入，先让一条简单规则接手一个决定，再回放新旧方法意见不同的样本，判断哪些能力仍需保留。[GapReturn](tracking/) 保留了检测器，把判断目标身份的工作从关联网络交给了 119 行程序。在 SportsMOT 上，综合跟踪得分 HOTA 几乎没变，衡量身份保持能力的 IDF1 却下降了 3.234 分。回放球员身份互换的片段，就能看出简单规则在哪些情况下还不够用。

把下面这行发给 [Codex](https://github.com/openai/skills#installing-a-skill) 即可安装。

```text
$skill-installer install https://github.com/giogio444/heuristic-learning/tree/main/skills/heuristic-learning
```

安装后重启 Codex，可以从一个具体的失败开始。

> $heuristic-learning 参考姿态更像人了，机器人却更难跟上。设计一个最小回放实验，判断下一步该改哪条规则。

## 四项实验

| 任务 | 从反馈中得到的规则 | 对应评测结果 |
|---|---|---|
| [相机运动恢复](camera/) | 用重叠片段相互校验，识别移动前景带来的定位漂移。 | 17 段室内视频复测，平均绝对轨迹误差 **6.95 对 10.56 mm**。相对使用一张 A10 和四核 CPU 的 WildPose，双核 CPU 推理速度为其 **6.42 倍**。 |
| [动作重定向](pivot/) | 腰关节跟不上前倾动作时，让骨盆分担转角。 | G1 上 52 段新动作，跟踪误差比 EMR **低 9.9%**，双方均完成 51 段。换到 H2 只改写了一轮。 |
| [机械臂规划](planning/) | 将两种路径搜索与两种负载约束下的配速方法交叉组合。 | Baxter 的 576 次请求中，计入独立复核和回放，联合改写在 200 ms 内通过 **411 次**，最佳单项改写通过 **306 次**。 |
| [多目标跟踪](tracking/) | 保留检测器，利用相邻目标的运动判断遮挡后重现的身份。 | SportsMOT 验证集 45 段，119 行 GapReturn 接替 2,077 万参数的关联网络。HOTA 为 **77.992 对 77.859**，IDF1 低 **3.234 分**。 |

两项机器人实验均在仿真中完成。相机复测包含开发时看过的片段。跟踪方法按能否使用外观特征和未来帧分别比较。详见[数据划分和统计方法](docs/evaluation.md)。

## 先核对结果

```bash
git clone https://github.com/giogio444/heuristic-learning.git
cd heuristic-learning
python evidence/check.py
```

第一步只需 Python 标准库。脚本核验两支视频的中英文版本和 **13 份实测源码**，再从随附记录重算结果。例如，逐段累加 17 段视频的推理用时，双核 CPU 为 20.4 分钟，WildPose 为 131.4 分钟。核算过程不加载模型。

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
| 相机 | [稀疏重建](camera/hz604/sparse.py) | [hz604](compact/hz604.py) | [轨迹评测](camera/README.md) · 每段做一次相似变换对齐，计算三维相机中心误差的均方根，再对视频等权平均。 |
| 重定向 | [Pivot Lite](pivot/PivotLite.py) | [G1](compact/pivot_lite.py) · [H2](adapt/pivot_lite_h2.py) | [回放评测](pivot/README.md) · 固定控制器，分别比较参考与人体、执行与参考、执行与人体。失败动作也纳入误差统计。 |
| 规划 | [Panda](planning/panda/timed.cpp) · [Baxter](planning/baxter/cpu.cpp) · [带载](planning/load/) | [P5](compact/panda.cpp) · [P1](adapt/p1.cpp) · [Baxter](compact/baxter.cpp) · [路径](compact/load.cpp) · [配速](compact/pace.cpp) · [双 Panda](adapt/dual_panda_route.cpp) | [编译和计分](planning/README.md) · 固定单核 CPU 和相同请求，分别统计规划阶段和计入复核回放的全流程达标数。 |
| 跟踪 | [四种关联策略](tracking/) | [纯框在线](compact/gap_return.py) · [纯框离线](compact/box_offline.py) · [外观在线](compact/centerline.py) · [外观离线](compact/appearance_offline.py) | [导出和计分](tracking/README.md) · 同组共用检测和允许的外观特征，分别报告 HOTA、AssA 与 IDF1。 |

`python tools/measure.py` 在 CPython 3.12 中重建 10 份极简源码并逐字节核对。[另 3 份跨本体实现](adapt/)直接保留了实测文件。[评测脚本](evaluation/)读取预处理后的输入。完整复跑需要自行准备对应数据、控制器、模型和场景，具体依赖见各任务页面。

## 来源与许可

原创代码采用 [MIT 许可](LICENSE)。第三方数据、模型、依赖和视频素材见[来源说明](docs/credits.md)。仓库不附模型权重或原始数据集。
