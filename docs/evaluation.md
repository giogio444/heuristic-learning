# Evaluation guide · 评测说明

[English](../README.md) · [中文](../README.zh-CN.md)

The [paper revision](https://github.com/giogio444/heuristic-learning/tree/07aae51ff077b46a40a29dc4dcc8f468eb47a2a8) pairs the original evaluators with the exact solvers used for the tables. For current code, `tools/measure.py` checks the compact implementations against their readable sources. For the paper, `evidence/check.py` verifies the files listed in [the measured manifest](../evidence/measured.json).

复现论文中的整套评测请使用 [论文版本](https://github.com/giogio444/heuristic-learning/tree/07aae51ff077b46a40a29dc4dcc8f468eb47a2a8)。当前分支的相机、G1 和多目标跟踪算法已优化，原始实测程序保留在 [归档目录](../evidence/release/compact/)。

## Three levels of verification

| Level | What to run | What it establishes |
|---|---|---|
| Published records | `python evidence/check.py` | Matches SHA-256 for 13 solver files and eight MP4s. Recomputes statistics and differences from the included measurements. No third-party packages. |
| Implementation checks | `python tools/measure.py` on CPython 3.12, then the checks below | Recreates 10 compact files in memory and compares bytes. Synthetic inputs check interfaces and numerical agreement. |
| New evaluation | Follow a task guide, prepare inputs and run its adapter | Produces results on the supplied inputs. Full benchmark reruns require external data, upstream implementations and matching splits. |

**核算结果。** 在仓库根目录运行 `python evidence/check.py`。脚本核验 13 份源码和四支视频的中英文版本，再从动作级、视频级或汇总记录重算相应的统计量。跟踪表只提供汇总得分，无法由此重建逐帧身份或置信区间。

**检验实现。** 在 CPython 3.12 下运行 `python tools/measure.py`，依次得到可读版有效行数、字节数、压缩版有效行数、字节数。统计排除空行、注释和文档字符串，共享库和模型不计入。10 份极简文件均能从可读实现重建，3 份适配程序直接按实测版本提供。`tools/compact.py` 会写入极简目录，复核时用只读的 `measure.py` 即可。

**重跑实验。** 以下命令从仓库根目录运行。评测脚本接收已准备的输入。复现原表还需要相同的序列清单、模型、场景、预处理和硬件。仓库提供核心算法和评测接口，详细输入格式见各任务页面。

| Task · 任务 | Synthetic check · 接口自检 | Evaluate your inputs · 使用自己的数据 |
|---|---|---|
| [Camera · 相机](../camera/README.md) | `python camera/check.py --compact` | `python evaluation/camera.py clip.npz pred.npz --truth centers_m.npy` |
| [G1 · 重定向](../pivot/README.md) | `python pivot/check.py --compact` | `python evaluation/retargeting.py replay.npz` |
| [Planning · 规划](../planning/README.md) | `COMPACT=1 bash planning/build.sh` then `python planning/check.py` | `python evaluation/planning.py requests.csv` |
| [Tracking · 跟踪](../tracking/README.md) | `python tracking/check.py` | `python evaluation/tracking.py box_online detections.npz sequence.txt` then TrackEval |

Without ground truth, [inspect prediction support and motion](../evaluation/camera_quality.md) with `python evaluation/camera_quality.py pred.npz --summary-only`. This does not measure accuracy.

没有真值时，可用[相机轨迹诊断](../evaluation/camera_quality.md)检查支持点数量与运动突变，不能据此判断精度。

## Metrics and splits · 统计口径

- **相机。** 列表为 Bonn 5 段、TUM 2 段、Wild-SLAM MoCap 10 段。共 14,568 帧，每段单独做一次 Sim(3) 对齐。每段取三维相机中心误差的均方根，再对视频等权平均。推理计入读图、加载权重和求解。另列进程启动开销。`table_tracking2` 曾用于诊断，Bonn 上 WildPose 按其配置额外裁边。
- **重定向。** 人体与机器人参考或执行的对比按 30 Hz 取样，缩放人体并对齐髋中心。跟踪按 50 Hz 取样，扣除各自根部平移后比较 12 个关节的位置。骨盆或腕踝高度误差超过 25 cm，或根部旋转误差超过 1 rad，该段即未完成，失败后仍计误差。52 段新增动作中 47 段来自同一表演者。H2 复用了 197 段已见动作。
- **带载规划。** 每机型 48 组端点、4 种负载、3 个种子。两种路径搜索和两种配速交叉组成四组。先要求独立验证通过，再分别按规划与全流程是否在 200 ms 内计数。联合改写的额外通过数等于联合方案通过数减去最佳单项改写的通过数。几何路径、带载规划和 128 个新布局上的适配是三个独立实验。
- **跟踪。** 纯框方法只读坐标与置信度，外观组另给同一份 512 维 OSNet 向量。在线方法不修改过去的输出。SportsMOT 45 段验证集使用本域权重，30 段迁移集沿用 DanceTrack 设置，两组分开比较。耗时只计身份关联，不计检测和特征抽取。

## Evidence index

- [G1/H2](../evidence/retargeting.csv) · [paired pelvis ablation](../evidence/pelvis-30.json) · [jump](../evidence/jump.json). In the JSON, `off` means no pelvis share and `lite` means 0.75. `local`, `track` and `human` are the three errors in millimeters.
- [Planning](../evidence/planning.csv). Eight aggregate rows, 576 requests each. Rows with the same robot use the same requests.
- [Tracking](../evidence/tracking.csv) · [paired tracking update](../evidence/tracking-update.csv). One in-domain result and four information settings on each of two transfer subsets. Deltas from printed values may differ by the last decimal from unrounded estimates.
- [Camera](../evidence/camera-17.csv) · [per-sequence CPU and WildPose measurements](../evidence/race.csv) · [aligned balloon2 centers](../evidence/balloon-trajectory.csv).
- [Measured code manifest](../evidence/measured.json) · [video manifest](../evidence/video-check.json). The code manifest covers the solvers used for the measurements. Evaluation adapters and smoke tests are distributed separately from those measured programs.
