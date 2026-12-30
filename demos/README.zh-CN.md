# Just Heuristic Learning

[English](README.md) · **简体中文**　/　[项目主页](../README.zh-CN.md) · [论文（英文 PDF）](../docs/Heuristic-Learning-EN.pdf) · [素材来源](../docs/credits.md)

四支演示均为中文标注的静音版，可直接播放或下载 1080p、30 帧的 MP4。

## 单目相机运动恢复

https://github.com/user-attachments/assets/4b09dbbf-41c7-4487-a835-1d7afeae2897

[下载 MP4 · 35.2 秒 · 14.4 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4)

- **0–7 秒**　左侧是 Bonn 数据集的 `balloon2` 片段，右侧相机的位置和朝向由单目视频恢复。
- **7–18 秒**　灰线是真值，青色是几何程序，橙色是 WildPose。画面展示轨迹在水平面上的投影，误差按三维相机中心计算。两种方法在这段视频上的轨迹误差分别为 11.47 和 23.63 mm。局部放大选取了差距明显的一次转弯。
- **18–22 秒**　`crowd2` 中的人群移动会干扰相机定位。[红色标注的判断](../compact/hz604.py#L592)检查两张局部地图在重叠区首尾的相对朝向是否变化。阈值约为 8.1°。程序还会检查视差和重投影结果。
- **22–35 秒**　两排进度按[逐段实测用时](../evidence/race.csv)回放。20.4 分钟时，双核 CPU 已完成 17 段，WildPose 完成了前两段。片尾结果对 17 段视频等权平均，包含启动开销的结果见[评测页](../camera/README.md)。

## G1 动作重定向

https://github.com/user-attachments/assets/e58bdbe7-356d-4416-87c3-0d5bcfb70d54

[下载 MP4 · 23.8 秒 · 7.4 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4)

- **0–13.5 秒**　同一段 CMU 88_11 跳跃动作中，Pivot Lite 落地站稳，EMR 向前摔倒。两者都[超过了完成判据中的高度阈值](../evidence/jump.json)。这段已见动作不在后面的 52 段新动作中。
- **13.5–18.3 秒**　用 CMU 06_07 展示[骨盆分担前倾的规则](../compact/pivot_lite.py#L22)。只把分担比例从 0 改为 0.75，在 30 段开发动作上，平均跟踪误差从 46.60 降至 42.13 mm。前面的跳跃对照比较两套完整算法，不能把落地差异单独归因于这个系数。
- **18.3–23.8 秒**　52 段新动作中，双方都完成了 51 段，Pivot Lite 的平均跟踪误差低 9.9%。速度来自另外 47 段动作的预热计时，重定向速度为 EMR 的 3.01 倍，全流程耗时减少 13.0%。

## Baxter 双臂规划

https://github.com/user-attachments/assets/3f8023ec-18ad-40ae-8858-bdb6be82b7fc

[下载 MP4 · 28 秒 · 3.1 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/planning.mp4)

- **0–6 秒**　双手要从上层移到下一层。如果让 14 个关节从起点直接插值到终点，前臂会撞上隔板。红圈标出首次检测到的接触位置。
- **6–15.5 秒**　前后两个视角同步回放[388 行规划程序](../compact/baxter.cpp)求出的路径。双臂先收回，绕过隔板再伸入。画面采用简化外形，沿关节路径等弧长取 241 个姿态。这个货架场景单独生成，不计入评测。
- **15.5–19.5 秒**　在 [MotionBenchMaker](../planning/README.md#geometry-and-transfer) 的 1,470 条请求中，独立复核通过了我们的 1,468 条路径和 pRRTC 的 1,390 条路径。
- **19.5–28 秒**　另一组[带载实验](../evidence/planning.csv)要求规划、校验和回放合计在 200 毫秒内完成。VAMP + TOPPRA 通过 261 次，最好的单项改动通过 306 次。联合优化[路径搜索](../compact/load.cpp)和[时间分配](../compact/pace.cpp)后通过 411 次。片尾的平均耗时只计规划。

## 多目标跟踪

https://github.com/user-attachments/assets/95a7565f-38e8-4333-aaf3-77bd3c3677ee

[下载 MP4 · 29 秒 · 11.6 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/tracking.mp4)

- **0–18 秒**　两种方法接收相同的检测框和置信度。黄框跟随原编号，蓝框标出 TDLP-bbox 给同一舞者分配的新编号。在 DanceTrack 0007 中，5 号变成 7 号，在 0030 中，2 号变成 1 号。第一段交叉处有慢放，算法没有输出的帧不补框。
- **18–23 秒**　短暂失配后，[GapReturn](../compact/gap_return.py#L9-L14)在预测线段上寻找离检测结果最近的点，给突然减速留出余地。注意第 648 帧重新出现的 1 号。
- **23–29 秒**　在 [SportsMOT 验证集的 45 段视频](../tracking/README.md)上，单线程 CPU 的身份关联耗时从对照方法在 A10 上的 22.595 降至 0.152 毫秒/帧，不含检测。HOTA 接近，IDF1 低 3.234 分。前面的两个交叉镜头是特意选出的成功案例，在 [DanceTrack 的 9 段复核视频](../evidence/tracking.csv)上，TDLP-bbox 的 HOTA 更高，为 71.857，GapReturn 为 67.987。
