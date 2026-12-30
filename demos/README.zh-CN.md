# Just Heuristic Learning

[English](README.md) · **简体中文**　/　[项目主页](../README.zh-CN.md)

[单目相机运动恢复 · 35.2 秒](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) · [G1 动作重定向 · 23.8 秒](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4) · [数据与素材来源](../docs/credits.md)

两支视频均为中文标注的静音版，分辨率 1920 × 1080，每秒 30 帧。点击预览图打开 MP4。

## 单目相机运动恢复

[![Bonn 的 balloon2 片段上，两种方法估计的相机轨迹与真值对比](camera.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4)

- **0–7 秒**　左侧是 Bonn 数据集的 `balloon2` 片段，右侧相机的位置和朝向由单目视频恢复。
- **7–18 秒**　灰线是真值，青色是几何程序，橙色是 WildPose。画面展示轨迹在水平面上的投影，误差按三维相机中心计算。两种方法在这段视频上的轨迹误差分别为 11.47 和 23.63 mm。局部放大选取了差距明显的一次转弯。
- **18–22 秒**　`crowd2` 中的人群移动会干扰相机定位。[红色标注的判断](../compact/hz604.py#L592)检查两张局部地图在重叠区首尾的相对朝向是否变化。阈值约为 8.1°。程序还会检查视差和重投影结果。
- **22–35 秒**　两排进度按[逐段实测用时](../evidence/race.csv)回放。20.4 分钟时，双核 CPU 已完成 17 段，WildPose 完成了前两段。片尾结果对 17 段视频等权平均，包含启动开销的结果见[评测页](../camera/README.md)。

## G1 动作重定向

[![同一个 G1 机器人和 SONIC 控制器跟踪两条跳跃轨迹](pivot.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.mp4)

- **0–13.5 秒**　同一段 CMU 88_11 跳跃动作中，Pivot Lite 落地站稳，EMR 向前摔倒。两者都[超过了完成判据中的高度阈值](../evidence/jump.json)。这段已见动作不在后面的 52 段新动作中。
- **13.5–18.3 秒**　用 CMU 06_07 展示[骨盆分担前倾的规则](../compact/pivot_lite.py#L22)。只把分担比例从 0 改为 0.75，在 30 段开发动作上，平均跟踪误差从 46.60 降至 42.13 mm。前面的跳跃对照比较两套完整算法，不能把落地差异单独归因于这个系数。
- **18.3–23.8 秒**　52 段新动作中，双方都完成了 51 段，Pivot Lite 的平均跟踪误差低 9.9%。速度来自另外 47 段动作的预热计时，重定向速度为 EMR 的 3.01 倍，全流程耗时减少 13.0%。
