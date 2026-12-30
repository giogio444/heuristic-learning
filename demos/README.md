# Just Heuristic Learning

**English** · [简体中文](README.zh-CN.md)　/　[Project overview](../README.md)

[Camera motion · 35.2 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4) · [G1 retargeting · 23.8 s](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4) · [Data and credits](../docs/credits.md)

Both clips are silent 1920 × 1080 H.264 videos at 30 fps with English captions. Click either image to open the original MP4. If your browser downloads the file, play it locally.

## Camera motion

[![Camera trajectories compared with ground truth](camera.en.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4)

- **0–7 s.** A monocular clip from Bonn, `balloon2`, alongside the recovered camera. The little screen follows the estimated position and orientation.
- **7–18 s.** Gray shows the reference trajectory. Teal is our geometric program. Orange is WildPose. The picture is a horizontal projection. Three-dimensional errors are 11.47 and 23.63 mm on this clip. The close-up pauses on a turn with a large difference.
- **18–22 s.** In `crowd2`, moving people can dominate matches. The [highlighted rule](../compact/hz604.py#L592) checks how much the relative orientation of two local maps changes across their overlap. The threshold corresponds to about 8°. The solver also checks parallax and reprojection support.
- **22–35 s.** The timeline replays [measured inference costs](../evidence/race.csv) in a common sequence order. At 20.4 minutes the CPU program has finished all 17 clips. WildPose has finished two. The final numbers average all 17 clips, with startup reported separately in [the task guide](../camera/README.md).

## Motion retargeting

[![Jump landing in simulation](pivot.en.jpg)](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4)

- **0–13.5 s.** The same G1 robot and frozen SONIC controller follow references from two retargeters on CMU 88_11. Pivot Lite lands upright while EMR falls forward. Both [exceed the completion threshold](../evidence/jump.json). This clip illustrates the severity of a failure and is outside the 52 new clips.
- **13.5–18.3 s.** A separate motion, CMU 06_07, illustrates the [pelvis rule](../compact/pivot_lite.py#L22). Changing the share from 0 to 0.75 lowered mean tracking error from 46.60 to 42.13 mm over 30 development clips. The jump compares complete solvers and cannot isolate the effect of that edit.
- **18.3–23.8 s.** On 52 new motions both methods completed 51. Pivot Lite reduced tracking error by 9.9%. The 3.01× speed figure measures retargeting alone on a separate warmed-up sample. Full replay time fell by 13.0%.
