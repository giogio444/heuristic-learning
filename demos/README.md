# Just Heuristic Learning

**English** · [简体中文](README.zh-CN.md)　/　[Project overview](../README.md) · [Paper (PDF)](../docs/Heuristic-Learning-EN.pdf) · [Credits](../docs/credits.md)

Four silent demos with English captions. Play them here or download the 1080p, 30 fps MP4 files.

## Camera motion

https://github.com/user-attachments/assets/1e0978a7-a263-471e-a645-88520f58ace6

[Download MP4 · 35.2 s · 13.5 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4)

- **0–7 s.** A monocular clip from Bonn, `balloon2`, alongside the recovered camera. The little screen follows the estimated position and orientation.
- **7–18 s.** Gray shows the reference trajectory. Teal is our geometric program. Orange is WildPose. The picture is a horizontal projection. Three-dimensional errors are 11.47 and 23.63 mm on this clip. The close-up pauses on a turn with a large difference.
- **18–22 s.** In `crowd2`, moving people can dominate matches. The [highlighted rule](../compact/hz604.py#L592) checks how much the relative orientation of two local maps changes across their overlap. The threshold corresponds to about 8°. The solver also checks parallax and reprojection support.
- **22–35 s.** The timeline replays [measured inference costs](../evidence/race.csv) in a common sequence order. At 20.4 minutes the CPU program has finished all 17 clips. WildPose has finished two. The final numbers average all 17 clips, with startup reported separately in [the task guide](../camera/README.md).

## G1 retargeting

https://github.com/user-attachments/assets/1b81b71b-1369-4c31-8100-6668c38b7154

[Download MP4 · 23.8 s · 7.8 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/pivot.en.mp4)

- **0–13.5 s.** The same G1 robot and frozen SONIC controller follow references from two retargeters on CMU 88_11. Pivot Lite lands upright while EMR falls forward. Both [exceed the completion threshold](../evidence/jump.json). This clip illustrates the severity of a failure and is outside the 52 new clips.
- **13.5–18.3 s.** A separate motion, CMU 06_07, illustrates the [pelvis rule](../compact/pivot_lite.py#L22). Changing the share from 0 to 0.75 lowered mean tracking error from 46.60 to 42.13 mm over 30 development clips. The jump compares complete solvers and cannot isolate the effect of that edit.
- **18.3–23.8 s.** On 52 new motions both methods completed 51. Pivot Lite reduced tracking error by 9.9%. The 3.01× speed figure measures retargeting alone on a separate warmed-up sample. Full replay time fell by 13.0%.

## Baxter planning

https://github.com/user-attachments/assets/c9a70a04-65f0-4275-98db-475ee6a6839d

[Download MP4 · 28 s · 3.1 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/planning.en.mp4)

- **0–6 s.** Move both hands down a level. The red ring marks the first sampled shelf contact when the 14 joint angles move directly from start to goal.
- **6–15.5 s.** Two views of the same [388-line planner’s path](../compact/baxter.cpp). The hands pull back, clear the shelf and reach in again. We replay 241 equally spaced samples along the joint path, with a simplified robot shell. This generated rack was selected for illustration and is outside the benchmark.
- **15.5–19.5 s.** On [MotionBenchMaker](../planning/README.md#geometry-and-transfer), 1,468 of 1,470 paths passed independent checks, compared with 1,390 for pRRTC.
- **19.5–28 s.** A [separate experiment](../evidence/planning.csv) tests [search](../compact/load.cpp) and [timing](../compact/pace.cpp) under load. Planning, validation and replay together must finish within 200 ms. Changing both yielded 411 passes, up from 261 with VAMP + TOPPRA and 306 with the best single change. The final milliseconds measure planning alone.

## Multi-object tracking

https://github.com/user-attachments/assets/51f012ba-3a82-4e31-8bad-24c0d2b11b98

[Download MP4 · 29 s · 11.7 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/tracking.en.mp4)

- **0–18 s.** On two selected DanceTrack crossings, both trackers receive the same boxes and scores. Yellow follows the original ID. Cyan marks the new ID assigned to the same dancer by TDLP-bbox. In sequence 0007 it changes from 5 to 7. In 0030 it changes from 2 to 1. The first crossing is slowed down. Missing outputs stay blank.
- **18–23 s.** After a gap, [GapReturn](../compact/gap_return.py#L9-L14) compares each detection with the closest point along the predicted segment. This allows the dancer to slow down. Watch ID 1 return at frame 648.
- **23–29 s.** On [45 SportsMOT validation videos](../tracking/README.md), association takes 0.152 ms/frame on one CPU thread versus 22.595 on an A10. Detector time is excluded. HOTA is close and IDF1 falls by 3.234 points. The two crossings illustrate specific wins. Over the [nine DanceTrack rechecks](../evidence/tracking.csv), TDLP-bbox leads on HOTA, 71.857 to 67.987.
