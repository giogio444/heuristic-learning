# Just Heuristic Learning

**English** · [简体中文](README.zh-CN.md)　/　[Project overview](../README.md) · [arXiv:2612.48653](https://arxiv.org/abs/2612.48653) · [PDF](https://arxiv.org/pdf/2612.48653) · [Credits](../docs/credits.md)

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

https://github.com/user-attachments/assets/dc6ecf95-88f4-447b-a933-ff9549bbdce5

[Download MP4 · 28 s · 4.5 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/planning.en.mp4)

- **0–5.5 s.** Move both hands down one shelf. Interpolating all 14 joint angles directly makes the forearm hit the shelf. The ring marks the first sampled contact.
- **5.5–15.5 s.** The [compact planner](../compact/baxter.cpp) and [pRRTC](https://github.com/CoMMALab/pRRTC/tree/6a516f73438f3ff6f06206d01be1bc9afb84670a) share the robot, obstacles, start and goal. Both [recorded paths](../evidence/shelf.json) passed discrete collision checks. Joint-space lengths are 19.10 and 48.77 on this example. Both replays take eight seconds at uniform path progress. The clip does not measure solve time.
- **15.5–20 s.** Each arm gets its own path. The planner [synchronizes the two](../compact/baxter.cpp#L301-L327) by fractional path length, then checks the combined motion for collisions.
- **20–28 s.** On [1,470 MotionBenchMaker requests](../planning/README.md#geometry-and-transfer), 1,468 and 1,390 paths passed validation. Size counts planner source. Full calls include pRRTC’s per-request device setup, transfers and reset. The generated shelf example is outside this benchmark.

## Multi-object tracking

https://github.com/user-attachments/assets/46223ab1-2a0e-477f-a91f-3c493ef18ac7

[Download MP4 · 29 s · 11.5 MB](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/tracking.en.mp4)

- **0–3 s.** The input video plays beside GapReturn’s numbered tracks. Follow the dancer marked 1.
- **3–18 s.** On two selected DanceTrack crossings, both trackers receive the same boxes and scores. Yellow follows the original ID. Cyan marks the new ID assigned to the same dancer by TDLP-bbox. In sequence 0007 it changes from 5 to 7. In 0030 it changes from 2 to 1. The first crossing is slowed down. Missing outputs stay blank.
- **18–23 s.** After a gap, [GapReturn](../compact/gap_return.py#L9-L14) compares each detection with the closest point along the predicted segment. This allows the dancer to slow down. Watch ID 1 return at frame 648.
- **23–29 s.** On [45 SportsMOT validation videos](../tracking/README.md), association takes 0.152 ms/frame on one CPU thread versus 22.595 on an A10. Detector time is excluded. HOTA is close and IDF1 falls by 3.234 points. The two crossings illustrate specific wins. Over the [nine DanceTrack rechecks](../evidence/tracking.csv), TDLP-bbox leads on HOTA, 71.857 to 67.987.
