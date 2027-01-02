# Multi-object tracking

[Overview](../README.md) · [中文](../README.zh-CN.md) · [Recorded scores](../evidence/tracking.csv)

When a detection disappears, two tracks can look equally plausible at its next observation. [GapReturn](box_online/gap_return.py) remembers a neighboring track at the first miss. It compares relative motion when the subject returns and may correct the identity from the current frame onward. The online tracker leaves earlier outputs unchanged.

## Match available information

| Mode | Readable code | Current entry point | Observations |
|---|---|---|---|
| `box_online` | [GapReturn](box_online/) | [GapReturn().step(boxes)](../compact/gap_return.py) | Current and past boxes and confidence |
| `box_offline` | [Bidirectional](box_offline/) | [track(frames)](../compact/box_offline.py) | Both time directions, gap filling and smoothing |
| `appearance_online` | [Centerline](appearance_online/) | [Centerline(confirm_appearance=True).step(boxes, features)](../compact/centerline.py) | Adds appearance to the online assignment |
| `appearance_offline` | [Bidirectional appearance](appearance_offline/) | [track(pairs, boxes="consensus")](../compact/appearance_offline.py) | Uses track-level appearance consistency to choose a direction |

Create one online instance per clip and call it once per frame, including empty frames. Online outputs contain `x1,y1,x2,y2,id`. Offline outputs add the zero-based frame number as the first column. All four methods retain the upstream detector.

The current [121-line GapReturn](../compact/gap_return.py) uses the one-step prediction directly when all active tracks were present in the previous frame. If any track has a gap, the original segment projection handles the whole frame.

The current [offline appearance tracker](../compact/appearance_offline.py) sums descriptors in blocks of 128 channels. Each row of a sparse matrix lists the detections in one group. This avoids a full sorted copy of the features in both direction selection and cross-window voting. The [paper implementation](../evidence/release/compact/appearance_offline.py) remains available.

## Export predictions

Use Python 3.12 with the root requirements. `python tracking/check.py` exercises each mode on two generated sequences with missed detections and compares readable and compact outputs element by element.

Prepare one NPZ per clip. Concatenate all detections in frame order. Use zero-based pixel coordinates with width `x2-x1`. Include repeated offsets for empty frames.

```python
import numpy as np

# frames is a list of (Ni,5) arrays in x1,y1,x2,y2,confidence order.
np.savez("detections.npz", boxes=np.vstack(frames),
         offsets=np.cumsum([0] + [len(b) for b in frames]))
```

For appearance modes also save `features`, an `(N,D)` matrix of L2-normalized embeddings aligned row for row with detections. We used 512-dimensional OSNet features. Avoid duplicate identical boxes in a frame.

```bash
python evaluation/tracking.py box_online detections.npz sequence.txt
```

Use the real sequence name in place of `sequence`. The exporter writes ten-column MOTChallenge text with one-based frames and top-left coordinates, track ID, width and height. Supply it to [TrackEval](https://github.com/JonathonLuiten/TrackEval) with the matching ground-truth split, sequence map and preprocessing. Select HOTA and Identity metrics. Use the combined sequence result for HOTA, AssA and IDF1. In an online evaluation, only the current row group is passed to the tracker. Reported runtimes cover association only.

## Tracking update

The [original programs](../evidence/release/compact/) and current versions produced the same boxes and identities in every frame. GapReturn matched all 605,823 rows on 84 clips. Offline appearance tracking matched all 310,822 rows on the 39 clips with OSNet features. TrackEval reproduced the paper's HOTA, AssA and IDF1. We also reran the two unchanged methods on the same 39 clips as controls.

| Method | Split | Clips | HOTA (both) | Time saved, runs 1 / 2 | Peak allocation saved, runs 1 / 2 |
|---|---|---:|---:|---:|---:|
| GapReturn | SportsMOT val | 45 | 77.992 | 6.2% / 5.6% | 4.3% / 4.3% |
| GapReturn | DanceTrack | 9 | 67.987 | 7.9% / 7.5% | 4.1% / 4.1% |
| GapReturn | SportsMOT transfer | 30 | 81.178 | 6.5% / 7.1% | 5.3% / 5.3% |
| Offline appearance | DanceTrack | 9 | 72.178 | 7.5% / 12.1% | 30.1% / 30.1% |
| Offline appearance | SportsMOT transfer | 30 | 92.887 | 9.5% / 13.0% | 30.5% / 30.5% |

**Timing.** Each entry compares two versions of the same tracker on identical cached inputs. Each clip ran on one Xeon Gold 6462C CPU thread. After warm-up we alternated the two versions for six pairs per clip, summed the per-clip median wall times and divided by the frame count. Run 2 changed the CPU cores, shuffled the clips and reversed the starting order. The timings exclude detection and feature extraction. We did not rerun the neural baselines.

**Memory.** We measured allocations separately with `tracemalloc` after loading inputs. For online tracking we took the peak additional allocation per frame and averaged first over frames, then over clips. For offline tracking we averaged the peak allocation per clip. Online mean peak process memory (RSS) changed by less than 0.1%. Offline mean peak RSS fell by **17.4–20.4%**. [Measurements](../evidence/tracking-update.csv) include both passes, per-frame timings and 95% paired bootstrap intervals for time savings (10,000 resamples by source video). All six paired rounds in each run showed a time saving on each split.

These optimizations grew out of [#1](https://github.com/giogio444/heuristic-learning/pull/1) and [#7](https://github.com/giogio444/heuristic-learning/pull/7) by [DushsK](https://github.com/DushsK). The tables below report the original paper results.

## Two comparisons

**In-domain SportsMOT.** Use all 45 validation clips and the same YOLOX-X detection stream. TDLP-bbox uses its SportsMOT weights. No appearance features or future frames are supplied.

| Association | HOTA ↑ | AssA ↑ | IDF1 ↑ | Parameters | ms/frame |
|---|---:|---:|---:|---:|---:|
| TDLP-bbox · A10 | 77.859 | **69.255** | **83.014** | 20,771,842 | 22.595 |
| GapReturn · one CPU thread | **77.992** | 68.942 | 79.780 | 0 | 0.152 |

The 95% paired interval for the HOTA difference spans −2.372 to +3.052 points. The [paper version of GapReturn](../evidence/release/compact/gap_return.py) has 119 effective lines and a similar HOTA score, but its IDF1 is 3.234 points lower. Detector cost and parameters are excluded.

**Transfer and re-evaluation.** Use matched detections for each pair, the same OSNet embeddings for appearance rows, and disable camera compensation. The two subsets are from training splits. The SportsMOT transfer column uses the DanceTrack configuration, including [DanceTrack TDLP weights](https://huggingface.co/Robotmurlock/tdlp_dancetrack_bboxes). Each cell is our HOTA / baseline HOTA.

| Mode | Baseline | DanceTrack · 9 | SportsMOT · 30 |
|---|---|---:|---:|
| Boxes, online | TDLP-bbox | 67.987 / 71.857 | 81.178 / 77.128 |
| Boxes, offline | SparseTrack (MFGCS) | 67.142 / 67.233 | 81.121 / 68.140 |
| Appearance, online | ARC-SORT | 70.033 / 67.069 | 84.370 / 83.845 |
| Appearance, offline | ARC-SORT + postprocessing | 72.178 / 67.371 | 92.887 / 91.029 |

Keep these 30 clips separate from the 45-clip validation comparison. Original cached detections, feature matrices, split manifests and weights are external. The supplied CSV contains combined scores, so it supports checking deltas but cannot regenerate identities or confidence intervals.
