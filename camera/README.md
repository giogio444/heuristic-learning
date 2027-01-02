# Monocular camera motion

[Overview](../README.md) · [中文](../README.zh-CN.md) · [English demo](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.en.mp4) · [中文演示](https://github.com/giogio444/heuristic-learning/raw/refs/heads/main/demos/camera.mp4) · [Per-sequence results](../evidence/race.csv)

Moving subjects can dominate a feature match. If two windows reconstruct the same static room, their relative orientation should stay nearly constant over the overlap. [The repair step](hz604/reconstruct.py#L137) checks the two ends. A large change in relative rotation, together with parallax and track support, can trigger relocalization against the neighboring map. Reprojection and support tests decide whether to keep the change.

The solver matches RootSIFT features, triangulates local landmarks, optimizes poses and structure with bundle adjustment, and recovers intermediate frames using bidirectional sparse optical flow. It also estimates rolling-shutter readout. No network weights are required.

The paper used the [758-line solver](../evidence/release/compact/hz604.py). The [current compact solver](../compact/hz604.py) and [readable implementation](hz604/sparse.py) select local tracks before expanding sparse observations. When landmarks are fixed, they accumulate camera updates in blocks of 4,096 observations to limit temporary memory.

## Run

Run commands from the repository root in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python camera/check.py --compact
```

This generates 33 frames with 48 textured patches at varying depths. It compares every returned field across the readable, compact and archived paper solvers. The number of reconstructed points may vary with library versions.

For a real clip prepare a NumPy archive with `gray` of shape `(T,H,W)` in uint8 and the corresponding rectified `K` of shape `(3,3)`. Sort frames and synchronize the ground truth before running. Use a textured sequence with parallax. The model can fail to initialize in scenes with too little visual support.

```python
import numpy as np
from compact.hz604 import recover

with np.load("clip.npz") as z:
    result = recover(z["gray"], z["K"], gap=4)
print(result["center"].shape, result["rotation"].shape)
```

```bash
python evaluation/camera.py clip.npz prediction.npz --truth centers_m.npy
```

Omit `--truth` for inference alone. The optional file is a finite `(T,3)` array in meters in the same frame order. `center` and `rotation` are camera centers and camera-to-world rotations. Monocular reconstruction has arbitrary global scale. The command saves predictions before reading the reference centers. An existing file named `STOP` in the working directory interrupts the original solver.

### Optional image archive reader

For a Linux timing run, the [archive reader](hz604/rgb.py) uses `camera.json` and `rgb.tar` in one input directory. The JSON contains `n`, `size` as [original width, original height, final width, final height, crop per edge], `intrinsics` as [fx, fy, cx, cy] in original pixels and `dist` as OpenCV distortion coefficients or an empty list. The tar members are encoded image files named `000000.rgb`, `000001.rgb`, and so on in temporal order. From an empty working directory run `python /path/to/camera/hz604/predict.py /path/to/input`. It writes `pred.npz` and `cost.json`. This entry uses the readable code. The [evaluation adapter](../evaluation/camera.py) imports the current compact solver. For the paper solver and its original evaluation code, run the same commands from [the paper revision](https://github.com/giogio444/heuristic-learning/tree/07aae51ff077b46a40a29dc4dcc8f468eb47a2a8).

## Match the evaluation

1. Use the [17 sequence names and counts](../evidence/camera-17.csv), totaling 14,568 frames. Follow the [WildPose reader](https://github.com/GradientSpaces/WildPose/blob/7dd74e72b9ed8e572176e6ce86212fda23d259c2/src/utils/datasets.py) for timestamp association, with an 80 ms tolerance and retained frames more than 1/60 s apart. Depth timestamps serve only to establish the evaluation times. The solver receives grayscale images and intrinsics.
2. Undistort Bonn and downsize from 640 × 480 to 512 × 384. WildPose uses its own 528 × 400 resize followed by an 8-pixel crop on every edge. Use that resize and crop for TUM and for undistorted Wild-SLAM MoCap. Update intrinsics for resizing and cropping. Apply the published hand–eye transform to the Bonn reference and orthogonalize reference rotations.
3. Fit a **single similarity transform per clip** from all predicted centers to synchronized ground truth. Compute the root mean square Euclidean residual in millimeters. Average the 17 clip errors with equal weight. A missing frame, invalid value or failed alignment invalidates the complete comparison. The evaluator scores center ATE only.
4. Measure the same input clips in separate processes. Inference includes image loading, model loading when applicable and solving. Cold time also includes startup, imports and device initialization. The prepared-array example skips raw image decoding and is intended for checking poses. The recorded measurements are in [race.csv](../evidence/race.csv) and [camera-17.csv](../evidence/camera-17.csv).

| System | Compute | Mean ATE (mm) | Median (mm) | Inference (s/clip) | With startup (s/clip) |
|---|---|---:|---:|---:|---:|
| GLOMAP | 2 CPU cores | 268.02 | 58.76 | 855.11 | 881.80 |
| DROID-W | A10 + 4 CPU cores | 11.13 | 7.14 | 185.26 | 455.43 |
| WildPose | A10 + 4 CPU cores | 10.56 | 4.94 | 463.65 | 669.40 |
| hz604 | 2 CPU cores | **6.95** | **4.83** | **72.17** | **113.77** |

Relative to WildPose, mean ATE decreased by **34.25%**. The ratio of summed inference times was **6.42×**, or **5.88×** including startup. Each system had lower ATE on five of the ten MoCap clips. The largest gains were on Bonn and TUM. This is a re-evaluation. One MoCap clip, `table_tracking2`, was used during diagnosis.

The [balloon2 trace](../evidence/balloon-trajectory.csv) contains aligned three-dimensional centers in meters. Its XZ projection appears in the demo. The reported error includes all three coordinates. The [credits](../docs/credits.md) link to the original data and baselines.
