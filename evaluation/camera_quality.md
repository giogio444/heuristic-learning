# Optional camera prediction diagnostics

After running `evaluation/camera.py`, inspect the saved prediction without ground truth or another reconstruction:

```sh
python evaluation/camera_quality.py prediction.npz --summary-only
python evaluation/camera_quality.py prediction.npz --fail-on-invalid
```

Only NumPy is required. The default JSON includes every frame, including zero-support and invalid ones. The summary keeps event counts and inclusive zero-based intervals. A motion step is attributed to its destination frame. Positive support counts nonzero valid observations, not guaranteed pose observability. `--min-support` (default 6) additionally flags low positive counts and excludes them from the motion reference; it is a heuristic, not a failure cutoff. Support divided by all reconstructed points is a proxy, not a visible-track inlier rate.

The translation ratio uses the median nonzero step between adequately supported frames. It is invariant to a global similarity transform up to floating-point precision; a stationary clip or one without an adequately supported moving reference has no ratio; any actual motion without a reference is explicitly reported. A ratio beyond 5 or a relative rotation beyond 45° is a configurable warning, not a measure of accuracy. Legitimate motion may trigger it. Warnings touching zero/invalid or low-support frames are distinguished from adequately supported motion. No trajectory is repaired, truncated or discarded from scoring. A null scalar denotes an unavailable value or an unrepresentable ratio, whose jump flag is still retained.

Exit status 0 means the report was generated; 2 means malformed input. Optional `--fail-on-invalid` returns 1 for invalid frames or zero support, not for motion warnings alone. It does not replace the synchronized-ground-truth ATE evaluator.

Tests: `python -m unittest discover -s evaluation -p test_camera_quality.py`.
