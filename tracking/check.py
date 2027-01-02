"""Exercise one frozen backend per process, without weights or video."""
import subprocess
import sys
from pathlib import Path
import numpy as np

MODES = ("box_online", "appearance_online", "box_offline", "appearance_offline")


def run(mode, compact, boxes, features):
    import importlib.util
    root = Path(__file__).resolve().parent
    module = dict(zip(MODES, ("gap_return", "centerline", "box_offline", "appearance_offline")))[mode]
    if not compact:
        sys.path.insert(0, str(root / mode))
        if mode == "appearance_offline":
            module = "offline"
    file = (root.parent / "compact" if compact else root / mode) / (module + ".py")
    spec = importlib.util.spec_from_file_location("impl", file)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    if mode == "box_offline":
        return impl.track(boxes)
    if mode == "appearance_offline":
        return impl.track(zip(boxes, features))
    tracker = impl.GapReturn() if mode == "box_online" else impl.Centerline(confirm_appearance=True)
    outputs = []
    for t, (x, f) in enumerate(zip(boxes, features)):
        y = tracker.step(x, None if mode == "box_online" else f)
        if len(y):
            outputs.append(np.column_stack((np.full(len(y), t), y)))
    return np.vstack(outputs)


def check_projection(mode):
    # Compare both paths with the dense projection, including the size and
    # gap-count boundaries. No detection may change a fresh endpoint.
    sys.path.insert(0, str(Path(__file__).resolve().parent / mode))
    from adaptive_segment import AdaptiveSegment
    tracker = AdaptiveSegment()
    rng = np.random.default_rng(1729)
    tracker.line = rng.normal(size=(32, 3))
    tracker.speed = rng.normal(size=(32, 3))
    tracker.speed[::7] = 0
    for n in (0, 31, 32, 49):
        z = rng.normal(size=(n, 3))
        for missing in (0, 1, 15, 16, 32):
            tracker.age = np.zeros(32, dtype=int)
            tracker.age[rng.permutation(32)[:missing]] = rng.integers(1, 31, missing)
            start = tracker.line[:, None]
            step = tracker.speed[:, None] * np.minimum(8, tracker.age + 1)[:, None, None]
            fraction = ((z - start) * step).sum(2) / np.maximum(1, (step * step).sum(2))
            fraction = np.where(tracker.age[:, None] == 0, 1, np.clip(fraction, 0, 1))
            np.testing.assert_array_equal(tracker._project(z), start + fraction[:, :, None] * step)


def check(mode):
    if mode in ("box_online", "box_offline"):
        check_projection(mode)
    boxes = [np.array([[10 + t, 20., 40 + t, 90., .99]]) for t in range(18)]
    boxes[7] = np.empty((0, 5))
    features = [np.eye(1, 8, dtype="f")[:len(b)] for b in boxes]
    rows = run(mode, False, boxes, features)
    assert rows.shape[1] == 6 and np.isfinite(rows).all()
    assert rows[:, 0].min() < 7 < rows[:, 0].max()
    assert len(np.unique(rows[:, 5])) == 1
    np.testing.assert_array_equal(rows, run(mode, True, boxes, features))
    boxes, features = [], []
    for t in range(48):
        x = np.array([2.*t, 91.-2*t, 26.])
        d = np.column_stack((x, [10, 12, 68], x+23, [80, 83, 118], [.93, .89, .74]))
        ix = [i for i in range(3) if (t+7*i) % 19 > 1]
        boxes.append(d[ix])
        features.append(np.eye(3, 8, dtype="f")[ix])
    np.testing.assert_array_equal(run(mode, False, boxes, features), run(mode, True, boxes, features))
    print(mode, "gap and crossing match")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for mode in MODES:
            subprocess.run([sys.executable, __file__, mode], check=True)
    elif sys.argv[1] in MODES:
        check(sys.argv[1])
    else:
        raise SystemExit("Unknown tracker")
