"""Exercise one tracking backend per process, without weights or video."""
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


def check_projection():
    from runpy import run_path
    root = Path(__file__).resolve().parents[1]
    paper = run_path(str(root / "evidence/release/compact/gap_return.py"))["GapReturn"]()
    current = run_path(str(root / "compact/gap_return.py"))["GapReturn"]()
    rng = np.random.default_rng(1729)
    for count, detections in ((0, 0), (0, 3), (4, 0), (9, 12), (32, 40)):
        paper.line = current.line = rng.normal(size=(count, 3))
        paper.speed = current.speed = rng.normal(size=(count, 3))
        z = rng.normal(size=(detections, 3))
        for gaps in (0, 1, count):
            paper.age = current.age = np.zeros(count, dtype=int)
            current.age[:gaps] = 3
            np.testing.assert_array_equal(current._project(z), paper._project(z))


def check_appearance():
    from runpy import run_path
    root = Path(__file__).resolve().parents[1]
    paper = run_path(str(root / "evidence/release/compact/appearance_offline.py"))
    current = run_path(str(root / "compact/appearance_offline.py"))
    rng = np.random.default_rng(728)
    # Keep the order within each group, even for partial channel blocks.
    time, ids = np.indices((63, 4)).reshape(2, -1)
    order = rng.permutation(len(ids))
    first = np.array([0, 1, 17, 82, 155, 251])
    for width in (1, 127, 128, 129, 512, 513):
        features = rng.standard_normal((len(ids), width), dtype=np.float32)
        expected = np.add.reduceat(features[order], first, axis=0, dtype=float)
        np.testing.assert_array_equal(current["_sum_features"](features, order, first), expected)
    vectors = features[:4][ids]
    args = (time, ids, vectors, 63)
    original = paper["_votes"](*args)
    updated = current["_votes"](*args)
    assert original is not None and updated is not None
    for a, b in zip(original, updated, strict=True):
        np.testing.assert_array_equal(a, b)


def check(mode):
    if mode == "box_online":
        check_projection()
    elif mode == "appearance_offline":
        check_appearance()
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
