"""Check the released files and recompute the example statistics without video or model dependencies."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean, median
from itertools import accumulate
from math import dist, isclose, sqrt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    if not __debug__:
        sys.exit("Run this check without -O")
    files = read("measured.json")
    assert len(files) == 13
    for path, sha in files.items():
        assert digest(ROOT / path) == sha, path
    print(f"Verified {len(files)} measured source files.")
    videos = read("video-check.json")
    tasks = ("Camera", "Pivot", "Planning", "Tracking")
    assert set(videos) == {task + lang for task in tasks for lang in ("", ".en")}
    for name, clip in videos.items():
        video = ROOT / "demos" / (name.lower() + ".mp4")
        base = videos[name.split(".")[0]]
        assert all(clip[k] == base[k] for k in ("frames", "fps", "width", "height", "seconds"))
        assert digest(video) == clip["sha256"] and video.stat().st_size == clip["size"], video
        print(f"{video.name} verified, {clip['frames']} frames.")
    shelf = read("shelf.json")
    paths = shelf["methods"]
    assert paths["compact"]["source"] == files["compact/baxter.cpp"]
    assert (ROOT / "compact/baxter.cpp").stat().st_size == 11267
    assert sum(f["bytes"] for f in shelf["pRRTC_source"]) == 80428
    assert sum(f["lines"] for f in shelf["pRRTC_source"]) == 1582
    for i in (0, -1):
        assert paths["compact"]["path"][i] == paths["pRRTC"]["path"][i]
    for method, record in paths.items():
        waypoints = record["path"]
        assert all(len(q) == 14 for q in waypoints)
        length = sum(dist(a, b) for a, b in zip(waypoints, waypoints[1:]))
        assert isclose(length, record["length"])
        print(f"Baxter rack, {method}: {len(waypoints)} waypoints, length {length:.3f}")
    jump = read("jump.json")
    assert all(jump[m]["complete"] == 0 for m in ("lite", "emr"))
    print("CMU 88_11 tracking error (mm)", *(round(jump[m]["track"], 2) for m in ("lite", "emr")))

    angles = read("pelvis-30.json")
    assert len(angles) == 30
    for group in ("hold", "cmu", "style", "all"):
        rows = [r for r in angles if group == "all" or group == r["topic"]]
        delta = [[r["lite"][x] - r["off"][x] for x in ("local", "track", "human")] for r in rows]
        gains = sum(a > 0 and b < 0 and c < 0 for a, b, c in delta)
        print(group, len(rows), *(round(mean(x), 2) for x in zip(*delta)), gains)

    # Recompute the benefit of changing both modules over the best single edit.
    plans = records("planning.csv")
    assert len(plans) == 8
    for robot, expected in [("Baxter", [13, 105]), ("Dual Panda", [0, 6])]:
        rows = {(r["search"], r["timing"]): r for r in plans if r["robot"] == robot}
        assert len(rows) == 4
        extra = []
        for key in ("plan_pass", "full_pass"):
            new = int(rows["Ours", "Direct"][key])
            single = max(int(rows["Ours", "TOPPRA"][key]), int(rows["VAMP", "Direct"][key]))
            extra.append(new - single)
        assert extra == expected
        print(robot, "additional planning and end-to-end passes", *extra)

    scores = records("tracking.csv")
    assert len(scores) == 9
    for r in scores:
        print(r["benchmark"], r["method"], "HOTA change",
              round(float(r["ours_hota"]) - float(r["base_hota"]), 3))
    assert round(float(scores[0]["ours_idf1"]) - float(scores[0]["base_idf1"]), 3) == -3.234
    assert round(float(scores[0]["ours_hota"]) - float(scores[0]["base_hota"]), 3) == .133

    clips = records("retargeting.csv")
    assert len(clips) == 6
    for ours, base in zip(clips[::2], clips[1::2]):
        assert ours["split"] == base["split"] and ours["n"] == base["n"]
        assert ours["method"] == "Pivot Lite" and base["method"] == "EMR"
        drop = 100 * (1 - float(ours["track_mm"]) / float(base["track_mm"]))
        print(ours["robot"], ours["split"], "tracking error drop (%)", round(drop, 1))

    race = records("race.csv")
    assert len(race) == 17 and sum(int(row['frames']) for row in race) == 14568
    cpu, wild = [list(accumulate(float(r[key + "_s"]) for r in race)) for key in ("cpu", "wildpose")]
    errors = [mean(float(r[key + "_ate_mm"]) for r in race) for key in ("cpu", "wildpose")]
    count = sum(sec <= cpu[-1] for sec in wild)
    assert count == 2
    print("Minutes", round(cpu[-1] / 60, 1), round(wild[-1] / 60, 1), "finished", len(cpu), count)
    print("Speed ratio", round(wild[-1] / cpu[-1], 2), "ATE reduction (%)", round(100 * (1 - errors[0] / errors[1]), 2))
    series = records("balloon-trajectory.csv")
    assert [int(r["frame"]) for r in series] == list(range(469))
    for key in ("cpu", "wildpose"):
        sq = [sum((float(row[key+"_"+a+"_m"]) - float(row["gt_"+a+"_m"]))**2
                  for a in "xyz") for row in series]
        ate = 1000 * sqrt(mean(sq))
        assert abs(ate - float(race[0][key + "_ate_mm"])) < .00001
        print(key, "balloon2 ATE and error at frame 216 (mm)", round(ate, 2), round(1000 * sqrt(sq[216]), 2))

    camera = records("camera-17.csv")
    assert len(camera) == 17 and sum(int(c["frames"]) for c in camera) == 14568
    assert all(c["sequence"] == r["scene"] and abs(float(c["compact_ate_mm"]) - float(r["cpu_ate_mm"])) < .00001
               for c, r in zip(camera, race))
    assert all(c["identical_poses"] == "true" and float(c["delta_mm"]) == 0 for c in camera)
    errors = [float(c["compact_ate_mm"]) for c in camera]
    print("Camera ATE mean and median (mm)", round(mean(errors), 2), round(median(errors), 2))


if __name__ == "__main__":
    run()
