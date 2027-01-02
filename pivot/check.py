"""A generated SOMA-like sequence. Tests the solver interface, not tracking."""
from pathlib import Path
import sys
import numpy as np
from emr.eval.locomotion import HUMAN_PELVIS, HUMAN_TO_PELVIS, HUMAN_KEYPOINTS, HUMAN_REGIONS
from emr.eval.robot_model import MjRobotModel


class Pose:
    human_model = "soma"
    fps = 30

    def __init__(self, robot):
        key = HUMAN_KEYPOINTS["soma"]
        names = [HUMAN_PELVIS["soma"], *key.values()]
        for chain in HUMAN_REGIONS["soma"].values():
            names.extend(chain)
        self.names = list(dict.fromkeys(names))
        self.parents = np.zeros(len(self.names), int)
        self.parents[0] = -1
        self.positions = np.zeros((10, len(self.names), 3))
        self.rotations = np.broadcast_to(np.eye(3), self.positions.shape + (3,)).copy()
        self.rotations[:, 0] = HUMAN_TO_PELVIS["soma"].T
        kp = robot.zero_pose_keypoints()
        for k, name in key.items():
            if k in kp:
                self.positions[:, self.index(name)] = kp[k]
        for s in ("Left", "Right"):
            self.positions[:, self.index(s+"ToeBase")] = self.positions[:, self.index(s+"Foot")] + [.1, 0., -.02]
        self.positions[:, :, 0] += np.arange(10)[:, None] * .005
        self.positions[:, self.index("LeftHand"), 2] += np.linspace(0, .09, 10)

    def index(self, name):
        return self.names.index(name)

    def indices(self, names):
        return [self.index(name) for name in names]


if __name__ == "__main__":
    from PivotLite import solve
    robot = MjRobotModel("unitree_g1")
    motion = Pose(robot)
    q = solve(robot, motion)
    assert q.shape == (10, 36) and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1., atol=1e-6)
    if "--compact" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact"))
        import pivot_lite
        np.testing.assert_array_equal(q, pivot_lite.solve(robot, motion))
        # Compare against the measured dense Jacobian, not just a second
        # rendering of the same solver. Bring both hands across the torso.
        import importlib.util
        source = Path(__file__).resolve().parents[1] / "evidence/release/compact/pivot_lite.py"
        spec = importlib.util.spec_from_file_location("measured_pivot", source)
        measured = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(measured)
        np.testing.assert_array_equal(q, measured.solve(robot, motion))
        for hand, sign in (("LeftHand", -1), ("RightHand", 1)):
            motion.positions[:, motion.index(hand), 1] += sign * np.linspace(.2, .6, 10)
            motion.positions[:, motion.index(hand), 2] += .25
        expected = measured.solve(robot, motion)
        assert np.isfinite(expected).all()
        for solver in (solve, pivot_lite.solve):
            np.testing.assert_array_equal(solver(robot, motion), expected)
    print("G1 reference", q.shape)
