# Pivot Lite / L2 | Frozen G1 reference solver, 30 Hz.
# Use solve(robot, human_motion) with EMR 0.2.10 and the original G1 model.
# Requires NumPy, SciPy and MuJoCo. Returns a reference, not motor commands.
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from emr.eval.locomotion import human_reference, human_to_robot_scale


def solve(g, c):
    """Retarget a 30 Hz SOMA motion to G1. Returns XYZ, wxyz, then 29 MuJoCo joints."""
    if g.model.nbody != 31 or g.model.nq != 36 or len(c.positions) < 3 or c.fps != 30:
        raise ValueError("Requires the 29-DoF G1 and at least three 30 Hz frames")
    m = g.model
    frames = len(c.positions)

    def smooth(signal, r=1.0):
        return gaussian_filter1d(signal, r, axis=0, mode="nearest") if r else signal

    h = human_reference(c)
    meters_ratio = human_to_robot_scale(h["kp"], g.zero_pose_keypoints())[0]
    keys = [
        s + "_" + k
        for k in ["hip", "knee", "ankle", "shoulder", "elbow", "wrist"]
        for s in "lr"
    ]
    links = [g.kp_ids[k] for k in keys]
    human_points = np.stack([h["kp"][k] for k in keys], 1) * meters_ratio
    center = human_points[:, :2].mean(1)
    goal = smooth(human_points - center[:, None], 0.7)
    body = R.from_matrix(smooth(h["pelvis_rot"], 1.1))
    # Trunk flexion relative to the pelvis. Move some of it to the floating base.
    axis = body.inv().apply((goal[:, 6] + goal[:, 7]) / 2)
    angle = 0 + 0.75 * np.arctan2(axis[:, 0], axis[:, 2]).clip(-0.4, 0.45)
    body = body * R.from_rotvec(angle[:, None] * np.array([0.0, 1.0, 0.0]))
    foot_R = c.rotations[:, c.indices(["LeftFoot", "RightFoot"])] @ np.eye(3)[[1, 2, 0]]
    target = np.concatenate(
        [
            goal,
            goal[:, 4:6] + 0.2 * foot_R[..., 0],
            goal[:, 4:6] + 0.2 * foot_R[..., 2],
        ],
        1,
    )
    links += links[4:6] * 2
    # Express each limb endpoint relative to a fraction of its parent.
    # Two extra axes on each ankle encode foot orientation.
    relative = np.eye(16)
    for j in (2, 3, 4, 5, 8, 9, 10, 11):
        relative[j, j - 2] = -(0.9 if j < 6 else 0.8)
    relative[12:16, 4:6] = -np.tile(np.eye(2), (2, 1))
    relative[4:6] *= 1.4
    target = relative @ target
    links = np.array(links)
    # A hinge moves only targets below it in the kinematic tree.
    chain = np.eye(31)
    for i in range(2, 31):
        chain[i] += chain[m.body_parentid[i]]
    # Only ancestor hinges can move a marker; store those pairs once.
    marker_idx, hinge_idx = np.nonzero(chain[links, 2:])
    rest = R.from_quat(m.body_quat[2:], scalar_first=True).as_matrix()
    axis = m.jnt_axis[1:]
    # Start from the standing pose used by the released policy.
    standing = np.r_[
        [-0.312, 0, 0, 0.669, -0.363, 0] * 2,
        0,
        0,
        0,
        0.2,
        0.2,
        0,
        0.6,
        0,
        0,
        0,
        0.2,
        -0.2,
        0,
        0.6,
        0,
        0,
        0,
    ]
    angles = np.tile(standing, (frames, 1))
    prior = 0.001
    body_positions = np.zeros((frames, 31, 3))
    r = np.zeros((frames, 31, 3, 3))
    r[:, 1] = body.as_matrix()
    for i in range(5 + 1):
        local = rest @ R.from_rotvec(
            (angles[:, :, None] * axis).reshape(-1, 3)
        ).as_matrix().reshape(frames, 29, 3, 3)
        for b in range(2, 31):
            par = m.body_parentid[b]
            body_positions[:, b] = body_positions[:, par] + r[:, par] @ m.body_pos[b]
            r[:, b] = r[:, par] @ local[:, b - 2]
        if i == 5:
            break
        markers = body_positions[:, links]
        markers[:, 12:14] += 0.2 * r[:, [7, 13]][:, :, :, 0]
        markers[:, 14:] += 0.2 * r[:, [7, 13]][:, :, :, 2]
        centered = markers - body_positions[:, [3, 9]].mean(1)[:, None]
        residual = (target - relative @ centered).reshape(frames, -1, 1)
        world_axes = (r[:, 2:] @ axis[..., None])[..., 0]
        # Spatial Jacobian measured from the midpoint of the two hips.
        derivative = np.zeros((frames, 16, 29, 3))
        derivative[:, marker_idx, hinge_idx] = np.cross(
            world_axes[:, hinge_idx],
            markers[:, marker_idx] - body_positions[:, hinge_idx + 2],
        )
        derivative -= derivative[:, :2].mean(1)[:, None]
        J = (
            (relative @ derivative.reshape(frames, 16, -1))
            .reshape(frames, 16, 29, 3)
            .transpose(0, 1, 3, 2)
            .reshape(frames, -1, 29)
        )
        transpose = J.transpose(0, 2, 1)
        step = np.linalg.solve(
            transpose @ J + (0.006 + prior) * np.eye(29),
            transpose @ residual + prior * (standing - angles)[..., None],
        )
        angles = np.clip(
            angles + np.clip(step[..., 0], -0.6, 0.6), *np.array(g.limits).T
        )
        angles = smooth(angles, 1.0 if i == 5 - 1 else 0.5)
        if i == 5 - 1:
            angles += 0.35 * np.gradient(angles, axis=0)
            angles = np.clip(angles, *np.array(g.limits).T)
    # Estimate the lowest sole corner, adding clearance only in flight.
    ankles = body_positions[:, [7, 13]]
    foot_vertical = r[:, [7, 13], 2]
    sole_height = (
        ankles[:, :, 2]
        - 0.036 * foot_vertical[:, :, 2]
        + np.minimum(0.141 * foot_vertical[:, :, 0], -0.065 * foot_vertical[:, :, 0])
        - 0.036 * abs(foot_vertical[:, :, 1])
    )
    feet = c.positions[
        :, c.indices(["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"]), 2
    ]
    flight = (
        np.maximum(0, (feet - np.percentile(feet, 5, axis=0)).min(1) - 0.01)
        * meters_ratio
    )
    path = smooth(center - body_positions[:, [3, 9]].mean(1), 1.1)
    path[:, :2] -= path[0, :2]
    path[:, 2] = flight - sole_height.min(1)
    # Smooth isolated launch spikes without flattening ordinary motion.
    v = (body[0].inv() * body[1]).as_rotvec()
    body[0] = body[0] * R.from_rotvec(
        v * max(0, 1 - 0.1 / max(np.linalg.norm(v), 1e-6))
    )
    path[0] = path[1] + np.clip(path[0] - path[1], -0.13, 0.13)
    q = np.c_[path, body.as_quat(scalar_first=True), angles]
    # Spread only the collision response, then check contacts again.
    correction = project(g, q.copy())[:, 7:] - q[:, 7:]
    q[:, 7:] += smooth(correction, 1.)
    return project(g, q)


def project(ev, q):
    # Separate penetrating body pairs along their contact normals.
    # Only the 29 hinges are free. The six floating-base DoFs stay fixed.
    m, d = ev.model, ev.data
    JA, JB = np.empty((2, 3, m.nv))
    for v in q:
        for _ in range(3):
            ev.set_qpos(v[:3], v[3:7], v[7:])
            mj.mj_comPos(m, d)
            mj.mj_collision(m, d)
            delta = np.zeros(29)
            for c in d.contact:
                a, b = m.geom_bodyid[c.geom]
                if not min(a, b) or c.dist >= -.002 or tuple(sorted((a, b))) in ev.excluded_body_pairs:
                    continue
                mj.mj_jac(m, d, JA, None, c.pos, a)
                mj.mj_jac(m, d, JB, None, c.pos, b)
                grad = c.frame[:3] @ (JB - JA)[:, 6:]
                # Use the same joint penalty for all 29 hinges.
                delta += grad * max(0., .001 - c.dist - grad @ delta) / (.002 + grad @ grad)
            if not delta.any():
                break
            v[7:] = np.clip(v[7:] + delta, *ev.limits.T)
    return q
