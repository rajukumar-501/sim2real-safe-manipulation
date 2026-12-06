"""
Forward kinematics, Jacobian and inverse kinematics written from scratch in NumPy.

Nothing here depends on MuJoCo: these functions are later checked AGAINST
MuJoCo to prove they are correct.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from .robot_params import ArmParams


def rot_x(t: float) -> np.ndarray:
    """Return the 4x4 homogeneous transform for a rotation of t radians about x."""
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_z(t: float) -> np.ndarray:
    """Return the 4x4 homogeneous transform for a rotation of t radians about z."""
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def trans(x: float, y: float, z: float) -> np.ndarray:
    """Return the 4x4 homogeneous transform for a pure translation."""
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def link_transform(alpha: float, a: float, theta: float, d: float) -> np.ndarray:
    """Return one modified-DH link transform: Rx(alpha) Tx(a) Rz(theta) Tz(d)."""
    return rot_x(alpha) @ trans(a, 0, 0) @ rot_z(theta) @ trans(0, 0, d)


def forward_kinematics(q: np.ndarray, p: ArmParams, all_frames: bool = False):
    """Compute the flange pose (4x4) for joint angles q.

    If all_frames is True, also return the list of the 7 joint frames, which the
    Jacobian needs (each frame's z axis is that joint's rotation axis).
    """
    T = np.eye(4)
    frames = []
    for i in range(7):
        T = T @ link_transform(p.alpha[i], p.a[i], q[i] + p.joint_offset[i], p.d[i])
        frames.append(T.copy())
    T_flange = T @ trans(0, 0, p.d_flange)
    return (T_flange, frames) if all_frames else T_flange


def jacobian(q: np.ndarray, p: ArmParams) -> np.ndarray:
    """Compute the 6x7 geometric Jacobian [linear; angular] of the flange in the base frame.

    For a revolute joint i with axis z_i through point p_i:
    linear column = z_i x (p_flange - p_i), angular column = z_i.
    """
    T_e, frames = forward_kinematics(q, p, all_frames=True)
    p_e = T_e[:3, 3]
    J = np.zeros((6, 7))
    for i, F in enumerate(frames):
        z, o = F[:3, 2], F[:3, 3]
        J[:3, i] = np.cross(z, p_e - o)
        J[3:, i] = z
    return J


def pose_error(T_target: np.ndarray, T_current: np.ndarray) -> np.ndarray:
    """Return the 6D error [position; rotation-vector] from current pose to target pose."""
    dp = T_target[:3, 3] - T_current[:3, 3]
    dR = T_target[:3, :3] @ T_current[:3, :3].T
    dw = R.from_matrix(dR).as_rotvec()
    return np.concatenate([dp, dw])


def inverse_kinematics(T_target: np.ndarray, p: ArmParams, q0: np.ndarray,
                       max_iter: int = 200, tol: float = 1e-6, damping: float = 1e-2,
                       null_gain: float = 0.05, q_rest: np.ndarray | None = None):
    """Solve IK with damped least squares (Levenberg-Marquardt style).

    The 7th degree of freedom is redundant, so a small null-space term pulls the
    arm toward q_rest to keep the solution near a comfortable pose. Returns
    (q, converged, final_error_norm, iterations).
    """
    q = q0.copy()
    q_rest = q0.copy() if q_rest is None else q_rest
    for it in range(max_iter):
        e = pose_error(T_target, forward_kinematics(q, p))
        err = np.linalg.norm(e)
        if err < tol:
            return q, True, err, it
        J = jacobian(q, p)
        JJt = J @ J.T + (damping ** 2) * np.eye(6)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
        dq = J_pinv @ e
        # Null-space motion does not change the flange pose (to first order).
        # The projector uses the EXACT pseudoinverse; the damped one would leak
        # null-space motion into the task and stall convergence.
        N = np.eye(7) - np.linalg.pinv(J) @ J
        dq += N @ (null_gain * (q_rest - q))
        q = np.clip(q + dq, p.q_min, p.q_max)
    return q, False, err, max_iter


def inverse_kinematics_restarts(T_target: np.ndarray, p: ArmParams, q0: np.ndarray,
                                n_restarts: int = 10, seed: int = 0, **kw):
    """Run IK from q0, then from random seeds until one converges.

    Local solvers get stuck at joint limits or far targets; restarting from
    random configurations is the standard, cheap fix. Returns the same tuple as
    inverse_kinematics plus the number of attempts used.
    """
    rng = np.random.default_rng(seed)
    best = None
    for attempt in range(n_restarts + 1):
        start = q0 if attempt == 0 else rng.uniform(p.q_min, p.q_max)
        q, ok, err, it = inverse_kinematics(T_target, p, start, **kw)
        if best is None or err < best[2]:
            best = (q, ok, err, it)
        if ok:
            return q, ok, err, it, attempt + 1
    return (*best, n_restarts + 1)


def manipulability(q: np.ndarray, p: ArmParams) -> float:
    """Return Yoshikawa's manipulability sqrt(det(J J^T)); near 0 means near a singularity."""
    J = jacobian(q, p)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
