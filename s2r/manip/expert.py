"""
Scripted expert: a Cartesian resolved-rate controller built on the from-scratch
kinematics. It generates the demonstrations used to train the learned policy.
"""
import numpy as np

from ..robot_params import Q_HOME
from ..kinematics import forward_kinematics, jacobian, pose_error
from .env import with_tool
from ..robot_params import ArmParams

PREGRASP_HEIGHT = 0.12  # approach from this far above the grasp point [m]


class ReachExpert:
    """Move above the cube, then descend vertically with the gripper pointing down.

    The expert is purely reactive (action depends only on the current
    observation), which makes it a valid labeller for every visited state; this
    matters for the noise-injection (DART) trick against covariate shift.
    """

    def __init__(self, nominal: ArmParams, dq_max: float = 0.08, gain: float = 4.0,
                 v_max: float = 0.30, dt: float = 0.05, xy_tol: float = 0.015):
        """Store the nominal tool model and controller limits."""
        self.p = with_tool(nominal)
        self.dq_max, self.gain, self.v_max, self.dt, self.xy_tol = dq_max, gain, v_max, dt, xy_tol
        self.R_down = forward_kinematics(Q_HOME, self.p)[:3, :3]  # home pose points the tool down

    def goal_for(self, tcp: np.ndarray, cube: np.ndarray) -> np.ndarray:
        """Pick the current Cartesian goal: pre-grasp until aligned in x-y, then the grasp point."""
        pre = cube + np.array([0, 0, PREGRASP_HEIGHT])
        aligned = np.linalg.norm(tcp[:2] - cube[:2]) < self.xy_tol
        # Only descend once aligned; while high up, keep heading to the pre-grasp point
        return cube if (aligned or tcp[2] < pre[2] - 0.02) else pre

    def __call__(self, obs: dict) -> np.ndarray:
        """Return a joint increment (7,) for the observed state."""
        q, cube = obs["q"], obs["cube"]
        T = forward_kinematics(q, self.p)
        goal = self.goal_for(T[:3, 3], cube)
        T_goal = np.eye(4)
        T_goal[:3, :3], T_goal[:3, 3] = self.R_down, goal
        e = pose_error(T_goal, T)
        v = self.gain * e
        speed = np.linalg.norm(v[:3])
        if speed > self.v_max:
            v[:3] *= self.v_max / speed
        J = jacobian(q, self.p)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
        qd = J_pinv @ v + (np.eye(7) - np.linalg.pinv(J) @ J) @ (0.5 * (Q_HOME - q))
        return np.clip(qd * self.dt, -self.dq_max, self.dq_max)
