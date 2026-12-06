"""
Deterministic pre-actuation safety filter.

Every action passes through this layer BEFORE it reaches the robot, whoever
produced it (the expert or a learned policy). This mirrors the 'verify before
actuation' idea of rule-based safety layers in physical-AI stacks: the learned
model proposes, the deterministic layer disposes.
"""
from dataclasses import dataclass, field
import numpy as np

from ..robot_params import ArmParams
from ..kinematics import forward_kinematics, jacobian
from .env import with_tool, TABLE_Z


@dataclass
class SafetyFilter:
    """Applies smoothing, a joint-speed clamp, joint limits and a table-floor guard (in that order)."""
    nominal: ArmParams
    dq_max: float = 0.06          # max joint change per step [rad] (= 1.2 rad/s at 20 Hz)
    ema: float = 0.6              # weight of the new action in the moving average
    floor_margin: float = 0.01    # keep the TCP at least this far above the table [m]
    limit_margin: float = 0.05    # stay this far inside joint limits [rad]
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        """Prepare the tool model and the counters."""
        self.p = with_tool(self.nominal)
        self.reset()

    def reset(self):
        """Clear the smoothing state and counters at the start of an episode."""
        self.prev = np.zeros(7)
        self.stats = {"speed_clamps": 0, "limit_clamps": 0, "floor_corrections": 0, "floor_stops": 0}

    def _tcp_z(self, q: np.ndarray) -> float:
        """Return the predicted TCP height for q using the nominal model."""
        return forward_kinematics(q, self.p)[2, 3]

    def __call__(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Return a safe joint increment for measured joints q and proposed increment dq."""
        # 1) smoothing: suppress high-frequency chatter from the policy
        dq = self.ema * dq + (1 - self.ema) * self.prev
        # 2) joint-speed clamp
        if np.any(np.abs(dq) > self.dq_max):
            self.stats["speed_clamps"] += 1
            dq = np.clip(dq, -self.dq_max, self.dq_max)
        # 3) joint limits
        lo, hi = self.nominal.q_min + self.limit_margin, self.nominal.q_max - self.limit_margin
        q_next = np.clip(q + dq, lo, hi)
        if np.any(q_next != q + dq):
            self.stats["limit_clamps"] += 1
        dq = q_next - q
        # 4) table floor: predict TCP height of the command with forward kinematics
        floor = TABLE_Z + self.floor_margin
        z = self._tcp_z(q + dq)
        if z < floor:
            self.stats["floor_corrections"] += 1
            # Minimum-norm correction that lifts the TCP back to the floor (one Gauss-Newton step)
            Jz = jacobian(q + dq, self.p)[2:3, :]
            dq = dq + (Jz.T / (Jz @ Jz.T + 1e-9)).ravel() * (floor - z)
            dq = np.clip(dq, -self.dq_max, self.dq_max)
            if self._tcp_z(q + dq) < floor - 1e-4:
                # Correction not enough: refuse to move this step
                self.stats["floor_stops"] += 1
                dq = np.zeros(7)
        self.prev = dq
        return dq
