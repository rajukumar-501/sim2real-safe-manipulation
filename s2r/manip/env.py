"""
Tabletop reaching environment with domain randomization.

The arm must bring its tool point (TCP = fingertip centre, 10 cm past the
flange, pointing down) to the grasp point: the centre of a cube placed randomly
on a table at z = 0. The fingertips then sit only 2.5 cm above the table, so
small errors can drive the tool into the table, which the safety filter prevents. Each episode samples a
new hidden 'real' arm (geometry errors from s2r.robot_params), actuator lag and
sensor noise, while the policy, expert and safety filter only know the NOMINAL
model, which is the same situation as deploying on hardware.

Two physics backends:
  - "kinematic": joints track commands with a randomized first-order lag (NumPy only)
  - "mujoco":    full rigid-body dynamics + computed-torque tracking (pip install mujoco)
"""
from dataclasses import dataclass
import numpy as np

from ..robot_params import ArmParams, RealityGap, make_real_arm, Q_HOME
from ..kinematics import forward_kinematics

TCP_OFFSET = 0.10        # tool point distance past the flange [m]
TABLE_Z = 0.0            # table surface height [m]
CUBE_HALF = 0.025        # cube half-size [m]


def with_tool(p: ArmParams) -> ArmParams:
    """Return a copy of the arm whose 'flange' is moved to the tool point (TCP)."""
    t = p.copy()
    t.d_flange = p.d_flange + TCP_OFFSET
    return t


def tcp_position(q: np.ndarray, p_tool: ArmParams) -> np.ndarray:
    """Return the TCP position for joint angles q, using an arm built with with_tool()."""
    return forward_kinematics(q, p_tool)[:3, 3]


@dataclass
class DomainRandomization:
    """Ranges sampled at every reset. Setting enabled=False gives the nominal world."""
    enabled: bool = True
    geometry: RealityGap = None            # link-length / offset errors (s2r.robot_params)
    obs_noise_max: float = 0.004           # joint-encoder noise std sampled in [0, max] [rad]
    cube_noise_std: float = 0.003          # perception noise on the cube position [m]
    lag_range: tuple = (0.5, 1.0)          # fraction of the command reached per step
    mass_rel_std: float = 0.15             # (mujoco) link mass error
    friction_range: tuple = (0.0, 0.6)     # (mujoco) joint Coulomb friction [Nm]

    def __post_init__(self):
        """Fill in the default geometry gap if none was given."""
        if self.geometry is None:
            self.geometry = RealityGap()


class _KinematicBackend:
    """Joint-space plant: q moves a random fraction of the way to the command each step."""

    def reset(self, real: ArmParams, q0: np.ndarray, rng, dr: DomainRandomization):
        """Start an episode at q0 and sample this episode's actuator lag."""
        self.q = q0.copy()
        self.alpha = rng.uniform(*dr.lag_range) if dr.enabled else 1.0
        return self.q.copy()

    def step(self, q_cmd: np.ndarray) -> np.ndarray:
        """Advance one control step towards q_cmd and return the true joint angles."""
        self.q = self.q + self.alpha * (q_cmd - self.q)
        return self.q.copy()


class _MujocoBackend:
    """Rigid-body plant: the hidden real arm is simulated in MuJoCo and tracked by a
    computed-torque controller that only knows the nominal model."""

    def __init__(self, nominal: ArmParams, dt_ctrl: float, timestep: float = 0.001):
        """Build the nominal model once (used by the controller)."""
        from ..simulation import load_model, Controller
        self._load_model = load_model
        self.timestep = timestep
        self.n_sub = int(round(dt_ctrl / timestep))
        nominal_model, _ = load_model(nominal, timestep)
        self.ctrl = Controller(nominal_model)

    def reset(self, real: ArmParams, q0: np.ndarray, rng, dr: DomainRandomization):
        """Build this episode's real-arm model (with mass/friction errors) and place it at q0."""
        import mujoco
        self._mj = mujoco
        if dr.enabled:
            real = real.copy()
            real.mass = real.mass * (1 + rng.normal(0, dr.mass_rel_std, 7))
            real.frictionloss = np.full(7, rng.uniform(*dr.friction_range))
        self.real = real
        self.model, self.data = self._load_model(real, self.timestep)
        self.data.qpos[:] = q0
        mujoco.mj_forward(self.model, self.data)
        self.q_cmd_prev = q0.copy()
        return self.data.qpos.copy()

    def step(self, q_cmd: np.ndarray) -> np.ndarray:
        """Track a straight joint-space ramp from the previous command to q_cmd."""
        dt = self.n_sub * self.timestep
        qd_des = (q_cmd - self.q_cmd_prev) / dt
        for k in range(self.n_sub):
            s = (k + 1) / self.n_sub
            q_des = self.q_cmd_prev + s * (q_cmd - self.q_cmd_prev)
            tau = self.ctrl(self.data.qpos.copy(), self.data.qvel.copy(), q_des, qd_des, np.zeros(7))
            self.data.ctrl[:] = np.clip(tau, -self.real.tau_max, self.real.tau_max)
            self._mj.mj_step(self.model, self.data)
        self.q_cmd_prev = q_cmd.copy()
        return self.data.qpos.copy()


class ReachEnv:
    """Gym-style reaching task: obs = (noisy q, noisy cube position), action = joint increment.

    The command sent to the robot is q_cmd = q_measured + action, so the policy
    works in delta-joint space, as in many real teleoperation and VLA setups.
    """

    def __init__(self, backend: str = "kinematic", dr: DomainRandomization | None = None,
                 dt: float = 0.05, max_steps: int = 120, success_tol: float = 0.02):
        """Create the environment; backend is 'kinematic' or 'mujoco'."""
        self.nominal = ArmParams()
        self.nominal_tool = with_tool(self.nominal)
        self.dr = DomainRandomization() if dr is None else dr
        self.dt, self.max_steps, self.success_tol = dt, max_steps, success_tol
        self.backend = _KinematicBackend() if backend == "kinematic" else _MujocoBackend(self.nominal, dt)

    def reset(self, seed: int):
        """Sample a cube position and a hidden real world, put the arm at home, return obs."""
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        self.cube = np.array([rng.uniform(0.35, 0.65), rng.uniform(-0.3, 0.3), TABLE_Z + CUBE_HALF])
        self.target = self.cube.copy()  # grasp point = cube centre
        if self.dr.enabled:
            self.real = make_real_arm(self.nominal, self.dr.geometry, seed=int(rng.integers(1 << 31)))
            self.obs_noise = rng.uniform(0, self.dr.obs_noise_max)
        else:
            self.real, self.obs_noise = self.nominal.copy(), 0.0
        self.real_tool = with_tool(self.real)
        q0 = Q_HOME + (rng.normal(0, 0.05, 7) if self.dr.enabled else 0)
        self.q = self.backend.reset(self.real, q0, rng, self.dr)
        # The cube is perceived once per episode (e.g. by a camera), with noise
        self.cube_obs = self.cube + (rng.normal(0, self.dr.cube_noise_std, 3) if self.dr.enabled else 0)
        self.t, self.min_z, self.collided, self.peak_qd = 0, np.inf, False, 0.0
        self.close_count = 0
        return self._obs()

    def _obs(self) -> dict:
        """Return the noisy observation the policy sees."""
        q_obs = self.q + self.rng.normal(0, self.obs_noise, 7) if self.obs_noise > 0 else self.q.copy()
        return {"q": q_obs, "cube": self.cube_obs.copy()}

    def true_tcp(self) -> np.ndarray:
        """Return the TCP position of the hidden real arm (ground truth, not observable)."""
        return tcp_position(self.q, self.real_tool)

    def step(self, q_meas: np.ndarray, action: np.ndarray):
        """Send q_cmd = q_meas + action, advance physics, return (obs, done, info)."""
        q_cmd = np.clip(q_meas + action, self.nominal.q_min, self.nominal.q_max)
        q_prev = self.q
        self.q = self.backend.step(q_cmd)
        self.t += 1
        self.peak_qd = max(self.peak_qd, float(np.max(np.abs(self.q - q_prev)) / self.dt))
        tcp = self.true_tcp()
        self.min_z = min(self.min_z, tcp[2])
        self.collided |= tcp[2] < TABLE_Z
        dist = float(np.linalg.norm(tcp - self.target))
        self.close_count = self.close_count + 1 if dist < self.success_tol else 0
        success = self.close_count >= 3
        done = success or self.t >= self.max_steps
        info = {"dist": dist, "tcp_z": float(tcp[2]), "success": success}
        return self._obs(), done, info
