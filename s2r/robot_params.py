"""
Robot parameters for a Franka Emika Panda-style 7-DOF arm.

Kinematics use the modified (Craig) Denavit-Hartenberg convention published
by Franka Emika. Dynamic parameters (masses, inertias) are APPROXIMATE values
chosen to give realistic behaviour; they are not the official identified ones.
"""
from dataclasses import dataclass, field, replace
import numpy as np


@dataclass
class ArmParams:
    """Holds every geometric and dynamic parameter needed to build one arm.

    Keeping everything in one object lets us create a 'nominal' arm (the model
    we believe in) and a 'real' arm (the nominal one plus hidden errors) from
    the same code path.
    """
    # Modified DH parameters, one entry per joint
    a: np.ndarray = field(default_factory=lambda: np.array(
        [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]))
    d: np.ndarray = field(default_factory=lambda: np.array(
        [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]))
    alpha: np.ndarray = field(default_factory=lambda: np.array(
        [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]))
    # Constant offset added to each joint angle (encoder zero error)
    joint_offset: np.ndarray = field(default_factory=lambda: np.zeros(7))
    # Distance from joint-7 frame to the flange along its z axis
    d_flange: float = 0.107

    # Joint limits [rad] and torque limits [Nm]
    q_min: np.ndarray = field(default_factory=lambda: np.array(
        [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]))
    q_max: np.ndarray = field(default_factory=lambda: np.array(
        [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]))
    tau_max: np.ndarray = field(default_factory=lambda: np.array(
        [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]))

    # Approximate dynamics (link 7 includes a lumped hand mass)
    mass: np.ndarray = field(default_factory=lambda: np.array(
        [4.97, 0.646, 3.228, 3.587, 1.225, 1.666, 1.465]))
    damping: np.ndarray = field(default_factory=lambda: np.full(7, 0.1))
    frictionloss: np.ndarray = field(default_factory=lambda: np.zeros(7))
    armature: np.ndarray = field(default_factory=lambda: np.full(7, 0.1))

    def copy(self) -> "ArmParams":
        """Return a deep copy so perturbing one arm never changes another."""
        return replace(self, **{k: (v.copy() if isinstance(v, np.ndarray) else v)
                                for k, v in self.__dict__.items()})


# A comfortable, singularity-free 'ready' pose for the Panda
Q_HOME = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])


@dataclass
class RealityGap:
    """Size of the hidden differences between the simulator and the 'real' arm.

    Each value is a standard deviation (or a fixed amount) used when sampling
    a perturbed 'real' robot. Values are in the range reported for real
    industrial and collaborative arms before calibration.
    """
    length_std: float = 0.0015        # DH a/d errors [m]
    alpha_std: float = np.deg2rad(0.1)  # twist-angle errors [rad]
    offset_std: float = np.deg2rad(0.2)  # encoder zero errors [rad]
    mass_rel_std: float = 0.10        # ±10 % mass error
    extra_friction: float = 0.3       # unmodelled Coulomb friction [Nm]
    damping_scale: float = 2.0        # real joints are more damped
    encoder_noise_std: float = 1e-4   # measurement noise on q [rad]
    velocity_noise_std: float = 2e-3  # measurement noise on qd [rad/s]


def make_real_arm(nominal: ArmParams, gap: RealityGap, seed: int = 0) -> ArmParams:
    """Create a 'real' arm by applying random, hidden errors to the nominal arm.

    This stands in for physical hardware: the controller and the simulator only
    know `nominal`, while the 'real' robot behaves according to the returned
    parameters.
    """
    rng = np.random.default_rng(seed)
    real = nominal.copy()
    real.a = nominal.a + rng.normal(0, gap.length_std, 7)
    real.d = nominal.d + rng.normal(0, gap.length_std, 7)
    real.alpha = nominal.alpha + rng.normal(0, gap.alpha_std, 7)
    real.joint_offset = nominal.joint_offset + rng.normal(0, gap.offset_std, 7)
    real.d_flange = nominal.d_flange + rng.normal(0, gap.length_std)
    real.mass = nominal.mass * (1 + rng.normal(0, gap.mass_rel_std, 7))
    real.frictionloss = nominal.frictionloss + gap.extra_friction
    real.damping = nominal.damping * gap.damping_scale
    return real
