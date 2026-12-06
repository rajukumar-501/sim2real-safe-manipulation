"""
Kinematic calibration: estimate the real arm's DH parameters from measured
flange positions (as you would with a laser tracker or motion-capture system).
"""
import numpy as np
from scipy.optimize import least_squares

from .robot_params import ArmParams
from .kinematics import forward_kinematics

# Order in which the parameter vector is packed
_FIELDS = ["a", "d", "alpha", "joint_offset"]


def pack(p: ArmParams) -> np.ndarray:
    """Flatten the calibratable DH parameters of an arm into one vector (29 values)."""
    return np.concatenate([getattr(p, f) for f in _FIELDS] + [[p.d_flange]])


def unpack(x: np.ndarray, template: ArmParams) -> ArmParams:
    """Build an ArmParams from a parameter vector, copying everything else from template."""
    p = template.copy()
    for i, f in enumerate(_FIELDS):
        setattr(p, f, x[7 * i: 7 * i + 7].copy())
    p.d_flange = float(x[28])
    return p


def sample_configs(p: ArmParams, n: int, seed: int = 0, margin: float = 0.15) -> np.ndarray:
    """Draw n random joint configurations inside the limits (minus a safety margin)."""
    rng = np.random.default_rng(seed)
    lo, hi = p.q_min + margin, p.q_max - margin
    return rng.uniform(lo, hi, size=(n, 7))


def measure_positions(qs: np.ndarray, real: ArmParams, noise_std: float = 0.0002,
                      seed: int = 0) -> np.ndarray:
    """Simulate an external tracker measuring the real flange position (with noise) at each q."""
    rng = np.random.default_rng(seed)
    pts = np.array([forward_kinematics(q, real)[:3, 3] for q in qs])
    return pts + rng.normal(0, noise_std, pts.shape)


def position_errors(qs: np.ndarray, measured: np.ndarray, model: ArmParams) -> np.ndarray:
    """Return the per-sample Euclidean error [m] between model-predicted and measured positions."""
    pred = np.array([forward_kinematics(q, model)[:3, 3] for q in qs])
    return np.linalg.norm(pred - measured, axis=1)


def calibrate(qs: np.ndarray, measured: np.ndarray, nominal: ArmParams,
              reg: float = 1e-3) -> tuple[ArmParams, dict]:
    """Fit DH parameters so the model matches measured positions (nonlinear least squares).

    Position-only data cannot identify every DH parameter independently, so a
    small Tikhonov term keeps unidentifiable parameters close to nominal. The
    meaningful check is the error on HELD-OUT poses, not the parameter values.
    """
    x0 = pack(nominal)

    def residuals(x):
        """Stack position residuals for all samples plus the regularisation term."""
        model = unpack(x, nominal)
        pred = np.array([forward_kinematics(q, model)[:3, 3] for q in qs])
        return np.concatenate([(pred - measured).ravel(), np.sqrt(reg) * (x - x0)])

    sol = least_squares(residuals, x0, method="lm", max_nfev=2000)
    fitted = unpack(sol.x, nominal)
    info = {"cost": float(sol.cost), "nfev": int(sol.nfev), "success": bool(sol.success)}
    return fitted, info
