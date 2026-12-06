"""
Unit tests for the NumPy-only parts (run with: python -m pytest -q).
"""
import numpy as np

from s2r.robot_params import ArmParams, RealityGap, make_real_arm, Q_HOME
from s2r.kinematics import forward_kinematics, jacobian, inverse_kinematics
from s2r.calibration import sample_configs, measure_positions, position_errors, calibrate


def test_home_pose_matches_known_value():
    """FK at the Panda 'ready' pose should land at the well-known flange position."""
    T = forward_kinematics(Q_HOME, ArmParams())
    np.testing.assert_allclose(T[:3, 3], [0.307, 0.0, 0.590], atol=2e-3)


def test_rotation_is_orthonormal():
    """The FK rotation block must always be a proper rotation matrix."""
    p = ArmParams()
    for q in sample_configs(p, 20):
        Rm = forward_kinematics(q, p)[:3, :3]
        np.testing.assert_allclose(Rm @ Rm.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(Rm) - 1) < 1e-12


def test_jacobian_matches_finite_differences():
    """The analytic linear Jacobian must equal a numerical derivative of FK."""
    p, eps = ArmParams(), 1e-7
    for q in sample_configs(p, 10, seed=3):
        J = jacobian(q, p)
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = eps
            num = (forward_kinematics(q + dq, p)[:3, 3] - forward_kinematics(q - dq, p)[:3, 3]) / (2 * eps)
            np.testing.assert_allclose(J[:3, i], num, atol=1e-6)


def test_ik_recovers_reachable_pose():
    """IK should reach a pose generated from a known configuration."""
    p = ArmParams()
    q_t = Q_HOME + np.array([0.3, 0.2, -0.2, 0.3, 0.1, -0.2, 0.3])
    T = forward_kinematics(q_t, p)
    q, ok, err, _ = inverse_kinematics(T, p, Q_HOME)
    assert ok and err < 1e-6


def test_calibration_reduces_heldout_error():
    """Calibration must cut held-out error to near the tracker-noise level."""
    nominal = ArmParams()
    real = make_real_arm(nominal, RealityGap(), seed=1)
    q_tr, q_te = sample_configs(nominal, 50, 2), sample_configs(nominal, 100, 3)
    m_tr, m_te = measure_positions(q_tr, real, 2e-4, 4), measure_positions(q_te, real, 2e-4, 5)
    fitted, _ = calibrate(q_tr, m_tr, nominal)
    before = position_errors(q_te, m_te, nominal).mean()
    after = position_errors(q_te, m_te, fitted).mean()
    assert after < 0.25 * before and after < 1e-3
