"""
Tests for the safe-manipulation module (kinematic backend, NumPy only).
"""
import numpy as np

from s2r.robot_params import ArmParams, Q_HOME
from s2r.kinematics import forward_kinematics, jacobian, inverse_kinematics
from s2r.manip.env import ReachEnv, DomainRandomization, with_tool, TABLE_Z
from s2r.manip.expert import ReachExpert
from s2r.manip.safety import SafetyFilter
from s2r.manip.policy import NumpyMLP, build_chunk_dataset


def test_tool_offset_is_10cm_along_flange_z():
    """with_tool() must move the reference point 10 cm along the flange z axis."""
    p = ArmParams()
    T_f, T_t = forward_kinematics(Q_HOME, p), forward_kinematics(Q_HOME, with_tool(p))
    np.testing.assert_allclose(T_t[:3, 3], T_f[:3, 3] + 0.10 * T_f[:3, 2], atol=1e-12)


def test_expert_solves_nominal_world():
    """The scripted expert must succeed on every nominal episode."""
    env = ReachEnv(dr=DomainRandomization(enabled=False))
    ex = ReachExpert(env.nominal)
    for s in range(10):
        obs, done = env.reset(s), False
        while not done:
            obs, done, info = env.step(obs["q"], ex(obs))
        assert info["success"]


def test_filter_never_commands_below_floor():
    """Whatever action is proposed, the filtered command must keep the predicted TCP above the floor."""
    p = ArmParams()
    sf = SafetyFilter(p)
    p_tool = with_tool(p)
    rng = np.random.default_rng(0)
    # Start 2 cm above the table (via IK), then push the tool downward plus random noise
    T = forward_kinematics(Q_HOME, p_tool)
    T[:3, 3] = [0.5, 0.0, 0.02]
    q, ok, _, _ = inverse_kinematics(T, p_tool, Q_HOME)
    assert ok
    for _ in range(300):
        Jz = jacobian(q, p_tool)[2]
        dq = sf(q, -0.1 * Jz / np.linalg.norm(Jz) + rng.normal(0, 0.05, 7))
        assert forward_kinematics(q + dq, p_tool)[2, 3] >= TABLE_Z + sf.floor_margin - 1e-4
        assert np.all(np.abs(dq) <= sf.dq_max + 1e-12)
        q = q + dq
    assert sf.stats["floor_corrections"] > 50  # the guard was actually exercised


def test_chunk_dataset_shapes_and_padding():
    """Chunks must hold the next k actions, padded with zeros at the episode end."""
    ep = [(np.full(16, t), np.full(7, t + 1.0)) for t in range(4)]
    X, Y = build_chunk_dataset([ep], k=3)
    assert X.shape == (4, 16) and Y.shape == (4, 21)
    np.testing.assert_allclose(Y[3].reshape(3, 7)[:, 0], [4, 0, 0])


def test_numpy_mlp_learns_simple_function():
    """The NumPy MLP must fit a smooth nonlinear function well."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (2000, 2))
    Y = np.c_[np.sin(2 * X[:, 0]) * X[:, 1], X[:, 0] ** 2]
    net = NumpyMLP(2, 2, hidden=64)
    hist = net.fit(X, Y, epochs=80)
    assert hist[-1] < 0.1 * hist[0] and hist[-1] < 5e-3
