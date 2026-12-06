"""
Generate a MuJoCo MJCF model directly from an ArmParams object.

Building the model from the same DH parameters means the nominal simulator and
the hidden 'real' twin differ only by the errors we inject, which makes the
sim-to-real gap fully controlled and measurable.
"""
import numpy as np

from .robot_params import ArmParams


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions given in MuJoCo's (w, x, y, z) order."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _fmt(v) -> str:
    """Format a vector as a space-separated string for MJCF attributes."""
    return " ".join(f"{x:.10g}" for x in np.atleast_1d(v))


def build_mjcf(p: ArmParams, timestep: float = 0.001, name: str = "panda_dh") -> str:
    """Return an MJCF XML string for a 7-DOF arm described by modified DH parameters.

    For link i the fixed body transform is Rx(alpha) Tx(a) Tz(d), so the body
    position is [a, -sin(alpha) d, cos(alpha) d] and its orientation is
    Rx(alpha) followed by Rz(joint_offset). The hinge rotates about local z.
    """
    body_xml = ""
    closing = ""
    for i in range(7):
        al, a, d, off = p.alpha[i], p.a[i], p.d[i], p.joint_offset[i]
        pos = np.array([a, -np.sin(al) * d, np.cos(al) * d])
        qx = np.array([np.cos(al / 2), np.sin(al / 2), 0, 0])
        qz = np.array([np.cos(off / 2), 0, 0, np.sin(off / 2)])
        quat = _quat_mul(qx, qz)
        m = p.mass[i]
        inertia = max(0.01 * m, 0.002)
        indent = "  " * (i + 2)
        body_xml += (
            f'{indent}<body name="link{i + 1}" pos="{_fmt(pos)}" quat="{_fmt(quat)}">\n'
            f'{indent}  <joint name="joint{i + 1}" axis="0 0 1" limited="true" '
            f'range="{p.q_min[i]:.6g} {p.q_max[i]:.6g}" damping="{p.damping[i]:.6g}" '
            f'frictionloss="{p.frictionloss[i]:.6g}" armature="{p.armature[i]:.6g}"/>\n'
            f'{indent}  <inertial pos="0 0 0" mass="{m:.6g}" diaginertia="{_fmt([inertia] * 3)}"/>\n'
            f'{indent}  <geom type="capsule" fromto="0 0 -0.05 0 0 0.05" size="0.05" '
            f'contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1"/>\n'
        )
        closing = f"{indent}</body>\n" + closing
    flange_indent = "  " * 9
    body_xml += f'{flange_indent}<site name="flange" pos="0 0 {p.d_flange:.10g}" size="0.01"/>\n'

    actuators = "\n".join(
        f'    <motor name="m{i + 1}" joint="joint{i + 1}" gear="1" ctrllimited="true" '
        f'ctrlrange="{-p.tau_max[i]:.6g} {p.tau_max[i]:.6g}"/>' for i in range(7))

    return f"""<mujoco model="{name}">
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0"/>
    <body name="link0" pos="0 0 0">
{body_xml}{closing}    </body>
  </worldbody>
  <actuator>
{actuators}
  </actuator>
</mujoco>
"""
