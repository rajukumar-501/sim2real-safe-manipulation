"""
Check the generated MJCF geometry without needing MuJoCo installed: parse the
XML, chain body transforms the way MuJoCo does, and compare with my FK.
"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R

from s2r.robot_params import ArmParams, RealityGap, make_real_arm
from s2r.kinematics import forward_kinematics, rot_z
from s2r.mjcf_builder import build_mjcf
from s2r.calibration import sample_configs


def mjcf_flange_position(xml: str, q: np.ndarray) -> np.ndarray:
    """Compose body pos/quat and hinge rotations from the XML to get the flange position."""
    root = ET.fromstring(xml)
    body = root.find("worldbody/body")  # link0
    T = np.eye(4)
    for i in range(7):
        body = body.find("body")
        pos = np.array(body.get("pos").split(), float)
        w, x, y, z = np.array(body.get("quat").split(), float)
        B = np.eye(4)
        B[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
        B[:3, 3] = pos
        T = T @ B @ rot_z(q[i])
    site = body.find("site")
    return (T @ np.r_[np.array(site.get("pos").split(), float), 1.0])[:3]


def test_mjcf_matches_fk_nominal_and_real():
    """The MJCF built from DH params must reproduce FK, including injected errors."""
    nominal = ArmParams()
    for p in (nominal, make_real_arm(nominal, RealityGap(), seed=7)):
        xml = build_mjcf(p)
        for q in sample_configs(nominal, 20, seed=5):
            np.testing.assert_allclose(mjcf_flange_position(xml, q),
                                       forward_kinematics(q, p)[:3, 3], atol=1e-9)


def test_mjcf_has_actuators_and_site():
    """The model must expose 7 torque motors and the 'flange' site."""
    root = ET.fromstring(build_mjcf(ArmParams()))
    assert len(root.findall("actuator/motor")) == 7
    assert root.find(".//site[@name='flange']") is not None
