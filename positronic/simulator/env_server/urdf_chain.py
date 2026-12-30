"""The kinematics of one link of a URDF.

The interpreters of the simulators import this module, so it uses only Python and numpy.
"""

import math
import xml.etree.ElementTree as ET
from typing import Any, NamedTuple

import numpy as np


def _axis_rotation(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def rpy_matrix(rpy: Any) -> np.ndarray:
    """The rotation of a URDF ``rpy``: Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    return _axis_rotation(2, yaw) @ _axis_rotation(1, pitch) @ _axis_rotation(0, roll)


_MOVING_JOINTS = ('revolute', 'prismatic', 'continuous')


class _Joint(NamedTuple):
    """A moving joint of a chain, and the fixed transform from the joint before it, or the root link, to its frame."""

    name: str
    prismatic: bool
    rot: np.ndarray
    pos: np.ndarray
    axis: np.ndarray  # a unit vector in the joint frame
    # The cross-product matrix of ``axis`` and its square: a turn by ``a`` is ``I + sin(a) skew + (1 - cos(a)) skew2``
    skew: np.ndarray
    skew2: np.ndarray


def _values(element: ET.Element | None, name: str, default: str) -> np.ndarray:
    text = default if element is None else element.get(name, default)
    return np.array([float(value) for value in text.split()])


def _link(joint: ET.Element, tag: str) -> str:
    element = joint.find(tag)
    assert element is not None  # every joint of a URDF names its parent link and its child link
    return str(element.get('link'))


class UrdfChain:
    """The joints of a URDF from the root link to ``link``, and the kinematics of ``link`` in the root link's frame.

    ``joints`` names the moving joints in order, and ``lower`` and ``upper`` hold their limits; a joint with no limit
    has an infinite one.
    """

    @staticmethod
    def _joints_to(urdf: ET.Element, link: str) -> list[ET.Element]:
        """The joints of ``urdf`` from the root link to ``link``, in order."""
        by_child = {_link(joint, 'child'): joint for joint in urdf.findall('joint')}
        joints = []
        while link in by_child:
            joints.append(by_child[link])
            link = _link(by_child[link], 'parent')
        return joints[::-1]

    @staticmethod
    def _moving_joint(element: ET.Element, rot: np.ndarray, pos: np.ndarray) -> _Joint:
        axis = _values(element.find('axis'), 'xyz', '1 0 0')
        x, y, z = axis = axis / np.linalg.norm(axis)
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        return _Joint(str(element.get('name')), element.get('type') == 'prismatic', rot, pos, axis, skew, skew @ skew)

    @staticmethod
    def _limits(element: ET.Element) -> tuple[float, float]:
        """The limits of a moving joint. A continuous joint and a joint with no limit have infinite ones."""
        limit = element.find('limit')
        if element.get('type') == 'continuous' or limit is None:
            return -math.inf, math.inf
        return float(limit.get('lower', 0)), float(limit.get('upper', 0))

    def __init__(self, urdf: ET.Element, link: str):
        self._joints: list[_Joint] = []
        limits = []
        rot, pos = np.eye(3), np.zeros(3)  # the fixed transform since the last moving joint
        for element in self._joints_to(urdf, link):
            origin = element.find('origin')
            pos = pos + rot @ _values(origin, 'xyz', '0 0 0')
            rot = rot @ rpy_matrix(_values(origin, 'rpy', '0 0 0'))
            if element.get('type') in _MOVING_JOINTS:
                self._joints.append(self._moving_joint(element, rot, pos))
                limits.append(self._limits(element))
                rot, pos = np.eye(3), np.zeros(3)
        self._tip_rot, self._tip_pos = rot, pos
        self.joints = tuple(joint.name for joint in self._joints)
        self.lower, self.upper = np.array(limits, dtype=np.float64).reshape(-1, 2).T

    def kinematics(self, q: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The position and the rotation matrix of the link at the joints ``q``, and its ``6 x n`` Jacobian."""
        rot, pos = np.eye(3), np.zeros(3)
        points, axes = [], []
        for joint, value in zip(self._joints, np.asarray(q, dtype=np.float64), strict=True):
            pos = pos + rot @ joint.pos
            rot = rot @ joint.rot
            points.append(pos)
            axes.append(rot @ joint.axis)
            if joint.prismatic:
                pos = pos + axes[-1] * value
            else:
                rot = rot @ (np.eye(3) + math.sin(value) * joint.skew + (1 - math.cos(value)) * joint.skew2)
        pos = pos + rot @ self._tip_pos
        rot = rot @ self._tip_rot
        jac = np.zeros((6, len(axes)))
        for column, (joint, point, axis) in enumerate(zip(self._joints, points, axes, strict=True)):
            if joint.prismatic:
                jac[:3, column] = axis
            else:
                lever = pos - point
                jac[:3, column] = [
                    axis[1] * lever[2] - axis[2] * lever[1],
                    axis[2] * lever[0] - axis[0] * lever[2],
                    axis[0] * lever[1] - axis[1] * lever[0],
                ]
                jac[3:, column] = axis
        return pos, rot, jac
