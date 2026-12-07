"""Random commands and chain faults through the YAM driver, judged by the independent Menagerie YAM model.

``YAM_HARNESS_CASES`` sets the count of random cases (default 8); the CI job of the YAM driver runs more.
"""

import os

import mujoco
import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import HalfSpace, MenagerieYam, Source
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.roboarm.yam.settle import PARK_SETTLE

CASES = int(os.environ.get('YAM_HARNESS_CASES', '8'))
# The grip point of the bundled YAM model (``GRIPPER_SITE``) in the ``link_6`` frame of the Menagerie model
GRIPPER_SITE_IN_LINK_6 = np.array([0.0, -0.0408, 0.1380])
SAME_POINT_M = 0.0005
SAME_JOINT_RAD = 0.01


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def test_the_judge_puts_the_grip_point_where_the_driver_puts_it(judge_model):
    kin = YamKinematics()
    link_6 = judge_model.model.body('link_6').id
    rng = np.random.default_rng(0)
    for q in rng.uniform(harness.JOINT_RANGES[:, 0], harness.JOINT_RANGES[:, 1], (200, 6)):
        judge_model.pose(q, 1.0)
        rotation = judge_model.data.xmat[link_6].reshape(3, 3)
        in_model = judge_model.data.xpos[link_6] + rotation @ GRIPPER_SITE_IN_LINK_6
        in_world = (harness.RIGHT_MOUNT * geom.Transform3D(np.array([0.0, 0.0, 0.0095]))).translation + in_model
        np.testing.assert_allclose(in_world, (harness.RIGHT_MOUNT * kin.fk(q)).translation, atol=SAME_POINT_M)


def test_a_side_distance_is_the_least_distance_over_every_mesh_vertex(judge_model):
    model, data = judge_model.model, judge_model.data
    sides = (HalfSpace('tilted', (0.3, -1.0, 0.2), 0.05), *harness.RIGHT_ARM_SIDES)
    rng = np.random.default_rng(1)
    for q in rng.uniform(harness.JOINT_RANGES[:, 0], harness.JOINT_RANGES[:, 1], (20, 6)):
        found = judge_model.side_distances(q, 0.5, sides)
        world = harness.RIGHT_MOUNT * geom.Transform3D(np.array([0.0, 0.0, 0.0095]))
        for row, part in enumerate(judge_model.parts):
            vertices = []
            for g in part.geoms:
                mesh = model.geom_dataid[g]
                local = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                vertices.append(local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
            points = np.vstack(vertices) @ world.rotation.as_rotation_matrix.T + world.translation
            for column, side in enumerate(sides):
                signed = (points @ np.asarray(side.normal) + side.offset) / np.linalg.norm(side.normal)
                assert found[row, column] == pytest.approx(signed.min(), abs=1e-9)


def test_the_judge_measures_each_moving_body_and_no_camera_that_the_rigs_lack(judge_model):
    bodies = {part.body for part in judge_model.parts}
    assert bodies == {f'link_{k}' for k in range(1, 7)} | {'left_finger', 'right_finger'}
    assert all(judge_model.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for p in judge_model.parts for g in p.geoms)


def test_with_no_guard_a_target_across_the_mid_plane_takes_the_arm_past_it(judge_model):
    across = command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns toward the other arm
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, across),), harness.Faults(), duration_s=3.0)
    verdict = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT), judge_model)
    nearest = verdict.nearest[harness.MID_PLANE.name]
    assert nearest.distance < -0.1
    assert nearest.source is Source.ARM or any(c.source is Source.ARM for c in verdict.contacts)


def test_a_case_frees_its_driver_when_it_returns(driver_refs):
    """The driver holds MuJoCo models in reference cycles. A worker that runs thousands of cases must not keep them."""
    target = command.JointPosition(np.array([-0.3, 1.2, 1.0, 0.0, 0.0, 0.0]))
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, target),), harness.Faults(), duration_s=1.0)
    harness.run_case(case, base_pose=harness.RIGHT_MOUNT)
    assert [ref() for ref in driver_refs] == [None]


@pytest.mark.parametrize('seed', range(CASES))
def test_a_random_case_sends_only_finite_joints_inside_the_joint_ranges(seed, judge_model):
    """A park presses joints 2 and 3 onto their stops, past the range by up to its largest correction."""
    trace = harness.run_case(harness.random_case(seed), base_pose=harness.RIGHT_MOUNT)
    assert len(trace.times) > 0
    assert np.all(np.isfinite(trace.sent))
    past = PARK_SETTLE.max_correction_rad + SAME_JOINT_RAD
    lower, upper = harness.JOINT_RANGES[:, 0] - past, harness.JOINT_RANGES[:, 1] + past
    assert np.all(trace.sent[:, :6] >= lower) and np.all(trace.sent[:, :6] <= upper)
    verdict = harness.judge_trace(trace, judge_model)
    assert set(verdict.nearest) == {side.name for side in harness.RIGHT_ARM_SIDES}


# The speed cap of a streamed target
JOINT_SPEED_CAP_RAD_S = yam._Arm._MAX_STREAMED_JOINT_SPEED_RAD_S
# A joint takes at least 0.25 s from rest to the speed cap
JOINT_ACCEL_BOUND_RAD_S2 = JOINT_SPEED_CAP_RAD_S / 0.25
REFUSED_FROM_S = 2.0


@pytest.fixture(scope='module', params=[False, True], ids=['no_box', 'box'])
def reach_return_motion(request) -> harness.JointMotion:
    """The commanded motion after the first target out of reach, with no box and with the box of the YAM guard."""
    box = None
    if request.param:
        pytest.importorskip('shared_kinematics')
        box = harness.guard_box()
    trace = harness.run_case(harness.reach_return_case(hold_s=REFUSED_FROM_S), base_pose=harness.RIGHT_MOUNT, box=box)
    return harness.commanded_motion(trace, REFUSED_FROM_S)


def test_the_return_into_reach_after_refused_targets_keeps_the_joint_speed_cap(reach_return_motion):
    assert np.max(reach_return_motion.speed_rad_s) > 0.5 * JOINT_SPEED_CAP_RAD_S  # the arm moves to the return target
    assert np.max(reach_return_motion.speed_rad_s) <= JOINT_SPEED_CAP_RAD_S * (1 + 1e-6)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='The YAM stream caps the joint speed but not the acceleration: a joint starts at the cap at once',
)
def test_the_return_into_reach_after_refused_targets_ramps_the_joint_speed(reach_return_motion):
    assert np.max(reach_return_motion.accel_rad_s2) <= JOINT_ACCEL_BOUND_RAD_S2
