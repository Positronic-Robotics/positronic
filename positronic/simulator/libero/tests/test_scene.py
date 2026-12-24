import mujoco
import numpy as np
import pytest

from positronic.simulator.libero import scene

_SINK = 0.0146  # metres; the depth of the ketchup bottle in the LIBERO living room table
_HALF_HEIGHT = 0.05
_TABLE_TOP = 0.4


def _sunk_box(shift: float) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """A free box on a table, `shift` metres above its rest height."""
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody>
        <geom name="table" type="box" size="0.3 0.3 0.02" pos="0 0 {_TABLE_TOP - 0.02}"/>
        <body name="box" pos="0 0 {_TABLE_TOP + _HALF_HEIGHT + shift}"><freejoint/>
          <geom type="box" size="0.02 0.03 {_HALF_HEIGHT}" density="300"/></body>
        </worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _highest(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """The largest height of the box above its rest height in the next second."""
    heights = []
    for _ in range(round(1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        heights.append(data.body('box').xpos[2])
    return max(heights) - _TABLE_TOP - _HALF_HEIGHT


def test_a_box_that_starts_inside_the_table_is_raised_onto_it_and_stays_there():
    model, data = _sunk_box(-_SINK)

    assert scene.raise_sunk_objects(model, data)
    assert data.body('box').xpos[2] == pytest.approx(_TABLE_TOP + _HALF_HEIGHT, abs=2e-3)
    assert _highest(model, data) < 2e-3


@pytest.mark.parametrize('shift', [-5e-4, 0.0, 0.02])
def test_a_box_that_rests_on_the_table_or_is_above_it_keeps_its_place(shift: float):
    model, data = _sunk_box(shift)
    start = data.qpos.copy()

    assert not scene.raise_sunk_objects(model, data)
    np.testing.assert_array_equal(data.qpos, start)


def test_a_texture_file_is_read_as_linear_color_and_a_builtin_texture_is_left_alone():
    xml = scene.keep_texture_brightness(
        '<mujoco><asset><texture name="floor" type="2d" file="floor.png"/>'
        '<texture name="sky" type="skybox" builtin="flat" width="8" height="8"/></asset></mujoco>'
    )

    assert '<texture name="floor" type="2d" file="floor.png" colorspace="linear" />' in xml
    assert xml.count('colorspace') == 1
