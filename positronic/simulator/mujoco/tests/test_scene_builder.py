import mujoco
import pytest

from positronic.simulator.mujoco.transforms import load_spec_from_file

scene_builder = pytest.importorskip('positronic.simulator.mujoco.scene_builder', exc_type=ImportError)


@pytest.fixture(scope='module')
def scene(tmp_path_factory) -> tuple[mujoco.MjModel, dict[str, str]]:
    """The scene that ``construct_scene`` writes, loaded back and compiled."""
    workdir = tmp_path_factory.mktemp('scene')
    with pytest.MonkeyPatch.context() as mp:
        # MuJoCo writes MUJOCO_LOG.TXT into the working directory.
        mp.chdir(workdir)
        scene_builder.construct_scene(workdir / 'scene.xml')
    spec, metadata = load_spec_from_file(str(workdir / 'scene.xml'))
    return spec.compile(), metadata


def test_a_constructed_scene_holds_the_arm_under_the_suffix_it_records(scene):
    model, metadata = scene
    suffix = metadata['model_suffix']

    joints = {model.joint(i).name for i in range(model.njnt)}
    assert {f'joint{i}{suffix}' for i in range(1, 8)} <= joints
    assert f'link7{suffix}' in {model.body(i).name for i in range(model.nbody)}
    assert [model.actuator(i).name for i in range(model.nu)] == [f'actuator{i}{suffix}' for i in range(1, 9)]


def test_a_constructed_scene_starts_the_arm_at_the_initial_ctrl_it_records(scene):
    model, metadata = scene

    assert [float(x) for x in metadata['initial_ctrl'].split(',')] == scene_builder.INITIAL_CTRL
    assert len(scene_builder.INITIAL_CTRL) == model.nu


def test_a_constructed_scene_keeps_its_view_and_offscreen_size(scene):
    model, _ = scene

    assert (model.vis.global_.azimuth, model.vis.global_.elevation) == (120, -20)
    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == (1920, 1080)


def test_a_constructed_scene_lights_the_table_with_a_spot_light_that_casts_no_shadow(scene):
    model, _ = scene

    assert model.light_type[0] == mujoco.mjtLightType.mjLIGHT_SPOT
    assert not model.light_castshadow[0]
