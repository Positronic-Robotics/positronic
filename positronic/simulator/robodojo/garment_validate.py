"""On-box check that a RoboDojo garment is simulated cloth: it falls on the table, stays there and stays whole, and the
other objects of its scene keep their places.

A garment that PhysX leaves out of the simulation keeps its spawn shape with no error, and an episode on it still ends.
It prints one line per check, and ``ALL CHECKS PASSED`` only when every check passes.

Run it on a GPU host after ``launcher.ensure_robodojo`` builds RoboDojo's environment. AppLauncher flags apply::

    cd ~/.cache/positronic/robodojo/src
    PYTHONPATH=<positronic>/positronic/simulator/env_server:. OMNI_KIT_ACCEPT_EULA=YES \\
        .venv-isaac60/bin/python <positronic>/positronic/simulator/robodojo/garment_validate.py --headless --max-envs 2
"""

from typing import Any

# ``serve`` starts the Isaac app, so it comes before every other import that needs the app.
import serve  # isort: skip
import keys
import numpy as np
from robodojo_env import RobodojoEnv


def _world_vertices(garment: Any) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of ``garment`` as it spawned and as it is now, in the world frame."""
    now, _local, position, rotation = garment.sample_mesh_vertices()
    scale = garment.get_world_scale().numpy()
    spawned = garment.transform_points(garment.initial_points_positions, position.numpy(), rotation.numpy(), scale)
    return spawned, now


def _check_garment(slot: int, garment: Any) -> None:
    # How far the top of the garment comes down at least, how far under the table top a vertex may be, and how far the
    # garment may slide while it settles.
    fall, sink, slide = 0.03, 0.01, 0.15  # m
    table_top = 0.765  # m
    spawned, now = _world_vertices(garment)
    assert np.isfinite(now).all(), f'slot {slot}: the garment has vertices that are not finite'
    fell = spawned[:, 2].max() - now[:, 2].max()
    assert fell > fall, f'slot {slot}: the top of the garment fell {fell:.3f} m, so PhysX does not simulate it'
    assert now[:, 2].min() > table_top - sink, f'slot {slot}: the garment is at {now[:, 2].min():.3f} m, in the table'
    slid = float(np.linalg.norm(now[:, :2].mean(axis=0) - spawned[:, :2].mean(axis=0)))
    assert slid < slide, f'slot {slot}: the garment slid {slid:.3f} m'
    print(f'  slot {slot}: OK (the top fell {fell:.3f} m, the garment slid {slid:.3f} m)')


def _check_reset(env: RobodojoEnv, task: str, slots: int, layout: int) -> None:
    """The garment of each slot is on the table after a reset, and RoboDojo finds the other objects stable."""
    draw = {keys.DRAW_SEED: 0, keys.DRAW_ATTEMPT: 1, keys.DRAW_MAX_ATTEMPTS: 3}
    draws = {slot: {**draw, keys.DRAW_LAYOUT: layout + slot} for slot in range(slots)}
    env.reset({keys.TOKEN_TASK: task, keys.TOKEN_LAYOUT_SET: 0}, draws)
    assert not env._native.unstable_envs, f'the layouts of slots {sorted(env._native.unstable_envs)} are unstable'
    for slot, garments in enumerate(env._native.scene_manager._garment_objects):
        assert garments, f'slot {slot} has no garment'
        for garment in garments.values():
            _check_garment(slot, garment)


def main() -> None:
    env = serve.robodojo_env()
    slots = serve.args.max_envs
    # The second task has rigid objects around the garment.
    tasks = ('fold_clothes', 'fold_clothes_random')
    # The second reset closes the scene and launches it again, as the next episode does.
    for start in range(2):
        for task in tasks:
            print(f'{task}, reset {start}:')
            _check_reset(env, task, slots, start * slots)
    env.close()
    print('ALL CHECKS PASSED')
    serve.simulation_app.close()


if __name__ == '__main__':
    main()
