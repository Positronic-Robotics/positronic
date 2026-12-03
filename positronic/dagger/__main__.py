"""``python -m positronic.dagger run`` runs DAgger rounds from the config that its arguments give. ``python -m
positronic.dagger mujoco_lift_cube`` runs them from ``positronic.dagger.cfg.mujoco_lift_cube``, and each other name
from the config of the same name in ``positronic.dagger.cfg``: ``mujoco_lift_cube_headset``, ``mujoco_lift_cube_phone``,
``robolab_banana_in_bowl`` and ``yambox_bottles``."""

import configuronic as cfn

from pimm.logging import init_logging
from positronic.dagger import cfg
from positronic.dagger.rounds import run

if __name__ == '__main__':
    init_logging()
    cfn.cli({
        'run': run,
        'mujoco_lift_cube': cfg.mujoco_lift_cube,
        'mujoco_lift_cube_headset': cfg.mujoco_lift_cube_headset,
        'mujoco_lift_cube_phone': cfg.mujoco_lift_cube_phone,
        'robolab_banana_in_bowl': cfg.robolab_banana_in_bowl,
        'yambox_bottles': cfg.yambox_bottles,
    })
