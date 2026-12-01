"""``python -m positronic.dagger run`` runs DAgger rounds from the config that its arguments give. ``python -m
positronic.dagger mujoco_lift_cube`` runs them from ``positronic.cfg.dagger.mujoco_lift_cube``, and
``mujoco_lift_cube_headset``, ``robolab_banana_in_bowl`` and ``yambox_bottles`` from the configs of these names in
``positronic.cfg.dagger``. ``python -m positronic.dagger yambox_check`` runs ``positronic.cfg.dagger.yambox_check``, the
check of the yambox rig with nobody in the headset."""

import configuronic as cfn

from pimm.logging import init_logging
from positronic.cfg import dagger
from positronic.dagger.rounds import run

if __name__ == '__main__':
    init_logging()
    cfn.cli({
        'run': run,
        'mujoco_lift_cube': dagger.mujoco_lift_cube,
        'mujoco_lift_cube_headset': dagger.mujoco_lift_cube_headset,
        'robolab_banana_in_bowl': dagger.robolab_banana_in_bowl,
        'yambox_bottles': dagger.yambox_bottles,
        'yambox_check': dagger.yambox_check,
    })
