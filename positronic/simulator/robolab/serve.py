"""Serves one robot in RoboLab's task scenes over the env-server protocol, as ``launcher.py`` spawns it.

``--robot`` names the robot: ``droid`` serves ``droid_env.DroidEnv`` and ``yam`` serves ``yam_env.YamEnv``. The server
imports only the module of the robot it serves.
"""

import importlib

import keys

# ``env`` launches the Isaac app, so it comes before the import of the robot module.
from env import RobolabEnv, args, parser, simulation_app, telemetry
from server import EnvServer

# The module and class of each robot. A DROID server does not import the YAM configs.
_ROBOT_ENVS = {keys.DROID: ('droid_env', 'DroidEnv'), keys.YAM: ('yam_env', 'YamEnv')}


def _robot_env(robot: str) -> type[RobolabEnv]:
    """The ``RobolabEnv`` subclass of ``robot``."""
    module, cls = _ROBOT_ENVS[robot]
    return getattr(importlib.import_module(module), cls)


def main() -> None:
    if args.port is None:
        parser.error('--port is required')
    # Under --timing the parent forwards the telemetry dir + run id via the environment; the server then
    # writes its own ``env.spans.jsonl`` sidecar. Inert otherwise.
    with telemetry.bind_from_env():
        env = _robot_env(args.robot)(args.max_envs)
        EnvServer(env, args.host, args.port, join_deadline=args.join_deadline).serve_forever()
    simulation_app.close()


if __name__ == '__main__':
    main()
