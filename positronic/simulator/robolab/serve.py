"""Serves one robot in RoboLab's task scenes over the env-server protocol, as ``launcher.py`` spawns it.

``--robot`` names the robot's ``RobolabEnv`` subclass as ``module:Class``. The module resolves on the server's
``PYTHONPATH`` or beside this script.
"""

import importlib

# ``env`` launches the Isaac app, so it comes before the import of the robot module.
from env import RobolabEnv, args, parser, simulation_app, telemetry
from physx_errors import PhysxEnv, PhysxErrors, exit_when_env_lost
from server import EnvServer


def _robot_env(name: str) -> type[RobolabEnv]:
    """The ``RobolabEnv`` subclass that ``name`` names as ``module:Class``."""
    module, _, cls = name.partition(':')
    if not module or not cls:
        raise ValueError(f'a robot is named as module:Class, not {name!r}')
    env_class = getattr(importlib.import_module(module), cls)
    if not (isinstance(env_class, type) and issubclass(env_class, RobolabEnv)):
        raise TypeError(f'{name} is no RobolabEnv subclass')
    return env_class


def main() -> None:
    if args.port is None:
        parser.error('--port is required')
    if args.robot is None:
        parser.error('--robot is required')
    # Under --timing the parent forwards the telemetry dir + run id via the environment; the server then
    # writes its own ``env.spans.jsonl`` sidecar. Inert otherwise.
    with exit_when_env_lost(), telemetry.bind_from_env():
        env = PhysxEnv(_robot_env(args.robot)(args.max_envs), PhysxErrors.of_isaac_sim().failure)
        EnvServer(env, args.host, args.port, join_deadline=args.join_deadline).serve_forever()
    simulation_app.close()


if __name__ == '__main__':
    main()
