"""Check robot spec files: the fields that all engines share, and the model entry of each engine of the spec. Print
the problems of the first check that fails:

uv run --locked python -m positronic.simulator.robot_spec my_robot.robot.yaml
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from positronic.simulator.mujoco_env import build, mujoco_spec
from positronic.simulator.robot_spec.spec import DataSpec, Engine, SpecError, load, place

# The check of the model entry of each engine, by engine name. A check takes the spec, the spec name for its messages,
# and the directory where the relative model paths start. It raises ``SpecError``.
ENGINE_CHECKS: dict[Engine, Callable[[DataSpec, str, Path], object]] = {mujoco_spec.ENGINE: build.build}


def check_all(path: Path) -> None:
    """Raise ``SpecError`` with the problems of the first stage that fails: ``load`` of the spec file at ``path``, then
    the check of each engine of its ``models``, in order."""
    spec = load(path)
    for engine in spec.models:
        if engine not in ENGINE_CHECKS:
            raise SpecError(
                str(path),
                [
                    f'{place("models", engine)}: no check of the engine {engine}; the engines that have a check are '
                    f'{", ".join(ENGINE_CHECKS)}'
                ],
            )
        ENGINE_CHECKS[engine](spec, str(path), path.parent)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m positronic.simulator.robot_spec',
        description=(
            'Check robot spec files: the fields that all engines share, and the model entry of each engine. Print the '
            'problems of the first check that fails.'
        ),
    )
    parser.add_argument('specs', nargs='+', type=Path, metavar='spec', help='a spec file that ends in .robot.yaml')
    failed = 0
    for path in parser.parse_args(argv).specs:
        try:
            check_all(path)
        except SpecError as error:
            print(error)
            failed += 1
        else:
            print(f'robot spec {path}: no problems')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
