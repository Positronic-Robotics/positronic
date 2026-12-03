"""Check robot specs by their names: the fields that all engines share, and the model entry of each engine of the
spec. Print the problems of the first check that fails:

uv run --locked python -m positronic.simulator.robot_spec my_robot.robot.yaml my_robots.yam:YAM

A simulator package gives the check of its engine in the entry-point group ``positronic.engine_check``, under the
name of the engine. The check is a function ``check(spec, name, directory)`` that raises ``SpecError``. Relative
model paths of the spec ``name`` start at ``directory``::

    [project.entry-points."positronic.engine_check"]
    maniskill = "my_simulator.spec:check"
"""

import argparse
import sys
from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path

from positronic.simulator.robot_spec.spec import DataSpec, Engine, SpecError, place
from positronic.simulator.robot_spec.spec_source import load, model_directory

GROUP = 'positronic.engine_check'


def engine_check(engine: Engine, name: str) -> Callable[[DataSpec, str, Path], None]:
    """The check of ``engine`` that the installed packages give. Raise ``SpecError`` for the spec ``name`` when no
    package or more than one package gives it."""
    entries = entry_points(group=GROUP, name=engine)
    if len(entries) != 1:
        if entries:
            given = f'the packages are {", ".join(sorted(entry.dist.name for entry in entries if entry.dist))}'
        else:
            given = f'the installed engines are {", ".join(sorted(entry_points(group=GROUP).names))}'
        raise SpecError(
            name,
            [
                f'{place("models", engine)}: {len(entries)} installed packages give the check of the engine {engine} '
                f'in the entry-point group {GROUP}, and the spec check runs an engine check only when exactly one '
                f'package gives it; {given}'
            ],
        )
    [entry] = entries
    return entry.load()


def check_all(name: str) -> None:
    """Raise ``SpecError`` with the problems of the first stage that fails: ``load`` of the spec ``name``, then the
    check of each engine of its ``models``, in order."""
    spec = load(name)
    directory = model_directory(name)
    for engine in spec.models:
        engine_check(engine, name)(spec, name, directory)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m positronic.simulator.robot_spec',
        description=(
            'Check robot specs: the fields that all engines share, and the model entry of each engine with the check '
            f'that its simulator package gives in the entry-point group {GROUP}. Print the problems of the first '
            'check that fails.'
        ),
    )
    parser.add_argument('specs', nargs='+', metavar='spec', help='a data file that ends in .robot.yaml, or module:attr')
    failed = 0
    for name in parser.parse_args(argv).specs:
        try:
            check_all(name)
        except SpecError as error:
            print(error)
            failed += 1
        else:
            print(f'robot spec {name}: no problems')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
