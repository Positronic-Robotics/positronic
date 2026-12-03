"""Find a robot spec by its name, and load and check it. The name is a data file, or an import path ``module:attr``::

    spec = load('yam_bimanual.robot.yaml')
    spec = load('my_robots.yam:YAM')

This module must work in an isolated interpreter without Positronic installed, so an env server can read a spec by
its name.
"""

import importlib
import importlib.util
from collections.abc import Iterator
from pathlib import Path
from typing import Any

if __package__:
    from positronic.simulator.robot_spec.spec import DATA_SUFFIX, DataSpec, SpecError, parse, problems, read
else:
    from spec import DATA_SUFFIX, DataSpec, SpecError, parse, problems, read


class NotFound(Exception):
    """An import path whose module or attribute does not exist."""


def import_object(path: str) -> Any:
    """The object that an import path ``module:attr`` names.

    Raise ``NotFound`` when the module or the attribute does not exist. An error that the module raises when it runs
    goes to the caller with its traceback.
    """
    module_name, _, attr = path.partition(':')
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name is None or not (module_name == error.name or module_name.startswith(f'{error.name}.')):
            raise
        raise NotFound(str(error)) from None
    try:
        return getattr(module, attr)
    except AttributeError as error:
        raise NotFound(str(error)) from None


def model_directory(name: str) -> Path:
    """The directory where the relative model paths of the spec ``name`` start: a data file, or ``module:attr``."""
    if name.endswith(DATA_SUFFIX):
        return Path(name).resolve().parent
    module = importlib.util.find_spec(name.partition(':')[0])
    if module is None or module.origin is None:
        raise ValueError(f'the module of the robot spec {name} has no file')
    return Path(module.origin).parent


def spec_object(name: str) -> object:
    """The spec that ``name`` gives, not checked: the data of a file that ends in ``.robot.yaml``, or the object of an
    import path ``module:attr``. When ``attr`` is a class, the spec is an instance of it."""
    if name.endswith(DATA_SUFFIX):
        return read(Path(name))
    module, _, attr = name.partition(':')
    if not module or not attr:
        raise SpecError(
            name, [f'a robot spec is a data file that ends in {DATA_SUFFIX}, or an import path module:attr']
        )
    try:
        spec = import_object(name)
    except NotFound as error:
        raise SpecError(name, [f'cannot import it: {error}']) from None
    return spec() if isinstance(spec, type) else spec


def load(name: str) -> DataSpec:
    """The checked robot spec that ``name`` gives: a data file that ends in ``.robot.yaml``, or an import path
    ``module:attr``. When ``attr`` is a class, the spec is an instance of it."""
    return check(spec_object(name), name)


def _static_meta_problems(spec: DataSpec) -> Iterator[str]:
    if spec.static_meta is None:
        return
    try:
        static_meta = import_object(spec.static_meta)
    except NotFound as error:
        yield f'static_meta: cannot import {spec.static_meta}: {error}'
        return
    if not callable(static_meta):
        yield f'static_meta: {spec.static_meta} is not a function'


def check(spec: object, source: str) -> DataSpec:
    """``spec`` as a checked ``DataSpec``: a mapping from a data file, or the attributes of a code spec.

    ``SpecError`` gives every problem of the first stage that fails. The first stage is the types and shapes of the
    fields. The second stage is the rules of a spec and, in positronic only, ``static_meta``. ``source`` names the spec
    in the message.
    """
    data = parse(spec, source)
    found = problems(data)
    if __package__:
        found += _static_meta_problems(data)
    if found:
        raise SpecError(source, found)
    return data
