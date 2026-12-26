"""What a policy needs, and the check that names what a run does not give.

    uv run --locked python positronic/policy/examples/needs.py

A policy returns the entry from ``meta()``. ``main`` checks the entry against the keys of one observation of a rig
with no wrist camera. ``base_needs_a_manager`` runs a base that needs a manager alone, and then in ``Dagger``.
"""

from contextlib import closing

from positronic import keys
from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, Step
from positronic.policy.dagger import MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.needs import Needs, UnmetNeeds, check, needs_entry, stated_needs

POLICY_META = needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK)))
RIG_OBSERVATION_KEYS = (keys.DESCRIPTOR, keys.EXTERIOR_IMAGE, keys.EE_POSE, keys.GRIP, keys.TASK)


class Constant(Policy):
    """Give ``step`` for each observation, and state ``needs``."""

    def __init__(self, step: Step, needs: Needs):
        self._step, self._needs = step, needs

    def meta(self):
        return needs_entry(self._needs)

    def run(self, runtime):
        yield
        while True:
            yield self._step


def unmet_needs(meta: dict) -> UnmetNeeds:
    """The error of the check of the needs that ``meta`` states, on the rig, with no helpers."""
    try:
        check(stated_needs(meta), RIG_OBSERVATION_KEYS, helpers=())
    except UnmetNeeds as error:
        return error
    raise AssertionError('the rig gives what the policy needs')


def main() -> UnmetNeeds:
    error = unmet_needs(POLICY_META)
    print(error)
    return error


def base_needs_a_manager() -> tuple[UnmetNeeds, Step]:
    base = Constant(Step({'joint': 0.0}, 10), Needs(observations=(keys.TASK,), helpers=(MANAGER,)))
    alone = unmet_needs(base.meta())
    print(f'Alone:\n{alone}')
    manager = Constant(Step({}, 10), Needs())
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        with closing(Dagger(base, manager).run(runtime)) as run:
            next(run)
            step = run.send(dict.fromkeys(RIG_OBSERVATION_KEYS) | runtime.start_tick())
    assert step is not None
    print(f'In Dagger: {step}')
    return alone, step


if __name__ == '__main__':
    main()
    base_needs_a_manager()
