"""A policy needs a wrist camera, and the rig sends none. The check names what is missing.

    uv run --locked python positronic/policy/examples/needs.py

A policy returns the entry from ``meta()``. This script reads the entry back and checks it against the keys of one
observation of a rig with no wrist camera.
"""

from positronic import keys
from positronic.policy.needs import Needs, UnmetNeeds, check, needs_entry, stated_needs

POLICY_META = needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK)))
RIG_OBSERVATION_KEYS = (keys.DESCRIPTOR, keys.EXTERIOR_IMAGE, keys.EE_POSE, keys.GRIP, keys.TASK)


def main() -> UnmetNeeds:
    try:
        check(stated_needs(POLICY_META), RIG_OBSERVATION_KEYS, helpers=())
    except UnmetNeeds as error:
        print(error)
        return error
    raise AssertionError('the rig gives what the policy needs')


if __name__ == '__main__':
    main()
