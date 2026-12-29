"""What a policy needs, and the check that names what a run does not give.

    uv run --locked python positronic/policy/examples/needs.py

A policy returns the entry from ``meta()``. ``main`` checks the entry against the keys of one observation of a rig
with no wrist camera.
"""

from positronic import keys
from positronic.policy.needs import UnmetNeeds, check, observations_entry, stated_needs

POLICY_META = observations_entry((keys.WRIST_IMAGE, keys.TASK))
RIG_OBSERVATION_KEYS = (keys.DESCRIPTOR, keys.EXTERIOR_IMAGE, keys.EE_POSE, keys.GRIP, keys.TASK)


def main() -> None:
    try:
        check(stated_needs(POLICY_META), RIG_OBSERVATION_KEYS)
    except UnmetNeeds as error:
        print(error)


if __name__ == '__main__':
    main()
