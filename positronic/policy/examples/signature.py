"""Check a run signature against a rig with no wrist camera.

uv run --locked python positronic/policy/examples/signature.py
"""

from positronic import keys
from positronic.policy import Signature, UnmetNeeds

INPUTS = Signature(required=(keys.WRIST_IMAGE, keys.TASK))
RIG_OBSERVATION_KEYS = (keys.DESCRIPTOR, keys.EXTERIOR_IMAGE, keys.EE_POSE, keys.GRIP, keys.TASK)


def main() -> None:
    try:
        INPUTS.resolve(RIG_OBSERVATION_KEYS)
    except UnmetNeeds as error:
        print(error)


if __name__ == '__main__':
    main()
