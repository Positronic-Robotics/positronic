"""Recording agents and names of signals and timelines in a recording."""

from eval_vocabulary.timeline import EMITTED_WALL
from eval_vocabulary.timeline import HARNESS_WALL as HARNESS_WALL
from eval_vocabulary.timeline import HARNESS_WORLD as HARNESS_WORLD

# The number of the step that a sample of the record goes with. The harness counts the steps of an episode from 0.
# TODO: move to eval_vocabulary.timeline beside HARNESS_WORLD, which owns the names of the harness's timelines. The
# move needs new versions of the vocabulary, positronic-evals and the platform client, and their pins.
HARNESS_STEP = 'harness.step'

# The driver's request and the emission time of the command that caused it.
REQUESTED_JOINTS = 'driver.requested_joints'
COMMAND_EMITTED_WALL = f'command.{EMITTED_WALL}'


def is_joint_request(name: str) -> bool:
    """Whether the signal holds a driver's joint requests, with or without an arm name."""
    channel, _, field = REQUESTED_JOINTS.partition('.')
    return name.startswith(f'{channel}.') and name.endswith(f'.{field}')
