"""A World with one protected background child, run as its own process by the signal tests.

The child sends frames through a shared-memory buffer, and its last act sends a value through the manager process.

Usage
    python -m pimm.tests.sigterm_probe <directory>
    python -m pimm.tests.sigterm_probe <directory> --poll-without-sleep   # the parent reads the stop flag nonstop

The child writes ``child.pid`` when it starts and ``shut_down`` when its shutdown ends.
"""

import os
import pathlib
import sys
import time

import numpy as np

from pimm.core import ControlSystem, ControlSystemEmitter, ShutdownPolicy, Sleep
from pimm.shared_memory import NumpySMAdapter
from pimm.world import World

CHILD_PID_FILE = 'child.pid'
SHUT_DOWN_FILE = 'shut_down'
POLL_WITHOUT_SLEEP = '--poll-without-sleep'


class Marker(ControlSystem):
    shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(self, directory: str):
        self.directory = pathlib.Path(directory)
        self.frames = ControlSystemEmitter(self)
        self.shut_down = ControlSystemEmitter(self)

    def run(self, should_stop, clock):
        temporary_pid_file = self.directory / f'{CHILD_PID_FILE}.tmp'
        temporary_pid_file.write_text(str(os.getpid()))
        temporary_pid_file.replace(self.directory / CHILD_PID_FILE)
        frame = NumpySMAdapter((4,), np.dtype(np.uint8))
        while not should_stop.value:
            self.frames.emit(frame)
            yield Sleep(0.01)
        self.shut_down.emit(True)
        (self.directory / SHUT_DOWN_FILE).write_text('')


if __name__ == '__main__':
    poll_without_sleep = POLL_WITHOUT_SLEEP in sys.argv[2:]
    with World() as world:
        marker = Marker(sys.argv[1])
        frames, _ = world.pair(marker.frames), world.pair(marker.shut_down)
        world.start([], marker)
        while not world.should_stop and frames.read() is None:
            time.sleep(0.01)
        while not world.should_stop:
            if not poll_without_sleep:
                time.sleep(0.05)
