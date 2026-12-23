"""A World with one protected background child, run as its own process by the signal tests.

The child sends frames and reads settings through shared-memory buffers, also in its shutdown. Its last act sends a
value through the manager process.

Usage
    python -m pimm.tests.sigterm_probe <directory>
    python -m pimm.tests.sigterm_probe <directory> --poll-without-sleep   # the parent reads the stop flag nonstop
    python -m pimm.tests.sigterm_probe <directory> --killed-in-a-read     # SIGKILL ends the parent as it copies a frame
    python -m pimm.tests.sigterm_probe <directory> --killed-in-an-emit    # the same, as it copies its first setting

The child writes ``child.pid`` when it starts and ``shut_down`` when its shutdown ends.
"""

import os
import pathlib
import signal
import sys
import time
from unittest import mock

import numpy as np

from pimm.core import (
    ControlSystem,
    ControlSystemEmitter,
    ControlSystemReceiver,
    ShutdownPolicy,
    SignalEmitter,
    SignalReceiver,
    Sleep,
)
from pimm.shared_memory import NumpySMAdapter
from pimm.world import World

CHILD_PID_FILE = 'child.pid'
SHUT_DOWN_FILE = 'shut_down'
POLL_WITHOUT_SLEEP = '--poll-without-sleep'
KILLED_IN_A_READ = '--killed-in-a-read'
KILLED_IN_AN_EMIT = '--killed-in-an-emit'


class Marker(ControlSystem):
    shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(self, directory: str):
        self.directory = pathlib.Path(directory)
        self.frames = ControlSystemEmitter(self)
        self.settings = ControlSystemReceiver(self)
        self.shut_down = ControlSystemEmitter(self)

    def run(self, should_stop, clock):
        temporary_pid_file = self.directory / f'{CHILD_PID_FILE}.tmp'
        temporary_pid_file.write_text(str(os.getpid()))
        temporary_pid_file.replace(self.directory / CHILD_PID_FILE)
        frame = NumpySMAdapter((4,), np.dtype(np.uint8))
        while not should_stop.value:
            self.frames.emit(frame)
            self.settings.read()
            yield Sleep(0.01)
        self.frames.emit(frame)
        self.settings.read()
        self.shut_down.emit(True)
        (self.directory / SHUT_DOWN_FILE).write_text('')


def _die_in_a_copy(frames: SignalReceiver, settings: SignalEmitter, copy: str) -> None:
    """Get SIGKILL inside ``copy``, the ``NumpySMAdapter`` method that a read or an emit runs under the pipe's lock."""
    with mock.patch.object(NumpySMAdapter, copy, lambda *_: os.kill(os.getpid(), signal.SIGKILL)):
        while True:
            frames.read()
            settings.emit(NumpySMAdapter((4,), np.dtype(np.uint8)))


if __name__ == '__main__':
    options = sys.argv[2:]
    with World() as world:
        marker = Marker(sys.argv[1])
        frames, settings, _ = world.pair(marker.frames), world.pair(marker.settings), world.pair(marker.shut_down)
        world.start([], marker)
        while not world.should_stop and frames.read() is None:
            time.sleep(0.01)
        if KILLED_IN_A_READ in options:
            _die_in_a_copy(frames, settings, 'read_from_buffer')
        if KILLED_IN_AN_EMIT in options:
            _die_in_a_copy(frames, settings, 'set_to_buffer')
        while not world.should_stop:
            if POLL_WITHOUT_SLEEP not in options:
                time.sleep(0.05)
