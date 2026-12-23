"""A World with one protected background child, run as its own process by the signal tests.

The child sends frames and reads settings through shared-memory buffers, also in its shutdown. Its last act sends a
value through the manager process.

Usage
    python -m pimm.tests.sigterm_probe <directory>
    python -m pimm.tests.sigterm_probe <directory> --poll-without-sleep   # the parent reads the stop flag nonstop
    python -m pimm.tests.sigterm_probe <directory> --killed-in-a-read     # SIGKILL ends the parent as it copies a frame
    python -m pimm.tests.sigterm_probe <directory> --killed-in-an-emit    # the same, as it copies its first setting
    python -m pimm.tests.sigterm_probe <directory> --killed-in-a-time-write    # the same, in the time of its second one

The child writes ``child.pid`` when it starts and ``shut_down`` when its shutdown ends.
"""

import os
import pathlib
import signal
import sys
import time
from unittest import mock

import numpy as np

from pimm.core import ControlSystem, ControlSystemEmitter, ControlSystemReceiver, ShutdownPolicy, Sleep
from pimm.shared_memory import NumpySMAdapter
from pimm.world import World, _SharedTime

CHILD_PID_FILE = 'child.pid'
SHUT_DOWN_FILE = 'shut_down'
POLL_WITHOUT_SLEEP = '--poll-without-sleep'
KILLED_IN_A_READ = '--killed-in-a-read'
KILLED_IN_AN_EMIT = '--killed-in-an-emit'
KILLED_IN_A_TIME_WRITE = '--killed-in-a-time-write'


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


def _die(*_: object) -> None:
    os.kill(os.getpid(), signal.SIGKILL)


_set_time = _SharedTime.set


def _set_half_of_the_time_and_die(shared_time: _SharedTime, payload: bytes) -> None:
    _set_time(shared_time, payload[: len(payload) // 2])
    _die()


# What the parent runs under the pipe's lock, and what it runs there in its place.
_KILLS = {
    KILLED_IN_A_READ: (NumpySMAdapter, 'read_from_buffer', _die),
    KILLED_IN_AN_EMIT: (NumpySMAdapter, 'set_to_buffer', _die),
    KILLED_IN_A_TIME_WRITE: (_SharedTime, 'set', _set_half_of_the_time_and_die),
}


if __name__ == '__main__':
    options = sys.argv[2:]
    with World() as world:
        marker = Marker(sys.argv[1])
        frames, settings, _ = world.pair(marker.frames), world.pair(marker.settings), world.pair(marker.shut_down)
        world.start([], marker)
        while not world.should_stop and frames.read() is None:
            time.sleep(0.01)
        setting = NumpySMAdapter((4,), np.dtype(np.uint8))
        if KILLED_IN_A_TIME_WRITE in options:
            settings.emit(setting)  # the child has no time to read it before the next emit
        for option in _KILLS.keys() & options:
            mock.patch.object(*_KILLS[option]).start()
            while True:
                frames.read()
                settings.emit(setting)
        while not world.should_stop:
            if POLL_WITHOUT_SLEEP not in options:
                time.sleep(0.05)
