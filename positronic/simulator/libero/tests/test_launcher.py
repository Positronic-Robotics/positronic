"""The environment the launcher hands its env-server subprocess.

Nothing here clones LIBERO or spawns it: the checkout and ``Popen`` are stubbed, so what is under test is the
choice ``_spawn`` makes rather than the rendering it leads to.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from positronic.simulator.libero import launcher


@pytest.fixture
def spawn_env(monkeypatch):
    """``_spawn``'s subprocess environment, for a platform and whatever the operator already exported."""

    def build(platform: str) -> dict[str, str]:
        captured: dict[str, str] = {}
        monkeypatch.setattr(sys, 'platform', platform)
        monkeypatch.setattr(launcher, '_ensure_libero_src', lambda: Path('/libero/src'))
        monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(Popen=lambda command, env: captured.update(env)))
        launcher._spawn('localhost', 4242)
        return captured

    return build


def test_headless_linux_gets_a_renderer_without_being_told(spawn_env, monkeypatch):
    """A GPU host has no display, and nobody running an eval should have to know that."""
    monkeypatch.delenv('MUJOCO_GL', raising=False)
    assert spawn_env('linux')['MUJOCO_GL'] == 'egl'


def test_an_operators_renderer_is_never_overridden(spawn_env, monkeypatch):
    """A software-rendering box (CI) exports its own backend; the default must not win over it."""
    monkeypatch.setenv('MUJOCO_GL', 'osmesa')
    assert spawn_env('linux')['MUJOCO_GL'] == 'osmesa'


def test_macos_keeps_glfw(spawn_env, monkeypatch):
    """robosuite forces GLFW on macOS, where it must init on the main thread; naming a backend here breaks
    rendering rather than fixing it."""
    monkeypatch.delenv('MUJOCO_GL', raising=False)
    assert 'MUJOCO_GL' not in spawn_env('darwin')
