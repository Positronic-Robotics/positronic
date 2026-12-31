"""The wait for the RTX renderer, on a stand-in for the Isaac app and its stage."""

import pytest

from positronic.simulator.robodojo.renderer import wait_for_renderer


class _App:
    """An Isaac app and its USD context. Each update takes ``update_s``, and the renderer attaches ``starts_at``
    seconds after the start, with its default ambient light."""

    def __init__(self, starts_at: float, update_s: float = 1.0):
        self.now = 0.0
        self.ambient_light: float | None = None
        self._starts_at = starts_at
        self._update_s = update_s
        self._engines: list[str] = []
        self._attach()

    def _attach(self) -> None:
        if not self._engines and self.now >= self._starts_at:
            self._engines, self.ambient_light = ['rtx'], 0.0

    def update(self) -> None:
        self.now += self._update_s
        self._attach()

    def get_attached_hydra_engine_names(self) -> list[str]:
        return self._engines

    def clock(self) -> float:
        return self.now


@pytest.mark.parametrize('starts_at', [0.0, 30.0])
def test_a_render_setting_written_after_the_wait_stays(starts_at: float):
    app = _App(starts_at)

    wait_for_renderer(app, app, timeout=60.0, clock=app.clock)
    app.ambient_light = 1.0
    for _ in range(100):
        app.update()

    assert app.ambient_light == 1.0


def test_a_renderer_that_runs_costs_no_update():
    app = _App(starts_at=0.0)

    wait_for_renderer(app, app, timeout=60.0, clock=app.clock)

    assert app.now == 0.0


def test_a_renderer_that_does_not_start_raises():
    app = _App(starts_at=float('inf'))

    with pytest.raises(TimeoutError, match='did not start within 60 s'):
        wait_for_renderer(app, app, timeout=60.0, clock=app.clock)
