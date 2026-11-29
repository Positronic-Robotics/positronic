"""The rig of the DAgger rounds on an env server: a simulator in a process of its own, which ``RemoteEnvControlSystem``
drives over a socket."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

from eval_vocabulary.episode import GT_STATE_SIGNAL

import pimm
from positronic.dagger.rounds import MakeTeleoperator, Rig, Station
from positronic.eval import Embodiment
from positronic.simulator.env_server.adapter import EnvAdapter
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem


class EnvServerRig(Rig):
    """A simulated rig: an env server that ``serve`` runs for each Collect step, through ``adapter``. ``embodiment``
    makes the embodiment of the proxy of the env server, as ``remote_embodiment`` does. ``teleoperator`` makes the
    teleoperator of each Collect step, which reads the privileged signal ``ground_truth`` of the proxy."""

    def __init__(
        self,
        adapter: EnvAdapter,
        serve: Callable[[], AbstractContextManager[tuple[str, int]]],
        *,
        embodiment: Callable[[RemoteEnvControlSystem], Embodiment],
        ground_truth: str,
        teleoperator: MakeTeleoperator,
    ):
        self._adapter = adapter
        self._serve = serve
        self._embodiment = embodiment
        self._ground_truth = ground_truth
        self._teleoperator = teleoperator

    @contextmanager
    def station(self) -> Iterator[Station]:
        with pimm.World(virtual_time=True) as world:
            proxy = RemoteEnvControlSystem(self._adapter, self._serve())
            truth = proxy.privileged[self._ground_truth]
            yield Station(
                world,
                self._embodiment(proxy),
                self._teleoperator(world.pair(truth)),
                proxy.done,
                privileged={GT_STATE_SIGNAL: truth},
            )
