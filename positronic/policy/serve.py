"""Serve a ``Policy`` object on a model server, so that a rig runs it as a remote policy.

``docs/connect-your-model.md`` shows the use and the limits.
"""

from collections.abc import Mapping
from typing import Any

from positronic_model_server.server import Model, Session

from positronic.drivers.roboarm.models import ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, PolicyRun, policy_end
from positronic.policy.codecs import BaseHelpFields, Codec, EndCommand, SelectObservationFields
from positronic.policy.executor import Executor, policy_frames
from positronic.policy.keys import CALL, END, NEEDS, OBS_TIME_NS
from positronic.policy.needs import Needs, check, joined_needs, needs_entry, stated_needs
from positronic.policy.processors import CallTag, EndOnField, HoldLatestCommands
from positronic.policy.sequential import Sequential


class PolicySession(Session):
    """One run of ``policy``, at the time of each observation, ``OBS_TIME_NS``. Each ``infer`` answers one element:
    the commands of the next step and its call tag in ``CALL``, or ``{END: end}`` once the run ends.

    The run starts with the session, so its ``metadata`` carries every frame that the run states, also the frames that
    it states only as it starts, such as a ``Selector``'s. Before the first observation the clock reads 0. The first
    observation must hold each observation that the policy needs.
    """

    def __init__(self, policy: Policy, client_stack: dict[str, Any]) -> None:
        # Each `infer` advances the run, so the rig sends one at a time.
        super().__init__(client_stack, max_in_flight=1)
        self._time_ns = 0
        self._runtime = Executor(lambda: self._time_ns, simulated=False, charge=InferenceCharge.NONE)
        self._run: PolicyRun | None = None
        self._end: PolicyEnd | None = None
        try:
            self._run = self._runtime.start(policy)
            self._runtime.frames = policy_frames(policy, self._runtime)
            needs = joined_needs(stated_needs(policy.meta()), stated_needs(self._runtime.metadata_snapshot()))
        except BaseException:
            self.close()
            raise
        # Checked at the first observation, which `codec` encodes, so the rig does not check these keys.
        self._needs: Needs | None = Needs(observations=needs.observations)
        if self._runtime.frames:
            self.metadata = ee_frames_entry(self._runtime.frames)

    def infer(self, observation: Any) -> list[dict[str, Any]]:
        if not isinstance(observation, Mapping):
            raise TypeError(f'A policy session observes a mapping, not {type(observation).__name__}')
        if self._end is None:
            try:
                return [self._step(observation)]
            except StopIteration as end:
                self._end = policy_end(end)
        return [{END: self._end.value}]

    def _step(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        if self._needs is not None:
            check(self._needs, obs.keys(), helpers=())
            self._needs = None
        self._time_ns = int(obs[OBS_TIME_NS])
        self._runtime.start_tick(self._time_ns)
        self._runtime.take_completed()
        assert self._run is not None
        step = self._run.send(obs)
        if step is None:
            raise TypeError('The policy yielded no Step for an observation')
        tag = {CALL: step.outputs[CALL]} if CALL in step.outputs else {}
        return {**step.commands, **tag}

    def close(self) -> None:
        # The workers close first, so no function of the policy runs after its run closes.
        self._runtime.close()
        if self._run is not None:
            self._run.close()


class PolicyModel(Model):
    """Serve ``policy``, one run for each session, with ``codec`` as the codec of the wire, polled at ``fps``.

    The commands of the policy are answer fields. ``codec`` must decode them as absolute targets, and an element of only
    reserved fields to no command. The handshake states ``policy.meta()``, with only the helpers and the pause of its
    needs, and the frames that the run states as it starts.
    """

    def __init__(self, policy: Policy, codec: Codec, fps: float) -> None:
        meta = policy.meta()
        needs = stated_needs(meta)
        rig = Needs(helpers=needs.helpers, pause_while_not_driving=needs.pause_while_not_driving)
        rest = {key: value for key, value in meta.items() if key != NEEDS}
        super().__init__(metadata=rest if rig == Needs() else {**rest, **needs_entry(rig)})
        self._policy = policy
        self._client_stack = self.client_stack(codec, fps)

    @staticmethod
    def client_stack(codec: Codec, fps: float) -> dict[str, Any]:
        """The client stack of a session: ``codec`` with the time, the end and the help fields, polled at ``fps``."""
        wire = codec & SelectObservationFields({OBS_TIME_NS: OBS_TIME_NS}) & EndCommand() & BaseHelpFields()
        return Sequential(EndOnField(), CallTag(), HoldLatestCommands(fps, obs_time_key=OBS_TIME_NS), wire).to_spec()

    def prepare_session(self, params: dict[str, Any]) -> PolicySession:
        return PolicySession(self._policy, self._client_stack)
