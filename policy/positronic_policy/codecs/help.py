from typing import Any

from positronic_model_server.spec import NAME, VERSION

from positronic_policy.control import CONTROL_HAS_HELPER, CONTROL_LAST_HELP_ANSWER, CONTROL_WAITING_HELP
from positronic_policy.keys import CALL, HELP, WITHDRAW

from .base import Codec

# The control observations that a served policy reads to ask a helper: whether there is a helper, the last result
# and the request that waits.
_OBSERVED = (CONTROL_HAS_HELPER, CONTROL_LAST_HELP_ANSWER, CONTROL_WAITING_HELP)
# The reserved fields of an answer element that the base sends to its selector and to ``CallTag``.
_DECODED = (HELP, WITHDRAW, CALL)


class BaseHelpFields(Codec):
    """Put the control observations of a base in the wire observation, and the help fields of an answer element in
    the commands.

    It is the base's side of the help request: a served policy that asks a helper reads whether there is a helper, the
    last result and the request that waits, and sends a ``help.Help``, a ``help.Withdraw`` and its call tag. A run with
    no selector observes none of them. ``PolicyModel.client_stack`` adds it, so the codec of a served policy does not
    compose it again.
    """

    WIRE_NAME = 'base_help_fields'

    def encode(self, data: dict) -> dict:
        return {key: data[key] for key in _OBSERVED if key in data}

    def _decode_single(self, data: dict) -> dict:
        return {key: data[key] for key in _DECODED if key in data}

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}
