"""The observation codec that a served policy's stack needs: select and rename literal input fields."""

from typing import Any

from positronic_model_server.spec import ARGS, NAME, VERSION

from .base import Codec


class SelectObservationFields(Codec):
    """Select and rename literal input fields; contribute no decoded commands."""

    WIRE_NAME = 'select_observation_fields'

    def __init__(self, mapping: dict[str, str]):
        self._mapping = dict(mapping)

    def encode(self, data: dict[str, Any]) -> dict[str, Any]:
        return {name: data[source] for name, source in self._mapping.items()}

    def to_spec(self):
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'mapping': dict(self._mapping)}}
