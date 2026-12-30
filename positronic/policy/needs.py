"""The published server and stack metadata format. Local runs yield a Signature instead."""

from collections.abc import Container, Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from positronic.policy import keys as policy_keys
from positronic.policy.base import Signature
from positronic.policy.base import UnmetNeeds as UnmetNeeds


class Needs(BaseModel):
    """The minimum observations required by a published deployment."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    observations: tuple[str, ...] = ()


def needs_entry(needs: Needs) -> dict[str, Any]:
    """The ``NEEDS`` entry of a ``meta()`` dict that states ``needs``."""
    return {policy_keys.NEEDS: needs.model_dump(mode='json')}


def observations_entry(names: Iterable[str]) -> dict[str, Any]:
    """The ``NEEDS`` entry of a ``meta()`` dict that states each observation of ``names`` once."""
    return needs_entry(Needs(observations=tuple(dict.fromkeys(names))))


def stated_needs(meta: Mapping[str, Any]) -> Needs:
    """The ``Needs`` that the ``NEEDS`` entry of ``meta`` states. A policy with no entry needs nothing."""
    return Needs.model_validate(meta.get(policy_keys.NEEDS, {}))


def joined_needs(*statements: Needs) -> Needs:
    """Each required observation once, in the order first stated."""
    return Needs(observations=tuple(dict.fromkeys(key for needs in statements for key in needs.observations)))


def joined_needs_entry(*metas: Mapping[str, Any]) -> dict[str, Any]:
    """The ``NEEDS`` entry that joins the needs that ``metas`` state. It is empty when they state none."""
    needs = joined_needs(*(stated_needs(meta) for meta in metas))
    return {} if needs == Needs() else needs_entry(needs)


def unmet(needs: Needs, observations: Container[str]) -> list[str]:
    """One line for each missing observation."""
    return [f'observation {key}: the run gives no {key}' for key in needs.observations if key not in observations]


def check(needs: Needs, observations: Iterable[str]) -> None:
    """Raise ``UnmetNeeds`` naming each missing observation."""
    Signature(required=needs.observations).resolve(observations)
