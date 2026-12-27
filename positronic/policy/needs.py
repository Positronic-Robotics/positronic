"""What a policy needs from a run, and the check that a run gives it.

A policy states its needs in ``meta()``, with ``needs_entry``. A run that learns its needs only as it starts writes
the same entry to its runtime before its first yield. ``docs/needs.md`` shows the use.
"""

from collections.abc import Container, Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from positronic.policy import keys as policy_keys


class Needs(BaseModel):
    """What a policy needs from a run. A policy states its own needs in its ``meta()``.

    ``observations`` are the keys that each observation must hold. ``pause_while_not_driving`` is for a policy
    with its own clock, such as an open-loop program: each call moves that clock, so a selector must not call it
    on a step that another policy drives.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    observations: tuple[str, ...] = ()
    pause_while_not_driving: bool = False


class UnmetNeeds(RuntimeError):
    """A run does not give what its policy needs."""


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
    """The needs of all ``statements``: each observation once, in the order first stated, and the pause
    when any statement states it."""
    return Needs(
        observations=tuple(dict.fromkeys(key for needs in statements for key in needs.observations)),
        pause_while_not_driving=any(needs.pause_while_not_driving for needs in statements),
    )


def joined_needs_entry(*metas: Mapping[str, Any]) -> dict[str, Any]:
    """The ``NEEDS`` entry that joins the needs that ``metas`` state. It is empty when they state none."""
    needs = joined_needs(*(stated_needs(meta) for meta in metas))
    return {} if needs == Needs() else needs_entry(needs)


def unmet(needs: Needs, observations: Container[str]) -> list[str]:
    """One line for each missing observation."""
    return [f'observation {key}: the run gives no {key}' for key in needs.observations if key not in observations]


def check(needs: Needs, observations: Iterable[str]) -> None:
    """Raise ``UnmetNeeds`` naming each missing observation."""
    available = set(observations)
    if missing := unmet(needs, available):
        raise UnmetNeeds(
            '\n'.join([
                'This run does not give what the policy needs.',
                *(f'  {item}' for item in missing),
                f'The run gives the observations: {", ".join(sorted(available)) or "none"}',
            ])
        )
