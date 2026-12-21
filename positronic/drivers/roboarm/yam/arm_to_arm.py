"""The arm-to-arm guard of one arm: the arm moves only inside its claim, and the other arm must grant each new claim.

A claim is a set of capsules in the world frame, one capsule per row (the ends ``a`` and ``b``, then the radius), and
each arm sends it with its open proposal and its grant to the other arm through a pimm port. An arm grants only a
proposal that is clear of the space it keeps, so the claims of the two arms never overlap, also when a message is late,
lost or out of order.
"""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from types import ModuleType

import numpy as np

from positronic.drivers import vendor_import


@dataclass(frozen=True)
class Proposal:
    """The capsules of the next move of an arm."""

    id: int
    capsules: np.ndarray


@dataclass(frozen=True)
class Grant:
    """The proposal ``id`` of the run ``run`` of the other arm."""

    run: int
    id: int


class ProposalOutcome(Enum):
    """How a proposal ends when the arm makes it."""

    OPENED = 'opened'  # it waits for a grant of the other arm
    TAKEN = 'taken'  # it is the claim at once, as the other arm sent a final claim in this run
    REFUSED = 'refused'  # the arm keeps that space clear, a proposal is open, or the other arm wins the tie


@dataclass(frozen=True)
class Claim:
    """What one arm sends to the other arm."""

    run: int  # grows with each start of the arm, so that the counts of a new run start again
    seq: int  # grows with each message of the run
    capsules: np.ndarray  # the space where the arm may move
    proposal: Proposal | None
    granted: Grant | None
    final: bool = False  # the arm does not move again in this run
    heard_run: int | None = None  # the run of the other arm in the last message that this arm took


_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'


@functools.cache
def _sk() -> ModuleType:
    """The ``shared_kinematics`` module, whose C++ code checks the capsules."""
    with vendor_import('shared_kinematics', 'the arm-to-arm guard', hint=_HINT):
        import shared_kinematics  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    return shared_kinematics


def touching(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """For each capsule of ``first``, whether it touches a capsule of ``second``."""
    return _sk().capsules_touching(first, second)


def overlap(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether a capsule of ``first`` touches a capsule of ``second``."""
    return _sk().capsules_overlap(first, second)


def lies_inside(inner: np.ndarray, outer: np.ndarray) -> bool:
    """Whether each capsule of ``inner`` lies inside one capsule of ``outer``."""
    return _sk().capsules_lie_inside(inner, outer)


def _overlaps_any(capsules: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    return any(overlap(capsules, other) for other in others)


class ArmToArm:
    """The claim of one arm, and what it knows of the other arm.

    The arm starts with ``capsules``, the space where it is. ``run`` must grow with each start of the arm. Where both
    open proposals overlap, the arm that ``wins_ties`` keeps its own. Each change of state sets ``changed``;
    ``message`` clears it.
    """

    def __init__(self, capsules: np.ndarray, *, run: int, wins_ties: bool):
        self.run = run
        self.wins_ties = wins_ties
        self.capsules = capsules
        self.proposal: Proposal | None = None
        self.changed = True
        self.final = False
        self._next_id = 1
        self._seq = 0
        self._other: Claim | None = None
        self._granted: Grant | None = None
        self._held: Proposal | None = None  # the granted proposal, until a message of the other arm settles it

    def others(self) -> list[np.ndarray]:
        """The space that this arm keeps clear: the claim of the other arm, and the proposal that it granted."""
        others = [] if self._other is None else [self._other.capsules]
        return others if self._held is None else [*others, self._held.capsules]

    def receive(self, claim: Claim | None) -> None:
        """Take a message of the other arm. An older one than the last does not count."""
        last = self._other
        if claim is None or (last is not None and (claim.run, claim.seq) <= (last.run, last.seq)):
            return
        if last is not None and claim.run != last.run:
            self._held = None
        self._other = claim
        if self._held is not None and (claim.proposal is None or claim.proposal.id != self._held.id):
            self._held = None  # committed, so in ``claim.capsules``, or dropped
        if self.proposal is not None and claim.granted == Grant(self.run, self.proposal.id):
            self.capsules, self.proposal = self.proposal.capsules, None
            self.changed = True
        self._settle()

    def holds(self, capsules: np.ndarray) -> bool:
        """Whether ``capsules`` lie inside the claim."""
        return lies_inside(capsules, self.capsules)

    def propose(self, capsules: np.ndarray) -> ProposalOutcome:
        """Propose ``capsules`` as the next claim."""
        if self.proposal is not None or _overlaps_any(capsules, self.others()):
            return ProposalOutcome.REFUSED
        proposal = Proposal(self._next_id, capsules)
        self.proposal = proposal
        self._next_id += 1
        self.changed = True
        self._settle()
        if self.proposal is proposal:
            return ProposalOutcome.OPENED
        return ProposalOutcome.TAKEN if self.capsules is capsules else ProposalOutcome.REFUSED

    def shrink(self, keep: np.ndarray) -> None:
        """Drop each capsule of the claim that does not touch ``keep``.

        ``keep`` must hold the arm and each move it can make before the next claim.
        """
        kept = touching(self.capsules, keep)
        if not np.all(kept):
            self.capsules = self.capsules[kept]
            self.changed = True
            self._settle()

    def finish(self) -> None:
        """Drop the open proposal, and make each later message final: the arm does not move again in this run.

        Where a final claim names the current run of the other arm, the other arm takes clear space without a grant.
        """
        self.proposal, self.final = None, True
        self.changed = True

    def message(self) -> Claim:
        """The message to send to the other arm."""
        self._seq += 1
        self.changed = False
        heard_run = None if self._other is None else self._other.run
        return Claim(self.run, self._seq, self.capsules, self.proposal, self._granted, self.final, heard_run)

    def _settle(self) -> None:
        """Drop the own proposal where it overlaps the space kept clear, and grant the proposal of the other arm where
        it is clear."""
        if self.proposal is not None and _overlaps_any(self.proposal.capsules, self.others()):
            self.proposal = None
            self.changed = True
        other = self._other
        if self.proposal is not None and other is not None and other.final and other.heard_run == self.run:
            self.capsules, self.proposal = self.proposal.capsules, None
            self.changed = True
        if other is None or other.proposal is None:
            return
        theirs = other.proposal
        if self._granted == Grant(other.run, theirs.id) or overlap(theirs.capsules, self.capsules):
            return
        if self.proposal is not None and overlap(theirs.capsules, self.proposal.capsules):
            if self.wins_ties:
                return
            self.proposal = None
        self._granted, self._held = Grant(other.run, theirs.id), theirs
        self.changed = True
