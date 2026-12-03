"""The arm-to-arm guard of one arm: the arm moves only inside its claim, and the other arm must grant each new claim.

A claim is a set of capsules in the world frame, one capsule per row: the ends ``a`` and ``b``, then the radius. Each
arm sends its ``Claim`` to the other arm through a pimm port: the space where it may move, its open proposal, and the
proposal of the other arm that it grants. An arm takes new space in two steps:

1. Propose: send the capsules of the next move, and hold still.
2. Commit: when a message of the other arm grants that proposal, the proposal becomes the claim.

An arm grants a proposal that is clear of its claim and of its own open proposal. When the two open proposals overlap,
the arm that wins ties keeps its own; the other arm drops its own and grants. Each later message repeats the grant,
and an arm commits a grant before it judges the proposal in the same message. So the claims of the two arms never
overlap, also when a message is late, lost or out of order, or never comes. An arm can drop capsules of its claim at
any time.
An arm also keeps clear a proposal that it granted, until the other arm commits or drops it.

An arm that will not move again in its run sends a final claim. When that claim names the current run of the other
arm, the other arm commits each proposal that is clear of it without a grant.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.spatial.distance import cdist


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


def _row_dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum('ij,ij->i', u, v)


def _segment_point_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance of each point to the segment ``a b`` in the same row."""
    d = b - a
    dd = _row_dot(d, d)
    t = np.clip(np.where(dd > 0.0, _row_dot(points - a, d) / np.where(dd > 0.0, dd, 1.0), 0.0), 0.0, 1.0)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1)


def _segment_distances(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """The least distance between each segment ``p0 p1`` and the segment ``q0 q1`` in the same row.

    It is where the two lines pass closest inside both segments, or at an end of one segment. It uses no fixed
    tolerance, so it holds for short segments too."""
    d0, d1, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b = _row_dot(d0, d0), _row_dot(d1, d1), _row_dot(d0, d1)
    c, f = _row_dot(d0, r), _row_dot(d1, r)
    denom = a * e - b * b
    skew = denom > 0.0
    safe = np.where(skew, denom, 1.0)
    s = np.clip(np.where(skew, (b * f - c * e) / safe, 0.0), 0.0, 1.0)
    t = np.clip(np.where(skew, (a * f - b * c) / safe, 0.0), 0.0, 1.0)
    inside = np.linalg.norm(r + d0 * s[:, None] - d1 * t[:, None], axis=1)
    ends = (
        _segment_point_distances(p0, q0, q1),
        _segment_point_distances(p1, q0, q1),
        _segment_point_distances(q0, p0, p1),
        _segment_point_distances(q1, p0, p1),
    )
    return np.minimum(inside, np.min(ends, axis=0))


def touching(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """For each capsule of ``first``, whether it touches a capsule of ``second``."""
    touches = np.zeros(len(first), dtype=bool)
    if len(first) == 0 or len(second) == 0:
        return touches
    centers = [(c[:, :3] + c[:, 3:6]) / 2 for c in (first, second)]
    bounds = [np.linalg.norm(c[:, 3:6] - c[:, :3], axis=1) / 2 + c[:, 6] for c in (first, second)]
    i, j = np.nonzero(cdist(centers[0], centers[1]) < bounds[0][:, None] + bounds[1][None, :])
    gaps = _segment_distances(first[i, :3], first[i, 3:6], second[j, :3], second[j, 3:6])
    touches[i[gaps < first[i, 6] + second[j, 6]]] = True
    return touches


def overlap(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether a capsule of ``first`` touches a capsule of ``second``."""
    return bool(np.any(touching(first, second)))


def _point_segment_distances(points: np.ndarray, capsules: np.ndarray) -> np.ndarray:
    """The distance of each point (rows) to the axis of each capsule (columns)."""
    a, b = capsules[None, :, :3], capsules[None, :, 3:6]
    d = b - a
    dd = np.sum(d * d, axis=2)
    along = np.sum((points[:, None, :] - a) * d, axis=2)
    t = np.clip(np.where(dd > 0.0, along / np.where(dd > 0.0, dd, 1.0), 0.0), 0.0, 1.0)
    return np.linalg.norm(points[:, None, :] - a - t[..., None] * d, axis=2)


def lies_inside(inner: np.ndarray, outer: np.ndarray) -> bool:
    """Whether each capsule of ``inner`` lies inside one capsule of ``outer``."""
    if len(inner) == 0:
        return True
    if len(outer) == 0:
        return False
    room = outer[None, :, 6] - inner[:, 6, None]
    ends_in = (_point_segment_distances(inner[:, :3], outer) <= room) & (
        _point_segment_distances(inner[:, 3:6], outer) <= room
    )
    return bool(np.all(np.any(ends_in, axis=1)))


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
        """Drop the open proposal, and make each later message final: the arm does not move again in this run."""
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
