"""The license rule: training data keeps a record only when each source that drove has a license that the caller
allows.

The sources are the names in the source of each step (``step_sources``), such as the base, the policy of the round, and
the manager, the teleoperator. A step of a hold has the source ``none``, which is not a source. The license of a source
is in its metadata in the record, under ``inference.policy.<source>``: at ``license``, from the ``meta()`` of a local
source, and at ``server.license``, from the server metadata of a remote source::

    rule = LicenseRule({'apache-2.0', 'internal'})
    if refused := rule.refused(record):
        ...  # drop the record; `refused` gives a refused license of each source that the rule refuses
"""

from collections.abc import Collection

from positronic.dataset.episode import Episode
from positronic.policy.control import NO_SOURCE, step_sources
from positronic.policy.keys import LICENSE, POLICY_META, SERVER

# The value of a missing license: a source that states no license, or that states the license `none`.
NO_LICENSE = 'none'


def license_keys(name: str) -> tuple[str, str]:
    """The keys of the license of the source ``name`` in a record: from its ``meta()``, and from its server
    metadata."""
    prefix = f'{POLICY_META}.{name}.'
    return prefix + LICENSE, f'{prefix}{SERVER}.{LICENSE}'


class LicenseRule:
    """The license rule, with the licenses that allow training in ``allowed``."""

    def __init__(self, allowed: Collection[str]):
        if isinstance(allowed, str):
            raise TypeError(
                f'The licenses that allow training are a collection of strings, such as [{allowed!r}], not the '
                f'string {allowed!r}'
            )
        if not allowed:
            raise ValueError('No license allows training, so the rule drops each record. Give at least one license')
        if NO_LICENSE in allowed:
            raise ValueError(f'{NO_LICENSE!r} is a missing license, and a missing license does not allow training')
        self._allowed = frozenset(allowed)

    def allows(self, license: str) -> bool:
        return license in self._allowed

    @staticmethod
    def _sources(record: Episode) -> set[str]:
        """The name of each source that drove in ``record``."""
        return set(step_sources(record)) - {NO_SOURCE}

    @staticmethod
    def _licenses(record: Episode, name: str) -> list[str]:
        """Each license that ``record`` has for the source ``name``, or ``[NO_LICENSE]`` when it has none. A value that
        is not a string is ``NO_LICENSE``."""
        stated = [record[key] for key in license_keys(name) if key in record]
        return [value if isinstance(value, str) else NO_LICENSE for value in stated] or [NO_LICENSE]

    def refused(self, record: Episode) -> dict[str, str]:
        """A license of each source of ``record`` that the rule refuses, by name: the first of its licenses that is not
        in ``allowed``. A source with no license, or with no entry in the record, has ``NO_LICENSE``."""
        refused = {}
        for name in sorted(self._sources(record)):
            if not_allowed := [value for value in self._licenses(record, name) if not self.allows(value)]:
                refused[name] = not_allowed[0]
        return refused
