"""Human corrections from verified DAgger recordings."""

import logging
from collections.abc import Collection, Iterator, Mapping
from functools import cached_property
from itertools import groupby
from typing import Any

import numpy as np
from positronic_model_server.keys import EFFECTIVE_PARAMS

from positronic import keys
from positronic.dataset import Dataset, Episode, Signal, Time
from positronic.dataset.episode import META_UID, EpisodeContainer
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WORLD, is_joint_request
from positronic.eval import keys as eval_keys
from positronic.eval import only_keep_written_signals
from positronic.policy import PolicyEnd
from positronic.policy.control import CONTROL_END, NO_SOURCE, step_sources
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.keys import LICENSE, LOG_PREFIX, OUTPUT_PREFIX, POLICY_META, SERVER, TYPE
from positronic.teleop.protocol import HOLD, TAKEOVER

RECORD_UID = 'record_uid'


class DaggerDataset(Dataset):
    """One episode per run of a single instruction under human control in verified station records."""

    def __init__(
        self,
        records: Dataset,
        observations: Collection[str],
        labels: Collection[str],
        allowed_licenses: Collection[str],
    ):
        for name, values in (
            ('observations', observations),
            ('labels', labels),
            ('allowed_licenses', allowed_licenses),
        ):
            if isinstance(values, str) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError(f'Give {name} as a nonempty collection of nonempty strings')
        if 'none' in allowed_licenses:
            raise ValueError("The license 'none' cannot permit training")
        self._records = records
        self._labels = frozenset(labels)
        self._names = self._labels.union(observations)
        for signal in self._names:
            if is_joint_request(signal):
                raise ValueError(f'{signal} can arrive on a later step. Match it to its original command before use')
        self._allowed = frozenset(allowed_licenses)

    _TAKEOVER = f'{POLICY_META}.{MANAGER}.{SERVER}.{EFFECTIVE_PARAMS}.{TAKEOVER}'

    @staticmethod
    def _is_finished_takeover(static: Mapping[str, Any]) -> bool:
        if static.get(f'{POLICY_META}.{TYPE}') != Dagger.TYPE or static.get(DaggerDataset._TAKEOVER) is not True:
            return False
        if static.get(eval_keys.TERMINATED) is not True or eval_keys.FAULT in static:
            return False
        if eval_keys.SUCCESS in static and static[eval_keys.SUCCESS] is not True:
            return False
        for name, value in static.items():
            if name == eval_keys.POLICY_END or name.startswith(f'{POLICY_META}.{CONTROL_END}.'):
                if value != PolicyEnd.COMPLETE:
                    return False
        match static.get(eval_keys.ENDED_BY):
            case eval_keys.EndedBy.OPERATOR:
                return True
            case eval_keys.EndedBy.POLICY:
                return static.get(eval_keys.POLICY_END) == PolicyEnd.COMPLETE
            case None:
                return static.get(eval_keys.SUCCESS) is True
            case _:
                return False

    @staticmethod
    def _at_steps(signal: Signal, count: int) -> list[Any]:
        """The latest sample at or before each harness step, or None before the first sample."""
        indices = np.searchsorted(signal.timestamps(HARNESS_STEP), np.arange(count), side='right') - 1
        values = signal.values()
        return [values[i] if i >= 0 else None for i in indices]

    @classmethod
    def _held_steps(cls, record: Episode, count: int) -> frozenset[int]:
        """A teleop reply applies until the next reply, including steps that reuse its commands."""
        state = f'{LOG_PREFIX}{MANAGER}.{HOLD}'
        if state in record:
            return frozenset(i for i, held in enumerate(cls._at_steps(record[state], count)) if held)
        # Legacy outputs mark individual steps, not state changes.
        name = f'{OUTPUT_PREFIX}{MANAGER}.{HOLD}'
        if name not in record:
            return frozenset()
        signal = record[name]
        return frozenset(
            int(step) for step, marked in zip(signal.timestamps(HARNESS_STEP), signal.values(), strict=True) if marked
        )

    def _runs(self, record: Episode) -> Iterator[tuple[range, str]]:
        static = record.static
        if not self._is_finished_takeover(static):
            return
        sources = step_sources(record)
        if MANAGER not in sources or not set(sources) <= {BASE, MANAGER, NO_SOURCE}:
            return
        uid = record.meta[META_UID]
        for source in set(sources) - {NO_SOURCE}:
            prefix = f'{POLICY_META}.{source}'
            server = f'{prefix}.{SERVER}.{LICENSE}'
            direct = f'{prefix}.{LICENSE}'
            # The recorder flattens structured declarations into child keys.
            nested = any(name.startswith((f'{server}.', f'{direct}.')) for name in static)
            terms = [static.get(server)]
            if direct in static:
                terms.append(static[direct])
            if nested or any(not isinstance(term, str) or term not in self._allowed for term in terms):
                logging.warning('Skip record %s. Check the licenses of %s', uid, source)
                return

        tasks = self._at_steps(record[eval_keys.INSTRUCTION], len(sources))
        held = self._held_steps(record, len(sources))
        for (source, task), group in groupby(
            range(len(sources)), key=lambda i: (NO_SOURCE if i in held else sources[i], tasks[i])
        ):
            if source != MANAGER:
                continue
            run = list(group)
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f'Record {uid} has no instruction at {HARNESS_STEP}={run[0]}')
            yield range(run[0], run[-1] + 1), task

    @cached_property
    def _index(self) -> list[tuple[int, range, str]]:
        return [(i, steps, task) for i, record in enumerate(self._records) for steps, task in self._runs(record)]

    def __len__(self) -> int:
        return len(self._index)

    def _get_episode(self, index: int) -> Episode:
        i, run, task = self._index[index]
        record = self._records[i]
        uid = record.meta[META_UID]
        steps = np.arange(run.start, run.stop)
        signals: dict[str, Signal] = {name: record[name] for name in self._names}
        latest = np.full(len(run), np.iinfo(np.int64).min)
        for name, signal in signals.items():
            if not isinstance(signal, Signal):
                raise ValueError(f'Record {uid} stores {name} as a static item. Select a signal')
            samples = np.asarray(signal.timestamps(HARNESS_STEP))
            end = np.searchsorted(samples, steps, side='right')
            if name in self._labels:
                if len(wrong := np.flatnonzero(end - np.searchsorted(samples, steps) != 1)):
                    raise ValueError(f'Record {uid} needs one {name} label at {HARNESS_STEP}={steps[wrong[0]]}')
            elif not end[0]:
                raise ValueError(f'Record {uid} has no {name} observation by {HARNESS_STEP}={run.start}')
            latest = np.maximum(latest, np.asarray(signal.timestamps(HARNESS_WORLD))[end - 1])

        # A camera can send one frame for several steps. The step coordinate excludes frames from a later step.
        times = [Time(**{HARNESS_STEP: step, HARNESS_WORLD: int(t)}) for step, t in zip(run, latest, strict=True)]
        data = only_keep_written_signals(record.static, set(signals))
        data[RECORD_UID] = uid
        data[keys.TASK] = task
        data.update({name: signal.time[times] for name, signal in signals.items()})
        return EpisodeContainer(data)
