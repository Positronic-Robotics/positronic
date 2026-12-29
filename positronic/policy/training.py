"""Episode transforms for model training."""

from collections.abc import Sequence
from functools import partial

import numpy as np
from eval_vocabulary.timeline import recording_timeline

from positronic import geom, keys
from positronic.dataset.episode import Episode
from positronic.dataset.time import Time
from positronic.dataset.transforms import image
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, FromValue, Group, Identity, map_signals
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import change_frame, ee_frames
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.policy.codecs.metadata import LEROBOT_FEATURES, lerobot_image

_QUAT = geom.Rotation.Representation.QUAT


def _image_column(source: str, size: tuple[int, int], resample: image.Resample, episode: Episode):
    return image.resize_with_pad(*size, signal=episode[source], method=resample)


def image_observation(
    images: dict[str, tuple[str, tuple[int, int]]], resample: image.Resample = image.Resample.BILINEAR
) -> EpisodeTransform:
    """Derive named padded image columns and their training feature descriptions."""
    return Derive(
        meta={LEROBOT_FEATURES: {name: lerobot_image(*size) for name, (_, size) in images.items()}},
        **{name: partial(_image_column, source, size, resample) for name, (source, size) in images.items()},
    )


class TrimStillEnds(EpisodeTransform):
    """Cut the time before ``signal`` first leaves its first value, and the time after it settles at its last one.

    A value has left the other when one of its elements is more than ``tolerance`` away.
    """

    def __init__(self, signal: str, tolerance: float):
        self._signal = signal
        self._tolerance = tolerance

    def _moving_span(self, episode: Episode) -> slice:
        signal = episode.signals[self._signal]
        values = np.asarray(signal.values())
        left_first = np.flatnonzero((np.abs(values - values[0]) > self._tolerance).any(axis=1))
        if not len(left_first):
            raise ValueError(f'{self._signal!r} never moves by more than {self._tolerance}')
        unsettled = (np.abs(values - values[-1]) > self._tolerance).any(axis=1)
        # A small motion can stay within the tolerance of its last value from the start.
        unsettled[: left_first[0]] = True
        settled = np.flatnonzero(unsettled)[-1] + 1
        timeline = recording_timeline(signal.timelines)
        times = signal.timestamps(timeline)
        # A time slice leaves its stop out, and the span keeps the first settled record.
        return slice(Time(**{timeline: times[left_first[0] - 1]}), Time(**{timeline: times[settled] + 1}))

    def __call__(self, episode: Episode) -> Episode:
        span = self._moving_span(episode)
        trimmed = {name: lambda episode, name=name: episode[name].time[span] for name in episode.signals}
        return Group(Derive(meta=None, **trimmed), Identity())(episode)


class ChangeEEFrame(EpisodeTransform):
    """Move recorded poses into ``frame``, and state where they now sit in ``EE_FRAMES``.

    Every field it moves must be recorded at ``frame.site`` with no offset, since the offset is measured from there.
    """

    def __init__(self, frame: EEFrame, fields: Sequence[str] = (keys.EE_POSE, keys.TARGET_EE_POSE, keys.ROBOT_COMMAND)):
        self._frame = frame
        self._fields = tuple(fields)

    def __call__(self, episode: Episode) -> Episode:
        frames = ee_frames(episode)
        moved = [key for key in self._fields if key in episode]
        for key in moved:
            if key not in frames:
                raise ValueError(f'{key!r} states no {roboarm_keys.EE_FRAMES} entry, so its site is unknown')
            recorded = frames[key]
            if recorded.site != self._frame.site or not np.allclose(recorded.offset.as_matrix, np.eye(4)):
                raise ValueError(
                    f'{key!r} sits at {recorded.offset.as_vector(_QUAT).tolist()} from {recorded.site!r}; the frame '
                    f'transform requires poses at {self._frame.site!r} with no offset'
                )
        convert = map_signals(partial(change_frame, transform=self._frame.offset), moved)
        stated = ee_frames_entry({**frames, **dict.fromkeys(moved, self._frame)})
        frame = Derive(meta=None, **{name: FromValue(value) for name, value in stated.items()})
        return Group(frame, convert)(episode)

    @property
    def meta(self):
        return ee_frames_entry(dict.fromkeys(self._fields, self._frame))
