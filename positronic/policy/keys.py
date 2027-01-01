"""Shared policy metadata and observation field names."""

# What a policy reports through static telemetry. A remote policy nests the server's metadata under
# ``SERVER``, and the harness records the result under ``POLICY_META``. ``TYPE`` names the policy at the top
# level and the vendor under ``SERVER``, so a reader composes a prefix with a field: f'{SERVER_META}.{TYPE}'.
# The block under ``SERVER`` is the server's handshake metadata as sent. A ``prompt`` in it is not the task.
TYPE = 'type'
CHECKPOINT_ID = 'checkpoint_id'
CHECKPOINT_PATH = 'checkpoint_path'
# The license of the weights or the code that a policy runs. A remote policy states it in its server metadata.
LICENSE = 'license'
EXPERIMENT_NAME = 'experiment_name'
CONFIG_NAME = 'config_name'
# The `provider:model` id that an API policy calls.
MODEL = 'model'
# The `TYPE` of an LLM policy, which the results tables name by its `MODEL`.
LLM_TYPE = 'llm'
ACTION_HORIZON_SEC = 'action_horizon_sec'
ACTION_FPS = 'action_fps'
# The wire specs of an inference schedule's ``RequestTiming`` and of its latency estimate.
REQUEST_TIMING = 'request_timing'
LATENCY_ESTIMATE = 'latency_estimate'
JPEG_QUALITY = 'jpeg_quality'
# Metadata understood by the legacy offboard client and server.
COMPRESS_IMAGES = 'compress_images'
POSITRONIC_VERSION = 'positronic_version'
# The name of the endpoint that served the episode.
LABEL = 'label'
SERVER = 'server'
# The server-issued ID of the session that served the episode.
SESSION_ID = 'session_id'
TRANSCRIPT = 'transcript'
STOP_REASON = 'stop_reason'
HINDSIGHT = 'hindsight'
# The SHA-256 prefixes of the API keys that an episode used from a key pool, in order of use.
API_KEY_FINGERPRINTS = 'api_key_fingerprints'
# The token counts of an API policy's model calls, summed over the episode.
USAGE = 'usage'
# Minimum inputs in published server and stack metadata, as a dumped ``needs.Needs``.
NEEDS = 'needs'

# The reserved field of a result element that holds the ``PolicyEnd`` that ends the run.
END = 'end'
# The reserved fields of a command element that hold a ``help.Help`` of a base and a ``help.AnswerPress`` of a manager.
HELP = 'help'
ANSWER = 'answer'
# An element that holds only reserved fields has no action.
RESERVED_FIELDS = frozenset({END, HELP, ANSWER})

POLICY_META = 'inference.policy'
OUTPUT_PREFIX = 'policy.'
SERVER_META = f'{POLICY_META}.{SERVER}'
# The episode stores ``telemetry.append`` series as f'{LOG_PREFIX}{name}', so no output is named ``LOG``
# or under it. The static items under ``LOG_META`` hold the version of the log and, by series, the counts of the
# values that the log dropped from a full queue and of the values that it or the recording rejected.
LOG = 'log'
LOG_PREFIX = f'{OUTPUT_PREFIX}{LOG}.'
LOG_META = 'policy_log'
LOG_VERSION = 'version'
LOG_DROPPED = 'dropped'
LOG_REJECTED = 'rejected'
# The static item f'{PRIVILEGED_FAULTS}.{name}' counts the ``pimm.SignalError`` messages that the Harness read from the
# privileged input ``name`` in the episode in place of data. Each message counts once, and an error held from before
# the episode counts at its first read. A camera driver holds one error until it is ready again, so one dropout of
# any length counts 1; f'{PRIVILEGED_FAULT_NS}.{name}' gives how long the input held an error, from the first sample
# that read it to the next sample that read data, or to the episode's end.
PRIVILEGED_FAULTS = 'privileged_faults'
PRIVILEGED_FAULT_NS = 'privileged_fault_ns'
# The static item f'{PRIVILEGED_SAMPLES}.{name}' counts the samples of the privileged input ``name`` that the episode
# holds. An input that sent nothing has 0 here and 0 faults. A value held from before the episode counts 1, except a
# joint request, which the episode does not record. An input that sends only on an event can have 0 and be healthy.
PRIVILEGED_SAMPLES = 'privileged_samples'

OBS_TIME_NS = 'obs_time_ns'
SAMPLE_INDEX = 'sample_index'
SKIPPED_SAMPLES = 'skipped_samples'
CALL_ID = 'call_id'
CALL_TIMINGS = 'call_timings'
ELAPSED_SEC = 'elapsed_sec'

PLAN = 'plan'
REPLAN_NOW = 'replan_now'


class OBS:
    """Time and tick of the current decision, even when reusing an older sample."""

    TIME_NS = 'policy.time_ns'
    TICK = 'policy.tick'
    TIME_KEYS = (TIME_NS, TICK)


class CallLog:
    """The series that a remote policy records with ``telemetry.append`` for each call, under ``NAME``.

    ``ID`` is the ``CALL_ID`` of the observation, when it carries one. ``REQUEST`` holds the observation as
    ``remote.request_digest`` gives it, with ``SHAPE`` and ``SHA256`` in place of each large value.
    """

    NAME = 'call'
    ID = 'id'
    SENT_NS = 'sent_ns'
    ANSWERED_NS = 'answered_ns'
    ELAPSED_MS = 'elapsed_ms'
    SERVED_MS = 'served_ms'
    UPLINK_MS = 'uplink_ms'
    DOWNLINK_MS = 'downlink_ms'
    ANSWER = 'answer'
    REQUEST = 'request'
    ERROR = 'error'
    SHAPE = 'shape'
    SHA256 = 'sha256'


class PlanLog:
    """The series that an inference schedule records with ``telemetry.append`` for each answer it reads, under ``NAME``.

    ``CHUNK`` holds each numeric command value of the chunk as f'{CHUNK}.<channel><suffix>'.
    """

    NAME = 'plan'
    ID = 'id'
    USED = 'used'
    START_NS = 'start_ns'
    LEN = 'len'
    CHUNK = 'chunk'


class RTC:
    """Observation fields describing the scheduler's remaining plan and timing."""

    ACTION_PREFIX = 'action_prefix'
    PREFIX_ACTIONS = 'actions'
    CHUNK_OFFSET_SEC = 'chunk_offset_sec'
    OBSERVATION_OFFSET_SEC = 'observation_offset_sec'
