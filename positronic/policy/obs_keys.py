"""Time and tick the harness supplies to the outer policy."""

# Decision time can be later than the sample time of a retained observation.
TIME_NS = 'policy.time_ns'
TICK = 'policy.tick'
TIME_KEYS = (TIME_NS, TICK)
