"""The span names and attribute keys that the policy layer writes. ``positronic.telemetry_keys`` holds the rest and
re-exports these.

A producer opens a span, or stamps an attribute, by these names, and the offline reduce
(``positronic.cli.eval.timing_report``) matches on the same ones.
"""

# Work submitted to a worker; its parent is the processor call that submitted it.
SPAN_POLICY_SUBMIT = 'policy.submit'
SPAN_POLICY_ENCODE = 'policy.encode'

# On `policy.submit`: the age in milliseconds of the newest frame of each camera that the harness reads, the oldest
# of them, when the call starts. The history frames of a temporal stack do not count.
ATTR_OBS_AGE_MS = 'obs.age_ms'
# On `policy.submit`, in a sim that charges server time: the milliseconds of episode time that the call costs. It is the
# server's own compute time, or the wall time from submission to completion for a call that reports none.
ATTR_CHARGED_MS = 'charged_ms'

# Which codec a `policy.encode` span timed.
ATTR_CODEC = 'codec'
