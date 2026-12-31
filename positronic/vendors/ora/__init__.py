"""Ora of Amazon FAR, a bimanual YAM policy, served over positronic's session protocol. NOTICE states its licence."""

# The fields of the request that the codec builds for `server.py`. Joints: per arm 6 joints, then the grip (1 = closed).
IMAGES = 'ora.images'
JOINTS = 'ora.joints'
PROMPT = 'ora.prompt'
RIG = 'ora.rig'
REPLAN = 'ora.replan'
# The id of this call, or `None` from a caller that numbers no calls.
CALL = 'ora.call'
# The round trip in seconds of each call that ended since the last request, as the client measures it, by its call id.
ELAPSED = 'ora.elapsed'
