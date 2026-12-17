"""Ora of Amazon FAR, a bimanual YAM policy, served over positronic's session protocol. NOTICE states its licence."""

# The fields of the request that the codec builds for `server.py`: the three model frames in Ora's camera order, the
# 14 joints of both arms (per arm 6 joints, then the grip, 1 = closed), the prompt, the Ora rig of the frames and the
# joints, and whether the client dropped its plan.
IMAGES = 'ora.images'
JOINTS = 'ora.joints'
PROMPT = 'ora.prompt'
RIG = 'ora.rig'
REPLAN = 'ora.replan'
