"""The signal names of the toy reach rig, shared by its embodiment, its eval and its policy."""

# The observations: where the arm tip is, and where the marker of the trial is, both as (x, y) in metres.
POSITION = 'toy.position'
MARKER = 'toy.marker'
# The command: where the arm tip goes, as (x, y) in metres.
TARGET = 'toy.target'

# The fields of the scene that a trial asks the rig to set.
SCENE_START = 'start'
SCENE_MARKER = 'marker'
