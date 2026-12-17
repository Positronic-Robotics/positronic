from pathlib import Path

# The directories of positronic whose modules each env server imports as flat files, after its own directory.
SERVER_DIRS = (Path(__file__).parent, Path(__file__).parents[1] / 'robot_spec')
