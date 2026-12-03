import configuronic as cfn

from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer

chunked_schedule = cfn.Config(ChunkedSchedule)
trajectory_player = cfn.Config(TrajectoryPlayer)
