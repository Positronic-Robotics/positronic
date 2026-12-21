# LeRobot 0.7 in Positronic

This vendor serves checkpoints of [LeRobot](https://github.com/huggingface/lerobot) 0.7. Some policy types are
only in LeRobot 0.7, for example `fineart_vla`. The vendors `lerobot` (LeRobot 0.4) and `lerobot_0_3_3` stay as
they are.

Install the extra `lerobot_0_7`. It needs Python 3.12 or later:

```bash
uv sync --locked --python 3.13 --extra lerobot_0_7
```

`LerobotModel` loads a checkpoint directory and its saved processors. Each session runs its own LeRobot
`PolicyRunner` over one copy of the weights, and each call returns the whole action chunk.

- `arms` splits each action row into equal parts, one for each arm, in the order of the arms.
- `subtask_interval` is for a policy that generates text, such as `fineart_vla`. The policy names the next subtask
  of the task at that interval in seconds, and its actions follow that subtask. The policy also names a new
  subtask when the task changes.
