# LeRobot 0.7 in Positronic

This vendor serves checkpoints of [LeRobot](https://github.com/huggingface/lerobot) 0.7. Some policy types are
only in LeRobot 0.7, for example `fineart_vla`. The vendor `lerobot` serves LeRobot 0.4, and the vendor
`lerobot_0_3_3` serves LeRobot 0.3.3.

Install the extra `lerobot_0_7`. It needs Python 3.12 or later:

```bash
uv sync --locked --python 3.13 --extra lerobot_0_7
```

`policy.LerobotModel` serves a checkpoint, and its docstring states what a session does.
