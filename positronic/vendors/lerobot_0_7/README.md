# LeRobot 0.7 in Positronic

This vendor serves checkpoints of [LeRobot](https://github.com/huggingface/lerobot) 0.7. Some policy types are
only in LeRobot 0.7, for example `fineart_vla`. The vendor `lerobot` serves LeRobot 0.4, and the vendor
`lerobot_0_3_3` serves LeRobot 0.3.3.

Install the extra `lerobot_0_7`. It needs Python 3.12 or later:

```bash
uv sync --locked --python 3.13 --extra lerobot_0_7
```

`policy.LerobotModel` serves a checkpoint, and its docstring states what a session does.

## Serve FineART-VLA

`fineart_vla` serves [FineART-VLA](https://huggingface.co/lerobot/FineART-VLA-subtask-midtrained) on the `trossen`
embodiment, at a fixed revision of the checkpoint:

```bash
cd docker && docker compose run --rm --service-ports lerobot-0_7-server fineart_vla
bash workflows/nebius/serve.sh lerobot_0_7 fineart-vla fineart_vla
```

- The server needs a CUDA GPU. It downloads 9.4 GB of weights.
- The processors of the checkpoint read the tokenizer `google/paligemma-3b-pt-224` from the Hub. That repository is
  gated. Set `HF_TOKEN` to a token of an account that has access to it.
- The weights are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- The action tokenizer of the checkpoint is Python code in the checkpoint (`action_tokenizer/`). `fineart_vla`
  imports it at the fixed revision only, and loads the PaliGemma tokenizer at a fixed revision too. `fineart`
  imports no code of a checkpoint.

The pipeline `fineart` sends `image.exterior` as `cam_high`, and the wrist cameras as `cam_left_wrist` and
`cam_right_wrist`. Left is the arm on the left of `cam_high`, in FineART and on the `trossen` embodiment. The FineART
views are 640x360, so a 640x480 frame gets black bands at its sides. The state and the action hold, per arm, 6
joints and the finger opening in metres. `fineart` plays all 50 actions of a chunk at 30 Hz. `fineart` with
`--model.repo_id` and `--model.revision` serves another checkpoint in the FineART format.
