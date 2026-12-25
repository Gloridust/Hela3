# ComfyUI pose helpers

These files are vendored from the local ComfyUI setup so Hela3 pose mode (`tela-pose` / `tela-motion --mode pose`) works without keeping a separate copy in sync:

- `h3_tools/` — custom nodes including `H3LoadVideo` used by the pose workflow.
- `user_h3/` — `build.py` (workflow graph helpers, including SDPose pose extraction) and example workflows.

`scripts/setup_comfyui_pose.sh` copies them into `COMFYUI_DIR` only when missing and mentions `ComfyUI-VideoHelperSuite` (needed for `VHS_VideoCombine`). Pose models are downloaded by `download_models.py pose`.

Hela3 does **not** redistribute ComfyUI itself or its Python/PyTorch environment. Install ComfyUI separately, then run:

```bash
python3 download_models.py pose --yes
bash scripts/setup_comfyui_pose.sh --yes
```
