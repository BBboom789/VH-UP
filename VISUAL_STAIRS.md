# G1 Visual Stairs reproduction (Ubuntu 22.04 / ZHX51)

This branch keeps InstinctLab's original 29-DoF G1 perceptive parkour pipeline and adds a stairs-only task.
It uses the existing `ZHX51` Conda environment; do not create another environment.

## Environment

```bash
conda activate ZHX51
cd /home/zheng/robot_simulation/instinctlab_visual_stairs
```

The local editable dependencies are:

```bash
python -m pip install -e /home/zheng/robot_simulation/instinct_rl
python -m pip install -e source/instinctlab
```

Download the motion reference and released ONNX models from the official project link:

```bash
python -m pip install gdown
python scripts/download_visual_stairs_assets.py
```

## Motion data

The upstream AMP task requires retargeted parkour motion data. The official Hiking in the Wild data package has
been extracted under `data/hiking-in-the-wild/`, which is the default location used by this branch. To keep the
data elsewhere, point the task at it without editing Python source:

```bash
export INSTINCT_PARKOUR_MOTION_DIR=/absolute/path/to/parkour_motions
export INSTINCT_PARKOUR_MOTION_YAML=/absolute/path/to/parkour_motion_without_run.yaml
```

## Smoke test, training, and playback

```bash
# Register and instantiate a four-environment playback scene.
python scripts/instinct_rl/train.py \
  --task Instinct-Visual-Stairs-G1-Play-v0 \
  --num_envs 4 --max_iterations 1 --headless

# Full stairs-only curriculum training.
python scripts/instinct_rl/train.py \
  --task Instinct-Visual-Stairs-G1-v0 --num_envs 256 --headless

# Play a checkpoint.
python source/instinctlab/instinctlab/tasks/parkour/scripts/play.py \
  --task Instinct-Visual-Stairs-G1-Play-v0 \
  --load_run /absolute/path/to/run

# Run the official released stair ONNX policy directly (finite headless smoke test).
python source/instinctlab/instinctlab/tasks/parkour/scripts/play.py \
  --task Instinct-Visual-Stairs-G1-Play-v0 --no_resume --useonnx --headless \
  --onnx_model_dir data/hiking-in-the-wild/checkpoints/parkour_onboard_preview_stair/exported \
  --num_envs 1 --max_steps 200
```

The policy observation retains the upstream simulated head depth camera: 64x36 rays, cropped/resized output,
depth noise and normalization, 37-frame sensor history, and eight delayed frames consumed by the CNN encoder.

The upstream default is 4096 environments. Start with 256 on an 8 GB RTX 4060 and increase only after checking
GPU memory usage. Training runs and checkpoints are stored under `logs/instinct_rl/g1_visual_stairs/`.

## Verified on this machine

- Ubuntu 22.04.5, Isaac Sim 5.1.0, the existing `ZHX51` environment, and an RTX 4060 Laptop GPU.
- Both `Instinct-Visual-Stairs-G1-v0` and `Instinct-Visual-Stairs-G1-Play-v0` register successfully.
- A one-iteration smoke train completed 24 simulation steps and wrote
  `logs/instinct_rl/g1_visual_stairs/20260723_000154/model_1.pt`.
- The released ONNX depth encoder and actor completed 500 closed-loop inference steps.
- A 1280x720, 50 FPS, 10-second replay is available at
  `logs/instinct_rl/g1_visual_stairs/_play/videos/play/model_scratch-step-0.mp4`.

The smoke train proves that the complete training pipeline runs; it is not a converged policy. Use the released
ONNX model for immediate reproduction, or run the full curriculum training command to train a new policy.

## Visual sim2sim

After training/export, follow `deploy/sim2sim/README.md` to run the depth camera,
depth encoder, actor, and G1 PD control loop in MuJoCo. This deployment package
is isolated from the Isaac Lab task and reuses the same `ZHX51` environment.
