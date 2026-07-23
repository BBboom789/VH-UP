# G1 visual stairs sim2sim

This package runs the official Hiking in the Wild depth encoder and actor
directly in MuJoCo. It reproduces `jie0110/hiking-in-the-wild-sim2sim` revision
`557d074`: depth becomes an 8 x 18 x 32 history, is encoded to 128 values, and
is combined with 768 proprioceptive values before the 29-DoF actor runs.

It is isolated from the Isaac Lab training task and reuses conda `ZHX51`.

## Prepare and run

```bash
conda run -n ZHX51 python deploy/sim2sim/setup_reference.py
conda run -n ZHX51 python scripts/download_visual_stairs_assets.py
conda run -n ZHX51 python deploy/sim2sim/visual_mujoco.py \
  --headless --steps 200
```

Interactive mode:

```bash
conda run -n ZHX51 python deploy/sim2sim/visual_mujoco.py --steps 0
```

Interactive mode automatically resets after the robot completes the stairs or
falls, so the window keeps running. The two tall side walls from the reference
scene are hidden and have collision disabled by default; pass `--keep-side-walls`
to restore them. A second window shows the live raw depth camera beside the
18 x 32 processed image actually consumed by the policy. Press `Q` or `Esc` in
that window to quit, or pass `--no-depth-window` to hide it. By default it uses
the same single raw, per-frame grayscale visualization as the reference.
`--depth-view both` shows raw and policy input side by side, while
`--depth-display color` enables the optional TURBO pseudocolor view.

Set velocity with `--vx`, `--vy`, and `--yaw-rate`. The reference 0.02 m
Gaussian depth noise is enabled by default; use `--no-depth-noise` for a
deterministic diagnostic run. This first layer validates the policy and sensor
pipeline without Unitree DDS. DDS dual-process deployment can then reuse the
verified preprocessing and observation layout.

## Verified result

On Ubuntu 22.04 with `ZHX51`, a 500-step (10 simulated seconds) closed-loop run
walked up the five 0.15 m steps, crossed the 0.75 m platform, and walked back
down. Base height changed from about 0.76 m to 1.55 m and returned to 0.76 m.
The depth encoder input and actor input are checked at runtime as `(1, 8, 18,
32)` and `(1, 896)`; the runner aborts on non-finite action or a fallen robot.
