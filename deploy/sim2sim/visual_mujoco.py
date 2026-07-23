#!/usr/bin/env python3
"""Single-process visual sim2sim for the Hiking in the Wild G1 policy."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "third_party" / "hiking-in-the-wild-sim2sim"
DEFAULT_SCENE = REFERENCE / "unitree_mujoco/unitree_robots/g1/scene_29dof_terrain_with_camera.xml"
DEFAULT_MODELS = ROOT / "data/hiking-in-the-wild/checkpoints/parkour_onboard_preview_stair/exported"
DEFAULT_CONFIG = Path(__file__).parent / "config/visual_stairs.yaml"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=1000, help="Policy steps; <=0 runs until GUI closes")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Hold the nominal pose before policy control")
    parser.add_argument("--min-base-height", type=float, default=0.45)
    parser.add_argument("--reset-x", type=float, default=5.2, help="Loop after completing the stair course")
    parser.add_argument("--keep-side-walls", action="store_true", help="Keep the reference scene's tall side walls")
    parser.add_argument("--vx", type=float, default=0.5)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=2.0, help="Stair centerline is y=2")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-depth-window", action="store_true", help="Do not show the live depth-camera window")
    parser.add_argument("--depth-display", choices=("gray", "color"), default="gray")
    parser.add_argument("--depth-view", choices=("raw", "policy", "both"), default="raw")
    parser.add_argument(
        "--depth-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reference 0.02 m Gaussian noise (use --no-depth-noise to disable)",
    )
    parser.add_argument("--print-every", type=int, default=100)
    return parser.parse_args()


def make_session(path: Path) -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def sensor(data, name: str) -> np.ndarray:
    return np.asarray(data.sensor(name).data, dtype=np.float32).copy()


def inverse_rotate_gravity(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    return rotation.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)


def preprocess_depth(depth: np.ndarray, maximum: float, noisy: bool) -> np.ndarray:
    depth = depth.copy()
    depth[depth < 0.0] = 0.0
    image = cv2.resize(depth, (64, 36), interpolation=cv2.INTER_NEAREST)[18:, 16:48].astype(np.float32)
    if noisy:
        image += np.random.normal(0.0, 0.02, image.shape).astype(np.float32)
    invalid = image < 0.2
    if invalid.any():
        mask = invalid.astype(np.uint8) * 255
        image = cv2.inpaint(image.astype(np.float32), mask, 3, cv2.INPAINT_NS)
    image = cv2.GaussianBlur(image, (3, 3), 1)
    return np.clip(image, 0.0, maximum).astype(np.float32) / maximum


def depth_display(raw: np.ndarray, processed: np.ndarray, style: str, view: str) -> np.ndarray:
    """Build a readable view of both the sensor image and policy input."""
    # Match the reference viewer: per-frame maximum scaling for raw depth.
    raw_normalized = np.clip(raw, 0.0, None) / max(float(np.nanmax(raw)), 1.0e-6)
    raw_u8 = np.asarray(raw_normalized * 255.0, dtype=np.uint8)
    processed_u8 = np.asarray(processed * 255.0, dtype=np.uint8)
    processed_u8 = cv2.resize(processed_u8, (480, 270), interpolation=cv2.INTER_NEAREST)
    if style == "color":
        raw_color = cv2.applyColorMap(raw_u8, cv2.COLORMAP_TURBO)
        processed_color = cv2.applyColorMap(processed_u8, cv2.COLORMAP_TURBO)
    else:
        raw_color = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2BGR)
        processed_color = cv2.cvtColor(processed_u8, cv2.COLOR_GRAY2BGR)
    if view == "raw":
        return raw_color
    if view == "policy":
        return processed_color
    cv2.putText(raw_color, "RAW DEPTH 480x270", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(
        processed_color,
        "POLICY INPUT 18x32",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return np.concatenate((raw_color, processed_color), axis=1)


def _depth_window_worker(frame_queue) -> None:
    """Run Tk outside the MuJoCo/GLFW process to keep GUI runtimes isolated."""
    import tkinter as tk

    root = tk.Tk()
    root.title("G1 Depth Camera")
    root.resizable(False, False)
    label = tk.Label(root)
    label.pack()
    state = {"image": None, "closed": False}

    def close() -> None:
        state["closed"] = True
        root.destroy()

    def poll() -> None:
        newest = False
        try:
            while True:
                newest = frame_queue.get_nowait()
        except queue.Empty:
            pass
        if newest is None:
            close()
            return
        if isinstance(newest, np.ndarray):
            rgb = cv2.cvtColor(newest, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            ppm = f"P6 {width} {height} 255\n".encode("ascii") + rgb.tobytes()
            state["image"] = tk.PhotoImage(data=ppm, format="PPM")
            label.configure(image=state["image"])
        if not state["closed"]:
            root.after(10, poll)

    root.protocol("WM_DELETE_WINDOW", close)
    root.bind("<Escape>", lambda _event: close())
    root.bind("q", lambda _event: close())
    root.after(10, poll)
    root.mainloop()


class DepthCameraWindow:
    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self.frame_queue = context.Queue(maxsize=2)
        self.process = context.Process(target=_depth_window_worker, args=(self.frame_queue,), daemon=True)
        self.process.start()

    def update(self, image: np.ndarray) -> bool:
        if not self.process.is_alive():
            return False
        try:
            self.frame_queue.put_nowait(image)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(image)
            except queue.Full:
                pass
        return True

    def close(self) -> None:
        if self.process.is_alive():
            try:
                self.frame_queue.put_nowait(None)
            except queue.Full:
                pass
            self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        self.frame_queue.close()


def repeat_history(value: np.ndarray, length: int) -> deque[np.ndarray]:
    return deque((value.copy() for _ in range(length)), maxlen=length)


def flatten_history(history: deque[np.ndarray]) -> np.ndarray:
    return np.concatenate(tuple(history)).astype(np.float32)


def main() -> None:
    args = arguments()
    if args.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.005
    if not args.keep_side_walls:
        hidden_walls = 0
        for geom_id in range(model.ngeom):
            position = model.geom_pos[geom_id]
            size = model.geom_size[geom_id]
            if np.allclose(position, (3.0, 1.225, 1.5), atol=1.0e-4) or np.allclose(
                position, (3.0, 2.775, 1.5), atol=1.0e-4
            ):
                model.geom_contype[geom_id] = 0
                model.geom_conaffinity[geom_id] = 0
                model.geom_rgba[geom_id, 3] = 0.0
                hidden_walls += 1
        print(f"side walls disabled: {hidden_walls}")
    decimation = round(float(cfg["step_dt"]) / model.opt.timestep)
    if decimation < 1:
        raise ValueError("Policy step must not be shorter than physics step")

    joint_map = np.asarray(cfg["joint_ids_map"], dtype=np.int64)
    signs = np.asarray(cfg["joint_signs"], dtype=np.float32)
    stiffness = np.asarray(cfg["stiffness"], dtype=np.float32)
    damping = np.asarray(cfg["damping"], dtype=np.float32)
    default = np.asarray(cfg["default_joint_pos"], dtype=np.float32)
    action_scale = np.asarray(cfg["action_scale"], dtype=np.float32)
    arrays = (joint_map, signs, stiffness, damping, default, action_scale)
    if model.nu != 29 or any(array.shape != (29,) for array in arrays):
        raise ValueError(f"Expected the 29-DoF G1 model, got nu={model.nu}")

    target_raw = np.zeros(29, dtype=np.float32)
    # The reference State_RLBase writes exported gains directly in SDK/MuJoCo
    # motor order; only positions/actions use joint_ids_map and joint_signs.
    kp_raw = stiffness.copy()
    kd_raw = damping.copy()
    target_raw[joint_map] = default * signs
    def reset_robot() -> None:
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        data.qpos[0:3] = (args.start_x, args.start_y, 0.793)
        data.qpos[3] = 1.0
        target_raw[joint_map] = default * signs
        data.qpos[7:] = target_raw
        mujoco.mj_forward(model, data)

    reset_robot()

    depth_encoder = make_session(args.models / "0-depth_encoder.onnx")
    actor = make_session(args.models / "actor.onnx")
    encoder_input = depth_encoder.get_inputs()[0].name
    actor_input = actor.get_inputs()[0].name
    renderer = mujoco.Renderer(model, height=270, width=480)
    renderer.enable_depth_rendering()
    viewer = None
    show_depth = not args.headless and not args.no_depth_window
    depth_window = DepthCameraWindow() if show_depth else None
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data)

    action = np.zeros(29, dtype=np.float32)
    command = np.array([args.vx, args.vy, args.yaw_rate], dtype=np.float32)
    histories: dict[str, deque[np.ndarray]] | None = None
    depth_history: deque[np.ndarray] | None = None
    depth_indices = np.asarray(cfg["depth_indices"], dtype=np.int64)
    history_length = int(cfg["proprio_history"])
    last_depth = np.zeros((18, 32), dtype=np.float32)
    completed = 0
    episodes = 1

    try:
        while args.steps <= 0 or completed < args.steps:
            if viewer is not None and not viewer.is_running():
                break
            qpos_policy = data.qpos[7:][joint_map].astype(np.float32) * signs
            qvel_policy = data.qvel[6:][joint_map].astype(np.float32) * signs
            terms = {
                "base_ang_vel": sensor(data, "secondary_imu_gyro") * 0.25,
                "projected_gravity": inverse_rotate_gravity(sensor(data, "secondary_imu_quat")),
                "velocity_commands": command,
                "joint_pos_rel": qpos_policy - default,
                "joint_vel_rel": qvel_policy * 0.05,
                "last_action": action,
            }
            if histories is None:
                histories = {name: repeat_history(value, history_length) for name, value in terms.items()}
            else:
                for name, value in terms.items():
                    histories[name].append(value.copy())
            proprio = np.concatenate([flatten_history(histories[name]) for name in terms]).astype(np.float32)

            renderer.update_scene(data, camera="depth_cam")
            raw_depth = renderer.render()
            last_depth = preprocess_depth(raw_depth, float(cfg["depth_max"]), args.depth_noise)
            if depth_window is not None:
                image = depth_display(raw_depth, last_depth, args.depth_display, args.depth_view)
                if not depth_window.update(image):
                    break
            if depth_history is None:
                depth_history = repeat_history(last_depth, int(cfg["depth_buffer"]))
            else:
                depth_history.append(last_depth.copy())
            depth_stack = np.stack([depth_history[index] for index in depth_indices])[None].astype(np.float32)
            embedding = depth_encoder.run(None, {encoder_input: depth_stack})[0].reshape(-1).astype(np.float32)
            actor_observation = np.concatenate((proprio, embedding)).astype(np.float32)[None]
            if proprio.shape != (768,) or embedding.shape != (128,) or actor_observation.shape != (1, 896):
                raise RuntimeError(f"Observation shape mismatch: {proprio.shape}, {embedding.shape}")
            action = actor.run(None, {actor_input: actor_observation})[0].reshape(29).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("Actor emitted a non-finite action")

            if completed >= args.warmup_steps:
                target_raw[joint_map] = (action * action_scale + default) * signs
            for _ in range(decimation):
                torque = kp_raw * (target_raw - data.qpos[7:]) - kd_raw * data.qvel[6:]
                data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)
            completed += 1
            fell = completed > 20 and data.qpos[2] < args.min_base_height
            course_complete = data.qpos[0] >= args.reset_x
            if fell and args.steps > 0:
                raise RuntimeError(f"Robot fell below safety height: z={data.qpos[2]:.3f} m")
            if course_complete or fell:
                reason = "course complete" if course_complete else "fall recovery"
                episodes += 1
                reset_robot()
                action.fill(0.0)
                histories = None
                depth_history = None
                print(f"episode reset ({reason}); episode={episodes}", flush=True)
            if viewer is not None:
                viewer.sync()
            if args.print_every > 0 and (completed == 1 or completed % args.print_every == 0):
                rms = np.sqrt(np.mean(action**2))
                center = raw_depth[raw_depth.shape[0] // 2, raw_depth.shape[1] // 2]
                print(
                    f"step={completed} time={data.time:.2f}s base=({data.qpos[0]:.2f}, {data.qpos[1]:.2f},"
                    f" {data.qpos[2]:.2f}) raw_depth_m=[min={np.nanmin(raw_depth):.3f},"
                    f" max={np.nanmax(raw_depth):.3f}, mean={np.nanmean(raw_depth):.3f}, center={center:.3f}]"
                    f" policy_depth=[{last_depth.min():.3f}, {last_depth.max():.3f}] action_rms={rms:.3f}",
                    flush=True,
                )
    finally:
        if depth_window is not None:
            depth_window.close()
        if viewer is not None:
            viewer.close()
        renderer.close()
    print(f"visual sim2sim completed: steps={completed}, simulated_time={data.time:.3f}s")


if __name__ == "__main__":
    main()
