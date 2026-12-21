"""
ManiSkill Simulated Robot — wraps a ManiSkill environment as a Repoch Robot.

Publishes joint positions and camera frames, receives actions over P2P.
Auto-resets the cube to a new random position when it reaches the goal.
The robot arm stays in place across resets.

Usage:
    uv run --extra maniskill python scripts/sim_getting_started/follower.py
"""

import logging
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread

import gymnasium as gym
import mani_skill.envs  # noqa: F401 — registers envs
import numpy as np
import sapien
from transforms3d.euler import euler2quat

from mani_skill.utils import sapien_utils

from repoch_client import Repoch

from repoch_cookbook.utils import run_until_stopped

logger = logging.getLogger(__name__)

JOINT_NAMES = [f"joint_{i}" for i in range(7)] + ["gripper"]

# Fixed cube position — no randomization
CUBE_CENTER = np.array([0.0, 0.0, 0.02])
CUBE_SPAWN_RADIUS = 0.10  # 10cm radius on the table


@dataclass
class ManiSkillFollowerConfig:
    robot_name: str = "maniskill_sim"
    env_id: str = "PickCube-v1"
    obs_hz: float = 30.0
    sim_backend: str = "auto"
    shader: str = "default"
    goal_thresh: float = 0.025


class ManiSkillFollower:
    """Simulated Panda robot using ManiSkill, exposed as a Repoch Robot node.

    Auto-resets the cube when the task succeeds (cube near goal).
    The robot arm is preserved across resets.
    """

    def __init__(self, config: ManiSkillFollowerConfig):
        self.config = config
        self._seed = 0

        # Create ManiSkill environment
        # render_mode="rgb_array" is needed to initialize the GPU rendering
        # context that scene cameras depend on, even though we don't call env.render().
        self.env = gym.make(
            config.env_id,
            obs_mode="none",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            sensor_configs=dict(shader_pack=config.shader),
            sim_backend=config.sim_backend,
        )
        self.env.reset(seed=self._seed)
        self.env.unwrapped.goal_thresh = config.goal_thresh

        # Goal is at the robot's home TCP position
        tcp_p = self.env.unwrapped.agent.tcp.pose.p.cpu().numpy()[0]
        self._goal_pos = tcp_p.copy()

        self._set_fixed_positions()

        # Above camera — scene camera at 640x480, looking down at workspace
        above_cam_pose = sapien_utils.look_at(
            eye=[0.6, 0.0, 1.0], target=[0.0, 0.0, 0.0]
        )
        self._above_camera = self.env.unwrapped.scene.add_camera(
            name="above_camera",
            pose=above_cam_pose,
            width=640, height=480,
            fovy=np.pi / 3,
            near=0.01, far=10,
        )

        # Wrist camera
        wrist_link = self.env.unwrapped.agent.robot.links_map["panda_hand"]
        wrist_cam_pose = sapien.Pose(
            p=[0.05, 0, 0.08],
            q=euler2quat(np.pi, -np.pi / 2.4, 0, axes="sxyz"),
        )
        self._wrist_camera = self.env.unwrapped.scene.add_camera(
            name="wrist_camera",
            pose=wrist_cam_pose,
            width=640, height=480,
            fovy=np.pi / 2,
            near=0.01, far=10,
            mount=wrist_link,
        )

        # Repoch Robot node
        self._repoch = Repoch()
        self.robot = self._repoch.device(config.robot_name)

        # Input: actions from controller
        self.robot.input.time_series(
            stream_name="actions",
            series=JOINT_NAMES,
            on_data=self._on_action,
        )

        # Output: joint positions
        self._joint_positions = self.robot.output.time_series(
            stream_name="joint_positions",
            series=JOINT_NAMES,
        )

        # Output: cameras
        self._cam_above = self.robot.output.image(
            stream_name="camera_high", width=640, height=480,
        )
        self._cam_wrist = self.robot.output.image(
            stream_name="camera_wrist", width=640, height=480,
        )

        # Scene state (cube + goal positions)
        SCENE_SERIES = ["cube_x", "cube_y", "cube_z", "goal_x", "goal_y", "goal_z"]
        self._scene_state = self.robot.output.time_series(
            stream_name="scene_state",
            series=SCENE_SERIES,
        )

        self._obs_thread: Thread | None = None
        self._stop_event = Event()
        self._sim_lock = Lock()
        self._resting_until = 0.0
        self._last_cube_pos = None
        self._cube_still_since = time.time()
        CUBE_STILL_TIMEOUT = 10.0  # seconds before respawning
        self._cube_still_timeout = CUBE_STILL_TIMEOUT
        self._cube_still_thresh = 0.005  # 5mm movement threshold

    def _get_qpos(self):
        qpos = self.env.unwrapped.agent.robot.get_qpos()
        if hasattr(qpos, "cpu"):
            qpos = qpos.cpu().numpy()
        if qpos.ndim == 2:
            qpos = qpos[0]
        return qpos

    def _set_fixed_positions(self):
        """Place cube and goal at their fixed positions."""
        base_env = self.env.unwrapped
        # Random position within spawn radius on the table
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(0, CUBE_SPAWN_RADIUS)
        cube_pos = CUBE_CENTER.copy()
        cube_pos[0] += dist * np.cos(angle)
        cube_pos[1] += dist * np.sin(angle)
        base_env.cube.set_pose(sapien.Pose(cube_pos))
        base_env.goal_site.set_pose(sapien.Pose(self._goal_pos))

    def _auto_reset(self):
        """Check if task succeeded. If so, reset cube to fixed position and rest."""
        result = self.env.unwrapped.evaluate()
        if not result["success"].item():
            return

        logger.info("Task success — resetting cube, resting 0.5s")
        self._set_fixed_positions()
        # Rest period: keep publishing observations but ignore actions
        self._resting_until = time.time() + 0.5

    def _on_action(self, ctx) -> None:
        """Receive action over P2P, step the simulation, auto-reset on success."""
        try:
            # During rest period, ignore actions
            if time.time() < self._resting_until:
                return

            data = ctx.data
            action = np.array([data[name] for name in JOINT_NAMES], dtype=np.float32)
            with self._sim_lock:
                self.env.step(action)
                self._auto_reset()
        except Exception as e:
            logger.warning(f"Error stepping sim: {e}")

    def _render_camera(self, camera):
        """Render a SAPIEN scene camera, return (H, W, 3) uint8."""
        camera.take_picture()
        rgba = camera.get_picture("Color")
        if isinstance(rgba, list):
            rgba = rgba[0] if rgba else None
        if rgba is None:
            return None
        if hasattr(rgba, "cpu"):
            rgba = rgba.cpu().numpy()
        if rgba.ndim == 4:
            rgba = rgba[0]
        rgb = rgba[..., :3]
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)
        return rgb


    def _observations_loop(self) -> None:
        """Background loop: publish joint positions and camera frames."""
        loop_period = 1.0 / self.config.obs_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._sim_lock:
                    qpos = self._get_qpos()
                    # env.render() updates the SAPIEN render state — needed
                    # before scene cameras can capture frames.
                    self.env.render()
                    above_frame = self._render_camera(self._above_camera)
                    wrist_frame = self._render_camera(self._wrist_camera)
                    # Scene state (cube + goal positions)
                    base_env = self.env.unwrapped
                    cube_pos = base_env.cube.pose.p.cpu().numpy()[0]
                    goal_pos = np.array(base_env.goal_site.pose.sp.p, dtype=np.float64)

                    # Respawn cube if it hasn't moved for too long
                    if self._last_cube_pos is not None:
                        if np.linalg.norm(cube_pos - self._last_cube_pos) > self._cube_still_thresh:
                            self._cube_still_since = time.time()
                    if time.time() - self._cube_still_since > self._cube_still_timeout:
                        logger.info("Cube still for 5s — respawning")
                        self._set_fixed_positions()
                        cube_pos = base_env.cube.pose.p.cpu().numpy()[0]
                        self._cube_still_since = time.time()
                    self._last_cube_pos = cube_pos.copy()

                # Joint positions
                joint_data = {f"joint_{i}": float(qpos[i]) for i in range(7)}
                joint_data["gripper"] = (
                    float((qpos[7] + qpos[8]) / 2) if len(qpos) > 8 else 0.0
                )
                self._joint_positions.log_ts(joint_data)

                # Scene state
                self._scene_state.log_ts({
                    "cube_x": float(cube_pos[0]),
                    "cube_y": float(cube_pos[1]),
                    "cube_z": float(cube_pos[2]),
                    "goal_x": float(goal_pos[0]),
                    "goal_y": float(goal_pos[1]),
                    "goal_z": float(goal_pos[2]),
                })

                # Cameras — log_frame sends to platform (recording) + P2P
                if above_frame is not None:
                    self._cam_above.log_frame(above_frame)
                if wrist_frame is not None:
                    self._cam_wrist.log_frame(wrist_frame)

            except Exception as e:
                logger.warning(f"Error publishing observations: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start observation streaming and return immediately."""
        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop, daemon=True, name="maniskill_obs",
        )
        self._obs_thread.start()
        logger.info(f"ManiSkill sim robot streaming at {self.config.obs_hz} Hz")

    def run(self) -> None:
        """Start and block until interrupted."""
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down ManiSkill sim robot...")
        self._stop_event.set()
        if self._obs_thread is not None and self._obs_thread.is_alive():
            self._obs_thread.join(timeout=2.0)
        self.robot.close()
        self.env.close()
        logger.info("ManiSkill sim robot shut down")
