"""
MuJoCo Simulated Robot — wraps a MuJoCo environment as a Repoch Robot.

Cross-platform alternative to ManiSkill: works on macOS (including Apple
Silicon), Linux and Windows.

Publishes joint positions and camera frames, receives actions over P2P.
Auto-resets the cube to a new random position when it reaches the goal.
The robot arm stays in place across resets.

Usage:
    uv run --extra mujoco python scripts/sim_getting_started/mujoco_follower.py
"""

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread

import mujoco
import numpy as np

from repoch_client import Repoch

from repoch_cookbook.utils import run_until_stopped

logger = logging.getLogger(__name__)

JOINT_NAMES = [f"joint_{i}" for i in range(7)] + ["gripper"]

# Scene geometry — cube spawns on the table in front of the robot.
CUBE_CENTER = np.array([0.0, 0.0, 0.05])
CUBE_SPAWN_RADIUS = 0.10

# MuJoCo joint names for the 7 arm joints
_ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
_FINGER_JOINTS = ["finger_joint1", "finger_joint2"]

ASSETS_DIR = Path(__file__).parent / "assets"


@dataclass
class MuJoCoFollowerConfig:
    robot_name: str = "mujoco_sim"
    obs_hz: float = 30.0
    goal_thresh: float = 0.025
    render_width: int = 640
    render_height: int = 480


class MuJoCoFollower:
    """Simulated Panda robot using MuJoCo, exposed as a Repoch Robot node.

    Auto-resets the cube when the task succeeds (cube near goal).
    The robot arm is preserved across resets.
    """

    def __init__(self, config: MuJoCoFollowerConfig):
        self.config = config

        # Load MuJoCo model
        mjcf_path = ASSETS_DIR / "panda_pickcube.xml"
        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)

        # Apply home keyframe
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)

        # Resolve joint/body/site IDs once
        self._arm_qpos_ids = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in _ARM_JOINTS
        ])
        self._finger_qpos_ids = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in _FINGER_JOINTS
        ])
        self._arm_actuator_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}")
            for i in range(1, 8)
        ])
        self._finger_actuator_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator_finger{i}")
            for i in range(1, 3)
        ])
        self._cube_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "cube",
        )
        self._cube_jnt_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint",
        )
        self._cube_qpos_adr = self.model.jnt_qposadr[self._cube_jnt_id]
        self._goal_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site",
        )
        self._tcp_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp",
        )

        # Goal position — ~18cm above table surface, matching ManiSkill.
        # Table surface at z=0.03, goal at z=0.03+0.18=0.21.
        # X near cube spawn centre, matching ManiSkill's TCP home x≈0.01.
        mujoco.mj_forward(self.model, self.data)
        table_surface_z = 0.03
        self._goal_pos = np.array([0.0, 0.0, table_surface_z + 0.18])
        self.model.site_pos[self._goal_site_id] = self._goal_pos

        # Randomise cube starting position
        self._randomise_cube()

        # Number of physics substeps per action (at 30 Hz control, 0.002 s timestep)
        self._substeps = max(1, round(1.0 / (config.obs_hz * self.model.opt.timestep)))

        # Renderer created lazily in the observation thread (EGL contexts
        # are thread-local and cannot cross thread boundaries).
        self._renderer: mujoco.Renderer | None = None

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
            stream_name="camera_high",
            width=config.render_width,
            height=config.render_height,
        )
        self._cam_wrist = self.robot.output.image(
            stream_name="camera_wrist",
            width=config.render_width,
            height=config.render_height,
        )

        # Scene state (cube + goal positions) — used by controllers
        SCENE_SERIES = ["cube_x", "cube_y", "cube_z", "goal_x", "goal_y", "goal_z"]
        self._scene_state = self.robot.output.time_series(
            stream_name="scene_state",
            series=SCENE_SERIES,
        )

        self._obs_thread: Thread | None = None
        self._stop_event = Event()
        self._sim_lock = Lock()
        self._resting_until = 0.0
        self._cube_pos_at_check: np.ndarray | None = None
        self._cube_check_time = time.time()
        self._cube_still_timeout = 20.0
        self._cube_still_thresh = 0.01  # 1cm movement over the full timeout window

    # --------------------------------------------------------------------- #
    # Sim helpers
    # --------------------------------------------------------------------- #

    def _randomise_cube(self) -> None:
        """Place cube at a random position within spawn radius on the table."""
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(0, CUBE_SPAWN_RADIUS)
        pos = CUBE_CENTER.copy()
        pos[0] += dist * np.cos(angle)
        pos[1] += dist * np.sin(angle)

        adr = self._cube_qpos_adr
        self.data.qpos[adr:adr + 3] = pos
        self.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]  # identity quaternion
        # Zero velocities
        vel_adr = self.model.jnt_dofadr[self._cube_jnt_id]
        self.data.qvel[vel_adr:vel_adr + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def _get_cube_pos(self) -> np.ndarray:
        return self.data.xpos[self._cube_body_id].copy()

    def _auto_reset(self) -> None:
        """Check if task succeeded. If so, reset cube and rest."""
        cube_pos = self._get_cube_pos()
        dist = np.linalg.norm(cube_pos - self._goal_pos)
        if dist > self.config.goal_thresh:
            return

        logger.info("Task success — resetting cube, resting 0.5s")
        self._randomise_cube()
        self._resting_until = time.time() + 0.5

    # --------------------------------------------------------------------- #
    # Action handling
    # --------------------------------------------------------------------- #

    def _on_action(self, ctx) -> None:
        """Receive action over P2P, step the simulation, auto-reset on success."""
        try:
            if time.time() < self._resting_until:
                return

            data = ctx.data
            # Set arm actuator targets
            for i, name in enumerate(JOINT_NAMES[:7]):
                self.data.ctrl[self._arm_actuator_ids[i]] = data[name]

            # Gripper value is a raw finger position target, clipped to [0, 0.04].
            # Same convention as ManiSkill pd_joint_pos (out-of-range values are clamped).
            gripper_val = data["gripper"]
            finger_target = float(np.clip(gripper_val, 0.0, 0.04))
            self.data.ctrl[self._finger_actuator_ids[0]] = finger_target
            self.data.ctrl[self._finger_actuator_ids[1]] = finger_target

            with self._sim_lock:
                for _ in range(self._substeps):
                    mujoco.mj_step(self.model, self.data)
                self._auto_reset()
        except Exception as e:
            logger.warning(f"Error stepping sim: {e}")

    # --------------------------------------------------------------------- #
    # Rendering
    # --------------------------------------------------------------------- #

    def _ensure_renderer(self) -> None:
        """Create the renderer if it doesn't exist yet (must be called from the obs thread)."""
        if self._renderer is None:
            # Default to EGL on Linux for headless offscreen rendering.
            if sys.platform == "linux" and "MUJOCO_GL" not in os.environ:
                os.environ["MUJOCO_GL"] = "egl"
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.config.render_height,
                width=self.config.render_width,
            )

    def _render_camera(self, camera_name: str) -> np.ndarray:
        """Render a named camera, return (H, W, 3) uint8."""
        self._ensure_renderer()
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    # --------------------------------------------------------------------- #
    # Observation loop
    # --------------------------------------------------------------------- #

    def _observations_loop(self) -> None:
        """Background loop: publish joint positions and camera frames."""
        loop_period = 1.0 / self.config.obs_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._sim_lock:
                    mujoco.mj_forward(self.model, self.data)

                    # Joint positions
                    arm_qpos = self.data.qpos[self._arm_qpos_ids]
                    finger_qpos = self.data.qpos[self._finger_qpos_ids]

                    # Cameras
                    above_frame = self._render_camera("camera_above")
                    wrist_frame = self._render_camera("camera_wrist")

                    # Scene state
                    cube_pos = self._get_cube_pos()

                    # Respawn if cube stuck — check displacement since last reset
                    if self._cube_pos_at_check is not None:
                        elapsed = time.time() - self._cube_check_time
                        if elapsed > self._cube_still_timeout:
                            dist = np.linalg.norm(cube_pos - self._cube_pos_at_check)
                            if dist < self._cube_still_thresh:
                                logger.info("Cube still for %.0fs — respawning", elapsed)
                                self._randomise_cube()
                                cube_pos = self._get_cube_pos()
                            # Reset the check window either way
                            self._cube_pos_at_check = cube_pos.copy()
                            self._cube_check_time = time.time()
                    else:
                        self._cube_pos_at_check = cube_pos.copy()

                # Publish joint positions
                joint_data = {f"joint_{i}": float(arm_qpos[i]) for i in range(7)}
                joint_data["gripper"] = float((finger_qpos[0] + finger_qpos[1]) / 2)
                self._joint_positions.log_ts(joint_data)

                # Publish scene state
                self._scene_state.log_ts({
                    "cube_x": float(cube_pos[0]),
                    "cube_y": float(cube_pos[1]),
                    "cube_z": float(cube_pos[2]),
                    "goal_x": float(self._goal_pos[0]),
                    "goal_y": float(self._goal_pos[1]),
                    "goal_z": float(self._goal_pos[2]),
                })

                # Publish camera frames
                self._cam_above.log_frame(above_frame)
                self._cam_wrist.log_frame(wrist_frame)

            except Exception as e:
                logger.warning(f"Error publishing observations: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # --------------------------------------------------------------------- #
    # Lifecycle
    # --------------------------------------------------------------------- #

    def start(self) -> None:
        """Start observation streaming and return immediately."""
        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop, daemon=True, name="mujoco_obs",
        )
        self._obs_thread.start()
        logger.info(f"MuJoCo sim robot streaming at {self.config.obs_hz} Hz")

    def run(self) -> None:
        """Start and block until interrupted."""
        run_until_stopped(self, stop_event=self._stop_event)

    def run_with_viewer(self) -> None:
        """Start streaming and open the MuJoCo viewer on the main thread.

        Camera rendering is disabled in GUI mode to avoid GL context
        conflicts between GLFW (viewer) and EGL (offscreen renderer).
        """
        import mujoco.viewer
        # Create viewer BEFORE starting background threads so the GL
        # context initialises without contention on model/data.
        viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.start()
        try:
            while viewer.is_running() and not self._stop_event.is_set():
                with self._sim_lock:
                    viewer.sync()
                time.sleep(1.0 / self.config.obs_hz)
        except KeyboardInterrupt:
            pass
        finally:
            viewer.close()
            self.shutdown()

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down MuJoCo sim robot...")
        self._stop_event.set()
        if self._obs_thread is not None and self._obs_thread.is_alive():
            self._obs_thread.join(timeout=2.0)
        self.robot.close()
        if self._renderer is not None:
            self._renderer.close()
        logger.info("MuJoCo sim robot shut down")
