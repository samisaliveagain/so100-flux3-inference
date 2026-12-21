"""Trossen WidowX AI arm driver.

Thin wrapper around the trossen_arm SDK. No Repoch or lerobot dependencies.
"""

import logging
import math
from dataclasses import dataclass, field

import trossen_arm

logger = logging.getLogger(__name__)

JOINT_NAMES = [
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "left_carriage_joint",
]
SERIES_NAMES = [f"{m}.pos" for m in JOINT_NAMES]
STAGED_POSITIONS = [0, math.pi / 3, math.pi / 6, math.pi / 5, 0, 0, 0]
SLEEP_POSITIONS = [0.0] * len(JOINT_NAMES)


@dataclass
class PIDGains:
    """PID gains. Fields left as None keep SDK defaults."""

    kp: float | None = None
    ki: float | None = None
    kd: float | None = None
    imax: float | None = None

    def has_overrides(self) -> bool:
        return any(v is not None for v in (self.kp, self.ki, self.kd, self.imax))


@dataclass
class TrossenConfig:
    ip: str = "192.168.1.100"
    min_time_to_move: float = 0.1

    # PID overrides (None = keep SDK defaults)
    arm_position_pid: PIDGains = field(default_factory=PIDGains)
    arm_velocity_pid: PIDGains = field(default_factory=PIDGains)
    gripper_position_pid: PIDGains = field(default_factory=PIDGains)
    gripper_velocity_pid: PIDGains = field(default_factory=PIDGains)

    # Joint limit overrides (None = keep SDK defaults)
    arm_velocity_max: float | None = None
    gripper_velocity_max: float | None = None
    arm_effort_max: float | None = None
    gripper_effort_max: float | None = None


class TrossenDriver:
    """Wraps trossen_arm.TrossenArmDriver for follower or leader mode.

    Not thread-safe — callers must synchronise access.
    """

    def __init__(self, config: TrossenConfig, mode: str = "follower"):
        if mode not in ("follower", "leader"):
            raise ValueError(f"mode must be 'follower' or 'leader', got {mode!r}")
        self.config = config
        self._mode = mode
        self._driver = trossen_arm.TrossenArmDriver()

    def connect(self) -> None:
        """Configure the arm, apply tuning, move to staged position."""
        ee = (
            trossen_arm.StandardEndEffector.wxai_v0_follower
            if self._mode == "follower"
            else trossen_arm.StandardEndEffector.wxai_v0_leader
        )
        self._driver.configure(
            model=trossen_arm.Model.wxai_v0,
            end_effector=ee,
            serv_ip=self.config.ip,
            clear_error=True,
        )

        self._apply_motor_parameters()
        self._apply_joint_limits()

        if self._mode == "follower":
            self._driver.set_all_modes(trossen_arm.Mode.position)
            self._driver.set_all_positions(STAGED_POSITIONS, goal_time=2.0, blocking=True)
        else:
            # Move to staged first in position mode, then switch to gravity comp
            self._driver.set_all_modes(trossen_arm.Mode.position)
            self._driver.set_all_positions(STAGED_POSITIONS, goal_time=2.0, blocking=True)
            self._driver.set_all_modes(trossen_arm.Mode.external_effort)
            self._driver.set_all_external_efforts(
                [0.0] * len(JOINT_NAMES), goal_time=0.0, blocking=True,
            )

        logger.info(f"Trossen arm connected ({self._mode}) at {self.config.ip}")

    def get_positions(self) -> dict[str, float]:
        """Read current joint positions as {series_name: value}."""
        positions = self._driver.get_robot_output().joint.all.positions
        return dict(zip(SERIES_NAMES, positions, strict=True))

    def set_positions(self, positions: dict[str, float]) -> None:
        """Command joint positions. positions is {series_name: value}."""
        goal = [positions[s] for s in SERIES_NAMES]
        self._driver.set_all_positions(
            goal,
            goal_time=self.config.min_time_to_move,
            blocking=False,
        )

    def disconnect(self) -> None:
        """Move to staged, then sleep, then cleanup."""
        try:
            self._driver.set_all_modes(trossen_arm.Mode.position)
            self._driver.set_all_positions(STAGED_POSITIONS, goal_time=2.0, blocking=True)
            self._driver.set_all_positions(SLEEP_POSITIONS, goal_time=2.0, blocking=True)
        except Exception as e:
            logger.warning(f"Error during shutdown positioning: {e}")
        self._driver.cleanup()
        logger.info(f"Trossen arm disconnected ({self._mode})")

    # --- Motor parameter / joint limit overrides ---

    @staticmethod
    def _merge_pid(sdk_pid, overrides: PIDGains) -> None:
        if overrides.kp is not None:
            sdk_pid.kp = overrides.kp
        if overrides.ki is not None:
            sdk_pid.ki = overrides.ki
        if overrides.kd is not None:
            sdk_pid.kd = overrides.kd
        if overrides.imax is not None:
            sdk_pid.imax = overrides.imax

    def _apply_motor_parameters(self) -> None:
        cfg = self.config
        has_overrides = any([
            cfg.arm_position_pid.has_overrides(), cfg.arm_velocity_pid.has_overrides(),
            cfg.gripper_position_pid.has_overrides(), cfg.gripper_velocity_pid.has_overrides(),
        ])
        if not has_overrides:
            return

        params = self._driver.get_motor_parameters()
        num_joints = len(params)

        for i, joint_params in enumerate(params):
            is_gripper = (i == num_joints - 1)
            pos_pid = cfg.gripper_position_pid if is_gripper else cfg.arm_position_pid
            vel_pid = cfg.gripper_velocity_pid if is_gripper else cfg.arm_velocity_pid

            for _mode, motor_param in joint_params.items():
                if pos_pid.has_overrides():
                    self._merge_pid(motor_param.position, pos_pid)
                if vel_pid.has_overrides():
                    self._merge_pid(motor_param.velocity, vel_pid)

        self._driver.set_motor_parameters(params)
        logger.info("Applied motor parameter overrides")

    def _apply_joint_limits(self) -> None:
        cfg = self.config
        has_overrides = any([
            cfg.arm_velocity_max is not None, cfg.gripper_velocity_max is not None,
            cfg.arm_effort_max is not None, cfg.gripper_effort_max is not None,
        ])
        if not has_overrides:
            return

        limits = self._driver.get_joint_limits()
        num_joints = len(limits)

        for i, limit in enumerate(limits):
            is_gripper = (i == num_joints - 1)
            if is_gripper:
                if cfg.gripper_velocity_max is not None:
                    limit.velocity_max = cfg.gripper_velocity_max
                if cfg.gripper_effort_max is not None:
                    limit.effort_max = cfg.gripper_effort_max
            else:
                if cfg.arm_velocity_max is not None:
                    limit.velocity_max = cfg.arm_velocity_max
                if cfg.arm_effort_max is not None:
                    limit.effort_max = cfg.arm_effort_max

        self._driver.set_joint_limits(limits)
        logger.info("Applied joint limit overrides")
