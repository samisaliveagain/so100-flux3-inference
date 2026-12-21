"""
Minimal Dynamixel motor bus wrapper using dynamixel_sdk directly.

Supports XL330-M077 motors (Protocol 2.0) for the DK1 leader arm.
"""

import logging
from dataclasses import dataclass

from dynamixel_sdk import (
    GroupSyncRead,
    PacketHandler,
    PortHandler,
    COMM_SUCCESS,
)

logger = logging.getLogger(__name__)

# Dynamixel Protocol 2.0
PROTOCOL_VERSION = 2.0

# XL330-M077 control table (Protocol 2.0, X-series)
CONTROL_TABLE = {
    "Return_Delay_Time": (9, 1),
    "Operating_Mode": (11, 1),
    "Current_Limit": (38, 2),
    "Torque_Enable": (64, 1),
    "Goal_Position": (116, 4),
    "Present_Position": (132, 4),
}

# Operating modes
OPERATING_MODE_CURRENT_POSITION = 5


@dataclass
class DynamixelMotor:
    """A single Dynamixel motor on the bus."""
    name: str
    motor_id: int


class DynamixelBus:
    """
    Minimal Dynamixel motor bus for reading positions and writing registers.
    """

    def __init__(self, port: str, motors: list[DynamixelMotor], baudrate: int = 57600):
        self.port = port
        self.baudrate = baudrate
        self.motors = {m.name: m for m in motors}
        self._port_handler = PortHandler(port)
        self._packet_handler = PacketHandler(PROTOCOL_VERSION)
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        """Open serial port and ping all motors."""
        if self._connected:
            raise RuntimeError("Already connected")

        if not self._port_handler.openPort():
            raise ConnectionError(f"Failed to open port {self.port}")

        if not self._port_handler.setBaudRate(self.baudrate):
            self._port_handler.closePort()
            raise ConnectionError(f"Failed to set baud rate {self.baudrate}")

        # Ping each motor to verify it's present
        for motor in self.motors.values():
            model_number, result, error = self._packet_handler.ping(
                self._port_handler, motor.motor_id
            )
            if result != COMM_SUCCESS:
                self._port_handler.closePort()
                raise ConnectionError(
                    f"Failed to ping motor '{motor.name}' (ID {motor.motor_id}): "
                    f"{self._packet_handler.getTxRxResult(result)}"
                )
            logger.info(f"Motor '{motor.name}' (ID {motor.motor_id}) found, model {model_number}")

        self._connected = True

        # Reduce return delay for faster communication
        for motor in self.motors.values():
            self.write(motor.name, "Return_Delay_Time", 0)

        logger.info(f"Connected to {len(self.motors)} motors on {self.port}")

    def disconnect(self) -> None:
        """Close serial port."""
        if not self._connected:
            return
        self._port_handler.closePort()
        self._connected = False
        logger.info(f"Disconnected from {self.port}")

    def write(self, motor_name: str, register: str, value: int) -> None:
        """Write a value to a single motor's register."""
        if not self._connected:
            raise RuntimeError("Not connected")

        motor = self.motors[motor_name]
        addr, size = CONTROL_TABLE[register]

        # Encode signed values as unsigned for Dynamixel protocol
        if value < 0:
            if size == 1:
                value = value & 0xFF
            elif size == 2:
                value = value & 0xFFFF
            elif size == 4:
                value = value & 0xFFFFFFFF

        if size == 1:
            result, error = self._packet_handler.write1ByteTxRx(
                self._port_handler, motor.motor_id, addr, value
            )
        elif size == 2:
            result, error = self._packet_handler.write2ByteTxRx(
                self._port_handler, motor.motor_id, addr, value
            )
        elif size == 4:
            result, error = self._packet_handler.write4ByteTxRx(
                self._port_handler, motor.motor_id, addr, value
            )
        else:
            raise ValueError(f"Unsupported register size: {size}")

        if result != COMM_SUCCESS:
            raise RuntimeError(
                f"Failed to write {register}={value} to '{motor_name}': "
                f"{self._packet_handler.getTxRxResult(result)}"
            )

    def disable_torque(self, motor_name: str | None = None) -> None:
        """Disable torque on one or all motors."""
        targets = [motor_name] if motor_name else list(self.motors.keys())
        for name in targets:
            self.write(name, "Torque_Enable", 0)

    def enable_torque(self, motor_name: str) -> None:
        """Enable torque on a motor."""
        self.write(motor_name, "Torque_Enable", 1)

    def sync_read_positions(self) -> dict[str, int]:
        """Read Present_Position from all motors simultaneously.

        Returns:
            Dict mapping motor name to raw position value (0-4095).
        """
        if not self._connected:
            raise RuntimeError("Not connected")

        addr, size = CONTROL_TABLE["Present_Position"]
        sync_read = GroupSyncRead(self._port_handler, self._packet_handler, addr, size)

        for motor in self.motors.values():
            if not sync_read.addParam(motor.motor_id):
                raise RuntimeError(f"Failed to add motor '{motor.name}' to sync read")

        result = sync_read.txRxPacket()
        if result != COMM_SUCCESS:
            raise RuntimeError(
                f"Sync read failed: {self._packet_handler.getTxRxResult(result)}"
            )

        positions = {}
        for motor in self.motors.values():
            if not sync_read.isAvailable(motor.motor_id, addr, size):
                raise RuntimeError(f"No data available for motor '{motor.name}'")
            raw = sync_read.getData(motor.motor_id, addr, size)
            # Decode as signed 32-bit
            if raw > 0x7FFFFFFF:
                raw -= 0x100000000
            positions[motor.name] = raw

        sync_read.clearParam()
        return positions
