"""Single-process SO101 teleop: leader + follower + connect."""

import argparse
import signal

from repoch_client import Repoch

from repoch_cookbook.controllers.so101.leader import SO101Leader, SO101LeaderConfig
from repoch_cookbook.robots.so101.follower import SO101Follower, SO101FollowerConfig
from repoch_cookbook.utils import parse_cameras, setup_logging


def main():
    parser = argparse.ArgumentParser(description="SO101 Teleop — single process")
    parser.add_argument("--leader-port", required=True, help="Leader serial port")
    parser.add_argument("--follower-port", required=True, help="Follower serial port")
    parser.add_argument("--id", required=True, help="Robot ID for lerobot calibration")
    parser.add_argument("--leader-name", default="so101_leader", help="Controller name")
    parser.add_argument("--robot-name", default="so101", help="Robot name")
    parser.add_argument("--cameras", type=str, default="{}", help="Camera config JSON")
    parser.add_argument("--hz", type=float, default=50.0, help="Streaming frequency in Hz")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    follower = SO101Follower(SO101FollowerConfig(
        port=args.follower_port,
        robot_id=args.id,
        robot_name=args.robot_name,
        cameras=parse_cameras(args.cameras),
        stream_hz=args.hz,
    ))
    leader = SO101Leader(SO101LeaderConfig(
        port=args.leader_port,
        robot_id=args.id,
        controller_name=args.leader_name,
        stream_hz=args.hz,
    ))

    repoch = Repoch()

    follower.start()
    leader.start()

    repoch.p2p.connect(f"{args.leader_name}/actions", f"{args.robot_name}/actions")
    print("Teleop active. Ctrl+C to stop.")

    def shutdown(*_):
        repoch.p2p.disconnect(f"{args.leader_name}", f"{args.robot_name}")
        leader.shutdown()
        follower.shutdown()

    signal.signal(signal.SIGTERM, shutdown)

    try:
        signal.pause()
    except KeyboardInterrupt:
        pass

    shutdown()


if __name__ == "__main__":
    main()
