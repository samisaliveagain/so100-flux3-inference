"""
Run SO101 replay locally and wire it to a live SO101 follower over P2P.

Standalone alternative to a Modal-hosted inference controller: streams a
recorded ``actions`` group back to the robot at the original sample rate,
in a loop.

Requires an SO101 follower already running and reachable over P2P (e.g.
``repoch-so101-follower --port /dev/ttyUSB1 --id <robot_id>``).
"""

import argparse
import signal

from repoch_client import Repoch

from repoch_cookbook.controllers.so101.replay import (
    SO101ReplayConfig,
    SO101ReplayController,
)
from repoch_cookbook.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="SO101 Replay — single process")
    parser.add_argument("--session-id", required=True, help="Recording session ID to replay")
    parser.add_argument("--name", default="so101_replay", help="Controller name (P2P namespace)")
    parser.add_argument("--robot-name", default="so101", help="Follower robot name (P2P namespace)")
    parser.add_argument("--group", default="actions", help="Timeseries group to replay")
    parser.add_argument("--no-loop", action="store_true", help="Stop after one playback")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    controller = SO101ReplayController(SO101ReplayConfig(
        recording_session_id=args.session_id,
        controller_name=args.name,
        group_name=args.group,
        loop=not args.no_loop,
    ))

    repoch = Repoch()

    controller.start()

    repoch.p2p.connect(f"{args.name}/actions", f"{args.robot_name}/actions")
    print("Replay active. Ctrl+C to stop.")

    shutdown_done = False

    def shutdown(*_):
        nonlocal shutdown_done
        if shutdown_done:
            return
        shutdown_done = True
        repoch.p2p.disconnect(args.name, args.robot_name)
        controller.shutdown()

    signal.signal(signal.SIGTERM, shutdown)

    try:
        signal.pause()
    except KeyboardInterrupt:
        pass

    shutdown()


if __name__ == "__main__":
    main()
