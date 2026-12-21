"""Wire SO101 leader -> follower over P2P. Blocks until Ctrl+C."""

import argparse
import signal

from repoch_client import Repoch


def main():
    parser = argparse.ArgumentParser(description="Connect SO101 leader to follower")
    parser.add_argument("--leader-name", default="so101_leader")
    parser.add_argument("--robot-name", default="so101")
    args = parser.parse_args()

    repoch = Repoch()

    repoch.p2p.connect(f"{args.leader_name}/actions", f"{args.robot_name}/actions")
    print("Connecting. Ctrl+C to disconnect.")

    try:
        signal.pause()
    except KeyboardInterrupt:
        pass

    repoch.p2p.disconnect(args.leader_name, args.robot_name)
    print("Disconnected.")


if __name__ == "__main__":
    main()
