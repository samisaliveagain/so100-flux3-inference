"""Wire inference controller <-> SO101 follower over P2P. Blocks until Ctrl+C."""

import argparse
import signal

from repoch_client import Repoch


def main():
    parser = argparse.ArgumentParser(
        description="Connect inference controller to SO101 follower",
    )
    parser.add_argument("--inference-name", default="so101_inference")
    parser.add_argument("--robot-name", default="so101")
    parser.add_argument("--cameras", default="wrist",
                        help="Comma-separated camera names to connect")
    parser.add_argument("--chunks", action="store_true",
                        help="Send whole action chunks for the robot to play, instead of one "
                        "action per step, and the robot's issued commands back. FLUX 3 needs it")
    args = parser.parse_args()

    repoch = Repoch()

    # Robot observations -> inference
    repoch.p2p.connect(
        f"{args.robot_name}/joint_positions",
        f"{args.inference_name}/joint_positions",
    )

    # Robot cameras -> inference
    for cam_name in args.cameras.split(","):
        cam_name = cam_name.strip()
        if cam_name:
            stream_name = f"camera_{cam_name}"
            repoch.p2p.connect(
                f"{args.robot_name}/{stream_name}",
                f"{args.inference_name}/{stream_name}",
            )

    # Issued commands -> inference, for the policies that take them
    if args.chunks:
        repoch.p2p.connect(
            f"{args.robot_name}/issued_actions",
            f"{args.inference_name}/issued_actions",
        )

    # Inference actions -> robot
    actions = "action_chunk" if args.chunks else "actions"
    repoch.p2p.connect(
        f"{args.inference_name}/{actions}",
        f"{args.robot_name}/{actions}",
    )

    print("Connecting. Ctrl+C to disconnect.")

    try:
        signal.pause()
    except KeyboardInterrupt:
        pass

    # Wait for it: exiting first drops the request, and the arm keeps following the policy.
    if repoch.p2p.disconnect(args.inference_name, args.robot_name, timeout=5):
        print("Disconnected.")
    else:
        print("NOT disconnected: the arm may still be following. Stop the inference controller.")


if __name__ == "__main__":
    main()
