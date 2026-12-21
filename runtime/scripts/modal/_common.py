"""Shared Modal image + entrypoint plumbing for scripts/modal.

Centralised so layer caches are reused across modal apps and the Headscale
plumbing is implemented once. The CLI entrypoints (``inference.py``,
``replay.py``) compose this with their own ``modal.App`` + remote function
declaration so they can attach app-specific options like GPU class, region,
or persistent volumes.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

# These paths are only resolved when Modal builds the image locally. Inside
# the container the script lives at /root/<entry>.py with no repo around it
# — image build already happened, so add_local_dir() calls become no-op
# cache lookups, but Path resolution would still raise IndexError without
# this guard.
if modal.is_local():
    from importlib.metadata import version

    COOKBOOK_SRC = HERE.parents[1]
    CLIENT_PINS = f"repoch-client=={version('repoch-client')} repoch-zenoh=={version('repoch-zenoh')}"
else:
    COOKBOOK_SRC = HERE
    CLIENT_PINS = ""

# The client and its patched zenoh transport come from the Repoch index at the versions
# installed locally, so the image runs what the cookbook was locked against.
INDEX = "https://__token__:$REPOCH__API_KEY@app.repoch.com/api/pypi/simple/"
INDEX_SECRET = modal.Secret.from_name("repoch-prod-api", required_keys=["REPOCH__API_KEY"])


def build_image() -> modal.Image:
    """Image used by all cookbook Modal apps.

    Installs repoch-cookbook with ``--no-deps`` (its hardware SDKs, sims and UI aren't
    wanted in the container) plus lerobot — all the inference and replay controllers need.
    """
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "curl",
            "git",
            "ffmpeg",
            "libgl1",
            "libglib2.0-0",
            "iproute2",
        )
        .run_commands("curl -fsSL https://tailscale.com/install.sh | sh")
        .uv_pip_install(
            "lerobot[feetech]==0.4.4",
            "PySocks==1.7.1",
        )
        .run_commands(
            f'uv pip install --system --extra-index-url "{INDEX}" {CLIENT_PINS}',
            secrets=[INDEX_SECRET],
        )
        .add_local_dir(
            str(COOKBOOK_SRC), "/opt/repoch-cookbook", copy=True, ignore=[".venv", "uv.lock"]
        )
        # --no-deps: repoch-client is installed from the index above and brings numpy and
        # opencv; the cookbook's hardware SDKs / UI deps aren't wanted here.
        .run_commands("uv pip install --system --no-deps /opt/repoch-cookbook")
        .add_local_file(str(HERE / "entrypoint.sh"), "/root/entrypoint.sh", copy=True)
        # Bake the helpers themselves into the image so the remote function
        # body can ``from _common import run_python_module`` without relying
        # on Modal's source auto-detection.
        .add_local_file(str(HERE / "_common.py"), "/root/_common.py", copy=True)
        .run_commands("chmod +x /root/entrypoint.sh")
        .entrypoint(["/root/entrypoint.sh"])
    )


def headscale_secrets() -> list[modal.Secret]:
    """Secrets required to join the Headscale tailnet and reach the Repoch server."""
    return [
        modal.Secret.from_name(
            "repoch-headscale",
            required_keys=["TAILSCALE_AUTHKEY", "HEADSCALE_LOGIN_SERVER"],
        ),
        modal.Secret.from_name(
            "repoch-server",
            required_keys=["REPOCH__SERVER_HOST"],
        ),
    ]


def modal_region() -> str:
    """Modal region for cookbook apps. Override with ``MODAL_REGION``."""
    return os.environ.get("MODAL_REGION", "eu-west")


def run_python_module(module: str, argv: list[str]) -> None:
    """Re-derive the Tailscale IP and ``exec`` the given module via subprocess.

    Modal's supervisor does not preserve env vars exported by the image
    entrypoint (``entrypoint.sh``), so we read ``tailscale ip -4`` here and
    inject the discovered address into the child process explicitly.
    Without this, the P2P beacon advertises Modal's private eth0 address
    (e.g. 172.20.x.x) and peers cannot connect.
    """
    import subprocess
    import sys

    lines = (
        subprocess.check_output(
            ["tailscale", "ip", "-4"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    ts_ip = lines[0] if lines else ""
    if not ts_ip:
        raise RuntimeError(
            "tailscale ip -4 returned no address — entrypoint.sh probably "
            "failed to bring the tailnet up. Check Modal logs."
        )
    print(f"Tailscale IPv4 (re-derived): {ts_ip}", flush=True)

    env = {
        **os.environ,
        "REPOCH__P2P__ADVERTISE_ADDRESS": ts_ip,
        "REPOCH__P2P__ZMQ_BIND_ADDRESS": "tcp://0.0.0.0",
        # Modal containers run Tailscale in userspace mode — there is no
        # kernel route to peer tailnet IPs. Outbound ZMQ destination-channel
        # connections must traverse the local SOCKS5 proxy that tailscaled
        # exposes (configured in entrypoint.sh on localhost:1080).
        "REPOCH__P2P__SOCKS_PROXY": "localhost:1080",
    }

    print(f"Launching: python -m {module} {' '.join(argv)}", flush=True)
    subprocess.run(
        [sys.executable, "-m", module, *argv],
        env=env,
        check=True,
    )
