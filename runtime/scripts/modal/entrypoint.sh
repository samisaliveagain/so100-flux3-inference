#!/bin/sh
# Modal container entrypoint: join the Headscale-managed tailnet, then exec
# the supplied command. Adapted from
# https://github.com/modal-labs/modal-examples/blob/main/10_integrations/tailscale/entrypoint.sh
#
# Required env (provided via Modal secrets):
#   TAILSCALE_AUTHKEY        — pre-auth key minted by `headscale preauthkeys create`
#   HEADSCALE_LOGIN_SERVER   — URL of the Headscale control server (e.g. https://headscale.example.com)
#
# After login this script exports:
#   HTTP(S)_PROXY / ALL_PROXY      — the local SOCKS5 proxy from tailscaled
#   REPOCH__P2P__SOCKS_PROXY       — same proxy for the zenoh forwarder shim
#   REPOCH__P2P__ZENOH__MODE       — client (NAT'd containers must dial out)

set -e

if [ -z "${TAILSCALE_AUTHKEY:-}" ] || [ -z "${HEADSCALE_LOGIN_SERVER:-}" ]; then
    echo "TAILSCALE_AUTHKEY and HEADSCALE_LOGIN_SERVER must be set." >&2
    exit 1
fi

tailscaled --tun=userspace-networking \
           --socks5-server=localhost:1080 \
           --outbound-http-proxy-listen=localhost:1080 &

tailscale up \
    --login-server="${HEADSCALE_LOGIN_SERVER}" \
    --authkey="${TAILSCALE_AUTHKEY}" \
    --hostname="modal-${MODAL_TASK_ID:-unknown}"

TS_IP="$(tailscale ip -4 | head -n1)"
echo "Headscale IPv4: ${TS_IP}"

export ALL_PROXY="socks5://localhost:1080/"
# Zenoh links open OS sockets directly and cannot use ALL_PROXY; the client's
# SOCKS5 forwarder shim reads this setting and tunnels zenoh 'connect'
# endpoints through tailscaled's proxy (userspace networking has no kernel
# routes to 100.x). Harmless for the legacy ZMQ transport.
export REPOCH__P2P__SOCKS_PROXY="localhost:1080"
# Modal containers are always NAT'd: zenoh peer mode gossips the container's
# internal locator (unreachable) and expects direct peer↔peer links for data,
# so node↔node traffic dies in a star topology. Client mode routes everything
# through the rendezvous session instead. Multicast scouting is pointless in
# a container network — disable to avoid the scouting-delay startup wait.
export REPOCH__P2P__ZENOH__MODE="client"
export REPOCH__P2P__ZENOH__SCOUTING_MULTICAST="false"
export HTTP_PROXY="http://localhost:1080/"
export HTTPS_PROXY="http://localhost:1080/"
export http_proxy="http://localhost:1080/"
export https_proxy="http://localhost:1080/"
export NO_PROXY="localhost,127.0.0.1"

# Wait until the headnet is reachable. Probe the Headscale server's /health
# endpoint over the SOCKS5 proxy — that is what we genuinely need to be up.
retry=0
while [ "$retry" -lt 15 ]; do
    code=$(curl -x socks5://localhost:1080 -o /dev/null -L -s -w '%{http_code}' \
           "${HEADSCALE_LOGIN_SERVER%/}/health" || true)
    if [ "$code" = "200" ]; then
        echo "Headscale reachable via SOCKS5 proxy."
        break
    fi
    retry=$((retry + 1))
    sleep 1
done

if [ "$retry" -ge 15 ]; then
    echo "Warning: Headscale /health probe never returned 200 — continuing anyway." >&2
fi

exec "$@"
