"""The onstart script: a watchdog that destroys the instance after max_hours.

vast.ai has no auto-destroy flag (VASTAI.md). Inside every instance it sets CONTAINER_ID (the
instance id) and CONTAINER_API_KEY (a per-instance key for CLI calls), and shows
`vastai destroy instance $CONTAINER_ID` run from inside (docs.vast.ai/guides/instances/
docker-environment, "Predefined Variables" and "Using the CLI from Inside an Instance").
The CLI reads its key from VAST_API_KEY (vastai 1.10.0 cli/main.py:154).

The script never prints the key. It installs a pinned vastai into its own venv with apt-get
(Ubuntu 24.04 blocks system-wide pip, PEP 668), so it does not depend on what the image ships.
After the deadline it retries destroy every 5 minutes; a successful destroy ends the container
and the loop with it. vast.ai limits onstart to 4048 characters (API docs, "Key Quirks").
"""

from vastgpu.core.vastai import CONFIRMED_VERSION

LOG_PATH = "/var/log/vastgpu-watchdog.log"
ONSTART_LIMIT = 4048

_TEMPLATE = """#!/bin/bash
# vastgpu watchdog for {label}: destroys this instance {seconds} s after it arms.
cat > /root/vastgpu-watchdog.sh <<'EOF'
set -u
log() {{ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) vastgpu-watchdog $*"; }}
log "starting: label={label} max_hours={max_hours} seconds={seconds}"
if [ -z "${{CONTAINER_ID:-}}" ] || [ -z "${{CONTAINER_API_KEY:-}}" ]; then
  log "NOT ARMED: CONTAINER_ID or CONTAINER_API_KEY is not set"; exit 1
fi
CLI=/opt/vastgpu-cli/bin/vastai
if [ ! -x "$CLI" ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq python3 python3-venv ca-certificates \\
    && python3 -m venv /opt/vastgpu-cli \\
    && /opt/vastgpu-cli/bin/pip install -q "vastai=={vastai_version}"
fi
if ! "$CLI" --version; then log "NOT ARMED: could not install vastai {vastai_version}"; exit 1; fi
DEADLINE=$(( $(date +%s) + {seconds} ))
UTC_DEADLINE=$(date -u -d "@$DEADLINE" +%Y-%m-%dT%H:%M:%SZ)
log "armed instance=$CONTAINER_ID deadline_utc=$UTC_DEADLINE sleep_seconds={seconds}"
sleep {seconds}
while true; do
  log "deadline reached: destroying instance $CONTAINER_ID"
  VAST_API_KEY="$CONTAINER_API_KEY" "$CLI" destroy instance "$CONTAINER_ID" -y --raw
  sleep 300
done
EOF
nohup bash /root/vastgpu-watchdog.sh >> {log_path} 2>&1 &
"""


def deadline_seconds(max_hours: float) -> int:
    return round(max_hours * 3600)


def render(label: str, max_hours: float) -> str:
    script = _TEMPLATE.format(
        label=label,
        max_hours=f"{max_hours:g}",
        seconds=deadline_seconds(max_hours),
        vastai_version=CONFIRMED_VERSION,
        log_path=LOG_PATH,
    )
    if len(script) > ONSTART_LIMIT:
        raise ValueError(f"onstart script is {len(script)} chars; vast.ai allows {ONSTART_LIMIT}")
    return script


def armed_probe(max_hours: float) -> str:
    """Remote command that succeeds only once the watchdog logged its armed line."""
    pattern = f"vastgpu-watchdog armed .* sleep_seconds={deadline_seconds(max_hours)}$"
    return f"grep -qE '{pattern}' {LOG_PATH}"
