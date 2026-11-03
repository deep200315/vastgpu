"""The onstart script: a watchdog that destroys the instance after max_hours.

vast.ai has no auto-destroy flag (VASTAI.md). Inside every instance it sets CONTAINER_ID (the
instance id) and CONTAINER_API_KEY (a per-instance key for API calls), and shows
`vastai destroy instance $CONTAINER_ID` run from inside (docs.vast.ai/guides/instances/
docker-environment, "Predefined Variables" and "Using the CLI from Inside an Instance").

The watchdog sends the request that CLI sends, with curl: `DELETE
https://console.vast.ai/api/v0/instances/<id>/`, header `Authorization: Bearer <key>`, JSON body
{} (vastai 1.10.0 api/instances.py:309-317, api/client.py:19 and 165). It needs only curl, which
it installs with apt-get when the image lacks it: until 0.7.0 it installed python3, a venv and
`pip install vastai` first, and on a slow host (2026-11-03, an RTX 4090 in Turkiye) that did not
finish within the 600 s arm timeout. It arms only once curl has reached the API (any HTTP
answer proves network and TLS), logs each step with a timestamp, and never prints the key.
After the deadline it retries the destroy every 5 minutes; a successful destroy ends the
container and the loop with it. vast.ai limits onstart to 4048 characters ("Key Quirks").
"""

from datetime import datetime

LOG_PATH = "/var/log/vastgpu-watchdog.log"
ONSTART_LIMIT = 4048
API = "https://console.vast.ai/api/v0"

_TEMPLATE = """#!/bin/bash
# vastgpu watchdog for {label}: destroys this instance {seconds} s after it arms.
cat > /root/vastgpu-watchdog.sh <<'EOF'
set -u
log() {{ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) vastgpu-watchdog $*"; }}
log "starting: label={label} max_hours={max_hours} seconds={seconds}"
if [ -z "${{CONTAINER_ID:-}}" ] || [ -z "${{CONTAINER_API_KEY:-}}" ]; then
  log "NOT ARMED: CONTAINER_ID or CONTAINER_API_KEY is not set"; exit 1
fi
URL="{api}/instances/$CONTAINER_ID/"
if ! command -v curl >/dev/null; then
  log "no curl: apt-get install curl ca-certificates"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q && apt-get install -y -q --no-install-recommends curl ca-certificates
  log "apt-get exit $?"
fi
if ! command -v curl >/dev/null; then log "NOT ARMED: no curl"; exit 1; fi
CODE=$(curl -s -m 30 -o /dev/null -w '%{{http_code}}' \\
  -H "Authorization: Bearer $CONTAINER_API_KEY" "$URL")
log "API check: HTTP $CODE from $(command -v curl)"
if [ "$CODE" = 000 ]; then log "NOT ARMED: curl cannot reach {api}"; exit 1; fi
DEADLINE=$(( $(date +%s) + {seconds} ))
UTC_DEADLINE=$(date -u -d "@$DEADLINE" +%Y-%m-%dT%H:%M:%SZ)
log "armed instance=$CONTAINER_ID deadline_utc=$UTC_DEADLINE sleep_seconds={seconds}"
sleep {seconds}
while true; do
  log "deadline reached: destroying instance $CONTAINER_ID"
  curl -s -m 60 -o /dev/null -w 'HTTP %{{http_code}}\\n' -X DELETE \\
    -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" \\
    -d '{{}}' "$URL"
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
        api=API,
        log_path=LOG_PATH,
    )
    if len(script) > ONSTART_LIMIT:
        raise ValueError(f"onstart script is {len(script)} chars; vast.ai allows {ONSTART_LIMIT}")
    return script


ARMED, WAITING, NOT_ARMED = "armed", "waiting", "not-armed"


def armed_probe(max_hours: float) -> str:
    """Remote command that prints armed, not-armed (the watchdog gave up) or waiting."""
    pattern = f"vastgpu-watchdog armed .* sleep_seconds={deadline_seconds(max_hours)}$"
    return (
        f"if grep -qE '{pattern}' {LOG_PATH} 2>/dev/null; then echo {ARMED}; "
        f"elif grep -q 'vastgpu-watchdog NOT ARMED' {LOG_PATH} 2>/dev/null; "
        f"then echo {NOT_ARMED}; else echo {WAITING}; fi"
    )


DEADLINE_KEY = "deadline_utc="


def deadline_probe() -> str:
    """Remote command that prints the armed watchdog's `deadline_utc=<UTC ISO time>`."""
    return f"grep -oE '{DEADLINE_KEY}[0-9TZ:-]+' {LOG_PATH} | tail -n 1"


def parse_deadline(out: str) -> datetime | None:
    """The deadline deadline_probe printed, or None when it printed nothing usable."""
    text = out.strip()
    if not text.startswith(DEADLINE_KEY):
        return None
    try:
        when = datetime.fromisoformat(text.removeprefix(DEADLINE_KEY))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def diagnostics_command() -> str:
    """What `up` copies into the local log before destroying an instance that failed to arm."""
    return (
        f"echo '== {LOG_PATH} (last 200 lines)'; tail -n 200 {LOG_PATH} 2>&1; "
        "echo '== disk'; df -h 2>&1; "
        "echo '== tools'; for t in curl wget python3 apt-get; do "
        'printf "%s: " "$t"; command -v "$t" || echo missing; done; '
        "echo '== uptime'; uptime 2>&1"
    )
