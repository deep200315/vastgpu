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

A VM gets neither variable (the first VM rental, 2026-11-03, logged "NOT ARMED: CONTAINER_ID or
CONTAINER_API_KEY is not set"; the VM docs say only that environment variables go to
/etc/environment). Its onstart cannot carry its own id either, as onstart is fixed before
create returns the id. So a VM's watchdog waits for vastgpu to write the instance id and the
owner's destroy-only key (WATCHDOG_KEY_FILE) into CRED_DIR over ssh, then arms the same way.
"""

from datetime import datetime
from pathlib import Path

from vastgpu.core.vastai import VastgpuError

LOG_PATH = "/var/log/vastgpu-watchdog.log"
ONSTART_LIMIT = 4048
API = "https://console.vast.ai/api/v0"

# Where vastgpu writes a VM's instance id and watchdog key, readable by root only.
CRED_DIR = "/root/.vastgpu-watchdog"
ID_FILE, KEY_FILE = "instance_id", "api_key"
CRED_WAIT_S = 3600  # how long a VM's watchdog waits for them before giving up

_CONTAINER_CREDENTIALS = """if [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ]; then
  log "NOT ARMED: CONTAINER_ID or CONTAINER_API_KEY is not set"; exit 1
fi"""

# Bash builtins only ($(< file), [, while), as the closed-PATH tests run it.
_VM_CREDENTIALS = """C={cred_dir}
log "VM: waiting for vastgpu to write the instance id and key to $C"
i=0
while [ $i -lt {polls} ] && {{ [ ! -s "$C/{id_file}" ] || [ ! -s "$C/{key_file}" ]; }}; do
  sleep 5; i=$((i + 1))
done
if [ ! -s "$C/{id_file}" ] || [ ! -s "$C/{key_file}" ]; then
  log "NOT ARMED: no instance id and key from vastgpu after {wait_s} s"; exit 1
fi
CONTAINER_ID="$(< "$C/{id_file}")"
CONTAINER_API_KEY="$(< "$C/{key_file}")"
"""

_TEMPLATE = """#!/bin/bash
# vastgpu watchdog for {label}: destroys this instance {seconds} s after it arms.
cat > /root/vastgpu-watchdog.sh <<'EOF'
set -u
log() {{ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) vastgpu-watchdog $*"; }}
log "starting: label={label} max_hours={max_hours} seconds={seconds}"
{credentials}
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


def render(label: str, max_hours: float, *, vm: bool = False, cred_dir: str = CRED_DIR) -> str:
    """The onstart script. A VM's waits for its id and key in cred_dir (tests move it)."""
    credentials = (
        _VM_CREDENTIALS.format(
            cred_dir=cred_dir,
            polls=CRED_WAIT_S // 5,
            wait_s=CRED_WAIT_S,
            id_file=ID_FILE,
            key_file=KEY_FILE,
        )
        if vm
        else _CONTAINER_CREDENTIALS
    ).rstrip("\n")
    script = _TEMPLATE.format(
        label=label,
        max_hours=f"{max_hours:g}",
        seconds=deadline_seconds(max_hours),
        api=API,
        log_path=LOG_PATH,
        credentials=credentials,
    )
    if len(script) > ONSTART_LIMIT:
        raise ValueError(f"onstart script is {len(script)} chars; vast.ai allows {ONSTART_LIMIT}")
    return script


def render_none(label: str) -> str:
    """The onstart script of a stage with `watchdog = "mac"`: no watchdog runs inside (the
    VM has no key to destroy itself with); a process on the Mac destroys it (mac_watchdog)."""
    return (
        f"#!/bin/bash\n# vastgpu: {label} has no watchdog inside; vastgpu's Mac watchdog "
        f"destroys it.\n"
    )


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


# The owner's own key for VM watchdogs, in $VASTGPU_HOME. vastgpu reads it only to hand it to a
# VM over ssh; it never creates it, prints it or writes it anywhere else.
WATCHDOG_KEY_FILE = "watchdog_api_key"
# Destroy only: docs.vast.ai/cli/permissions lists endpoints inside a category, each with
# constraints ("Constrained Key for a Specific Instance": api.instance.show, .destroy,
# .reboot; operators eq, gte, lte; read 2026-11-03). Ids are unknown before rent, so the
# constraint is every id. Stopping is left out: the watchdog only destroys, and no endpoint
# name for stop (Manage Instance) is documented.
WATCHDOG_KEY_PERMISSIONS = (
    '{"api": {"instance_write": {"api.instance.destroy": {"constraints": {"id": {"gte": 1}}}}}}'
)


def key_instructions(path: Path) -> str:
    """The owner's one-time commands, for their own terminal."""
    perms = "/tmp/vastgpu-watchdog-permissions.json"
    extract = (
        "python3 -c 'import ast, sys; out = sys.stdin.read(); "
        'print(ast.literal_eval(out.split("api-key created ", 1)[1])["key"])\''
    )
    return (
        f"a VM stage's watchdog needs a vast.ai API key that can only destroy instances, in "
        f"{path} (vast.ai gives a VM no CONTAINER_API_KEY). Create it once, in your own "
        f"terminal:\n"
        f"  echo '{WATCHDOG_KEY_PERMISSIONS}' > {perms}\n"
        f"  (umask 077; mkdir -p {path.parent}; vastai create api-key --name vastgpu-watchdog "
        f"--permission_file {perms} | {extract} > {path})\n"
        f"  chmod 600 {path}\n"
        f"The key goes straight into the file; `vastai show api-keys` lists it by name."
    )


def read_key(path: Path) -> bytes:
    """The watchdog key, after checking the file; errors never include its contents."""
    if not path.is_file():
        raise VastgpuError(key_instructions(path))
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        raise VastgpuError(f"{path} is readable by others (mode {mode:o}): chmod 600 {path}")
    key = path.read_bytes().strip()
    if not key or any(c in key for c in b" \t\r\n"):
        raise VastgpuError(
            f"{path} must hold the key alone, on one line; recreate it:\n" + key_instructions(path)
        )
    return key
