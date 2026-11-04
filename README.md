# vastgpu

A small wrapper around the official `vastai` CLI that the portfolio projects use to rent GPUs on
vast.ai. Each project describes its GPU stages in `gpu/vastai.toml`. `vastgpu` finds an offer,
rents it with a watchdog that destroys it after a deadline, ships committed code, runs the stage
over ssh, brings the results back, destroys the instance, and records what it really cost.

A stage can instead run on Kaggle's free GPUs (`backend = "kaggle"`, through the official
`kaggle` CLI): the code goes up as a private dataset, the stage runs in a private script kernel,
and the output comes back with the hours it used. See "Kaggle stages" below.

A paired stage rents two vast.ai instances as one: a model box that serves on its own loopback
and a runner that reaches it through an ssh tunnel, so several cheap GPUs can stand in for one
expensive one. See "Paired stages" below.

Version 0.12.2 (0.2.0 added VM stages, 0.3.0 the Kaggle backend, 0.3.1 fixed the offer
re-check in `up`, 0.4.0 added Kaggle CPU sessions, extra datasets and kernel sources, 0.4.1 stops
the e2e tests from leaving `vastgpu run-all` processes behind, 0.4.2 runs Kaggle kernels from
the folders Kaggle unpacks uploads into, 0.5.0 rents offers a search did not show and adds
`--cheapest`, 0.6.0 pushes and pulls by streaming tar over ssh instead of `vastai copy`, 0.7.0
arms the watchdog with curl instead of a pip-installed CLI, fails fast on NOT ARMED, and saves
diagnostics before destroying an instance that did not arm, 0.8.0 adds paired stages, gives
every run its watchdog deadline as `VASTGPU_DEADLINE_UTC`, lets `vm = false` keep VM machines
out, and leaves out the `cuda_vers` search terms below 12 that vast.ai answers with nothing,
0.9.0 arms a VM's watchdog with the owner's destroy-only key, since a VM has no
`CONTAINER_API_KEY`, 0.10.0 records what vast.ai really billed, bandwidth and storage included,
prices bandwidth into offers and `--cheapest`, and reads ledgers written by any vastgpu
version, 0.11.0 lets a VM stage be watched from the owner's Mac instead, with `watchdog =
"mac"`, as vast.ai would not create the destroy-only key, 0.11.1 adds `vastgpu sweep`, run
first by every `up` and `run-all`, and an opt-in LaunchAgent that sweeps every 5 minutes, since a
Mac watchdog dies when the Mac restarts, 0.12.0 makes a rental survive a power cut on the Mac:
the run is detached on the instance, and `vastgpu resume` carries a rental on from wherever its
vastgpu stopped, 0.12.1 gives a pair's key to the model box through vast.ai and checks the
runner's way in before anything heavy runs, 0.12.2 pins a VM's ssh host key only once the VM has
booted, as a VM's first boot can change it). A project that leaves `watchdog` out uses the in-instance watchdog, as on
0.10.0; from 0.12.0 every run is detached, and `run-all` on a stage with a rental recorded
resumes it instead of refusing.

## Spend rule (from `../VASTAI.md`)

> Creating an instance is a purchase. Only the owner runs `vastgpu up` / `vastgpu run-all`, or a
> session after the owner said yes in words to a specific offer id, $/hour and max hours. Every
> rental is written to the `vastgpu` ledger with the real `dph` read from the instance, start,
> end and cost; results record that real price instead of a placeholder.

## One-time setup (owner, in your own terminal)

Follow `../VASTAI.md`: install the CLI (`uv tool install vastai`), run `vastai set api-key <key>`,
and register an SSH key with `vastai create ssh-key ~/.ssh/id_ed25519.pub`. Use an ssh-agent for a
passphrase-protected key: vastgpu runs ssh with `BatchMode=yes`, so it never stops at a prompt.

```bash
cd ~/Downloads/nvidia-portfolio/00-vastgpu
make install            # uv sync --python 3.12
make check              # format, lint, types, tests + coverage, secret scan
```

Run it from anywhere without installing it:

```bash
VG="uv run --project $HOME/Downloads/nvidia-portfolio/00-vastgpu vastgpu"
$VG --project ~/Downloads/nvidia-portfolio/02-one-kernel-four-ways check
```

(`uv run --project` picks the vastgpu environment; the second `--project` is vastgpu's own
option, the project directory holding `gpu/vastai.toml`. It defaults to the current directory.)

## Commands

All take `--project <dir>` before the command; every stage command takes `--stage <name>`.

| Command | What it does |
| --- | --- |
| `check [--online]` | `vastai` is on PATH and runs (`vastai --version`); an API key is configured (`VAST_API_KEY` is set or `~/.config/vastai/vast_api_key` exists; the file is never read); `ssh` exists; `gpu/vastai.toml` validates; which watchdog each stage uses, the destroy-only key for the VM stages whose watchdog is inside (named), and `caffeinate` when a stage's is on this Mac. `--online` adds one read-only call (`vastai show instances`) and prints only `key accepted` or `key check failed: HTTP <code>`. |
| `offers --stage S [--limit 10]` | One `vastai search offers` per `gpu_name`, merged, cheapest first: id, gpu, num_gpus, $/h, reliability, CUDA, VM (vms_enabled), location. For a paired stage, each side's list. |
| `up --stage S (--offer ID \| --cheapest) --max-dph X [--max-hours H] --yes` | Rents one instance: the offer given, or with `--cheapest` the cheapest offer that fits the stage and `--max-dph` right now. Details below. |
| `push --stage S` | Refuses a dirty tree (changes or untracked files) in the project or any extra repo, then for each: `git archive --format=tar HEAD` streamed into `ssh ... 'mkdir -p <remote_dir> && tar -xf - -C <remote_dir>'`. The instance needs only `tar`. A failure prints ssh's exit code and stderr. Records the SHAs in the state file. |
| `run --stage S` | `cd <remote_dir> && ( <setup> ) && ( <run> )` with the env below, started detached on the instance (it goes on if this Mac stops; see "Power cuts"), then polled over ssh every `VASTGPU_RUN_POLL_SECONDS` (30) until it ends. New output is printed and appended to `$VASTGPU_HOME/logs/` at each poll. Exits with the remote exit code (1 if the run died without one). |
| `resume --stage S` | Carries on a rental whose vastgpu stopped (a power cut, a closed terminal) from its recorded phase: boot and arm, push, run or re-attach to its run, pull, down, on every exit path as `run-all`. A rental whose instance is gone is closed in the ledger. Sweeps first. See "Power cuts". |
| `pull --stage S` | For each results path, `ssh ... 'cd <remote_dir> && tar -cf - -- <path>'` into a temp file, unpacked into the project with Python's `tarfile` (the `data` filter: no absolute paths, nothing outside the project). A missing path is a warning with ssh's exit code and tar's message. |
| `down --stage S` | `vastai destroy instance <id> -y`, then polls `show instance` until it is gone (a 404 counts as gone), writes the ledger `down` record (end, hours, cost = real dph x hours) and clears the state file. Then, and only then, it stops a Mac watchdog (a failed destroy leaves it watching). For a paired stage, both sides that are recorded, each even if the other fails. |
| `run-all --stage S (--offer ID \| --cheapest) --max-dph X [--max-hours H] --yes` | up, push, run, pull, down; on a stage with a rental recorded already, `resume` instead. down runs on every exit path (a `finally`, plus SIGINT/SIGTERM handlers that unwind cleanly; signals are held off while it destroys, and it retries 3 times). pull runs even if run failed. Exit code is run's, 130 on a signal, or 1 if a step failed. Ends with the ledger line (dph x hours) and then what vast.ai billed (see "Billed cost"). |
| `run-all --stage P --cheapest --model-max-dph X --runner-max-dph Y --max-cost Z [--max-hours H] --yes` | A paired stage: both sides rented, model then runner run, both pulled, both destroyed on every exit path. See "Paired stages". |
| `sweep [--quiet]` | Destroys every recorded rental past its deadline, of any project, and closes it in the ledger (`down`, then `cost` once the invoices have it). `up` and `run-all` run it first. Exit 1 if one could not be confirmed gone. See "Sweep". |
| `sweep-agent install\|uninstall\|status` | The opt-in LaunchAgent that runs `sweep --quiet` at login and every 5 minutes. Nothing installs it but `install`. See "Sweep". |
| `ledger [--json] [--reconcile [--days 14]]` | Every rental: start, end, label, instance, offer, real $/h, hours, cost at dph, and, once read, what vast.ai billed and its bandwidth part, with totals. `--reconcile` first reads the invoices for the rentals closed in the last `--days` days and records any bill that is new or changed. Open rentals (an `up` with no `down`) are flagged with `!!! OPEN RENTAL` and the exact `down` command. |

### What `up` does, in order

1. Refuses if `--max-hours` is above the stage's `max_hours` (it defaults to it), or if a state
   file for `<project>-<stage>` exists (an instance may still be running; it prints the `down`
   command).
2. Re-checks the offer: the same searches `offers` runs (one per gpu_name, `--limit 200`), then
   picks the offer out by id and checks gpu name, num_gpus, gpu RAM, CUDA, disk and
   `$/h <= --max-dph` on the answer itself. Never an `id=` term: vast.ai's search answers `[]`
   to any query with one (seen 2026-11-03 against a live offer), which blocked every `up` in
   0.3.0. If the id is not in this search's answer, `up` rents it anyway: vast.ai returns a
   different sample of offer ids on every search (2026-11-03: two identical searches 1 s apart
   shared 19 of 39 ids, and one machine came back under a new id), so a missing id does not mean
   a gone offer. Create (with `--cancel-unavail`) refuses a gone offer and nothing is rented;
   otherwise the real price must be within `--max-dph` and the instance's own `gpu_name` and
   `num_gpus` must match the stage, or it is destroyed at once.
   With `--cheapest` it rents the cheapest offer that fits the stage and `--max-dph` in a fresh
   search, and if vast.ai refuses that one (an HTTP 4xx, so nothing was created), the next
   cheapest, up to 3.
3. Prints the estimate: `dph x max_hours`, the most this rental can cost before the watchdog
   destroys it (the watchdog's clock starts when it arms, a few minutes after create; a Mac
   watchdog's at create). For an offer the search did not show, `--max-dph x max_hours`
   instead. A stage with `watchdog = "mac"` also prints that it is protected only while this
   Mac is on and online.
4. Refuses without `--yes`.
5. `vastai create instance <id> --image <img> --disk <GB> --ssh --direct --label <project>-<stage>
   --cancel-unavail --onstart <file> --raw` and takes the id from `new_contract`. The state file
   is written at once, so a crash still leaves a record for `down`. A stage with `watchdog =
   "mac"` starts its Mac watchdog right here (see "Mac watchdog"); if it does not start, the
   instance is destroyed at once.
6. Polls `show instance`. The first answer gives the **real** price (`dph_total`/`dph`): it is
   written to the ledger (`up` record) and, if above `--max-dph`, the instance is destroyed at once.
   `exited`, `unknown` or `offline` also destroy it (the docs say these never reach running).
7. Waits for SSH and for the watchdog's armed line with the expected deadline. The probe answers
   armed, waiting or not-armed; a watchdog that logged NOT ARMED fails `up` at once, and one not
   armed within `VASTGPU_ARM_TIMEOUT_S` (default 900 s) fails it then. Either way, before
   destroying, `up` copies the watchdog log, `df -h` and where `curl`, `wget`, `python3` and
   `apt-get` are into `$VASTGPU_HOME/logs/<label>-<instance>-up-failed-<time>.log` and prints its
   last 40 lines (ssh, 90 s at most). A Mac-watched VM has nothing to arm: `up` waits only for
   SSH to answer (`VASTGPU_VM_ARM_TIMEOUT_S`), and destroys it if it never does.

Any failure or Ctrl-C after create destroys the instance and closes its ledger entry.

### The watchdog (the onstart script)

vast.ai has no auto-destroy flag. The onstart script starts a background watchdog that logs each
step with a timestamp to `/var/log/vastgpu-watchdog.log`. It:

1. refuses to arm unless `CONTAINER_ID` and `CONTAINER_API_KEY` are set;
2. uses `curl`, installing only `curl ca-certificates` with apt-get when the image lacks it;
3. checks that curl reaches vast.ai's API with the key (any HTTP answer: network and TLS work);
4. writes `armed instance=<id> deadline_utc=<time> sleep_seconds=<N>` and sleeps `max_hours`;
5. sends the request `vastai destroy instance` sends (`api/instances.py:309-317`,
   `api/client.py:19,165`): `DELETE https://console.vast.ai/api/v0/instances/<id>/` with
   `Authorization: Bearer $CONTAINER_API_KEY` and body `{}`, every 5 minutes until the destroy
   ends the container.

It never prints the key, and logs `NOT ARMED: <why>` when it cannot arm. Until 0.7.0 it installed
python3, a venv and `pip install vastai` before arming; on a slow host (2026-11-03, an RTX 4090
in Türkiye, $0.09) that did not finish in 600 s. curl alone needs one small apt-get at most, and
none on an image that ships it. On an image without apt-get or curl it does not arm, and `up`
destroys the instance.

## `gpu/vastai.toml`

Every project uses this schema. Unknown keys are errors.

```toml
project = "p2"                                  # slug; instance label = "<project>-<stage>"
remote_dir = "/workspace/02-one-kernel-four-ways"   # always explicit: where push unpacks the project

[[stage]]
name = "kernels"                                # slug, unique
description = "Four-way kernel comparison"
gpu_names = ["H100_SXM"]                        # vast.ai gpu_name values, underscores for spaces
num_gpus = 1
min_gpu_ram_gb = 80                             # per GPU, GB
min_cuda = 13.0                                 # offer's max CUDA (cuda_vers / cuda_max_good) >= this
disk_gb = 80                                    # --disk; cannot change later
image = "nvidia/cuda:13.2.1-devel-ubuntu24.04"  # pinned: a version tag or a sha256 digest
setup = "bash gpu/setup.sh"                     # run in remote_dir on the instance
run = "bash gpu/run_all.sh"
results = ["results", "profiles"]               # paths under remote_dir that pull brings back
max_hours = 3.0                                 # default watchdog / --max-hours ceiling
extra_query = ["reliability>0.98", "verified=true", "rentable=true"]   # optional
env = { K4_EXAMPLE = "1" }                      # optional, exported for setup and run
vm = false                                      # optional: true a KVM VM, false never a VM-capable machine
expected_download_gb = 30                       # optional: traffic priced into each offer's estimate
expected_upload_gb = 1                          # optional
max_inet_down_cost = 0.02                       # optional: refuse hosts above this $/GB (also max_inet_up_cost)

[[extra_repo]]                                  # optional, any number
path = "../02-one-kernel-four-ways"             # local git repo, relative to the project dir
remote_dir = "/workspace/02-one-kernel-four-ways"
```

Validation:

- `project`, stage `name`: slugs (`a-z`, `0-9`, `-`). Stage names unique.
- `remote_dir` (project and extra repos): absolute, no `..`, no spaces, not `/` or `/root`, all
  distinct. No directory is derived from the project slug.
- `image`: `repo:tag` with a tag other than `latest`, or a digest ref `repo@sha256:<64 hex>` /
  `repo:tag@sha256:<64 hex>` (both count as pinned). No tag, or `:latest` without a digest, fails.
- Numbers (`num_gpus`, `min_gpu_ram_gb`, `min_cuda`, `disk_gb`, `max_hours`) are positive.
- `results`: relative, no `..`, no `:`, no duplicates.
- `extra_query`: each item is one `field op value` term (or `field in [a,b]`); it may not set
  `id`, `num_gpus`, `gpu_name`, `gpu_ram`, `disk_space`, `cuda_vers` or `cuda_max_good`.
- `env`: names are shell identifiers and may not start with `VASTGPU_`. Values may use these
  placeholders, filled by `run` from the real read-back values: `{dph}`, `{instance_id}`,
  `{offer_id}`, `{label}`, `{git_commit}`, `{date}` (UTC `YYYY-MM-DD` at run time), `{image}` and
  `{gpu_name}` (the stage image and the rented offer's GPU, as in the table below). Any other
  `{name}`, `{}` or a format spec like `{dph:.2f}` is a validation error. Write `{{` / `}}` for
  literal braces. Example from P1:
  `env = { TTC_GPU_COST_PER_HOUR = "{dph}", TTC_GPU_COST_SOURCE = "vast.ai instance {instance_id} dph_total via vastgpu, {date}" }`
- `extra_repo.path`: relative to the project dir (it may start with `..`) and must end in a plain
  directory name; those names must be unique (they key `VASTGPU_EXTRA_COMMITS`).

The search query for a stage is
`num_gpus=<n> gpu_name=<name> gpu_ram>=<GB> disk_space>=<GB> cuda_vers>=<v> <extra_query...>`,
run as `vastai search offers '<query>' -o dph --limit N --storage <disk_gb> --raw`.

### VM stages (`vm = true`)

For workloads that need Docker, systemd or the like inside the instance (for example
Terminal-Bench through Harbor). A normal instance is itself a Docker container and cannot run
Docker; a VM can ("Init manager support (e.g., `systemd`), required for running Docker",
docs.vast.ai virtual-machines page, read 2026-11-03).

- The image must be a `docker.io/vastai/kvm:<tag>` image (for example
  `docker.io/vastai/kvm:ubuntu_terminal`): "All VM templates must use one of these images". A
  kvm image on a stage without `vm = true` is an error too.
- The search adds `vms_enabled=true` (a query field in `api/query.py:163`; `cli/commands/offers.py:123`
  describes it as "is the machine a VM instance"), `extra_query` may not set it, and `offers`
  shows a VM column. `up` refuses an offer whose `vms_enabled` is not true.
- `up` waits `VASTGPU_VM_BOOT_TIMEOUT_S` (2400 s) for running and `VASTGPU_VM_ARM_TIMEOUT_S`
  (1800 s) for the watchdog, twice the container defaults: VMs have "Slower creation and boot
  times" (no figures given).
- **A VM's ssh host key is pinned only once it has booted.** A VM can answer ssh while it boots
  with one host key and, once its first boot makes new ones (cloud-init), with another. E's
  runner (2026-11-04, VM 59091621, pair attempt 3, $0.03) answered with one key, and its next
  connection a minute later met another ("Host key for [76.71.171.67]:14370 has changed ... Host
  key verification failed"), so the pair key's write failed. Attempt 2 on the same host first
  answered after the change, and went through.

  So for a VM, `up` (and `resume`) learns the host key in `known_hosts/<instance>.boot` while
  polling the guest: `systemctl is-system-running` must say running or degraded, and
  `cloud-init status` done, error or disabled where cloud-init exists. Exactly one change is
  allowed there, with a warning naming both fingerprints; a second change is refused and the
  instance destroyed. Once the guest says it has booted, the key moves to
  `known_hosts/<instance>`, and every later connection checks it strictly (`accept-new` on a
  recorded key refuses any change). A VM that answers but never says it booted within
  `VASTGPU_VM_ARM_TIMEOUT_S` (at most 15 minutes) is pinned with a warning. Checking is never
  turned off. A container pins its key at the first contact, as before.
- A VM is SSH-only ("Currently only SSH is supported"); `push` and `pull` stream tar over ssh
  there as everywhere (`vastai copy` would refuse paths of a VM anyway: "copy between VM
  instances does not currently support subpaths", `cli/commands/storage.py:123-126`).
- The state file and the ledger's `up` record carry `vm: true`.
- **A VM's watchdog needs a key from the owner.** vast.ai sets neither `CONTAINER_ID` nor
  `CONTAINER_API_KEY` in a VM: the first VM rental (2026-11-03, E's runner) logged "NOT ARMED:
  CONTAINER_ID or CONTAINER_API_KEY is not set", and `up` destroyed both boxes ($0.15). An
  onstart script cannot carry the id either, since it is fixed before create returns the id.
  So a VM's watchdog waits for vastgpu to write two files to `/root/.vastgpu-watchdog/` (mode
  600, over ssh's stdin, never on a command line): the instance id, and the owner's API key that
  can only destroy instances, read from `$VASTGPU_HOME/watchdog_api_key`. Then it arms as a
  container's does. vastgpu never creates, prints, logs or stores that key anywhere else, and a
  VM stage refuses to rent without the file (mode 600, the key alone on one line). The owner
  creates it once, in their own terminal:

  ```bash
  echo '{"api": {"instance_write": {"api.instance.destroy": {"constraints": {"id": {"gte": 1}}}}}}' > /tmp/vastgpu-watchdog-permissions.json
  ```

  ```bash
  (umask 077; mkdir -p ~/.vastgpu; vastai create api-key --name vastgpu-watchdog --permission_file /tmp/vastgpu-watchdog-permissions.json | python3 -c 'import ast, sys; out = sys.stdin.read(); print(ast.literal_eval(out.split("api-key created ", 1)[1])["key"])' > ~/.vastgpu/watchdog_api_key)
  ```

  ```bash
  chmod 600 ~/.vastgpu/watchdog_api_key && vastgpu --project <dir> check
  ```

  The permissions follow docs.vast.ai/cli/permissions ("Constrained Key for a Specific
  Instance" lists `api.instance.destroy` inside `instance_write`; constraint operators `eq`,
  `gte`, `lte`); `id >= 1` because a rental's id is unknown until it is created. The key can
  destroy any of the account's instances and do nothing else: not create, read, stop or spend.
  Stopping is left out, as the watchdog only destroys and no endpoint name for stop is
  documented. `vastai create api-key` prints `api-key created {...}` with the key in it
  (`cli/commands/keys.py:32-39`), so the second command sends that straight into the file.
  `vastai show api-keys` lists the key by name, and `vastai delete api-key <id>` revokes it.
- `vm = false` is the opposite, and explicit: the search adds `vms_enabled=false` and `up`
  refuses an offer whose `vms_enabled` is true, so a container stage never lands on a machine
  set up for VMs. Leave `vm` out to accept both kinds (as before 0.8.0). The real search honours
  both values (2026-11-03, RTX 4090: `vms_enabled=false` gave 43 offers, all false;
  `vms_enabled=true` gave 5, all true).

### Mac watchdog (`watchdog = "mac"`)

vast.ai refused to create the destroy-only key three times (HTTP 401 "not authorized to create
an API key with these permissions", 2026-11-03), so a VM stage can opt into a watchdog that runs
on the owner's Mac instead, with the owner's own vastai login:

```toml
vm = true
watchdog = "mac"   # default "instance": the onstart watchdog; "mac" is for vm stages only
```

**The instance is then protected only while this Mac is on and online.** `up`, `run-all` and
`check` say so. Without the field nothing changes: a VM stage still refuses to rent when the key
file is missing or empty.

- **Start.** Right after create (billing starts there), vastgpu starts `caffeinate -i <python>
  -P -m vastgpu.core.mac_watchdog --home ... --label ... --instance ... --deadline ...` in a new
  session, so it outlives run-all crashing and the terminal closing, and waits until it logs
  that it is watching. Its pid and the deadline (create + max_hours) go in the state file; the
  state file and the ledger's `up` record carry `watchdog: "mac"`; the run's
  `VASTGPU_DEADLINE_UTC` is that deadline. The VM's onstart is a comment: nothing inside arms,
  and no key is handed over. `up` waits only for SSH.
- **Wait.** It sleeps to the deadline a minute at a time against the wall clock: monotonic time
  stands still while a Mac sleeps, so after a sleep past the deadline it destroys as soon as the
  Mac wakes. `caffeinate -i` keeps the Mac from idle sleep until then, but not from the sleep
  the owner asks for (closing the lid, the Apple menu). macOS caffeinate keeps the pid it was
  started as for the watcher and forks itself beside it, holding the assertion on the watcher's
  behalf (seen with `ps` and `pmset -g assertions`, 2026-11-04); both share one process group.
- **Destroy.** At the deadline it sends `vastai destroy instance <id> -y` until `vastai show
  instance` confirms the instance is gone. Any error (no network, vast.ai down) is retried after
  10 s, doubling to 5 min, for as long as it takes: it never gives up while the instance may be
  billing, and never loops without a wait. An instance that is already gone is not destroyed.
- **Record.** Then it writes the ledger `down` record (reason `mac watchdog: deadline <UTC>`)
  and clears the state file, unless vastgpu closed the rental first. It logs every step to
  `$VASTGPU_HOME/logs/<label>-<instance>-mac-watchdog.log`. It never sees a key: the `vastai`
  CLI reads the owner's login itself.
- **Stop.** `down`, the end of run-all and a failed `up` stop it, after the instance is
  confirmed gone, so a down that fails leaves it watching. Stopping checks with `ps` that the
  pid is still this instance's watcher (not a process that reused the pid), sends SIGTERM to the
  group, and waits; the watcher finishes a ledger write it began. If the deadline came first,
  `down` finds the rental closed and writes no second record.

In a paired stage, each side has its own: E's A100 model box keeps the watchdog inside it, and
its VM runner uses the Mac's.

A Mac watchdog is a process, so **it dies when the Mac restarts** (the owner's Mac restarted at
about 04:25 UTC on 2026-11-04). The sweep below is the backstop: install the sweep agent before
a long Mac-watched rental.

### Sweep (`vastgpu sweep`) and the sweep agent

`vastgpu sweep` reads every state file in `$VASTGPU_HOME/instances/` (any project) and, for
each rental past its deadline:

1. destroys the instance unless vast.ai says it is already gone, and waits until vast.ai confirms
   it gone (`VASTGPU_DESTROY_TIMEOUT_S`);
2. stops its Mac watchdog if one still runs;
3. writes the ledger's `down` record (reason `sweep: past its deadline <UTC> (Mac watchdog)` or
   `(watchdog inside)`, plus `, already gone`) and clears the state file, unless the watchdog
   closed it first;
4. records what vast.ai billed (`cost`) if its invoices have it already (one read, no waiting),
   or says to run `vastgpu ledger --reconcile` later.

The deadline is the recorded `deadline_utc`: create + max_hours for a Mac watchdog, or the
inside watchdog's own, read when it armed. An inside watchdog whose deadline was never read
counts from create + max_hours + the boot and arm timeouts, the latest it could have armed, so a
sweep never ends a rental sooner than its own watchdog would. That covers every other rental
too: one whose watchdog never armed or failed is destroyed by the next sweep after its deadline.

An error (no network, vast.ai down) is retried twice, 10 s and then 20 s later. An instance still
not confirmed gone stays recorded for the next sweep, and the sweep exits 1. Running it again is
safe: a closed rental has no state file, so the next sweep finds nothing. A lock in
`$VASTGPU_HOME` keeps two sweeps from closing one rental twice. Every step goes to the console
and to `$VASTGPU_HOME/logs/sweep.log`, timestamped. No key is read: the `vastai` CLI uses the
owner's login. With nothing due it prints one line, or nothing with `--quiet`.

It never resumes a rental. For each one still within its deadline that no vastgpu is driving
(its run-all or resume died with the Mac; see "Power cuts"), it prints one line: its deadline,
its phase, whether its Mac watchdog is running, and the `resume` and `down` commands for it.
With `--quiet` (the agent) it names each such rental once per boot of this Mac (`sysctl
kern.boottime`, remembered in `$VASTGPU_HOME/sweep-reported.json`), so the agent's log gets one
line per rental after a restart, not one every 5 minutes.

`up`, `run-all` and `resume` sweep first, quietly, without naming live rentals. A rental the sweep
could not confirm gone is a warning, and the command goes ahead.

**The sweep agent** (opt-in, macOS): `vastgpu sweep-agent install` writes
`~/Library/LaunchAgents/local.vastgpu.sweep.plist` and loads it with `launchctl bootstrap
gui/<uid>` (unloading an older copy first). The plist sets `RunAtLoad` and `StartInterval` 300,
so a rental past its deadline is destroyed within 5 minutes of the owner logging in after a
restart, and within 5 minutes of its deadline while the Mac is awake. It runs this vastgpu's
Python (`<python> -P -m vastgpu.cli sweep --quiet`) with `VASTGPU_HOME`, a PATH that finds the
same `vastai`, and `XDG_CONFIG_HOME` if set. Its output goes to `$VASTGPU_HOME/logs/sweep-agent.log`.
It never copies `VAST_API_KEY`: the agent's `vastai` reads the key file `vastai set api-key`
wrote, and `install` warns when that file is missing or empty. `sweep-agent status` shows whether
it is installed and loaded and its last exit code; `sweep-agent uninstall` unloads it (`launchctl
bootout`) and deletes the plist. It is persistent configuration, so nothing installs it but
`install`, which the owner runs or approves. The plist points at this checkout's `.venv`: run
`install` again after moving or recreating it.

### Power cuts: detached runs and `resume`

The owner's Mac loses power about hourly (2026-11-04: it booted at 09:56, 11:49, 12:39 and 13:34
IST), and each cut killed `run-all` along with the ssh session that carried the stage's run.
Since 0.12.0 a rental survives that.

**The run is detached on the instance** (`core/remote_run.py`). `run` writes the command (exports,
`cd`, setup, run) to `$HOME/.vastgpu-run/<run id>/cmd.sh` on the instance and starts it in its
own session (`setsid` where there is one, SIGHUP ignored, stdin from /dev/null), with its output
in `log` there. A wrapper records its pid and then its exit code in `exit`. `mkdir started` is
atomic, so launching the same id twice starts one run. The Mac then polls with short ssh calls
every `VASTGPU_RUN_POLL_SECONDS` (30). Each poll answers the run's status (`exit <code>`,
running, crashed: its process gone without an exit code, starting, absent: never launched) and
the log bytes since the last poll, at most 1 MiB, which the Mac prints and appends to its copy of
the log. No ssh session lasts longer than one poll. An ssh failure is retried at the next poll;
if vast.ai then says the instance is gone, the wait ends. The instance needs bash and coreutils
(`tail`, `head`, `tr`), which every Ubuntu-based image has.

**Each state file records how far its rental got:** its `phase` (created, up, pushed, running,
ran, pulled), the run's id and exit code, whether a pair's runner has the throwaway key, and the
boot and arm timeouts it waits with (`boot_timeout_s`, `arm_timeout_s`, from
`VASTGPU_*_TIMEOUT_S` at create).

**`vastgpu resume --stage S`** carries the rental on from its phase, on every exit path as
`run-all`, and `run-all` does the same when the stage has a rental recorded:

- **created**: waits for running within the recorded boot timeout, counted from create, so a
  box stuck in created or loading past it is destroyed at the first answer. Then it waits for the
  watchdog to arm (or for SSH, Mac-watched) and goes on.
- **up**: push, then run.
- **pushed** or **running**: re-attaches to the recorded run, which goes on whatever happened
  to the Mac: it waits for it and keeps one log across the cut. A run the instance never got
  (the Mac died between recording and launching it) is started under the same id. A run that
  crashed counts as exit 1.
- **ran**: pull, then down. **pulled**: down.
- **The instance is gone** (its watchdog or vast.ai destroyed it): the rental is closed in the
  ledger (`resume: the instance was already gone`) and resume exits 1.
- **A Mac watchdog** that died with the Mac is started again, for the same deadline.
- **A pair**: each side carries on from its own phase, the key is given to the runner once,
  and the runner starts only after the model side exited 0. If either box is gone, no new run
  starts: a run still going on the other is waited for and pulled, then both are closed.

One vastgpu drives a rental at a time. `run-all` and `resume` hold a lock (flock on
`instances/<label>.lock`) that ends with their process, so a power cut frees it, and a second
`run-all` or `resume` of the same rental refuses while the first runs. A state file written
before 0.12.0 has no phase, so resume refuses it and names the `down` command.

Resuming stays a manual or `run-all` action. The sweep agent never resumes; it only names, once
per boot, each rental within its deadline that no vastgpu drives (see "Sweep"). The deadline
holds throughout: the watchdog, the Mac's or the instance's, destroys the instance at its
deadline whether or not anything resumed it, and the sweep destroys any rental past it.

### Kaggle stages (`backend = "kaggle"`)

Free GPUs within the account's weekly quota, for stages that fit Kaggle's machines. Uploading
code is an external action, so `push` and `run-all` refuse without `--yes`, and only the owner
runs them. vastgpu never reads `~/.kaggle`: the `kaggle` CLI uses the owner's own login.

```toml
[[stage]]
name = "tbench"
description = "..."
backend = "kaggle"
machine_shape = "NvidiaTeslaT4"      # GPU T4 x2; also NvidiaL4, NvidiaL4X1, NvidiaTeslaA100, NvidiaH100, NvidiaRtxPro6000, or "cpu"
enable_internet = true               # required, stated: kaggle-cli's code defaults it to true, its docs say false
timeout_hours = 3.0                  # kaggle kernels push --timeout (seconds)
setup = "bash gpu/setup.sh"
run = "bash gpu/run_all.sh"
results = ["results"]
env = { COST = "{dph}" }             # {dph} is 0; {instance_id} and {offer_id} are empty; {gpu_name} is the shape
after_pull = "uv run runlog validate-all results"   # optional, run locally after pull
datasets = ["owner/p3-asr-slice"]    # optional: more datasets mounted next to the code
kernel_sources = ["owner/vastgpu-p3-finetune"]   # optional: earlier kernels' output, e.g. a checkpoint
```

`machine_shape = "cpu"` runs a CPU-only session (`enable_gpu` false, no `machine_shape` in the
metadata), for data preparation that should not spend GPU quota; the ledger's weekly GPU hours
leave such runs out. `datasets` and `kernel_sources` go into `kernel-metadata.json`'s
`dataset_sources` (after the code dataset) and `kernel_sources` ("username/dataset-slug",
"username/kernel-slug" in kaggle-cli's docs). A stage's own kernel is
`<user>/vastgpu-<project>-<stage>`. Where Kaggle mounts them under `/kaggle/input` is not
documented, so the stage should search there; whether a kernel may list its own earlier output
as a source is not stated either (another stage's kernel is the documented case).

The machine shapes are the GPU ones kaggle-cli's `docs/kernels.md` lists ("Accelerators
available as of Sep 2026"); it notes that some are only for certain competitions or admins.
Set `VASTGPU_KAGGLE_USER` to the Kaggle username: it names the dataset and kernel.

| Command | What it does |
| --- | --- |
| `push --stage S --yes` | Refuses a dirty tree, then `git archive HEAD` of the project and its extra repos into one folder with `dataset-metadata.json`, and `kaggle datasets create -t` (first time; never `--public`) or `kaggle datasets version -t -m "<project> @ <sha>"`. It polls `kaggle datasets status --format json` until the new version is `ready` (`VASTGPU_KAGGLE_DATASET_TIMEOUT_S`, 1800 s), then `kaggle kernels push -p <dir> -t <timeout_hours x 3600>` with a private script kernel (`kernel-metadata.json`: `is_private`, `enable_gpu`, `enable_internet`, `machine_shape`, `dataset_sources`). State goes to `$VASTGPU_HOME/kaggle/<label>.json`. |
| `status --stage S` | `kaggle kernels status`: QUEUED, RUNNING, COMPLETE, ERROR, CANCEL_REQUESTED, CANCEL_ACKNOWLEDGED or NEW_SCRIPT, with Kaggle's failure message. |
| `pull --stage S` | Refuses until the kernel is COMPLETE, ERROR or CANCEL_ACKNOWLEDGED, then `kaggle kernels output -p <tmp> -o` and copies each results path into the project, keeps the kernel log in `$VASTGPU_HOME/logs/`, writes a `kaggle` ledger record, clears the state, and runs `after_pull` if any results came back. Exits with the stage's exit code (1 if unknown) or after_pull's failure. |
| `run-all --stage S --yes` | push, then `status` every `VASTGPU_KAGGLE_POLL_SECONDS` (60) until done or `timeout_hours` plus `VASTGPU_KAGGLE_QUEUE_TIMEOUT_S` (3600 s), then pull. Ctrl-C only stops watching: the kernel keeps running on Kaggle and can be pulled later. |

The kernel runs `vastgpu_run.py` (written by `vastgpu/core/kaggle_script.py`): it finds each
archive by name under `/kaggle/input` (the mount layout is not documented, so it searches),
unpacks it under the temp dir at its `remote_dir`, runs `( setup ) && ( run )` with the
`VASTGPU_*` variables (`VASTGPU_PROVIDER=kaggle`, `VASTGPU_LABEL`, `VASTGPU_KERNEL`,
`VASTGPU_MACHINE_SHAPE`, `VASTGPU_GPU_NAME`, `VASTGPU_GIT_COMMIT`, `VASTGPU_EXTRA_COMMITS`; no
instance id or price, since nothing is rented) and the stage env, copies the results paths into
`/kaggle/working`, and writes `vastgpu-exit.json` with the stage's exit code. It always exits 0,
so the output can be pulled even when the stage fails.

The ledger's `kaggle` record holds the kernel and its version, the dataset and its version, the
shape, the commits, start (push) and end (the script's own end time), the hours between them,
Kaggle's final status and the stage's exit code. Those hours are wall-clock, so queueing counts:
an upper bound on the quota used. `vastgpu ledger` sums the last 7 days against an assumed
30 h weekly quota (`VASTGPU_KAGGLE_WEEKLY_GPU_HOURS`): Kaggle's docs state none. Kaggle's own
numbers come from `kaggle quota` (used, remaining and total GPU hours, and when it refreshes).

Facts from the kaggle 2.2.5 source (`kaggle/cli.py`, `kaggle/api/kaggle_api_extended.py`,
`kagglesdk`), cited in `vastgpu/core/kaggle.py`: the CLI exits 1 on API errors, but a refused
dataset upload prints `Dataset creation error: ...` and exits 0, so vastgpu requires the success
line (and refuses any answer that says the dataset is public); `kernels status` prints
`<id> has status "KernelWorkerStatus.<NAME>"`; `kernels output` saves the log as
`<kernel-slug>.log`; `datasets status --format json` prints the status and version number.

Kaggle unpacks an uploaded `.tar.gz` into a folder named after it, on a read-only mount (Project
3's first run, 2026-11-03: the dataset listed `vastgpu-<repo>-<sha>/...` and no archive). Since
0.4.2 the script takes either the archive or that folder, copies the folder and makes the copy
writable; uploads pass `-t` so Kaggle keeps tabular files as they are. Still not confirmed: where
Kaggle mounts the dataset (hence the search), the temp dir's size (a project with torch needs
several GB), and whether a session's quota counts queue time. The Kaggle image runs Python 3.13.

### Billed cost and bandwidth

`dph` covers the GPU and the disk while an instance exists; vast.ai bills bandwidth per GB on
top, at each host's own price. P1's RTX 4090 run (2026-11-03) was billed $0.142 of GPU time and
$0.608 of bandwidth, while the ledger, at dph x hours, said $0.19.

- **After down**, `run-all` reads the instance's lines from vast.ai's invoices (`vastai show
  invoices --only_charges --start_date <day it started> --raw`), sums them into GPU, storage,
  download and upload, and appends a `cost` record to the ledger. Its last lines are the
  ledger line and `billed: GPU $… + storage $… + bandwidth $… (… GB down, … GB up) = $…;
  the dph estimate was $…`. The invoices can lag: it reads them `VASTGPU_INVOICE_TRIES` times
  (2), `VASTGPU_INVOICE_WAIT_S` apart (60 s), once only after a signal, and otherwise says to
  run `vastgpu ledger --reconcile` later. A failed read is a warning, never a failed run.
- **`vastgpu ledger --reconcile`** reads the invoices again for the rentals closed in the last
  `--days` days (14) and records each bill that is new or changed; the latest one counts.
- **Before renting**, a stage can say how much traffic it expects (`expected_download_gb`,
  `expected_upload_gb`). `offers` shows each host's `inet_down_cost` and `inet_up_cost`
  ($/GB) and an estimate: `max_hours` x $/h plus the expected traffic at that host's prices.
  `offers` and `--cheapest` rank by that estimate instead of $/h alone, and `up` prints the
  bandwidth part next to the dph ceiling. `max_inet_down_cost` / `max_inet_up_cost` refuse
  dearer hosts (in the search and on every offer). A paired stage's `--max-cost` adds both
  sides' expected bandwidth to their dph ceilings.
- **Not in the experiment logs yet.** runlog's manifest records the instance's `dph`, which the
  GPU run knows. The bill exists only after the instance is gone, and runlog has no field for it
  yet: `vastgpu ledger --json` is where a project cites it.

### Paired stages (`pair = { model = ..., runner = ... }`)

Two vast.ai stages rented as one. Each side is an ordinary stage in the same file, with its own
`gpu_names`, `extra_query` filters, image, `vm` flag, `setup`, `run`, `results` and `max_hours`
(and can still be rented on its own). The paired stage only names them:

```toml
[[stage]]
name = "tbench"
description = "vLLM on two RTX 4090s, Terminal-Bench in a VM"
pair = { model = "tbench-model", runner = "tbench-runner", port = 8000 }
```

`run-all --stage tbench --cheapest --model-max-dph X --runner-max-dph Y --max-cost Z --yes`:

1. Searches both sides and picks each one's cheapest fitting offer under its own max-dph. It
   prints both ceilings (max-dph x max-hours) and refuses, before renting anything, when they
   add up to more than `--max-cost`.
2. Creates both, then waits for each to run and arm its own watchdog, so they boot together (a
   side with `watchdog = "mac"` starts its Mac watchdog at create and waits only for SSH). If
   either fails (vast.ai refuses the create, a dead status, a watchdog that does not arm), both
   are destroyed at once, with diagnostics from the side that failed.
3. As soon as both are up, before anything heavy, makes a throwaway ed25519 keypair in a
   private temp folder (`$VASTGPU_HOME/tmp/pair-*`; never the owner's key). Its public half goes
   to the model box through vast.ai (`vastai attach ssh <model> <public key>`) and is also
   appended to its `~/.ssh/authorized_keys`. Its private half, and the model box's host key as
   this Mac's ssh recorded it, go to the runner's `~/.vastgpu-pair/` (mode 600, over ssh's
   stdin, never on a command line). The local folder is deleted as soon as both have their half.
   Then the **pair preflight**: the runner logs in to the model box with that key, and asks to
   forward to the model's port (`ssh -W 127.0.0.1:<port>`). With nothing listening yet, "connect
   failed" is the expected answer; "administratively prohibited" means the box forbids the
   tunnel. A refused login is retried 12 times, `VASTGPU_POLL_SECONDS` apart, as vast.ai says a
   new key can take seconds to arrive. If it never works, the model box's ssh setup (who owns
   `~` and `~/.ssh`, whether the pair key is in `authorized_keys`, sshd's `AuthorizedKeys*`,
   `StrictModes` and `AllowTcpForwarding` settings, no key contents) is saved to
   `logs/<label>-<instance>-pair-preflight-<time>.log`. Both are then destroyed within about two
   minutes of being up, not after the setup. Then it pushes the code to both.
   On 2026-11-04 this cost 12 minutes and $0.32. 0.12.0 only appended the key by hand, and
   vast.ai's model box (`vllm/vllm-openai`, Czechia) refused it: the runner's tunnel got "Permission
   denied (publickey)" after its whole setup. The owner's own keys, which vast.ai manages,
   worked on the same box throughout. vast.ai's docs do not say why a key written by hand is
   refused; the preflight log names the reason the next time one is.
4. Runs the model side's `setup` and `run`. Its `run` must start the server in the background,
   bound to 127.0.0.1, and exit 0 once it serves; any other exit stops the pair there.
5. Runs the runner side's `setup`, then opens the tunnel on the runner: `ssh -f -N -M -L
   127.0.0.1:<port>:127.0.0.1:<port>` to the model box, with the throwaway key,
   `StrictHostKeyChecking=yes` against the recorded host key, `ExitOnForwardFailure` and
   keepalives (it installs `openssh-client` if the image has no `ssh`). The runner's `run` then
   talks to its own 127.0.0.1:<port>; the model's port is never public. The tunnel is closed
   when the run ends, and the run's exit code is kept.
6. Pulls the runner's results, then the model's (also after a failed run), so each side's
   `results` must be different paths. Destroys both on every exit path (SIGINT/SIGTERM
   included), and prints both ledger lines and the pair's total.

Both runs are detached on their boxes, and `resume --stage <pair>` carries a pair on after a
power cut (see "Power cuts").

Both sides' `up` records in the ledger (and their state files) carry `pair: "<project>-<pair>"`.

## Environment on the instance (`run`)

The stage `env` (templates filled) plus, with these exact names:

| Variable | Value |
| --- | --- |
| `VASTGPU_PROVIDER` | `vast.ai` |
| `VASTGPU_INSTANCE_ID` | the instance id (`new_contract`) |
| `VASTGPU_OFFER_ID` | the offer id rented |
| `VASTGPU_LABEL` | `<project>-<stage>` |
| `VASTGPU_DPH` | the real `dph_total` read back from the instance |
| `VASTGPU_GIT_COMMIT` | the project SHA pushed |
| `VASTGPU_EXTRA_COMMITS` | `<repo dir name>=<sha>,...` for the extra repos, in config order (empty if none) |
| `VASTGPU_IMAGE` | the stage `image` exactly as passed to `create instance` (a digest ref pins what ran) |
| `VASTGPU_GPU_NAME` | the rented offer's `gpu_name`, e.g. `H100 SXM` |
| `VASTGPU_NUM_GPUS` | the rented offer's `num_gpus` |
| `VASTGPU_DEADLINE_UTC` | when this instance's watchdog destroys it (`YYYY-MM-DDTHH:MM:SSZ`), read from its log once it armed; empty if that failed |

On each side of a paired stage, also:

| Variable | Value |
| --- | --- |
| `VASTGPU_PAIR` | `<project>-<pair stage>` |
| `VASTGPU_PAIR_ROLE` | `model` or `runner` |
| `VASTGPU_PAIR_PORT` | the tunnelled port |
| `VASTGPU_PAIR_DPH` | both sides' real $/h added up |
| `VASTGPU_PAIR_DEADLINE_UTC` | the earlier of the two watchdog deadlines (empty if either is unknown) |
| `VASTGPU_PEER_INSTANCE_ID`, `VASTGPU_PEER_LABEL`, `VASTGPU_PEER_DPH`, `VASTGPU_PEER_GPU_NAME`, `VASTGPU_PEER_DEADLINE_UTC` | the other side's |

## Files

`VASTGPU_HOME` (default `~/.vastgpu`):

- `ledger.jsonl`: append-only records (Pydantic, never rewritten): `up` and `down` per rental,
  `cost` (what vast.ai billed, read after down or by `--reconcile`) and `kaggle`. An `up`
  record holds the project, stage, instance and offer ids, the real $/h, the image, the GPU name
  and count, the start time and the limits; its `down` holds the end time, hours, cost at dph
  and why. `vastgpu ledger --json` prints them validated; this is the rental provenance a GPU
  run cites. Every project on this Mac shares the file and may run another vastgpu version
  (0.7.0 crashed on a line 0.8.0 wrote, over its new `pair` field). So since 0.10.0 each line
  carries the version that wrote it (`vastgpu`), a field a reader does not know is kept, and a
  record kind it does not know is kept and left out of the sums. Only a line that is not JSON,
  or lacks a field every version writes, is an error. Versions before 0.10.0 refuse any
  unknown field, so run every project's vastgpu at 0.10.0 or later.
- `instances/<label>.json`: the current instance for a project+stage, with its phase, its
  run's id and exit code, its timeouts and a Mac watchdog's pid.
- `instances/<label>.lock`: held by the vastgpu driving that rental (run-all or resume).
- `logs/<label>-<instance>-<run id>.log`: a run's output, one file across a power cut.
- `sweep-reported.json`: the live rentals the agent named since this Mac booted.
- On the instance, `$HOME/.vastgpu-run/<run id>/`: the detached run's command, pid, log and
  exit code.
- `logs/<label>-<instance>-mac-watchdog.log`: a Mac watchdog's steps, timestamped.
- `logs/sweep.log` and `logs/sweep-agent.log`: what each sweep did, and the agent's output.
- `logs/<label>-<instance>-pair-preflight-<time>.log`: the model box's ssh setup, when a pair's
  preflight failed.
- `sweep.lock`: one sweep at a time.
- `~/Library/LaunchAgents/local.vastgpu.sweep.plist` (outside `VASTGPU_HOME`): the sweep agent,
  only after `vastgpu sweep-agent install`.
- `known_hosts/<instance>`: one ssh known_hosts file per instance (vast.ai reuses host:port pairs).
  `known_hosts/<instance>.boot` holds a VM's key while it boots, until it is pinned.
- `watchdog_api_key`: the owner's destroy-only key for VM watchdogs (mode 600; see "VM
  stages"). vastgpu only reads it, to hand it to a VM over ssh.

Other settings (`.env.example`): `VASTGPU_POLL_SECONDS` (10), `VASTGPU_BOOT_TIMEOUT_S` (1200),
`VASTGPU_ARM_TIMEOUT_S` (900), `VASTGPU_DESTROY_TIMEOUT_S` (180), `VASTGPU_RUN_POLL_SECONDS` (30).

## vast.ai facts this relies on

Checked against docs.vast.ai (read 2026-11-03) and the `vastai` 1.10.0 source from PyPI
(sdist sha256 `c31aa2851251a26f35c5ddb9f3b10d409f49bedbad33eaa332aafba9c70c084f`). Source paths are
inside the `vastai/` package. Every call passes `--raw`, a global flag accepted after any
subcommand (`cli/parser.py`, `apwrap.add_argument`).

| Call / field | Reference |
| --- | --- |
| `search offers '<q>' -o dph --limit N --storage GB` | docs `cli/reference/search-offers`; `cli/commands/offers.py:22-33`. `-o dph` is aliased to `dph_total` and `cuda_vers` to `cuda_max_good` (`api/query.py:168-175`); `gpu_ram` in the query is GB and is multiplied by 1000 (`api/query.py:177-180`); offers return MB (`cli/display.py:69`). `--storage` (default 5 GiB) is the disk size the returned `dph_total` is priced with, so vastgpu passes the stage's `disk_gb`. |
| Offer fields `id gpu_name num_gpus gpu_ram disk_space dph_total cuda_max_good reliability geolocation` | `cli/display.py:58-84`; docs `api-reference/search/search-offers` example. Also accepted: `dph`, `cuda_vers` (docs `cli/reference/search-offers` field table). |
| `create instance <id> --image --disk --ssh --direct --label --cancel-unavail --onstart <file>` | docs `cli/reference/create-instance`; `cli/commands/instances.py:122-150` (the onstart file is read locally, `:84-86`). Result `{"success": true, "new_contract": <id>}` (docs "Return value"). |
| `show instance <id>` | docs `cli/reference/show-instance` and `api-reference/instances/show-instance`; `instances.py:41-58` (`{"instances": null}` when not found). Fields `actual_status` (or `status`), `dph_total` (or `dph`), `cur_state` (`unloaded` = released on destroy). |
| `destroy instance <id> -y` | docs `cli/reference/destroy-instance`; `instances.py:226-248`. |
| `ssh-url <id>` | docs `cli/reference/ssh-url`; `cli/commands/misc.py:153-225` (prints `ssh://root@host:port`). |
| `show instances` (check `--online`) | docs `cli/reference/show-instances`; `instances.py:1060-1063` (a flat JSON list). |
| `CONTAINER_ID`, `CONTAINER_API_KEY` | docs `guides/instances/docker-environment`, "Predefined Variables" and "Using the CLI from Inside an Instance"; also `serverless/remote/serve_deployment.py:25-28`. |
| `VAST_API_KEY` and `~/.config/vastai/vast_api_key` | `cli/main.py:154`, `cli/util.py:177` (honours `XDG_CONFIG_HOME`). |
| onstart limit 4048 characters; `exited`/`unknown`/`offline` never reach running | docs `api-reference/instances/show-instance`, "Key Quirks". |

### Things the source showed that the docs do not say

- **Errors exit 0.** With `--raw`, an HTTP error prints `{"error": true, "status_code": N, "msg":
  ...}` to stderr and the process exits 0 (`cli/main.py:54-64, 213-255`). vastgpu checks stderr
  for that object on every call and treats anything that is not the expected JSON as an error,
  never as an empty result.
- **`destroy instance` needs `-y`.** 1.10.0 asks `[y/N]` on stdin and, on EOF, prints "Aborted."
  and destroys nothing (`instances.py:237-247`). The docs page does not list `-y`. Both vastgpu
  and the watchdog pass it, and the watchdog pins 1.10.0. It also discards the API result, so
  `--raw` prints nothing on success (`instances.py:248`); vastgpu verifies with `show instance`.
- **vastgpu does not use `vastai copy`** (since 0.6.0). It runs rsync on both ends
  (`storage.py:35-118`), ignores rsync's exit code (`storage.py:102-118`), and the
  `nvidia/cuda:*-devel` images ship no rsync: the first real rental (2026-11-03, RTX 4090,
  $0.05) failed at push that way, with no detail. Streaming tar over the ssh vastgpu already
  uses needs only `tar` on the instance, and reports ssh's exit code and stderr.

### Measured on the real search (2026-11-03, read-only, `tests/test_live.py`)

- **Every search is a sample.** The same RTX 4090 query run twice returned 46 offers each time
  and only 21 in common; seven searches returned 136 distinct ids between them, with no `--limit`
  reached. So an offer one search shows and the next does not is not gone, and a stricter
  `cuda_vers` looking like it "keeps" offers a looser one "drops" is the sample, not the filter:
  `>=12.0` against `>=12.8` shared 21 of 46 ids, the same as the identical pair. vastgpu re-checks
  offers with fresh searches and lets create decide (0.3.1, 0.5.0).
- **`cuda_vers` below 12 returns nothing.** `cuda_vers>=9.0`, `>=10.0`, `>=11.0`, `>11.0` and
  `cuda_max_good>=11.0` all returned 0 offers, though every RTX 4090 offer listed has
  `cuda_max_good` 12.2 or more. `>=11.9`, `>=12.0` and `>=12.1` returned as many as no filter, and
  `>=12.8` and `>=13.0` returned only offers at or above the threshold. The CLI sends the value
  as a string (`"12.0"`; `cuda_vers` has no multiplier, `api/query.py:378-394`), and what the
  server does with it is not documented. So vastgpu sends the term only when `min_cuda` is 12 or
  more (`SEARCH_CUDA_FLOOR`), and otherwise checks each offer's CUDA itself, as it always does;
  `offers` says so.

- **Invoice lines** (`vastai show invoices --only_charges --raw`, a read-only call on
  2026-11-03). One row per instance per UTC day and kind, with numbers as strings:
  `"Instance <id> GPU  charge:    hours * $/hr"`, `"... storage charge: hours * $/hr"`,
  `"... download charge"` and `"... upload charge"` (quantity in GB, rate in $/GB), each with
  `instance_id`. For the RTX 4090 run above they summed to $0.937 (GPU $0.710 at $0.3491/h,
  storage $0.091 at $0.0444/h, 3.45 GB down at $0.039/GB, 0.01 GB up), against $0.79 at the
  instance's dph ($0.3935/h, the GPU and storage rates together). Storage ran 0.011 h longer
  than the GPU. The rows were there within the hour; whether they can still change later is not
  known, hence `--reconcile`. The command is deprecated in favour of `show invoices-v1`, whose
  rows nest; vastgpu pins 1.10.0, where it works.

### Could not confirm

- **Digest image refs.** `create instance --image` passes the string through untouched
  (`instances.py:126`, `api/instances.py:245` puts it in the payload's `image` field); nothing in
  the source or docs mentions digests, and the template docs say the image field "must be in the
  format `repository/image_name:tag`" (`guides/templates/template-settings`). Whether vast.ai's
  servers accept `repo@sha256:...` is unconfirmed. vastgpu still accepts digest refs as pinned;
  if one is rejected, use a version tag.
- The curl watchdog has run only locally with fake curl and apt-get (`tests/test_watchdog.py`),
  not yet on a real instance. That the per-instance `CONTAINER_API_KEY` works with the REST
  endpoint (not just the CLI) follows from the CLI sending exactly that request, but is
  untested. Its apt-get time counts against `VASTGPU_ARM_TIMEOUT_S`.
- Whether a destroyed instance shows as `{"instances": null}`, a 404, or `cur_state: "unloaded"`:
  all three are treated as gone; which one vast.ai returns has not been observed.
- **VMs.** The first VM rental (2026-11-03) confirmed that onstart runs in a VM, that
  `vastai ssh-url` and ssh work for a VM (the diagnostics came back), and that creating from a
  kvm image with the CLI makes a VM (its root disk is `/dev/vda`); and that a VM has no
  `CONTAINER_ID` or `CONTAINER_API_KEY`, hence the watchdog key. Not yet seen: that vast.ai
  accepts the destroy-only permissions above (with `"id": {"gte": 1}`; the docs show `eq`
  for destroy), and that such a key's DELETE destroys a VM. vast.ai answers the first when the
  owner creates the key (an invalid permission is refused then). The second shows only if the
  watchdog ever reaches its deadline: its log records the HTTP code of every DELETE it sends.
  Until then, vastgpu's own `down` (with the owner's login) is what destroys a VM.
- **Paired stages.** Not stated by vast.ai, so the first paired rental is the test: that a
  key appended to a box's `authorized_keys` is accepted through the `ssh-url` host and port
  (vast.ai's ssh proxy, or the direct port) from another instance, that the box's sshd allows
  TCP forwarding, and that one instance can reach another's ssh port at all. Each failure stops
  the pair with ssh's message and destroys both.
- No command has been run against real vast.ai.

## Tests

`make check` runs the format check, lint, mypy over `src` and `tests`, the tests with branch
coverage of `src/vastgpu/core` (floor 80%, now 90%) and a detect-secrets scan of every tracked
file. It passes from a fresh clone in a clean shell and never touches the network.

- **Fakes.** A fake `vastai` (`tests/fakes/vastai`) placed first on PATH replays the fixtures
  in `tests/fixtures/` and logs its argv, so tests assert the exact commands; it can hold
  several instances at once, as a paired stage rents. A fake `ssh` does the same, tells
  instances apart by their known_hosts file, keeps what a pair writes to each box, can run the remote command locally (optionally on a PATH with only `tar` and
  `mkdir`, to show nothing needs rsync), and streams tar for push and pull. A fake
  `kaggle` answers in the 2.2.5 CLI's shapes, keeps what was uploaded, and can run the
  generated kernel script on the uploaded archives, so that script is tested end to end. No
  test calls the real Kaggle. `HOME` is a temp folder, so the real
  `~/.config/vastai` is out of reach, and a test fails if the real tools come first on PATH.
- **Markers.** Every test has exactly one tier, `unit`, `integration`, `e2e` or `live` (the run
  stops at collection otherwise), and `contract` is added on top. `make test-counts`: 133 unit,
  159 integration, 10 e2e, 4 live, 30 contract.
- **No network.** Any connect off this machine, or DNS lookup, raises in every non-live test and
  in the Python processes they start, the fakes included (`tests/netguard/`).
- **Deterministic.** Commands run in-process on a fake clock (`vastgpu.cli.CLOCK`) that moves
  only when the code sleeps, so timeouts, poll counts, ledger times, hours and cost are exact.
  The e2e tests run the installed `vastgpu` command in a fresh process and process group; they
  wait on its output, never with a sleep, and however a test ends its process is stopped
  (SIGTERM, then SIGKILL) and reaped, and a process that outlives it, the fake ssh included,
  fails the test. The watchdog script runs on a closed PATH of fakes (`curl`, `apt-get`, `sleep`, and
  `date`), so it never reaches vast.ai.
- **Mac watchdog.** The watcher runs on a fake clock against a fake vast.ai client: it sleeps
  to create + max_hours a minute at a time, destroys at once after a Mac slept through the
  deadline, leaves an instance that is already gone alone, retries errors at 10 s doubling to
  5 min, and destroys nothing once stopped. In-process CLI tests use a fake watcher
  (`vastgpu.cli.WATCHER`), so none starts a process: no key needed, the watcher started at
  create, stopped only after the destroy (and not after a failed one), no second ledger record
  when the deadline came first, a pair whose runner alone is watched from the Mac. Three e2e
  tests run the real detached process against the fake `vastai`: one destroys the instance after
  the process that started it has exited, one is stopped with its caffeinate, and the installed
  `vastgpu run-all` starts one and stops it at the end. Any watcher that outlives its test is
  killed and fails it.
- **Sweep.** On a fake clock against a fake vast.ai client: a rental past its deadline is
  destroyed, closed and billed while one not due is untouched; one already gone is closed
  without a destroy; errors are retried at 10 s and 20 s, and one still not confirmed gone stays
  recorded (exit 1) until a later sweep; a second sweep does nothing; a watchdog that closed it
  first leaves no second record; a rental watched inside is swept too; an unreadable state file
  fails the sweep but not the others. Through the CLI and the fake `vastai`, `up` and `run-all`
  sweep before their own search. The sweep agent runs against a fake `launchctl` (first on PATH;
  the tests check that) and a temp HOME: the plist's path and content, no key in it, reload,
  status and uninstall. An e2e test runs the plist's own command with only its own environment,
  as launchd would, and it sweeps.
- **Host keys.** The fake ssh checks host keys as OpenSSH does, and a box can present a new one
  on a given connection, as E's runner VM did while it booted. Tests:
  - a VM whose key changes once while it boots is pinned to the new key after the boot, with a
    warning naming both fingerprints;
  - a change after the pin still fails ("Host key verification failed.") and leaves the pin as
    it was;
  - a second change while booting is refused and the instance destroyed;
  - a VM that never says it booted is pinned after the wait;
  - a container pins at its first contact, with no boot wait.
  E's pair attempt 3 is replayed: it goes through with the boot wait, and fails as on the rental
  without it. The fingerprints match `ssh-keygen -l`. The change is read from what ssh printed
  on that rental (`tests/fixtures/recorded_ssh_host_key_changed.txt`).
- **The pair key.** The fake model box lets in only keys attached through `vastai attach ssh`,
  as vast.ai's did on 2026-11-04. A pair attaches its key through vast.ai, never sends a
  private key to vast.ai, and runs the preflight on the runner before any push, setup or run.
  The regression test drops the attach, as 0.12.0 did: the pair then stops at the preflight
  after 12 tries, with nothing heavy run, the model box's ssh setup saved and both destroyed.
  A key that arrives late is retried; a box that forbids forwarding fails at once; a key
  vast.ai refuses to attach destroys both. The preflight's own shell runs under bash against
  an `ssh` that answers with vast.ai's banner: a login, a refusal, and refused forwarding.
- **Power cuts.** The detached run's own scripts run for real under bash on this machine (the
  "ssh" is `bash -c`): a finished run's exit code and log, a run polled while it goes on (each
  log byte once), one whose process was killed without an exit code (crashed), one the instance
  never got (started, or crashed without a way to start it), a launch sent twice (one run), a
  log of more than 2 MiB read in pieces, and an unreachable instance waited on until vast.ai says
  it is gone. Through the CLI, with the fake `vastai` and `ssh` emulating the detached run:
  resume re-attaches to a run still going, one that finished while the Mac was off, one that
  crashed, and one the box never got; it closes a box that is gone, destroys one stuck booting
  past its recorded boot timeout, and carries one still booting, or up but not pushed, through
  to the end. `run-all` with a rental recorded resumes it; a rental another vastgpu drives is
  left to it; a state file from before 0.12.0 is refused; a Mac watchdog that died is started
  again for the same deadline; each rental records its timeouts and the sweep counts them; a
  pair re-attaches to its runner, or closes both when the runner is gone. An e2e test SIGKILLs
  a real `vastgpu run-all`'s process group mid-run (the run really detached on this machine),
  then `vastgpu resume` waits for the same run, pulls its result and destroys, with one log
  across the cut.
- **Contract tests** parse every vast.ai answer shape vastgpu relies on, including both
  field-name variants and the shapes it must refuse. No real vast.ai call has been recorded, so
  every fixture is synthetic; `tests/fixtures/README.md` lists each with its source, and a test
  fails if one is missing.
- **Provenance.** A run-all leaves exactly one valid `up` and `down` record, also after
  SIGINT/SIGTERM mid-run. A canary test puts fake keys in `VAST_API_KEY` and the key file, runs
  run-all, and checks that neither reaches the ledger, state, logs, the CLI's arguments or the
  output.
- **Live** (`make test-live`, the owner only): read-only, free calls to the real vast.ai with the
  owner's own login: the installed `vastai` version, a real H100 SXM offer search, the
  instance list, and the `cuda_vers` and `vms_enabled` search behaviour vastgpu relies on,
  parsed with the same schemas as the fixtures. Never part of `make test`.
