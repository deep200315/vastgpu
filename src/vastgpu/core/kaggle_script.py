"""The files `push` uploads for a Kaggle stage: the code dataset's metadata, and the private
script kernel (its metadata and the one Python file it runs).

Kaggle unpacks an uploaded .tar.gz into a folder named after it (seen on the first real run,
2026-11-03: the dataset listed vastgpu-<repo>-<sha>/... and no archive), so the kernel takes
either form. It places the committed code, runs the stage's setup and run with
the VASTGPU_* variables, and copies the results paths into the output directory, which
`kaggle kernels output` downloads. It always exits 0 and writes vastgpu-exit.json, so the output
and the stage's own exit code can be pulled even when the stage fails.

Field names and values: kaggle-cli docs/kernels_metadata.md and docs/datasets_metadata.md;
kaggle 2.2.5 accepts JSON booleans (`get_bool`). The dataset slug must be 3-50 characters and
its title 6-50; a kernel's title must slugify to its id (kaggle prints a warning otherwise).
"""

import json
from dataclasses import dataclass
from typing import Any

from vastgpu.schemas.project import KaggleStage

SCRIPT_FILE = "vastgpu_run.py"
EXIT_FILE = "vastgpu-exit.json"


@dataclass(frozen=True)
class Archive:
    file: str  # vastgpu-<repo>-<sha12>.tar.gz, as uploaded into the dataset
    remote_dir: str  # where it unpacks, under the kernel's temp dir


def kernel_slug(label: str) -> str:
    return f"vastgpu-{label}"


def dataset_slug(label: str) -> str:
    return f"vastgpu-{label}-code"


def check_names(label: str) -> None:
    if len(dataset_slug(label)) > 50:
        raise ValueError(
            f"Kaggle allows 50 characters in a dataset slug; {dataset_slug(label)!r} is longer. "
            f"Shorten the project or stage name."
        )


def dataset_metadata(user: str, label: str) -> dict[str, Any]:
    return {
        "title": f"vastgpu {label} code",
        "id": f"{user}/{dataset_slug(label)}",
        "licenses": [{"name": "other"}],
    }


def kernel_metadata(user: str, label: str, stage: KaggleStage) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": f"{user}/{kernel_slug(label)}",
        "title": f"vastgpu {label}",  # slugifies to the id
        "code_file": SCRIPT_FILE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": stage.gpu,
        "enable_tpu": False,
        "enable_internet": stage.enable_internet,
        "dataset_sources": [f"{user}/{dataset_slug(label)}", *stage.datasets],
        "competition_sources": [],
        "kernel_sources": list(stage.kernel_sources),
        "model_sources": [],
    }
    if stage.gpu:  # a CPU session names no accelerator
        meta["machine_shape"] = stage.machine_shape
    return meta


_TEMPLATE = '''"""vastgpu runner for {label}, written by vastgpu (regenerated on every push).

Unpacks the committed code from this kernel's private dataset, runs the stage's setup and run,
and copies the results paths into the output directory. Always exits 0 and writes
{exit_file}, so the output and the stage's exit code can be pulled even when the stage fails.
VASTGPU_KAGGLE_INPUT / _WORKING / _BASE move the three directories (to run it outside Kaggle).
"""

import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CONFIG = json.loads({config!r})
INPUT = Path(os.environ.get("VASTGPU_KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("VASTGPU_KAGGLE_WORKING", "/kaggle/working"))
BASE = Path(os.environ.get("VASTGPU_KAGGLE_BASE", os.path.join(tempfile.gettempdir(), "vastgpu")))


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def find(name, want_dir):
    # Where Kaggle mounts a dataset is not documented, so search the whole input tree.
    for root, dirs, files in os.walk(INPUT):
        if name in (dirs if want_dir else files):
            return Path(root) / name
    return None


def unpack(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def copy_unpacked(folder, dest):
    # Kaggle unpacks an uploaded .tar.gz into a folder named after it, on a read-only mount:
    # copy it and make the copy writable (setup may create a .venv or a build dir in it).
    shutil.copytree(folder, dest, dirs_exist_ok=True)
    for root, dirs, files in os.walk(dest):
        for name in dirs:
            path = os.path.join(root, name)
            os.chmod(path, os.stat(path).st_mode | stat.S_IRWXU)
        for name in files:
            path = os.path.join(root, name)
            if not os.path.islink(path):
                os.chmod(path, os.stat(path).st_mode | stat.S_IRUSR | stat.S_IWUSR)
    os.chmod(dest, os.stat(dest).st_mode | stat.S_IRWXU)


def place(item):
    dest = BASE / item["remote_dir"].lstrip("/")
    archive = find(item["file"], want_dir=False)
    if archive is not None:
        unpack(archive, dest)
        return
    folder = find(item["file"][: -len(".tar.gz")], want_dir=True)
    if folder is not None:
        copy_unpacked(folder, dest)
        return
    raise RuntimeError(
        item["file"] + " is not in the dataset under " + str(INPUT) + ", packed or unpacked"
    )


def main():
    report = {{"started_at": now(), "exit_code": None, "missing_results": [], "error": None}}
    try:
        for item in CONFIG["archives"]:
            place(item)
        project = BASE / CONFIG["remote_dir"].lstrip("/")
        env = dict(os.environ)
        env.update(CONFIG["env"])
        command = "( " + CONFIG["setup"] + " ) && ( " + CONFIG["run"] + " )"
        print("vastgpu: running stage " + CONFIG["stage"] + " in " + str(project), flush=True)
        report["exit_code"] = subprocess.call(["bash", "-c", command], cwd=project, env=env)
        for rel in CONFIG["results"]:
            src, dst = project / rel, WORKING / rel
            if not src.exists():
                report["missing_results"].append(rel)
            elif src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    except Exception as error:  # reported in the exit file, never lost
        report["error"] = type(error).__name__ + ": " + str(error)
    report["ended_at"] = now()
    WORKING.mkdir(parents=True, exist_ok=True)
    (WORKING / "{exit_file}").write_text(json.dumps(report, indent=2) + "\\n")
    print("vastgpu: " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
'''


def render_script(
    *,
    label: str,
    stage: KaggleStage,
    remote_dir: str,
    archives: list[Archive],
    env: dict[str, str],
) -> str:
    config = {
        "stage": stage.name,
        "remote_dir": remote_dir,
        "archives": [{"file": a.file, "remote_dir": a.remote_dir} for a in archives],
        "setup": stage.setup,
        "run": stage.run,
        "results": stage.results,
        "env": env,
    }
    return _TEMPLATE.format(label=label, exit_file=EXIT_FILE, config=json.dumps(config))
