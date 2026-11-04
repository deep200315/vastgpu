"""Tool settings from the environment (prefix VASTGPU_); see .env.example."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VASTGPU_", extra="forbid", frozen=True)

    home: Path = Field(default_factory=lambda: Path.home() / ".vastgpu")
    poll_seconds: float = Field(default=10.0, ge=0)
    boot_timeout_s: float = Field(default=1200.0, gt=0)
    arm_timeout_s: float = Field(default=900.0, gt=0)
    destroy_timeout_s: float = Field(default=180.0, gt=0)
    # How often the Mac asks a detached run (remote_run) whether it has finished.
    run_poll_seconds: float = Field(default=30.0, ge=0)
    # VMs boot more slowly than containers ("Slower creation and boot times", docs.vast.ai
    # virtual-machines page, which gives no figures), so vm stages wait twice as long.
    vm_boot_timeout_s: float = Field(default=2400.0, gt=0)
    vm_arm_timeout_s: float = Field(default=1800.0, gt=0)
    # After down, run-all reads the instance's billed cost from vast.ai's invoices this many
    # times, this far apart, until it is there; `ledger --reconcile` reads it again later.
    invoice_tries: int = Field(default=2, ge=1)
    invoice_wait_s: float = Field(default=60.0, ge=0)
    # Kaggle stages. The owner's Kaggle username names the private dataset and kernel; it is
    # not a secret, and vastgpu never reads ~/.kaggle for it.
    kaggle_user: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")
    # Kaggle's docs state no weekly GPU quota; 30 h is an assumption. `kaggle quota` shows the
    # account's real numbers.
    kaggle_weekly_gpu_hours: float = Field(default=30.0, gt=0)
    kaggle_poll_seconds: float = Field(default=60.0, ge=0)
    # How long push waits for Kaggle to process the code dataset before starting the kernel,
    # and how long run-all waits beyond the stage's timeout_hours (queueing, start-up).
    kaggle_dataset_timeout_s: float = Field(default=1800.0, gt=0)
    kaggle_queue_timeout_s: float = Field(default=3600.0, gt=0)
