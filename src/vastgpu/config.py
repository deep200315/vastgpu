"""Tool settings from the environment (prefix VASTGPU_); see .env.example."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VASTGPU_", extra="forbid", frozen=True)

    home: Path = Field(default_factory=lambda: Path.home() / ".vastgpu")
    poll_seconds: float = Field(default=10.0, ge=0)
    boot_timeout_s: float = Field(default=1200.0, gt=0)
    arm_timeout_s: float = Field(default=600.0, gt=0)
    destroy_timeout_s: float = Field(default=180.0, gt=0)
    # VMs boot more slowly than containers ("Slower creation and boot times", docs.vast.ai
    # virtual-machines page, which gives no figures), so vm stages wait twice as long.
    vm_boot_timeout_s: float = Field(default=2400.0, gt=0)
    vm_arm_timeout_s: float = Field(default=1200.0, gt=0)
