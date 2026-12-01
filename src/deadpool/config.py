"""Configuration and artifact path resolution for Deadpool AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "artifacts"

_ENV_LOADED = False


def load_local_env(env_path: Path | None = None, *, force: bool = False) -> None:
    """Populate os.environ from a local .env file without overriding existing variables."""
    global _ENV_LOADED
    if _ENV_LOADED and not force and env_path is None:
        return

    target = env_path or (ROOT_DIR / ".env")
    if env_path is None:
        _ENV_LOADED = True
    if not target.is_file():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from environment variables and repo defaults."""

    artifacts_dir: Path
    models_dir: Path
    reports_dir: Path
    champion_pipeline_path: Path
    champion_config_path: Path
    portable_npz_path: Path
    portable_json_path: Path
    api_host: str
    api_port: int
    api_url: str
    dataset_base_closure_rate: float = 0.203


def get_settings() -> Settings:
    """Build runtime settings from environment variables with local defaults."""
    load_local_env()
    artifacts_dir = Path(os.getenv("DEADPOOL_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))).resolve()
    models_dir = Path(os.getenv("DEADPOOL_MODELS_DIR", str(artifacts_dir / "models"))).resolve()
    reports_dir = Path(os.getenv("DEADPOOL_REPORTS_DIR", str(artifacts_dir / "reports"))).resolve()
    champion_pipeline_path = Path(
        os.getenv("DEADPOOL_MODEL_PATH", str(models_dir / "champion_pipeline.joblib"))
    ).resolve()
    champion_config_path = Path(
        os.getenv("DEADPOOL_CONFIG_PATH", str(models_dir / "champion_config.joblib"))
    ).resolve()
    portable_npz_path = Path(
        os.getenv("DEADPOOL_PORTABLE_NPZ_PATH", str(models_dir / "champion_portable.npz"))
    ).resolve()
    portable_json_path = Path(
        os.getenv("DEADPOOL_PORTABLE_JSON_PATH", str(models_dir / "champion_portable.json"))
    ).resolve()
    api_host = os.getenv("DEADPOOL_API_HOST", "127.0.0.1")
    api_port = int(os.getenv("DEADPOOL_API_PORT", "8000"))
    api_url = os.getenv("DEADPOOL_API_URL", f"http://{api_host}:{api_port}").rstrip("/")

    return Settings(
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        champion_pipeline_path=champion_pipeline_path,
        champion_config_path=champion_config_path,
        portable_npz_path=portable_npz_path,
        portable_json_path=portable_json_path,
        api_host=api_host,
        api_port=api_port,
        api_url=api_url,
    )
