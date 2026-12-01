from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FRAUDSHIELD_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_path: Path = Path("data/fraudshield.sqlite3")
    model_dir: Path = Path("../artifacts/xgboost-comparison-v1/xgboost-chronological-v1")
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def sqlite_path(self) -> Path:
        return BACKEND_DIR / self.database_path

    @property
    def model_path(self) -> Path:
        return BACKEND_DIR / self.model_dir
