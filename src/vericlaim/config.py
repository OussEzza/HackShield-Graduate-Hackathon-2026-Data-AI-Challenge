"""Application configuration and documented decision/scoring constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_repo_root() -> Path:
    """Locate the repository root containing the contracts directory."""
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "contracts" / "evidence-store.schema.json").exists():
            return parent
    return Path.cwd().resolve()


@dataclass(frozen=True)
class FraudScoringConfig:
    """Explicit, documented weights and thresholds for the fraud-risk engine."""

    baseline_score: float = 0.05
    backdated_estimate_weight: float = 0.40
    severe_amount_inflation_weight: float = 0.35
    moderate_amount_mismatch_weight: float = 0.15
    policy_period_conflict_weight: float = 0.45
    damage_image_contradiction_weight: float = 0.25
    overnight_high_claim_weight: float = 0.12
    recent_policy_high_claim_weight: float = 0.12
    excluded_peril_exposure_factor: float = 0.20

    low_risk_max: float = 0.30
    medium_risk_max: float = 0.60

    severe_amount_ratio_threshold: float = 2.0
    moderate_amount_diff_ratio_threshold: float = 0.15
    high_claim_amount_eur: float = 5000.0
    recent_policy_days_threshold: int = 180


@dataclass(frozen=True)
class ImageQualityThresholds:
    """Thresholds for raster image quality checks."""

    min_width_px: int = 200
    min_height_px: int = 150
    min_laplacian_variance: float = 35.0
    min_mean_brightness: float = 20.0
    max_mean_brightness: float = 245.0


@dataclass(frozen=True)
class DecisionThresholds:
    """Conservative confidence and routing thresholds for the BlindArbiter."""

    min_auto_confidence: float = 0.70
    max_auto_fraud_score: float = 0.29


FRAUD_SCORING = FraudScoringConfig()
IMAGE_QUALITY = ImageQualityThresholds()
DECISION_THRESHOLDS = DecisionThresholds()

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".svg", ".png", ".jpg", ".jpeg", ".webp"})
ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})
ALLOWED_FORM_EXTENSIONS: frozenset[str] = frozenset({".json"})
ALLOWED_ALL_EXTENSIONS: frozenset[str] = (
    ALLOWED_IMAGE_EXTENSIONS | ALLOWED_DOCUMENT_EXTENSIONS | ALLOWED_FORM_EXTENSIONS
)

ALLOWED_MIME_BY_EXTENSION: dict[str, frozenset[str]] = {
    ".json": frozenset({"application/json", "text/plain", "text/json"}),
    ".txt": frozenset({"text/plain"}),
    ".pdf": frozenset({"application/pdf"}),
    ".svg": frozenset({"image/svg+xml", "text/xml", "application/xml"}),
    ".png": frozenset({"image/png"}),
    ".jpg": frozenset({"image/jpeg"}),
    ".jpeg": frozenset({"image/jpeg"}),
    ".webp": frozenset({"image/webp"}),
}

ESTIMATED_LOCAL_COST_USD: float = 0.0
ESTIMATED_LLM_COST_PER_CLAIM_USD: float = 0.004


class Settings(BaseSettings):
    """Runtime settings loaded safely from environment variables or local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["local", "gemini", "openai", "groq", "ollama"] = "local"
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 20.0

    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"

    groq_api_key: str | None = Field(default=None, repr=False)
    groq_model: str = "llama-3.3-70b-versatile"

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"

    yolo_model_path: Path = Field(
        default_factory=lambda: find_repo_root() / "models" / "vehide_yolov8.onnx"
    )
    yolo_conf_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45

    max_upload_size_mb: int = 10
    log_level: str = "INFO"

    repo_root: Path = Field(default_factory=find_repo_root)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def schema_path(self) -> Path:
        return self.repo_root / "contracts" / "evidence-store.schema.json"

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "data"

    @property
    def sample_claim_dir(self) -> Path:
        return self.data_dir / "sample-claim"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic-dataset"

    @property
    def contract_path(self) -> Path:
        return self.synthetic_dir / "contracts" / "auto-policy-synthetic.md"

    @property
    def results_dir(self) -> Path:
        return self.repo_root / "results"
