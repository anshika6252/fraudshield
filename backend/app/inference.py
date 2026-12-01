"""Load and score with the trusted local chronological XGBoost bundle."""

import json
import logging
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field

from app.schemas import TransactionInput

if TYPE_CHECKING:
    from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
MODEL_VERSION = "xgboost-chronological-v1"
# Release digest of the trusted native bundle selected for this demo.
MODEL_SHA256 = "baf1bebc527882d2d60fb17d3106e53a0800014afcb895a12d9fb1a71d0fc9a9"
FEATURE_ORDER = tuple(TransactionInput.model_fields)


class ModelMetadata(BaseModel):
    model_version: Literal["xgboost-chronological-v1"]
    feature_order: list[str]
    threshold: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
    calibration_status: Literal["uncalibrated"]
    library_versions: dict[str, str]


class InferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class InferenceService:
    model: "XGBClassifier"
    metadata: ModelMetadata

    def predict(self, transaction: TransactionInput) -> tuple[float, int]:
        import numpy as np
        from xgboost.core import XGBoostError

        row = np.array([[getattr(transaction, name) for name in FEATURE_ORDER]], dtype=np.float64)
        # XGBoost represents features as float32, so detect finite inputs outside its range.
        if np.any(np.abs(row) > np.finfo(np.float32).max):
            raise ValueError("Transaction features exceed the supported numerical range.")
        try:
            probabilities = self.model.predict_proba(row)
            score = float(probabilities[0, 1])
        except (XGBoostError, ValueError, IndexError) as error:
            raise InferenceError("Model scoring failed.") from error
        if not isfinite(score) or not 0 <= score <= 1:
            raise InferenceError("Model returned a score outside [0, 1].")
        return score, int(score >= self.metadata.threshold)


def load_inference(directory: Path) -> InferenceService | None:
    try:
        from xgboost import XGBClassifier, __version__
        from xgboost.core import XGBoostError
    except (ImportError, OSError) as error:
        logger.warning("Prediction model unavailable: %s", type(error).__name__)
        return None

    try:
        metadata = ModelMetadata.model_validate_json(
            (directory / "metadata.json").read_bytes()
        )
        if metadata.feature_order != list(FEATURE_ORDER):
            raise ValueError("Incompatible feature order")
        if metadata.library_versions.get("xgboost") != __version__:
            raise ValueError("Incompatible XGBoost version")
        model_bytes = bytearray((directory / "model.ubj").read_bytes())
        if sha256(model_bytes).hexdigest() != MODEL_SHA256:
            raise ValueError("Incompatible artifact checksum")
        model = XGBClassifier(n_jobs=1, device="cpu")
        model.load_model(model_bytes)
        booster = model.get_booster()
        objective = json.loads(booster.save_config())["learner"]["objective"]["name"]
        if (
            booster.num_features() != len(FEATURE_ORDER)
            or objective != "binary:logistic"
            or model.n_classes_ != 2
            or booster.feature_names not in (None, list(FEATURE_ORDER))
        ):
            raise ValueError("Incompatible model structure")
    except (OSError, ValueError, XGBoostError, KeyError, TypeError, AttributeError) as error:
        logger.warning("Could not load prediction model from %s (%s)", directory, type(error).__name__)
        return None
    return InferenceService(model, metadata)
