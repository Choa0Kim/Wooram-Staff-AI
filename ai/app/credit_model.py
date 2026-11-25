"""Real inference for the legacy XGBoost credit model.

The model file and its metadata are produced by scripts/export_legacy_model.py and
committed under ai/models/. Design choices (see D-032):

- Load once per process behind a lock, and warm up at startup, instead of loading
  per request.
- Feed a float32 array in the metadata's feature order; missing values stay NaN
  (never filled with 0) so XGBoost's learned missing branches apply.
- Use the metadata's iteration_range for both probabilities and SHAP, so the
  explanation describes exactly the model that produced the prediction.
- No pandas and no shap package: XGBoost's own pred_contribs computes TreeSHAP.
- nthread defaults to 1: single-row prediction is dominated by thread start-up
  (p50 0.081 ms with 1 thread vs 5.192 ms with the default, 02_model-port-report.json).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("uvicorn.error")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "xgb-lc-grade-v1.ubj"


class CreditModelError(RuntimeError):
    """The model could not be loaded or does not match its metadata."""


@dataclass(frozen=True)
class CreditPrediction:
    class_index: int
    probabilities: np.ndarray  # (num_class,)
    contributions: np.ndarray  # (num_features,) SHAP values for the predicted class
    bias: float


class CreditModel:
    def __init__(self, model_path: Path, nthread: int) -> None:
        import xgboost as xgb

        meta_path = model_path.with_name(model_path.stem + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        booster = xgb.Booster(model_file=str(model_path))
        names = [feature["name"] for feature in meta["features"]]
        if list(booster.feature_names or []) != names:
            raise CreditModelError("model feature names or order differ from the metadata")
        if booster.num_boosted_rounds() != meta["iteration_range"][1]:
            raise CreditModelError("model boosting rounds differ from the metadata iteration_range")
        booster.set_param({"nthread": nthread})

        self._xgb = xgb
        self._booster = booster
        self._predict_lock = threading.Lock()
        self.meta = meta
        self.model_version: str = meta["model_version"]
        self.feature_names: list[str] = names
        self.feature_types: list[str] = [feature["type"] for feature in meta["features"]]
        self.iteration_range: tuple[int, int] = tuple(meta["iteration_range"])
        self.class_to_grade: dict[int, str] = {int(k): v for k, v in meta["class_to_grade"].items()}
        self.nthread = nthread

    def _dmatrix(self, features: dict[str, float | None]):
        row = np.array(
            [[np.nan if features[name] is None else float(features[name]) for name in self.feature_names]],
            dtype=np.float32,
        )
        return self._xgb.DMatrix(row, feature_names=self.feature_names, feature_types=self.feature_types, missing=np.nan)

    def predict(self, features: dict[str, float | None]) -> CreditPrediction:
        dmatrix = self._dmatrix(features)
        # One lock keeps prediction safe under the threadpool that runs sync endpoints;
        # at ~2 ms per call it is not the bottleneck at demo load (revisit in load testing).
        with self._predict_lock:
            probabilities = self._booster.predict(dmatrix, iteration_range=self.iteration_range)[0]
            contributions = self._booster.predict(dmatrix, pred_contribs=True, iteration_range=self.iteration_range)[0]
        index = int(np.argmax(probabilities))
        return CreditPrediction(
            class_index=index,
            probabilities=probabilities,
            contributions=contributions[index, :-1],
            bias=float(contributions[index, -1]),
        )

    def margin(self, features: dict[str, float | None]) -> np.ndarray:
        """Raw per-class scores, used to check that SHAP values add up."""
        with self._predict_lock:
            return self._booster.predict(self._dmatrix(features), output_margin=True, iteration_range=self.iteration_range)[0]


_load_lock = threading.Lock()
_model: CreditModel | None = None
_load_error: str | None = None


def get_credit_model() -> CreditModel:
    """Return the process-wide model, loading it on first use. A load failure is cached."""
    global _model, _load_error
    if _model is not None:
        return _model
    with _load_lock:
        if _model is None and _load_error is None:
            path = Path(os.getenv("CREDIT_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
            nthread = int(os.getenv("CREDIT_MODEL_NTHREAD", "1"))
            started = time.perf_counter()
            try:
                _model = CreditModel(path, nthread)
                logger.info(
                    "credit model loaded version=%s path=%s nthread=%d load_ms=%d",
                    _model.model_version, path, nthread, round((time.perf_counter() - started) * 1000),
                )
            except Exception as exc:  # noqa: BLE001 - any load failure becomes MODEL_UNAVAILABLE
                _load_error = f"{type(exc).__name__}: {exc}"
                logger.error("credit model load failed: %s", _load_error)
        if _model is None:
            raise CreditModelError(_load_error or "credit model unavailable")
        return _model


def loaded_model_version() -> str:
    return _model.model_version if _model is not None else "unavailable"


def reset_credit_model() -> None:
    """Forget the loaded model or cached failure (tests only)."""
    global _model, _load_error
    with _load_lock:
        _model = None
        _load_error = None
