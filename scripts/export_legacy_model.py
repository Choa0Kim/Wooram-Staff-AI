"""Convert the legacy XGBoost pickle into XGBoost's native UBJSON format and prove equivalence.

Source: https://github.com/Fisa5th-AI-Final-Wooram/LLM.git at commit
3c658ba236b83aa52c430b7762ab95dfc2c57499, app/model/xgboost_model_original_features.pkl.
The legacy repository is read-only; mount its model directory read-only.

Run in the same base image as the AI service, with pinned packages:

    docker run --rm -v "<legacy app/model>:/legacy:ro" -v "<wooram-staff-ai>:/repo" \
      -v "<_workspace/wooram-staff-ai>:/ws" python:3.12.11-slim sh -c \
      "pip install -q xgboost-cpu==3.1.2 numpy==2.5.5 pandas==2.3.3 && \
       python -I /repo/scripts/export_legacy_model.py \
         --pickle /legacy/xgboost_model_original_features.pkl \
         --out-dir /repo/ai/models --report /ws/02_model-port-report.json"

Steps:
1. Check the source sha256 and list the pickle's imports from opcodes before
   unpickling anything; refuse anything outside the allow-list.
2. Unpickle, keep only the boosting rounds that prediction uses
   (best_iteration + 1), and save them as `.ubj` plus a metadata JSON.
3. Reload the `.ubj` into a fresh Booster and compare probabilities and SHAP
   values against the original sklearn wrapper.
4. Negative control: predicting with every stored round (the trap) must fail
   the same comparison, which proves the comparison can detect a difference.
5. Measure single-row latency with the default thread count and with one thread.

pandas is used here only to feed the original sklearn wrapper; the AI service
runtime does not need it.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import pickle
import pickletools
import sys
import time
import warnings
from pathlib import Path

import numpy as np

SOURCE = {
    "repository": "https://github.com/Fisa5th-AI-Final-Wooram/LLM.git",
    "commit": "3c658ba236b83aa52c430b7762ab95dfc2c57499",
    "path": "app/model/xgboost_model_original_features.pkl",
    "sha256": "8c8969225a08728e7ebd91891e3eb173ebd146232f487662024cf7e501b8c098",
}
ALLOWED_IMPORTS = {
    "xgboost.sklearn.XGBClassifier",
    "xgboost.core.Booster",
    "builtins.bytearray",
    "collections.OrderedDict",
}
MODEL_STEM = "xgb-lc-grade-v1"
MODEL_VERSION = "xgb-lc-grade-" + SOURCE["sha256"][:8]
# Reversed relative to the legacy service (0=G ... 6=A); see class_to_grade_basis below.
CLASS_TO_GRADE = {str(index): grade for index, grade in enumerate("GFEDCBA")}
TOLERANCE = 1e-6
SEED = 20261124


def pickle_imports(data: bytes) -> set[str]:
    """Every global the unpickler would import, read from opcodes without executing them."""
    imports: set[str] = set()
    recent: list[str] = []
    for opcode, arg, _pos in pickletools.genops(data):
        if opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            recent = (recent + [arg])[-2:]
        elif opcode.name == "STACK_GLOBAL":
            imports.add(".".join(recent[-2:]))
        elif opcode.name in ("GLOBAL", "INST"):
            imports.add(str(arg).replace(" ", "."))
    return imports


def split_statistics(booster, features: list[str]) -> dict[str, dict]:
    """Split counts and threshold ranges per feature, from the JSON tree dump."""
    thresholds: dict[str, list[float]] = {name: [] for name in features}
    indicator_splits = {name: 0 for name in features}

    def walk(node: dict) -> None:
        if "split" not in node:
            return
        if "split_condition" in node:
            thresholds[node["split"]].append(float(node["split_condition"]))
        else:
            indicator_splits[node["split"]] += 1
        for child in node.get("children", []):
            walk(child)

    for text in booster.get_dump(dump_format="json"):
        walk(json.loads(text))

    stats: dict[str, dict] = {}
    for name in features:
        values = np.asarray(thresholds[name], dtype=float)
        entry: dict = {
            "used_in_model": bool(values.size or indicator_splits[name]),
            "split_count": int(values.size),
            "indicator_split_count": indicator_splits[name],
        }
        if values.size:
            q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95])
            entry.update(
                {
                    "split_min": float(values.min()),
                    "split_p05": float(q05),
                    "split_p50": float(q50),
                    "split_p95": float(q95),
                    "split_max": float(values.max()),
                }
            )
            distinct = np.unique(np.round(values, 6))
            if distinct.size <= 8:
                entry["thresholds"] = distinct.tolist()
        stats[name] = entry
    return stats


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def softmax(margin: np.ndarray) -> np.ndarray:
    shifted = np.exp(margin - margin.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def percentile(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 3)


def time_calls(fn, repeats: int) -> dict:
    for _ in range(3):
        fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return {"n": repeats, "p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pickle", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    # 1. Verify before unpickling.
    data = args.pickle.read_bytes()
    source_sha = hashlib.sha256(data).hexdigest()
    if source_sha != SOURCE["sha256"]:
        print(f"FAIL source sha256 {source_sha} != {SOURCE['sha256']}")
        return 1
    imports = pickle_imports(data)
    if not imports <= ALLOWED_IMPORTS:
        print(f"FAIL unexpected pickle imports: {sorted(imports - ALLOWED_IMPORTS)}")
        return 1

    import pandas as pd
    import xgboost as xgb

    # 2. Load, slice to the rounds prediction uses, save.
    with warnings.catch_warnings(record=True) as load_warnings:
        warnings.simplefilter("always")
        model = pickle.loads(data)
    source_booster = model.get_booster()
    features = list(source_booster.feature_names)
    feature_types = list(source_booster.feature_types)
    best_iteration = int(model.best_iteration)
    num_class = int(model.n_classes_)
    rounds_in_source = source_booster.num_boosted_rounds()
    used_rounds = best_iteration + 1

    sliced = source_booster[0:used_rounds]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ubj_path = args.out_dir / f"{MODEL_STEM}.ubj"
    meta_path = args.out_dir / f"{MODEL_STEM}.meta.json"
    sliced.save_model(str(ubj_path))

    # 3. Reload into a fresh Booster, exactly as the service will.
    with warnings.catch_warnings(record=True) as reload_warnings:
        warnings.simplefilter("always")
        candidate = xgb.Booster(model_file=str(ubj_path))
    checks = {
        "feature_names_match": list(candidate.feature_names) == features,
        "feature_types_match": list(candidate.feature_types) == feature_types,
        "rounds_match": candidate.num_boosted_rounds() == used_rounds,
    }
    iteration_range = (0, used_rounds)

    stats = split_statistics(candidate, features)
    rng = np.random.default_rng(SEED)
    n_features = len(features)
    split_scale = np.full((256, n_features), np.nan, dtype=np.float32)
    for column, name in enumerate(features):
        entry = stats[name]
        if "split_min" in entry:
            low, high = entry["split_min"], entry["split_max"]
            span = max(high - low, 1.0)
            split_scale[:, column] = rng.uniform(low - 0.1 * span, high + 0.1 * span, size=256)
        elif entry["indicator_split_count"]:
            split_scale[:, column] = rng.integers(0, 2, size=256)
    inputs = {
        "zeros": np.zeros((1, n_features), dtype=np.float32),
        "all_missing": np.full((1, n_features), np.nan, dtype=np.float32),
        "random_normal_64": rng.normal(size=(64, n_features)).astype(np.float32),
        "split_range_256": split_scale,
    }

    comparisons = {}
    worst = {"probability": 0.0, "shap": 0.0, "additivity": 0.0}
    for name, matrix in inputs.items():
        frame = pd.DataFrame(matrix, columns=features)
        reference_proba = model.predict_proba(frame)
        dmatrix = xgb.DMatrix(matrix, feature_names=features, feature_types=feature_types, missing=np.nan)
        candidate_proba = candidate.predict(dmatrix, iteration_range=iteration_range)
        reference_shap = source_booster.predict(dmatrix, pred_contribs=True, iteration_range=iteration_range)
        candidate_shap = candidate.predict(dmatrix, pred_contribs=True, iteration_range=iteration_range)
        candidate_margin = candidate.predict(dmatrix, output_margin=True, iteration_range=iteration_range)
        trap_proba = source_booster.predict(dmatrix, iteration_range=(0, rounds_in_source))
        entry = {
            "rows": int(matrix.shape[0]),
            "probability_max_abs_err": float(np.abs(candidate_proba - reference_proba).max()),
            "shap_max_abs_err": float(np.abs(candidate_shap - reference_shap).max()),
            "shap_additivity_max_abs_err": float(np.abs(candidate_shap.sum(axis=-1) - candidate_margin).max()),
            "softmax_margin_vs_probability_max_abs_err": float(np.abs(softmax(candidate_margin) - candidate_proba).max()),
            "negative_control_all_rounds_max_abs_err": float(np.abs(trap_proba - reference_proba).max()),
            "predicted_class_counts": {
                str(k): int(v) for k, v in zip(*np.unique(candidate_proba.argmax(axis=1), return_counts=True))
            },
        }
        comparisons[name] = entry
        worst["probability"] = max(worst["probability"], entry["probability_max_abs_err"])
        worst["shap"] = max(worst["shap"], entry["shap_max_abs_err"])
        worst["additivity"] = max(worst["additivity"], entry["shap_additivity_max_abs_err"])

    equivalence_pass = worst["probability"] <= TOLERANCE and worst["shap"] <= TOLERANCE
    trap_errors = [c["negative_control_all_rounds_max_abs_err"] for c in comparisons.values()]
    negative_control_failed_as_expected = max(trap_errors) > TOLERANCE

    # 5. Latency of the candidate, one row.
    row = xgb.DMatrix(inputs["split_range_256"][:1], feature_names=features, feature_types=feature_types, missing=np.nan)
    latency = {}
    for label, nthread in (("nthread_default", None), ("nthread_1", 1)):
        booster = xgb.Booster(model_file=str(ubj_path))
        if nthread is not None:
            booster.set_param({"nthread": nthread})
        latency[label] = {
            "predict_1row": time_calls(lambda b=booster: b.predict(row, iteration_range=iteration_range), 100),
            "shap_1row": time_calls(
                lambda b=booster: b.predict(row, pred_contribs=True, iteration_range=iteration_range), 30
            ),
        }

    ubj_sha = sha256_file(ubj_path)
    meta = {
        "model_version": MODEL_VERSION,
        "model_file": ubj_path.name,
        "model_sha256": ubj_sha,
        "format": "xgboost-ubjson",
        "generated_by": "scripts/export_legacy_model.py",
        "xgboost_version": xgb.__version__,
        "objective": str(getattr(model, "objective", "")),
        "num_class": num_class,
        "boosted_rounds": used_rounds,
        "iteration_range": list(iteration_range),
        "missing_value": "NaN",
        "source": {**SOURCE, "rounds_in_source": rounds_in_source, "best_iteration_in_source": best_iteration},
        "class_to_grade": CLASS_TO_GRADE,
        "class_to_grade_status": "inferred_from_model_behavior",
        "class_to_grade_basis": [
            "No XGBoost training code or notebook exists in the read-only legacy sources, so the "
            "label encoding cannot be read from code.",
            "The legacy service maps indices 0..6 to A..G (app/pipelines/line1_predict.py:61), and the "
            "sibling LightGBM script encodes LC_grade with LabelEncoder (app/services/ml_model.py:48-49). "
            "The model's behaviour contradicts that order.",
            "One-lever-at-a-time sweep (2026-11-24) over 6 age x sex base groups and 10 risk levers: "
            "52 of 60 comparisons of the safest versus riskiest value moved toward a lower class index; "
            "LC_mths_since_last_delinq was the only lever moving the other way (6 of 6). Some levers "
            "are non-monotonic between the endpoints.",
            "An all-zero row (annual income 0) predicts class 0 with probability 0.55.",
            "Decision 2026-11-25 (user): read higher class index as better grade, 0=G ... 6=A.",
        ],
        "features": [{"name": name, "type": feature_types[i], **stats[name]} for i, name in enumerate(features)],
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    report = {
        "result": "PASS" if (all(checks.values()) and equivalence_pass and negative_control_failed_as_expected) else "FAIL",
        "tolerance": TOLERANCE,
        "structure_checks": checks,
        "equivalence_pass": equivalence_pass,
        "negative_control_failed_as_expected": negative_control_failed_as_expected,
        "worst": {**worst, "negative_control": max(trap_errors)},
        "comparisons": comparisons,
        "model_version": MODEL_VERSION,
        "model_file": ubj_path.name,
        "model_sha256": ubj_sha,
        "model_bytes": ubj_path.stat().st_size,
        "source_bytes": len(data),
        "rounds_in_source": rounds_in_source,
        "rounds_exported": used_rounds,
        "features_used": sum(1 for s in stats.values() if s["used_in_model"]),
        "features_unused": [name for name in features if not stats[name]["used_in_model"]],
        "load_warnings": [str(w.message)[:300] for w in load_warnings],
        "reload_warnings": [str(w.message)[:300] for w in reload_warnings],
        "latency": latency,
        "versions": {p: md.version(p) for p in ("xgboost-cpu", "numpy", "pandas")} | {"python": sys.version.split()[0]},
        "seed": SEED,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"{report['result']} equivalence={equivalence_pass} "
        f"negative_control_failed={negative_control_failed_as_expected} "
        f"prob_err={worst['probability']:.2e} shap_err={worst['shap']:.2e} "
        f"trap_err={max(trap_errors):.2e} structure={checks}"
    )
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
