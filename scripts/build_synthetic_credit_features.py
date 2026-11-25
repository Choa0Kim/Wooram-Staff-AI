"""Build the three synthetic credit-feature customers (C001 normal, C002 risk, C003 prime).

These are fictitious demo customers, not real people. Every value records where it came from:

- group_stats      value from one age x sex row of the legacy group statistics
                   (https://github.com/Fisa5th-AI-Final-Wooram/LLM.git @ 3c658ba,
                   app/data/stats_df.parquet, read-only, not copied)
- scenario_lever   risk/prime adjustment placed on the model's own split thresholds
                   (from ai/models/xgb-lc-grade-v1.meta.json)
- missing_no_data  used by the model, but no group statistic and not a scenario lever: null
- unused_by_model  never used in any split, so no value can change the output: null

All three customers share the same base group, so differences in the model output
come only from the scenario levers.

Run in the AI base image with pinned packages:

    docker run --rm -v "<legacy app/data>:/legacy:ro" -v "<wooram-staff-ai>:/repo" \
      python:3.12.11-slim sh -c "pip install -q xgboost-cpu==3.1.2 numpy==2.5.5 pandas==2.3.3 pyarrow && \
      python -I /repo/scripts/build_synthetic_credit_features.py --stats /legacy/stats_df.parquet \
        --meta /repo/ai/models/xgb-lc-grade-v1.meta.json \
        --out /repo/ai/app/fixtures/synthetic_credit_features.json"

Exit status is non-zero, and nothing is written, if a check fails:
all 72 features present, values numeric or null, credit (LC_*) values inside the
model's split range, and the risk customer graded worse than the prime customer
(compared by grade letter, using the class-to-grade mapping in the model metadata).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

STATS_SOURCE = {
    "repository": "https://github.com/Fisa5th-AI-Final-Wooram/LLM.git",
    "commit": "3c658ba236b83aa52c430b7762ab95dfc2c57499",
    "path": "app/data/stats_df.parquet",
}
BASE_GROUP = {"AGE_ORDINAL": 7, "SEX_CD": 1}
GRADE_ORDER = "ABCDEFG"  # best to worst

# feature -> how it moves risk. Values are placed on the model's split thresholds.
HIGHER_IS_RISKIER = ["LC_dti", "LC_bc_util", "LC_revol_util", "LC_revol_bal"]
LOWER_IS_RISKIER = ["LC_annual_inc"]
COUNT_LEVERS = ["LC_delinq_2yrs", "LC_inq_last_6mths", "학자금_연체횟수_분기"]

SCENARIOS = {
    "C001": ("normal", "기준 그룹 통계값 그대로인 보통 고객"),
    "C002": ("risk", "부채비율·이용률이 높고 최근 연체·조회가 있는 위험 고객"),
    "C003": ("prime", "부채비율·이용률이 낮고 연체가 없으며 근속이 긴 우량 고객"),
}


def number(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, 6)


def build_customer(scenario: str, base_row: dict, meta_features: dict) -> tuple[dict, dict, list[str]]:
    features: dict[str, float | None] = {}
    sources: dict[str, str] = {}
    adjustments: list[str] = []
    for name, spec in meta_features.items():
        if not spec["used_in_model"]:
            features[name], sources[name] = None, "unused_by_model"
        elif name in base_row:
            features[name], sources[name] = number(base_row[name]), "group_stats"
        else:
            features[name], sources[name] = None, "missing_no_data"

    def lever(name: str, value: float | None, why: str) -> None:
        features[name] = None if value is None else round(float(value), 6)
        sources[name] = "scenario_lever"
        adjustments.append(f"{name} = {features[name]} ({why})")

    # Levers without a group statistic need a value in every scenario.
    for name in COUNT_LEVERS:
        top = max(meta_features[name]["thresholds"])
        if scenario == "risk":
            lever(name, top, f"최상위 분기 기준값 {top} 이상")
        else:
            lever(name, 0, "모든 분기 기준값 미만(없음)")
    emp = meta_features["EMP_LENGTH_NUM"]
    if scenario == "risk":
        lever("EMP_LENGTH_NUM", 0, f"최하위 분기 기준값 {emp['split_min']} 미만")
    elif scenario == "prime":
        lever("EMP_LENGTH_NUM", emp["split_max"], "최상위 분기 기준값")
    else:
        lever("EMP_LENGTH_NUM", emp["split_p50"], "분기 기준값 중앙값")

    if scenario == "risk":
        for name in HIGHER_IS_RISKIER:
            lever(name, meta_features[name]["split_p95"], "분기 기준값 95백분위")
        for name in LOWER_IS_RISKIER:
            lever(name, meta_features[name]["split_p05"], "분기 기준값 5백분위")
        recent = meta_features["LC_mths_since_last_delinq"]["split_min"]
        lever("LC_mths_since_last_delinq", recent, f"최근 연체(최하위 분기 기준값 {recent}개월)")
    elif scenario == "prime":
        for name in HIGHER_IS_RISKIER:
            lever(name, meta_features[name]["split_p05"], "분기 기준값 5백분위")
        for name in LOWER_IS_RISKIER:
            lever(name, meta_features[name]["split_p95"], "분기 기준값 95백분위")
        lever("LC_mths_since_last_delinq", None, "연체 이력 없음(결측)")
    return features, sources, adjustments


def out_of_split_range(features: dict, meta_features: dict) -> list[str]:
    outside = []
    for name, value in features.items():
        spec = meta_features[name]
        if value is None or "split_min" not in spec:
            continue
        if "thresholds" in spec:  # discrete feature: any non-negative value is a valid bucket
            if value < 0:
                outside.append(name)
            continue
        # Lever values are rounded to 6 decimals; allow that rounding at the split edges.
        tolerance = 1e-6 * max(1.0, abs(spec["split_min"]), abs(spec["split_max"]))
        if not spec["split_min"] - tolerance <= value <= spec["split_max"] + tolerance:
            outside.append(name)
    return outside


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--meta", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import pandas as pd
    import xgboost as xgb

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    meta_features = {f["name"]: f for f in meta["features"]}
    feature_names = list(meta_features)
    booster = xgb.Booster(model_file=str(args.meta.parent / meta["model_file"]))
    booster.set_param({"nthread": 1})

    stats = pd.read_parquet(args.stats)
    rows = stats[
        (pd.to_numeric(stats["AGE_ORDINAL"]) == BASE_GROUP["AGE_ORDINAL"])
        & (pd.to_numeric(stats["SEX_CD"]) == BASE_GROUP["SEX_CD"])
    ]
    if len(rows) != 1:
        print(f"FAIL base group rows = {len(rows)}")
        return 1
    base_row = {k: v for k, v in rows.iloc[0].to_dict().items() if k in meta_features}

    customers = {}
    errors = []
    for customer_id, (scenario, description) in SCENARIOS.items():
        features, sources, adjustments = build_customer(scenario, base_row, meta_features)
        if list(features) != feature_names:
            errors.append(f"{customer_id}: feature keys differ from model order")
        outside = out_of_split_range(features, meta_features)
        if any(name.startswith("LC_") for name in outside):
            errors.append(f"{customer_id}: LC_* outside split range: {outside}")
        matrix = np.array([[np.nan if features[n] is None else features[n] for n in feature_names]], dtype=np.float32)
        dmatrix = xgb.DMatrix(
            matrix,
            feature_names=feature_names,
            feature_types=[meta_features[n]["type"] for n in feature_names],
            missing=np.nan,
        )
        proba = booster.predict(dmatrix, iteration_range=tuple(meta["iteration_range"]))[0]
        index = int(proba.argmax())
        customers[customer_id] = {
            "scenario": scenario,
            "description": description,
            "features": features,
            "sources": sources,
            "adjustments": adjustments,
            "out_of_split_range": outside,
            "expected": {
                "class_index": index,
                "credit_grade": meta["class_to_grade"][str(index)],
                "class_probabilities": {
                    meta["class_to_grade"][str(i)]: round(float(p), 4) for i, p in enumerate(proba)
                },
            },
        }
        print(customer_id, scenario, "->", customers[customer_id]["expected"]["credit_grade"],
              [round(float(p), 3) for p in proba], "outside:", outside)

    # Compare grade letters (A best ... G worst), independent of how class indices map to grades.
    risk = customers["C002"]["expected"]["credit_grade"]
    prime = customers["C003"]["expected"]["credit_grade"]
    directional = GRADE_ORDER.index(risk) > GRADE_ORDER.index(prime)
    if not directional:
        errors.append(f"directional check failed: risk grade {risk} is not worse than prime grade {prime}")

    if errors:
        print("FAIL")
        for error in errors:
            print("  -", error)
        return 1

    fixture = {
        "description": "가상의 데모 고객 3명의 신용 feature. 실제 고객이 아니다.",
        "generated_by": "scripts/build_synthetic_credit_features.py",
        "model_version": meta["model_version"],
        "model_sha256": meta["model_sha256"],
        "source_statistics": {
            **STATS_SOURCE,
            "sha256": hashlib.sha256(args.stats.read_bytes()).hexdigest(),
            "base_group": BASE_GROUP,
        },
        "value_rules": {
            "group_stats": "기준 그룹(나이×성별) 통계값",
            "scenario_lever": "모델 분기 기준값에 맞춘 위험/우량 조정",
            "missing_no_data": "모델이 쓰지만 통계가 없고 조정 대상도 아니라서 결측",
            "unused_by_model": "모델 분기에 한 번도 쓰이지 않아 어떤 값이든 결과가 같음; 결측",
        },
        "expected_note": "expected는 정답이 아니라, 모델 파일이나 런타임이 바뀌었는지 감지하는 기준값이다.",
        "checks": {"directional_risk_worse_than_prime": directional},
        "customers": customers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("PASS wrote", args.out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
