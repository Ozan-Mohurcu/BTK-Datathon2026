# -*- coding: utf-8 -*-
"""Validate multi-dimensional LLM features before the full 20k scoring run."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import datathon_common as D  # noqa: E402


ID = D.ID
TARGET = D.TARGET
DIMENSIONS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def lgb_cv(frame: pd.DataFrame, y: np.ndarray, features: list[str]) -> tuple[float, np.ndarray]:
    folds = KFold(5, shuffle=True, random_state=42)
    oof = np.zeros(len(frame))
    cats = [column for column in D.CAT if column in features]
    min_child_samples = max(10, min(50, len(frame) // 15))
    for train_idx, valid_idx in folds.split(frame):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=2000,
            learning_rate=0.025,
            num_leaves=7,
            min_child_samples=min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=5.0,
            verbosity=-1,
            random_state=42,
        )
        model.fit(
            frame.iloc[train_idx][features],
            y[train_idx],
            eval_set=[(frame.iloc[valid_idx][features], y[valid_idx])],
            categorical_feature=cats,
            callbacks=[early_stopping(150), log_evaluation(0)],
        )
        oof[valid_idx] = model.predict(frame.iloc[valid_idx][features])
    return mean_squared_error(y, oof), oof


def main(model_name: str) -> None:
    train = pd.read_csv(ROOT / "train.csv")
    single = pd.read_csv(ROOT / "_emb_cache" / "llm_score_tr.csv")
    dims_path = HERE / "cache" / f"llm_dimensions_{slug(model_name)}_tr.csv"
    dimensions = pd.read_csv(dims_path)

    data = train.merge(single, on=ID, how="inner").merge(dimensions, on=ID, how="inner")
    data = data.dropna(subset=["llm_score", *DIMENSIONS]).reset_index(drop=True)
    if len(data) < 100:
        raise RuntimeError(f"Need at least 100 scored train rows; found {len(data)}")

    y = data[TARGET].to_numpy("float64")
    features = D.fe(data)
    for column in D.CAT:
        features[column] = features[column].astype("category")
    features["llm_score"] = data["llm_score"].to_numpy()
    for column in DIMENSIONS:
        features[column] = data[column].to_numpy()
    features["llm_red_flag_strength"] = 100.0 - features["llm_red_flag_risk"]

    base = [
        c
        for c in features.columns
        if c not in (ID, TARGET, D.TEXT, "llm_score", *DIMENSIONS, "llm_red_flag_strength")
    ]
    dim_features = [c for c in DIMENSIONS if c != "llm_red_flag_risk"] + ["llm_red_flag_strength"]

    baseline_mse, baseline_oof = lgb_cv(features, y, base)
    residual = y - baseline_oof
    rows = []
    print(f"rows={len(data)}")
    print(f"baseline CV MSE={baseline_mse:.5f}")
    for column in ["llm_score", *dim_features]:
        corr_y = np.corrcoef(features[column], y)[0, 1]
        corr_residual = np.corrcoef(features[column], residual)[0, 1]
        rows.append({"feature": column, "corr_y": corr_y, "corr_baseline_residual": corr_residual})
        print(f"{column:28s} corr_y={corr_y:+.4f} corr_residual={corr_residual:+.4f}")

    configs = {
        "baseline": base,
        "single_llm": base + ["llm_score"],
        "dimensions": base + dim_features,
        "single_plus_dimensions": base + ["llm_score", *dim_features],
    }
    scores = {}
    for name, selected in configs.items():
        mse, _ = lgb_cv(features, y, selected)
        scores[name] = mse
        print(f"{name:28s} CV MSE={mse:.5f} delta_vs_baseline={mse-baseline_mse:+.5f}")

    full_features = configs["single_plus_dimensions"]
    for drop in dim_features:
        mse, _ = lgb_cv(features, y, [c for c in full_features if c != drop])
        print(f"ablation drop {drop:20s} CV MSE={mse:.5f} delta_vs_full={mse-scores['single_plus_dimensions']:+.5f}")

    result = {
        "model": model_name,
        "rows": len(data),
        "scores": scores,
        "correlations": rows,
        "go_full_run": scores["single_plus_dimensions"] <= scores["single_llm"] - 0.30,
    }
    output = HERE / "validation_result.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-oss:120b-cloud")
    args = parser.parse_args()
    main(args.model)
