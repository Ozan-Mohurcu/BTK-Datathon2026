# -*- coding: utf-8 -*-
"""Complete partial 120B test dimensions with an externally validated student stack.

Inputs:
    - 10,000 direct 120B train labels
    - partial direct 120B test labels
    - OOF/full predictions from independent text views

Outputs:
    1) direct train + direct/imputed hybrid test
    2) fully student-generated OOF train + train-only student test
    3) an audit-only source file and validation report

The competition target is never read by this script.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "cache"
ID = "student_id"
DIMENSIONS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]
SEED = 2026


def find_multitask_dir() -> Path:
    candidates = [
        path
        for path in HERE.iterdir()
        if path.is_dir() and (path / "berturk_multitask_oof_features.csv").exists()
    ]
    if not candidates:
        raise FileNotFoundError("Turkish multi-task output directory was not found.")
    return candidates[0]


def aligned(path: Path, ids: pd.Series) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame[ID].duplicated().any():
        raise ValueError(f"Duplicate IDs in {path}")
    frame[ID] = frame[ID].astype(str)
    indexed = frame.set_index(ID)
    missing = set(ids.astype(str)) - set(indexed.index)
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} required IDs.")
    return indexed.loc[ids.astype(str)].reset_index()


def build_meta_features(train_ids: pd.Series, test_ids: pd.Series):
    distilled_train = aligned(
        CACHE / "llm_dimensions_distilled_direct10k_tr.csv", train_ids
    )
    distilled_test = aligned(
        CACHE / "llm_dimensions_distilled_direct10k_te.csv", test_ids
    )

    multitask = find_multitask_dir()
    bert_train = aligned(
        multitask / "berturk_multitask_oof_features.csv", train_ids
    )
    bert_test = aligned(
        multitask / "berturk_multitask_test_features.csv", test_ids
    )

    claude_train = aligned(
        HERE / "claude_llm_v2" / "claude_student_scores_train_all_pred.csv",
        train_ids,
    ).drop(columns=["label_source"], errors="ignore")
    claude_test = aligned(
        HERE / "claude_llm_v2" / "claude_student_scores_test.csv",
        test_ids,
    ).drop(columns=["label_source"], errors="ignore")

    single_train = aligned(ROOT / "_emb_cache" / "llm_score_tr.csv", train_ids)
    single_test = aligned(ROOT / "_emb_cache" / "llm_score_te.csv", test_ids)

    train_parts = [
        distilled_train[DIMENSIONS].add_prefix("distilled_"),
        bert_train.drop(columns=[ID], errors="ignore").add_prefix("bert_"),
        claude_train.drop(columns=[ID], errors="ignore").add_prefix("claude_"),
        single_train[["llm_score"]].add_prefix("single_"),
    ]
    test_parts = [
        distilled_test[DIMENSIONS].add_prefix("distilled_"),
        bert_test.drop(columns=[ID], errors="ignore").add_prefix("bert_"),
        claude_test.drop(columns=[ID], errors="ignore").add_prefix("claude_"),
        single_test[["llm_score"]].add_prefix("single_"),
    ]
    return (
        pd.concat(train_parts, axis=1).to_numpy("float64"),
        pd.concat(test_parts, axis=1).to_numpy("float64"),
    )


def make_model(dimension: str, seed: int):
    if dimension == "llm_communication":
        return ExtraTreesRegressor(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=12,
            n_jobs=1,
            random_state=seed,
        )
    return LGBMRegressor(
        n_estimators=500,
        learning_rate=0.025,
        num_leaves=15,
        min_child_samples=80,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        verbosity=-1,
        n_jobs=1,
        random_state=seed,
    )


def metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "mse": float(mean_squared_error(y_true, prediction)),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "corr": float(np.corrcoef(y_true, prediction)[0, 1]),
    }


def main() -> None:
    train_ids = pd.read_csv(ROOT / "train.csv", usecols=[ID])[ID].astype(str)
    test_ids = pd.read_csv(ROOT / "test_x.csv", usecols=[ID])[ID].astype(str)

    direct_train = aligned(
        CACHE / "llm_dimensions_gpt_oss_120b_cloud_tr.csv", train_ids
    )[[ID, *DIMENSIONS]]
    partial_test_raw = pd.read_csv(
        CACHE / "llm_dimensions_gpt_oss_120b_cloud_te.csv"
    )
    partial_test_raw[ID] = partial_test_raw[ID].astype(str)
    partial_test = partial_test_raw.drop_duplicates(ID).set_index(ID)

    if len(direct_train) != len(train_ids):
        raise ValueError("Direct train dimensions must contain all 10,000 rows.")
    if not 0 < len(partial_test) < len(test_ids):
        raise ValueError("Expected a non-empty partial test cache.")

    x_train, x_test = build_meta_features(train_ids, test_ids)
    test_row = pd.Series(np.arange(len(test_ids)), index=test_ids)
    labelled_test_rows = test_row.loc[partial_test.index].to_numpy()
    x_external = x_test[labelled_test_rows]

    student_oof = np.zeros((len(train_ids), len(DIMENSIONS)), dtype="float64")
    train_only_test = np.zeros((len(test_ids), len(DIMENSIONS)), dtype="float64")
    semi_supervised_test = np.zeros_like(train_only_test)
    external_report = {}
    chosen_models = {}

    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for dimension_index, dimension in enumerate(DIMENSIONS):
        y_train = direct_train[dimension].to_numpy("float64")
        y_external = partial_test[dimension].to_numpy("float64")

        for fold, (fit_idx, valid_idx) in enumerate(folds.split(x_train), 1):
            model = make_model(dimension, SEED + fold)
            model.fit(x_train[fit_idx], y_train[fit_idx])
            student_oof[valid_idx, dimension_index] = model.predict(
                x_train[valid_idx]
            )

        train_only_model = make_model(dimension, SEED)
        train_only_model.fit(x_train, y_train)
        train_only_test[:, dimension_index] = train_only_model.predict(x_test)
        external_prediction = train_only_test[
            labelled_test_rows, dimension_index
        ]
        external_report[dimension] = metrics(y_external, external_prediction)
        chosen_models[dimension] = type(train_only_model).__name__

        combined_x = np.vstack([x_train, x_external])
        combined_y = np.concatenate([y_train, y_external])
        combined_model = make_model(dimension, SEED + 100)
        combined_model.fit(combined_x, combined_y)
        semi_supervised_test[:, dimension_index] = combined_model.predict(x_test)

        print(
            f"{dimension:24s} model={chosen_models[dimension]:20s} "
            f"external_mse={external_report[dimension]['mse']:.4f} "
            f"corr={external_report[dimension]['corr']:.4f}"
        )

    student_oof = np.clip(student_oof, 0, 100)
    train_only_test = np.clip(train_only_test, 0, 100)
    semi_supervised_test = np.clip(semi_supervised_test, 0, 100)

    all_student_train = pd.DataFrame({ID: train_ids})
    all_student_test = pd.DataFrame({ID: test_ids})
    hybrid_train = direct_train.copy()
    hybrid_test = pd.DataFrame({ID: test_ids})
    source = pd.DataFrame({ID: test_ids, "llm_dimension_source": "student_imputed"})

    direct_test_ids = set(partial_test.index)
    direct_mask = test_ids.isin(direct_test_ids).to_numpy()
    source.loc[direct_mask, "llm_dimension_source"] = "direct_120b"

    for index, dimension in enumerate(DIMENSIONS):
        all_student_train[dimension] = student_oof[:, index]
        all_student_test[dimension] = train_only_test[:, index]
        hybrid_test[dimension] = semi_supervised_test[:, index]
        mapped_direct = test_ids.map(partial_test[dimension])
        hybrid_test.loc[direct_mask, dimension] = mapped_direct[direct_mask].to_numpy()

    hybrid_train_path = CACHE / "llm_dimensions_120b_hybrid_complete_tr.csv"
    hybrid_test_path = CACHE / "llm_dimensions_120b_hybrid_complete_te.csv"
    student_train_path = CACHE / "llm_dimensions_student_stack_oof_tr.csv"
    student_test_path = CACHE / "llm_dimensions_student_stack_te.csv"
    source_path = CACHE / "llm_dimensions_completion_source_te.csv"

    hybrid_train.to_csv(hybrid_train_path, index=False)
    hybrid_test.to_csv(hybrid_test_path, index=False)
    all_student_train.to_csv(student_train_path, index=False)
    all_student_test.to_csv(student_test_path, index=False)
    source.to_csv(source_path, index=False)

    report = {
        "direct_train_rows": int(len(direct_train)),
        "direct_test_rows": int(direct_mask.sum()),
        "imputed_test_rows": int((~direct_mask).sum()),
        "meta_feature_count": int(x_train.shape[1]),
        "chosen_models": chosen_models,
        "external_test_validation": external_report,
        "mean_external_mse": float(
            np.mean([value["mse"] for value in external_report.values()])
        ),
        "mean_external_mae": float(
            np.mean([value["mae"] for value in external_report.values()])
        ),
        "mean_external_corr": float(
            np.mean([value["corr"] for value in external_report.values()])
        ),
        "hybrid_note": (
            "Train contains direct 120B dimensions. Test preserves available "
            "direct 120B rows and imputes missing rows with a student stack "
            "refit on 10K train plus the available direct test labels."
        ),
        "all_student_note": (
            "Train contains five-fold OOF student predictions. Test contains "
            "train-only student predictions. This is the distribution-consistent "
            "fallback view."
        ),
    }
    report_path = HERE / "llm_partial_test_completion_metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for path in [
        hybrid_train_path,
        hybrid_test_path,
        student_train_path,
        student_test_path,
        source_path,
        report_path,
    ]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
