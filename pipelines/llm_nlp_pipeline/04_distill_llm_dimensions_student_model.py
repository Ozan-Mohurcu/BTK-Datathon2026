# -*- coding: utf-8 -*-
"""Distill 1k expensive LLM rubric labels into features for all 20k rows.

Teacher labels:
    cache/llm_dimensions_gpt_oss_120b_cloud_tr.csv

Student views:
    1) cached multilingual sentence embeddings
    2) word + character TF-IDF

The best teacher-CV student/blend is fitted on all labelled rows and predicts
the complete train/test feature tables. It then runs a full-target LGB sanity
check against the already validated single llm_score.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import datathon_common as D  # noqa: E402


TEACHER_COLUMNS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]


def score_teacher(y_true: np.ndarray, pred: np.ndarray) -> dict:
    per_dimension = {}
    correlations = []
    normalized_mses = []
    for idx, column in enumerate(TEACHER_COLUMNS):
        corr = float(np.corrcoef(y_true[:, idx], pred[:, idx])[0, 1])
        mse = float(mean_squared_error(y_true[:, idx], pred[:, idx]))
        variance = float(np.var(y_true[:, idx]))
        per_dimension[column] = {"corr": corr, "mse": mse}
        correlations.append(corr)
        normalized_mses.append(mse / max(variance, 1e-9))
    return {
        "mean_corr": float(np.mean(correlations)),
        "mean_normalized_mse": float(np.mean(normalized_mses)),
        "per_dimension": per_dimension,
    }


def ridge_oof(
    x,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
) -> np.ndarray:
    oof = np.zeros_like(y, dtype="float64")
    for train_idx, valid_idx in folds:
        model = Ridge(alpha=alpha, solver="lsqr")
        model.fit(x[train_idx], y[train_idx])
        oof[valid_idx] = model.predict(x[valid_idx])
    return oof


def build_tfidf(train_text: pd.Series, test_text: pd.Series):
    all_text = pd.concat([train_text.fillna(""), test_text.fillna("")], ignore_index=True)
    word = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 3),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=30000,
        sublinear_tf=True,
    )
    word_matrix = word.fit_transform(all_text)
    char_matrix = char.fit_transform(all_text)
    return sparse.hstack([word_matrix, char_matrix], format="csr")


def full_target_lgb_cv(
    train: pd.DataFrame,
    y: np.ndarray,
    extra: pd.DataFrame,
    feature_columns: list[str],
) -> float:
    merged = train.merge(extra[[D.ID, *feature_columns]], on=D.ID, how="left")
    x = D.fe(merged)
    for column in feature_columns:
        x[column] = merged[column].to_numpy()
    for column in D.CAT:
        x[column] = x[column].astype("category")
    selected = [c for c in x.columns if c not in (D.ID, D.TARGET, D.TEXT)]
    folds = KFold(5, shuffle=True, random_state=42)
    oof = np.zeros(len(train))
    for train_idx, valid_idx in folds.split(x):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=3000,
            learning_rate=0.02,
            num_leaves=15,
            min_child_samples=120,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=8.0,
            verbosity=-1,
            random_state=42,
        )
        model.fit(
            x.iloc[train_idx][selected],
            y[train_idx],
            eval_set=[(x.iloc[valid_idx][selected], y[valid_idx])],
            categorical_feature=D.CAT,
            callbacks=[early_stopping(150), log_evaluation(0)],
        )
        oof[valid_idx] = model.predict(x.iloc[valid_idx][selected])
    return float(mean_squared_error(y, oof))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--teacher-path",
        type=Path,
        default=HERE / "cache" / "llm_dimensions_gpt_oss_120b_cloud_tr.csv",
    )
    parser.add_argument(
        "--output-tag",
        default="",
        help="Optional suffix for distilled CSV and result filenames.",
    )
    parser.add_argument(
        "--uniform-oof",
        action="store_true",
        help="Generate every train row from a student that excluded its full-data fold.",
    )
    args = parser.parse_args()
    tag = f"_{args.output_tag.strip('_')}" if args.output_tag else ""

    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test_x.csv")
    y_target = train[D.TARGET].to_numpy("float64")
    teacher = pd.read_csv(args.teacher_path)
    teacher = teacher.dropna(subset=TEACHER_COLUMNS).drop_duplicates(D.ID)
    id_to_index = pd.Series(np.arange(len(train)), index=train[D.ID].astype(str))
    labelled_indices = id_to_index.loc[teacher[D.ID].astype(str)].to_numpy()
    y_teacher = teacher[TEACHER_COLUMNS].to_numpy("float64")
    folds = list(KFold(5, shuffle=True, random_state=2026).split(y_teacher))
    print(f"teacher rows={len(teacher)}")

    emb_train = np.load(ROOT / "_emb_cache" / "distiluse_tr.npy").astype("float32")
    emb_test = np.load(ROOT / "_emb_cache" / "distiluse_te.npy").astype("float32")
    emb_labelled = emb_train[labelled_indices]

    tfidf_all = build_tfidf(train[D.TEXT], test[D.TEXT])
    tfidf_train = tfidf_all[: len(train)]
    tfidf_test = tfidf_all[len(train) :]
    tfidf_labelled = tfidf_train[labelled_indices]
    print(f"embedding={emb_train.shape} tfidf={tfidf_train.shape}")

    candidates: dict[str, np.ndarray] = {}
    reports: dict[str, dict] = {}
    for view_name, matrix in [("embedding", emb_labelled), ("tfidf", tfidf_labelled)]:
        for alpha in [1.0, 10.0, 100.0, 1000.0]:
            name = f"{view_name}_ridge_{alpha:g}"
            pred = ridge_oof(matrix, y_teacher, folds, alpha)
            candidates[name] = pred
            reports[name] = score_teacher(y_teacher, pred)
            print(
                f"{name:24s} mean_corr={reports[name]['mean_corr']:.4f} "
                f"norm_mse={reports[name]['mean_normalized_mse']:.4f}"
            )

    best_embedding = max(
        (name for name in candidates if name.startswith("embedding")),
        key=lambda name: reports[name]["mean_corr"],
    )
    best_tfidf = max(
        (name for name in candidates if name.startswith("tfidf")),
        key=lambda name: reports[name]["mean_corr"],
    )
    for weight in [0.25, 0.5, 0.75]:
        name = f"blend_emb_{weight:.2f}"
        pred = weight * candidates[best_embedding] + (1 - weight) * candidates[best_tfidf]
        candidates[name] = pred
        reports[name] = score_teacher(y_teacher, pred)
        print(
            f"{name:24s} mean_corr={reports[name]['mean_corr']:.4f} "
            f"norm_mse={reports[name]['mean_normalized_mse']:.4f}"
        )

    best_name = max(candidates, key=lambda name: reports[name]["mean_corr"])
    print(f"best teacher-CV student={best_name}: {reports[best_name]}")

    def fit_predict(view: str, alpha: float):
        if view == "embedding":
            model = Ridge(alpha=alpha, solver="lsqr").fit(emb_labelled, y_teacher)
            return model.predict(emb_train), model.predict(emb_test)
        model = Ridge(alpha=alpha, solver="lsqr").fit(tfidf_labelled, y_teacher)
        return model.predict(tfidf_train), model.predict(tfidf_test)

    def parse_candidate(name: str):
        if name.startswith("embedding_ridge_"):
            return fit_predict("embedding", float(name.rsplit("_", 1)[1]))
        if name.startswith("tfidf_ridge_"):
            return fit_predict("tfidf", float(name.rsplit("_", 1)[1]))
        weight = float(name.rsplit("_", 1)[1])
        emb_full = fit_predict("embedding", float(best_embedding.rsplit("_", 1)[1]))
        tfidf_full = fit_predict("tfidf", float(best_tfidf.rsplit("_", 1)[1]))
        return (
            weight * emb_full[0] + (1 - weight) * tfidf_full[0],
            weight * emb_full[1] + (1 - weight) * tfidf_full[1],
        )

    pred_train, pred_test = parse_candidate(best_name)
    if args.uniform_oof:
        train_folds = KFold(5, shuffle=True, random_state=2026)
        uniform_train = np.zeros_like(pred_train)
        teacher_global_indices = labelled_indices

        def fold_view_predict(view: str, alpha: float, fit_mask, valid_idx):
            if view == "embedding":
                model = Ridge(alpha=alpha, solver="lsqr").fit(
                    emb_train[teacher_global_indices[fit_mask]],
                    y_teacher[fit_mask],
                )
                return model.predict(emb_train[valid_idx])
            model = Ridge(alpha=alpha, solver="lsqr").fit(
                tfidf_train[teacher_global_indices[fit_mask]],
                y_teacher[fit_mask],
            )
            return model.predict(tfidf_train[valid_idx])

        for fold, (train_idx, valid_idx) in enumerate(train_folds.split(train), 1):
            fit_mask = np.isin(teacher_global_indices, train_idx)
            if best_name.startswith("embedding_ridge_"):
                fold_pred = fold_view_predict(
                    "embedding",
                    float(best_name.rsplit("_", 1)[1]),
                    fit_mask,
                    valid_idx,
                )
            elif best_name.startswith("tfidf_ridge_"):
                fold_pred = fold_view_predict(
                    "tfidf",
                    float(best_name.rsplit("_", 1)[1]),
                    fit_mask,
                    valid_idx,
                )
            else:
                weight = float(best_name.rsplit("_", 1)[1])
                fold_pred = weight * fold_view_predict(
                    "embedding",
                    float(best_embedding.rsplit("_", 1)[1]),
                    fit_mask,
                    valid_idx,
                )
                fold_pred += (1.0 - weight) * fold_view_predict(
                    "tfidf",
                    float(best_tfidf.rsplit("_", 1)[1]),
                    fit_mask,
                    valid_idx,
                )
            uniform_train[valid_idx] = fold_pred
            print(
                f"uniform student fold={fold} teacher_fit={fit_mask.sum()} "
                f"valid={len(valid_idx)}"
            )
        pred_train = uniform_train
    else:
        # Keep labelled train features honest while retaining full-fit predictions
        # for rows that do not have an expensive teacher label.
        pred_train[labelled_indices] = candidates[best_name]
    pred_train = np.clip(pred_train, 0, 100)
    pred_test = np.clip(pred_test, 0, 100)
    out_train = pd.DataFrame({D.ID: train[D.ID]})
    out_test = pd.DataFrame({D.ID: test[D.ID]})
    for idx, column in enumerate(TEACHER_COLUMNS):
        out_train[column] = pred_train[:, idx]
        out_test[column] = pred_test[:, idx]
    train_output = HERE / "cache" / f"llm_dimensions_distilled{tag}_tr.csv"
    test_output = HERE / "cache" / f"llm_dimensions_distilled{tag}_te.csv"
    out_train.to_csv(train_output, index=False)
    out_test.to_csv(test_output, index=False)

    single_train = pd.read_csv(ROOT / "_emb_cache" / "llm_score_tr.csv")
    single_frame = train[[D.ID]].merge(single_train, on=D.ID, how="left")
    single_mse = full_target_lgb_cv(train, y_target, single_frame, ["llm_score"])
    distilled_mse = full_target_lgb_cv(train, y_target, out_train, TEACHER_COLUMNS)
    combined = single_frame.merge(out_train, on=D.ID, how="left")
    combined_mse = full_target_lgb_cv(train, y_target, combined, ["llm_score", *TEACHER_COLUMNS])
    print(f"full-target LGB single_llm={single_mse:.5f}")
    print(f"full-target LGB distilled_dims={distilled_mse:.5f}")
    print(f"full-target LGB combined={combined_mse:.5f}")

    result = {
        "teacher_rows": len(teacher),
        "best_student": best_name,
        "uniform_oof": args.uniform_oof,
        "teacher_cv": reports,
        "full_target_lgb": {
            "single_llm": single_mse,
            "distilled_dimensions": distilled_mse,
            "combined": combined_mse,
        },
    }
    result_output = HERE / f"distillation_result{tag}.json"
    result_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {train_output}")
    print(f"wrote {test_output}")
    print(f"wrote {result_output}")


if __name__ == "__main__":
    main()
