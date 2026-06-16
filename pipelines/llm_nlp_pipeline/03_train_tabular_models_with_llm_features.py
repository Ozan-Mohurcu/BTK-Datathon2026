# -*- coding: utf-8 -*-
"""Train the compact final candidate: LightGBM + TabM + RealMLP + Ridge stack.

This script is also embedded into DATATHON_CODEX_GPU.ipynb.
It expects complete train/test LLM feature CSV files in codex/cache.
"""
from __future__ import annotations

import os
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict


HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parent if (HERE.parent / "train.csv").exists() else HERE
sys.path.insert(0, str(ROOT))
import datathon_common as D  # noqa: E402


SEED = 42
N_SPLITS = 5
DIMENSIONS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def find_data_dir() -> Path:
    candidates = [ROOT, HERE, Path.cwd()]
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        candidates.extend([p for p in kaggle.rglob("*") if p.is_dir()])
    for candidate in candidates:
        if (candidate / "train.csv").exists() and (candidate / "test_x.csv").exists():
            return candidate
    raise FileNotFoundError("Could not find train.csv and test_x.csv")


def find_feature_file(filename: str) -> Path:
    candidates = [HERE / "cache" / filename, ROOT / "_emb_cache" / filename, ROOT / filename]
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        candidates.extend(kaggle.rglob(filename))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename}")


def compact_text_svd(train_text: pd.Series, test_text: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_text = pd.concat([train_text.fillna(""), test_text.fillna("")], ignore_index=True)
    outputs_train = []
    outputs_test = []
    for prefix, vectorizer, components in [
        (
            "word",
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True),
            50,
        ),
        (
            "char",
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=30000),
            30,
        ),
    ]:
        matrix = vectorizer.fit_transform(all_text)
        svd = TruncatedSVD(n_components=components, random_state=SEED)
        dense = svd.fit_transform(matrix)
        columns = [f"tfidf_{prefix}_{i}" for i in range(components)]
        outputs_train.append(pd.DataFrame(dense[: len(train_text)], columns=columns))
        outputs_test.append(pd.DataFrame(dense[len(train_text) :], columns=columns))
    return pd.concat(outputs_train, axis=1), pd.concat(outputs_test, axis=1)


def load_features(model_name: str = "gpt-oss:120b-cloud"):
    data_dir = find_data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test_x.csv")
    y = train[D.TARGET].to_numpy("float64")

    single_train = pd.read_csv(find_feature_file("llm_score_tr.csv"))
    single_test = pd.read_csv(find_feature_file("llm_score_te.csv"))
    dim_train = pd.read_csv(find_feature_file("llm_dimensions_distilled_tr.csv"))
    dim_test = pd.read_csv(find_feature_file("llm_dimensions_distilled_te.csv"))

    train = train.merge(single_train, on=D.ID, how="left").merge(dim_train, on=D.ID, how="left")
    test = test.merge(single_test, on=D.ID, how="left").merge(dim_test, on=D.ID, how="left")
    required = ["llm_score", *DIMENSIONS]
    for column in required:
        median = train[column].median()
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)
    train["llm_red_flag_strength"] = 100.0 - train["llm_red_flag_risk"]
    test["llm_red_flag_strength"] = 100.0 - test["llm_red_flag_risk"]

    x_train = D.fe(train)
    x_test = D.fe(test)
    text_train, text_test = compact_text_svd(train[D.TEXT], test[D.TEXT])
    x_train = pd.concat([x_train.reset_index(drop=True), text_train], axis=1)
    x_test = pd.concat([x_test.reset_index(drop=True), text_test], axis=1)
    for column in ["llm_score", *DIMENSIONS, "llm_red_flag_strength"]:
        x_train[column] = train[column].to_numpy()
        x_test[column] = test[column].to_numpy()

    features = [c for c in x_train.columns if c not in (D.ID, D.TARGET, D.TEXT)]
    for column in D.CAT:
        x_train[column] = x_train[column].astype("category")
        x_test[column] = x_test[column].astype("category")
    return train, test, y, x_train[features], x_test[features], features


def train_lgb(x_train, x_test, y, folds):
    oof = np.zeros(len(x_train))
    pred = np.zeros(len(x_test))
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=5000,
            learning_rate=0.015,
            num_leaves=15,
            min_child_samples=120,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=10.0,
            verbosity=-1,
            random_state=SEED + fold,
        )
        model.fit(
            x_train.iloc[train_idx],
            y[train_idx],
            eval_set=[(x_train.iloc[valid_idx], y[valid_idx])],
            categorical_feature=D.CAT,
            callbacks=[early_stopping(200), log_evaluation(0)],
        )
        oof[valid_idx] = model.predict(x_train.iloc[valid_idx])
        pred += model.predict(x_test) / len(folds)
    return oof, pred


def prepare_nn_matrix(x_train: pd.DataFrame, x_test: pd.DataFrame):
    train = x_train.copy()
    test = x_test.copy()
    for column in D.CAT:
        categories = pd.concat([train[column].astype(str), test[column].astype(str)]).unique()
        mapping = {value: idx for idx, value in enumerate(categories)}
        train[column] = train[column].astype(str).map(mapping)
        test[column] = test[column].astype(str).map(mapping)
    medians = train.median(numeric_only=True)
    train = train.fillna(medians).fillna(0)
    test = test.fillna(medians).fillna(0)
    return train.astype("float32"), test.astype("float32")


def train_nn(name, model_factory, x_train, x_test, y, folds):
    oof = np.zeros(len(x_train))
    pred = np.zeros(len(x_test))
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = model_factory(SEED + fold)
        model.fit(x_train.iloc[train_idx], y[train_idx])
        oof[valid_idx] = np.asarray(model.predict(x_train.iloc[valid_idx])).reshape(-1)
        pred += np.asarray(model.predict(x_test)).reshape(-1) / len(folds)
    print(f"{name} OOF MSE={mean_squared_error(y, oof):.5f}")
    return oof, pred


def main() -> None:
    train, test, y, x_train, x_test, _features = load_features()
    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(x_train))
    oof = {}
    pred = {}

    start = time.time()
    oof["lgb"], pred["lgb"] = train_lgb(x_train, x_test, y, folds)
    print(f"lgb OOF MSE={mean_squared_error(y, oof['lgb']):.5f}")

    try:
        from pytabkit import RealMLP_TD_Regressor, TabM_D_Regressor

        device = "cuda"
        x_nn, test_nn = prepare_nn_matrix(x_train, x_test)
        oof["tabm"], pred["tabm"] = train_nn(
            "tabm",
            lambda seed: TabM_D_Regressor(device=device, n_cv=4, random_state=seed, verbosity=0),
            x_nn,
            test_nn,
            y,
            folds,
        )
        oof["realmlp"], pred["realmlp"] = train_nn(
            "realmlp",
            lambda seed: RealMLP_TD_Regressor(device=device, n_cv=4, random_state=seed, verbosity=0),
            x_nn,
            test_nn,
            y,
            folds,
        )
    except Exception as exc:
        print(f"NN models skipped: {exc}")

    names = list(oof)
    meta_train = np.column_stack([oof[name] for name in names])
    meta_test = np.column_stack([pred[name] for name in names])
    meta_cv = KFold(5, shuffle=True, random_state=123)
    meta_oof = np.clip(cross_val_predict(Ridge(alpha=100.0), meta_train, y, cv=meta_cv), 0, 100)
    print("members:", names)
    print(f"Ridge stack honest CV MSE={mean_squared_error(y, meta_oof):.5f}")

    final_meta = Ridge(alpha=100.0).fit(meta_train, y)
    final_pred = np.clip(final_meta.predict(meta_test), 0, 100)
    submission = pd.DataFrame({D.ID: test[D.ID], D.TARGET: final_pred})
    output_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE
    submission.to_csv(output_dir / "submission.csv", index=False)
    print(f"wrote {output_dir / 'submission.csv'} in {(time.time()-start)/60:.1f} minutes")


if __name__ == "__main__":
    main()
