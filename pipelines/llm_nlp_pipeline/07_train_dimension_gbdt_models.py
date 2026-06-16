# -*- coding: utf-8 -*-
"""Train XGBoost and native-text CatBoost with distilled LLM dimensions."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from xgboost import XGBRegressor


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import datathon_common as D  # noqa: E402


DIMENSIONS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]


def load_data():
    train, test, y = D.load_data()
    single_train = pd.read_csv(ROOT / "_emb_cache" / "llm_score_tr.csv")
    single_test = pd.read_csv(ROOT / "_emb_cache" / "llm_score_te.csv")
    dims_train = pd.read_csv(HERE / "cache" / "llm_dimensions_distilled_tr.csv")
    dims_test = pd.read_csv(HERE / "cache" / "llm_dimensions_distilled_te.csv")
    train = train.merge(single_train, on=D.ID).merge(dims_train, on=D.ID)
    test = test.merge(single_test, on=D.ID).merge(dims_test, on=D.ID)
    train["llm_red_flag_strength"] = 100.0 - train["llm_red_flag_risk"]
    test["llm_red_flag_strength"] = 100.0 - test["llm_red_flag_risk"]
    return train, test, y


def add_llm_features(frame, raw):
    for column in ["llm_score", *DIMENSIONS, "llm_red_flag_strength"]:
        frame[column] = raw[column].to_numpy()
    return frame


def save(name, oof, pred, y):
    output = ROOT / "outputs" / name
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "oof.npy", oof)
    np.save(output / "test.npy", pred)
    print(f"{name} CV MSE={mean_squared_error(y, oof):.5f}")


def main():
    train, test, y = load_data()
    x_train = add_llm_features(D.fe(train), train)
    x_test = add_llm_features(D.fe(test), test)
    svd_train, svd_test = D.text_svd(train[D.TEXT], test[D.TEXT], n_word=60, n_char=40)
    xgb_train = pd.concat([x_train.reset_index(drop=True), svd_train], axis=1)
    xgb_test = pd.concat([x_test.reset_index(drop=True), svd_test], axis=1)
    features = [c for c in xgb_train.columns if c not in (D.ID, D.TARGET, D.TEXT)]
    for column in D.CAT:
        xgb_train[column] = xgb_train[column].astype("category")
        xgb_test[column] = xgb_test[column].astype("category")
    folds = list(KFold(5, shuffle=True, random_state=42).split(xgb_train))

    oof = np.zeros(len(train))
    pred = np.zeros(len(test))
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=4000,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=8,
            subsample=0.82,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=10.0,
            early_stopping_rounds=180,
            random_state=42 + fold,
            n_jobs=-1,
        )
        model.fit(
            xgb_train.iloc[train_idx][features],
            y[train_idx],
            eval_set=[(xgb_train.iloc[valid_idx][features], y[valid_idx])],
            verbose=False,
        )
        oof[valid_idx] = model.predict(xgb_train.iloc[valid_idx][features])
        pred += model.predict(xgb_test[features]) / len(folds)
    save("xgb_llm_dims", oof, pred, y)

    cat_train = add_llm_features(D.fe(train), train)
    cat_test = add_llm_features(D.fe(test), test)
    cat_features = [c for c in cat_train.columns if c not in (D.ID, D.TARGET)]
    for column in D.CAT:
        cat_train[column] = cat_train[column].astype(str)
        cat_test[column] = cat_test[column].astype(str)
    cat_train[D.TEXT] = cat_train[D.TEXT].fillna("")
    cat_test[D.TEXT] = cat_test[D.TEXT].fillna("")
    cat_indices = [cat_features.index(column) for column in D.CAT]
    text_indices = [cat_features.index(D.TEXT)]

    oof = np.zeros(len(train))
    pred = np.zeros(len(test))
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=3500,
            learning_rate=0.025,
            depth=6,
            l2_leaf_reg=6.0,
            random_seed=42 + fold,
            early_stopping_rounds=180,
            verbose=0,
            thread_count=-1,
        )
        train_pool = Pool(
            cat_train.iloc[train_idx][cat_features],
            y[train_idx],
            cat_features=cat_indices,
            text_features=text_indices,
        )
        valid_pool = Pool(
            cat_train.iloc[valid_idx][cat_features],
            y[valid_idx],
            cat_features=cat_indices,
            text_features=text_indices,
        )
        test_pool = Pool(cat_test[cat_features], cat_features=cat_indices, text_features=text_indices)
        model.fit(train_pool, eval_set=valid_pool)
        oof[valid_idx] = model.predict(valid_pool)
        pred += model.predict(test_pool) / len(folds)
    save("cat_text_llm_dims", oof, pred, y)


if __name__ == "__main__":
    main()
