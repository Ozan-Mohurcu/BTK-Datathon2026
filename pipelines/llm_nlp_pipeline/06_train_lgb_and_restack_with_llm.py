# -*- coding: utf-8 -*-
"""Train the distilled-LLM LightGBM and re-stack all strong saved members."""
from __future__ import annotations

import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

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


DIMENSIONS = [
    "llm_overall_potential",
    "llm_technical_depth",
    "llm_growth_potential",
    "llm_red_flag_risk",
    "llm_communication",
    "llm_problem_solving",
]


def train_new_member(tag: str):
    train, test, y = D.load_data()
    member_name = f"lgb_llm_dims_{tag}" if tag else "lgb_llm_dims"
    cached_oof = ROOT / "outputs" / member_name / "oof.npy"
    cached_test = ROOT / "outputs" / member_name / "test.npy"
    if cached_oof.exists() and cached_test.exists():
        oof = np.load(cached_oof)
        pred = np.load(cached_test)
        print(f"{member_name} cached CV MSE={mean_squared_error(y, oof):.5f}")
        return train, test, y, member_name, oof, pred
    single_train = pd.read_csv(ROOT / "_emb_cache" / "llm_score_tr.csv")
    single_test = pd.read_csv(ROOT / "_emb_cache" / "llm_score_te.csv")
    suffix = f"_{tag}" if tag else ""
    dims_train = pd.read_csv(HERE / "cache" / f"llm_dimensions_distilled{suffix}_tr.csv")
    dims_test = pd.read_csv(HERE / "cache" / f"llm_dimensions_distilled{suffix}_te.csv")
    train = train.merge(single_train, on=D.ID).merge(dims_train, on=D.ID)
    test = test.merge(single_test, on=D.ID).merge(dims_test, on=D.ID)
    train["llm_red_flag_strength"] = 100.0 - train["llm_red_flag_risk"]
    test["llm_red_flag_strength"] = 100.0 - test["llm_red_flag_risk"]

    x_train = D.fe(train)
    x_test = D.fe(test)
    for column in ["llm_score", *DIMENSIONS, "llm_red_flag_strength"]:
        x_train[column] = train[column].to_numpy()
        x_test[column] = test[column].to_numpy()
    features = [c for c in x_train.columns if c not in (D.ID, D.TARGET, D.TEXT)]
    for column in D.CAT:
        x_train[column] = x_train[column].astype("category")
        x_test[column] = x_test[column].astype("category")

    folds = list(KFold(5, shuffle=True, random_state=42).split(x_train))
    oof = np.zeros(len(train))
    pred = np.zeros(len(test))
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=4000,
            learning_rate=0.02,
            num_leaves=15,
            min_child_samples=120,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=8.0,
            verbosity=-1,
            random_state=42 + fold,
        )
        model.fit(
            x_train.iloc[train_idx][features],
            y[train_idx],
            eval_set=[(x_train.iloc[valid_idx][features], y[valid_idx])],
            categorical_feature=D.CAT,
            callbacks=[early_stopping(150), log_evaluation(0)],
        )
        oof[valid_idx] = model.predict(x_train.iloc[valid_idx][features])
        pred += model.predict(x_test[features]) / len(folds)
    output = ROOT / "outputs" / member_name
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "oof.npy", oof)
    np.save(output / "test.npy", pred)
    print(f"{member_name} CV MSE={mean_squared_error(y, oof):.5f}")
    return train, test, y, member_name, oof, pred


def load_pair(rows, name, oof_path, test_path, n_train, n_test):
    if not oof_path.exists() or not test_path.exists():
        return
    oof = np.load(oof_path).astype("float64")
    pred = np.load(test_path).astype("float64")
    if len(oof) == n_train and len(pred) == n_test:
        rows[name] = (oof, pred)


def collect_members(n_train, n_test):
    rows = {}
    for name in [
        "lgb_llm",
        "xgb_llm",
        "cat_llm",
        "lgb_llm_dims",
        "xgb_llm_dims",
        "cat_text_llm_dims",
        "tabm_llm_dims",
        "realmlp_llm_dims",
    ]:
        load_pair(
            rows,
            name,
            ROOT / "outputs" / name / "oof.npy",
            ROOT / "outputs" / name / "test.npy",
            n_train,
            n_test,
        )
    new_dir = next((path for path in ROOT.glob("10.06.2026*") if path.is_dir()), None)
    if new_dir:
        for name in ["tabm", "realmlp", "catboost", "lgb", "xgb"]:
            load_pair(
                rows,
                f"new_{name}",
                new_dir / f"{name}_oof.npy",
                new_dir / f"{name}_test.npy",
                n_train,
                n_test,
            )
    for name, directory in [
        ("old_catboost", ROOT / "outputs" / "01_catboost"),
        ("old_tabm", ROOT / "tabm"),
        ("old_lgb", ROOT / "outputs" / "lgb"),
        ("old_xgb_v2", ROOT / "outputs" / "xgb_v2"),
        ("ridge_text", ROOT / "outputs" / "ridge_text"),
        ("ridge_tab", ROOT / "outputs" / "ridge_tab"),
        ("ridge_tab_text", ROOT / "outputs" / "ridge_tab_text"),
    ]:
        load_pair(rows, name, directory / "oof.npy", directory / "test.npy", n_train, n_test)
    load_pair(
        rows,
        "strong_xgb",
        ROOT / "outputs" / "strong_xgb_oof.npy",
        ROOT / "outputs" / "strong_xgb_test.npy",
        n_train,
        n_test,
    )
    for directory in ROOT.glob("nlp*"):
        if directory.is_dir():
            for subdir in directory.iterdir():
                if subdir.is_dir():
                    load_pair(
                        rows,
                        f"nlp_{subdir.name}",
                        subdir / "oof.npy",
                        subdir / "test.npy",
                        n_train,
                        n_test,
                    )
    return rows


def make_columns(rows, names, y):
    columns = []
    for name in names:
        oof, pred = rows[name]
        columns.append((name, oof, pred))
        clipped = np.clip(oof, 0, 100)
        if mean_squared_error(y, clipped) < mean_squared_error(y, oof):
            columns.append((f"{name}_clip", clipped, np.clip(pred, 0, 100)))
    return columns


def honest_stack(rows, names, y, alpha=3000.0):
    columns = make_columns(rows, names, y)
    x_meta = np.column_stack([oof for _, oof, _ in columns])
    t_meta = np.column_stack([pred for _, _, pred in columns])
    folds = KFold(5, shuffle=True, random_state=123)
    meta_oof = np.clip(cross_val_predict(Ridge(alpha=alpha), x_meta, y, cv=folds), 0, 100)
    model = Ridge(alpha=alpha).fit(x_meta, y)
    test_pred = np.clip(model.predict(t_meta), 0, 100)
    return mean_squared_error(y, meta_oof), test_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag",
        default="",
        help="Suffix identifying the distilled feature snapshot.",
    )
    args = parser.parse_args()
    tag = args.tag.strip("_")

    train, test, y, member_name, member_oof, member_pred = train_new_member(tag)
    rows = collect_members(len(train), len(test))
    rows[member_name] = (member_oof, member_pred)
    print("members:")
    for name in sorted(rows, key=lambda key: mean_squared_error(y, rows[key][0])):
        print(f"  {name:18s} {mean_squared_error(y, rows[name][0]):.5f}")

    all_names = list(rows)
    base_names = [name for name in all_names if name != member_name]
    base_cv, _ = honest_stack(rows, base_names, y)
    full_cv, full_pred = honest_stack(rows, all_names, y)
    print(f"honest stack without dims={base_cv:.5f}")
    print(f"honest stack with dims={full_cv:.5f} delta={full_cv-base_cv:+.5f}")

    current = list(all_names)
    current_cv, current_pred = honest_stack(rows, current, y)
    while len(current) > 3:
        candidates = []
        for name in current:
            trial = [item for item in current if item != name]
            cv, pred = honest_stack(rows, trial, y)
            candidates.append((cv, name, pred))
        best_cv, removed, best_pred = min(candidates, key=lambda item: item[0])
        if best_cv < current_cv - 1e-4:
            current.remove(removed)
            current_cv = best_cv
            current_pred = best_pred
            print(f"remove {removed:18s} -> CV={current_cv:.5f}")
        else:
            break

    print(f"selected members={current}")
    print(f"selected honest CV={current_cv:.5f}")
    submission = pd.DataFrame({D.ID: test[D.ID], D.TARGET: current_pred})
    suffix = f"_{tag.upper()}" if tag else ""
    output = ROOT / f"submission_CODEX_DIMS{suffix}.csv"
    submission.to_csv(output, index=False)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
