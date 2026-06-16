# -*- coding: utf-8 -*-
"""Knowledge distillation: learn the 7 Claude pilot dimensions from mentor_feedback_text,
then predict all 10k train + 10k test. The 500 real Claude labels are the TEACHER set.

NOT real Claude labels: train rows outside the pilot 500 and ALL test rows are STUDENT
PREDICTIONS distilled from the 500 Claude labels (marked in `label_source`).

Rules honored: works under codex/claude_llm_v2; reads only mentor_feedback_text (+ the 500
pilot labels); NEVER reads career_success_score; does not touch Ollama / gpt-oss caches / logs.

Pipeline: sentence-transformer embeddings (reused, leakage-free) -> TruncatedSVD(120) ->
per-dimension 5-fold OOF compare {Ridge, ExtraTrees, LightGBM, blend} -> best per dim ->
fit on 500 -> predict 20k -> clip [0,100] -> keep real pilot labels in train output.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EMB = os.path.join(ROOT, "_emb_cache")
ID = "student_id"
FIELDS = ["academic_performance", "technical_understanding", "learning_progress",
          "engagement", "communication", "problem_solving", "academic_risk"]
SEED = 42
N_SVD = 120

# --- load aligned embeddings (read-only) + ids (never read career_success_score) ---
E_tr = np.load(os.path.join(EMB, "distiluse_tr.npy")).astype("float64")
E_te = np.load(os.path.join(EMB, "distiluse_te.npy")).astype("float64")
tr_ids = pd.read_csv(os.path.join(ROOT, "train.csv"), usecols=[ID])[ID].astype(str).tolist()
te_ids = pd.read_csv(os.path.join(ROOT, "test_x.csv"), usecols=[ID])[ID].astype(str).tolist()
assert len(tr_ids) == len(E_tr) == 10000 and len(te_ids) == len(E_te) == 10000

# unsupervised dim reduction fit on ALL 20k (leakage-free)
svd = TruncatedSVD(n_components=N_SVD, random_state=SEED)
Z_all = svd.fit_transform(np.vstack([E_tr, E_te]))
Z_tr, Z_te = Z_all[:10000], Z_all[10000:]
row_of = {sid: i for i, sid in enumerate(tr_ids)}

# --- teacher set: 500 pilot labels ---
pilot = pd.read_csv(os.path.join(HERE, "claude_education_scores_train_500.csv"))
pilot[ID] = pilot[ID].astype(str)
idx = pilot[ID].map(row_of).to_numpy()
Xs = Z_tr[idx]                                   # (500, 120)
print(f"teacher: {len(pilot)} rows, features {Xs.shape[1]} (SVD of {E_tr.shape[1]}-d embeddings)")

folds = KFold(5, shuffle=True, random_state=SEED)

def models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
        "extratrees": ExtraTreesRegressor(n_estimators=400, max_features=0.5,
                                          min_samples_leaf=3, random_state=SEED, n_jobs=1),
        "lightgbm": LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.7, reg_lambda=5.0, verbosity=-1, random_state=SEED),
    }

report = {}
chosen = {}                                       # dim -> ('blend'|model_name)
oof_store = {}
print("\n=== per-dimension 5-fold OOF comparison (lower MAE better) ===")
for dim in FIELDS:
    y = pilot[dim].to_numpy("float64")
    base_mae = mean_absolute_error(y, np.full_like(y, y.mean()))
    oofs = {}
    for name, mdl in models().items():
        oofs[name] = cross_val_predict(mdl, Xs, y, cv=folds, n_jobs=None)
    oofs["blend"] = np.mean([oofs["ridge"], oofs["extratrees"], oofs["lightgbm"]], axis=0)
    stats = {}
    for name, p in oofs.items():
        p = np.clip(p, 0, 100)
        stats[name] = {
            "mae": float(mean_absolute_error(y, p)),
            "rmse": float(mean_squared_error(y, p) ** 0.5),
            "corr": float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-9 else 0.0,
        }
    best = min(stats, key=lambda k: stats[k]["mae"])
    chosen[dim] = best
    oof_store[dim] = np.clip(oofs[best], 0, 100)
    report[dim] = {"baseline_mae": float(base_mae), "best_model": best, "models": stats}
    print(f"  {dim:24s} base_MAE={base_mae:5.2f} | " +
          " ".join(f"{n}={stats[n]['mae']:.2f}" for n in ["ridge", "extratrees", "lightgbm", "blend"]) +
          f"  -> BEST={best} (MAE {stats[best]['mae']:.2f}, r={stats[best]['corr']:.2f})")

# --- fit chosen per dim on all 500, predict 20k, clip ---
def fit_predict(dim):
    y = pilot[dim].to_numpy("float64")
    best = chosen[dim]
    if best == "blend":
        preds_tr, preds_te = [], []
        for name, mdl in models().items():
            mdl.fit(Xs, y); preds_tr.append(mdl.predict(Z_tr)); preds_te.append(mdl.predict(Z_te))
        return np.clip(np.mean(preds_tr, 0), 0, 100), np.clip(np.mean(preds_te, 0), 0, 100)
    mdl = models()[best]; mdl.fit(Xs, y)
    return np.clip(mdl.predict(Z_tr), 0, 100), np.clip(mdl.predict(Z_te), 0, 100)

pred_tr = {d: None for d in FIELDS}; pred_te = {d: None for d in FIELDS}
for dim in FIELDS:
    pr, pe = fit_predict(dim)
    pred_tr[dim] = pr; pred_te[dim] = pe

# --- assemble consistent all-student output, then keep real pilot labels in hybrid output ---
train_all_pred_df = pd.DataFrame({ID: tr_ids})
for dim in FIELDS:
    train_all_pred_df[dim] = np.rint(pred_tr[dim]).astype(int)
train_all_pred_df["label_source"] = "student_pred"

train_df = train_all_pred_df.copy()
train_df["label_source"] = "student_pred"
real = pilot.set_index(ID)
mask = train_df[ID].isin(real.index)
for dim in FIELDS:
    train_df.loc[mask, dim] = train_df.loc[mask, ID].map(real[dim]).astype(int)
train_df.loc[mask, "label_source"] = "claude_pilot"

test_df = pd.DataFrame({ID: te_ids})
for dim in FIELDS:
    test_df[dim] = np.rint(pred_te[dim]).astype(int)
test_df["label_source"] = "student_pred"

train_all_pred_df.to_csv(
    os.path.join(HERE, "claude_student_scores_train_all_pred.csv"), index=False
)
train_df.to_csv(os.path.join(HERE, "claude_student_scores_train.csv"), index=False)
test_df.to_csv(os.path.join(HERE, "claude_student_scores_test.csv"), index=False)

# --- validation json ---
val = {
    "note": "STUDENT PREDICTIONS distilled from 500 real Claude pilot labels. "
            "Only rows with label_source=claude_pilot (500 train rows) are real Claude labels; "
            "all other train rows and ALL test rows are model predictions. "
            "career_success_score was never used.",
    "teacher_rows": int(len(pilot)),
    "features": f"distiluse-base-multilingual embeddings -> TruncatedSVD({N_SVD})",
    "cv": "5-fold OOF on the 500 teacher rows",
    "per_dimension": report,
    "chosen_model_per_dim": chosen,
    "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
    "train_real_claude_labels": int(mask.sum()),
    "train_student_pred": int((~mask).sum()),
    "all_pred_train_file": "claude_student_scores_train_all_pred.csv",
}
with open(os.path.join(HERE, "claude_student_validation.json"), "w", encoding="utf-8") as f:
    json.dump(val, f, ensure_ascii=False, indent=2)

print("\n=== OUTPUTS ===")
print(f"  claude_student_scores_train_all_pred.csv : {len(train_all_pred_df)} rows "
      "(all student_pred; train/test-consistent)")
print(f"  claude_student_scores_train.csv : {len(train_df)} rows "
      f"({int(mask.sum())} real claude_pilot + {int((~mask).sum())} student_pred)")
print(f"  claude_student_scores_test.csv  : {len(test_df)} rows (all student_pred)")
print(f"  claude_student_validation.json")
avg_mae = np.mean([report[d]['models'][chosen[d]]['mae'] for d in FIELDS])
avg_corr = np.mean([report[d]['models'][chosen[d]]['corr'] for d in FIELDS])
print(f"  mean OOF MAE across dims = {avg_mae:.2f} | mean OOF corr = {avg_corr:.2f}")
print("\nNOT: bunlar gerçek Claude etiketi DEĞİL; 500 Claude etiketinden öğrenilmiş student tahminleridir.")
