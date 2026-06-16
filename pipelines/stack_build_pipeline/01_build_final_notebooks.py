"""Build the two exact final presentation/reproduction notebooks."""
from __future__ import annotations

import ast
from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def write(name: str, cells: list) -> None:
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
        "accelerator": "GPU",
    }
    for index, cell in enumerate(cells):
        if cell.cell_type == "code" and not cell.source.lstrip().startswith("!"):
            ast.parse(cell.source, filename=f"{name}:cell_{index}")
    nbf.write(notebook, HERE / name)
    print(HERE / name)


SETUP = r"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (11, 5)

SEED = 2026
ID = "student_id"
TARGET = "career_success_score"
TEXT = "mentor_feedback_text"
YEAR = "application_year"


def find_exact(name):
    matches = list(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(
            f"{name} bulunamadi. Notebook input listesini kontrol edin."
        )
    matches.sort(key=lambda path: (len(str(path)), str(path)))
    print(name, "->", matches[0])
    return matches[0]


train = pd.read_csv(find_exact("train.csv"))
test = pd.read_csv(find_exact("test_x.csv"))
extra_train = pd.read_csv(find_exact("final_extra_features_train.csv"))
extra_test = pd.read_csv(find_exact("final_extra_features_test.csv"))
level1_oof = pd.read_csv(find_exact("final_level1_oof.csv"))
level1_test = pd.read_csv(find_exact("final_level1_test.csv"))

for frame in [train, test, extra_train, extra_test, level1_oof, level1_test]:
    frame[ID] = frame[ID].astype(str)

train_extra = train.merge(
    extra_train, on=ID, how="left", validate="one_to_one"
)
test_extra = test.merge(
    extra_test, on=ID, how="left", validate="one_to_one"
)
level1_oof = train[[ID]].merge(
    level1_oof, on=ID, how="left", validate="one_to_one"
)
level1_test = test[[ID]].merge(
    level1_test, on=ID, how="left", validate="one_to_one"
)

assert len(train) == len(test) == 10000
assert train[ID].is_unique and test[ID].is_unique
assert not level1_oof.drop(columns=ID).isna().any().any()
assert not level1_test.drop(columns=ID).isna().any().any()
assert train[ID].tolist() == level1_oof[ID].tolist()
assert test[ID].tolist() == level1_test[ID].tolist()

y = train[TARGET].to_numpy("float64")
print("Train/Test:", train.shape, test.shape)
print("Extra features:", extra_train.shape, extra_test.shape)
print("Level-1 package:", level1_oof.shape, level1_test.shape)
"""


EDA = r"""
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

sns.histplot(
    train[TARGET], bins=35, kde=True, color="#386cb0", ax=axes[0, 0]
)
axes[0, 0].set_title("Hedef Dagilimi: Career Success Score")

year_share = pd.concat(
    [
        train[YEAR].value_counts(normalize=True).rename("Train"),
        test[YEAR].value_counts(normalize=True).rename("Test"),
    ],
    axis=1,
).sort_index()
year_share.plot(kind="bar", ax=axes[0, 1], color=["#7fc97f", "#fdc086"])
axes[0, 1].set_title("Application Year: Train/Test Dagilim Kaymasi")
axes[0, 1].set_ylabel("Oran")
axes[0, 1].tick_params(axis="x", rotation=0)

missing = (
    train.drop(columns=[TARGET]).isna().mean()
    .sort_values(ascending=False).head(12)
)
sns.barplot(
    x=missing.values, y=missing.index, color="#beaed4", ax=axes[1, 0]
)
axes[1, 0].set_title("En Yuksek Eksik Deger Oranlari")
axes[1, 0].set_xlabel("Eksik oran")

role_target = (
    train.groupby("target_role")[TARGET].agg(["mean", "count"])
    .query("count >= 100").sort_values("mean")
)
sns.barplot(
    data=role_target.reset_index(),
    x="mean", y="target_role", color="#fdc086", ax=axes[1, 1]
)
axes[1, 1].set_title("Hedef Role Gore Ortalama Basari")
axes[1, 1].set_xlabel("Ortalama hedef")

plt.tight_layout()
plt.show()

display(
    train.groupby(YEAR)[TARGET]
    .agg(["count", "mean", "std", "min", "max"])
    .round(3)
)
"""


NLP = r"""
def sentiment_group(score):
    if score >= 75:
        return "Olumlu"
    if score >= 60:
        return "Notr"
    return "Olumsuz"


nlp_view = train_extra[[ID, TEXT, TARGET, "llm_score"]].copy()
nlp_view[TEXT] = nlp_view[TEXT].fillna("").astype(str)
nlp_view["yorum_grubu"] = nlp_view["llm_score"].map(sentiment_group)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
order = ["Olumsuz", "Notr", "Olumlu"]
palette = ["#d95f02", "#7570b3", "#1b9e77"]
sns.countplot(
    data=nlp_view, x="yorum_grubu", order=order,
    palette=palette, hue="yorum_grubu", legend=False, ax=axes[0]
)
axes[0].set_title("LLM Skoruna Gore Mentor Yorum Gruplari")

sns.boxplot(
    data=nlp_view, x="yorum_grubu", y=TARGET,
    order=order, palette=palette, hue="yorum_grubu",
    legend=False, ax=axes[1]
)
axes[1].set_title("Yorum Grubu ile Hedef Iliskisi")
plt.tight_layout()
plt.show()

turkish_stop = {
    "ve", "ile", "bir", "bu", "icin", "için", "daha", "ancak",
    "olarak", "olan", "oldugu", "olduğu", "gibi", "hem", "da", "de",
    "cok", "çok", "iyi", "ogrenci", "öğrenci", "alaninda", "alanında",
    "uzerinde", "üzerinde", "konusunda", "gerekir", "gerekiyor",
    "sahip", "gosteriyor", "gösteriyor", "gelisim", "gelişim",
}


def top_terms(texts, count=8):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=3,
        max_features=5000,
        stop_words=list(turkish_stop),
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
    )
    matrix = vectorizer.fit_transform(texts)
    means = np.asarray(matrix.mean(axis=0)).ravel()
    indices = np.argsort(means)[-count:]
    return pd.DataFrame(
        {
            "terim": vectorizer.get_feature_names_out()[indices],
            "tfidf": means[indices],
        }
    ).sort_values("tfidf")


fig, axes = plt.subplots(1, 3, figsize=(18, 6))
term_tables = {}
for axis, group, color in zip(axes, order, palette):
    table = top_terms(nlp_view.loc[nlp_view["yorum_grubu"] == group, TEXT])
    term_tables[group] = table
    axis.barh(table["terim"], table["tfidf"], color=color)
    axis.set_title(f"{group}: Ayirt Edici Kelime/Cumleler")
    axis.set_xlabel("Ortalama TF-IDF")
plt.tight_layout()
plt.show()

examples = (
    nlp_view.sort_values(["yorum_grubu", "llm_score"])
    .groupby("yorum_grubu", group_keys=False)
    .apply(lambda frame: frame.sample(min(2, len(frame)), random_state=SEED))
)
display(examples[["yorum_grubu", "llm_score", TARGET, TEXT]])

dimension_columns = [
    "hybrid_llm_overall_potential",
    "hybrid_llm_technical_depth",
    "hybrid_llm_growth_potential",
    "hybrid_llm_red_flag_risk",
    "hybrid_llm_communication",
    "hybrid_llm_problem_solving",
]
dimension_view = train_extra[[ID, *dimension_columns]].merge(
    nlp_view[[ID, "yorum_grubu"]], on=ID
)
dimension_means = dimension_view.groupby("yorum_grubu")[
    dimension_columns
].mean().reindex(order)
dimension_means.columns = [
    column.replace("hybrid_llm_", "") for column in dimension_means
]
plt.figure(figsize=(12, 4))
sns.heatmap(dimension_means, annot=True, fmt=".1f", cmap="RdYlGn")
plt.title("LLM Boyutlarinin Yorum Gruplarina Gore Ortalamasi")
plt.show()
"""


FEATURES = r"""
ROLE_SKILLS = {
    "Software Developer": [
        "coding_score", "problem_solving_score", "data_structures_score"
    ],
    "Backend Developer": ["backend_score", "sql_score", "coding_score"],
    "Frontend Developer": [
        "frontend_score", "coding_score", "project_quality_score"
    ],
    "Data Analyst": [
        "sql_score", "problem_solving_score", "machine_learning_score"
    ],
    "Data Scientist": [
        "machine_learning_score", "problem_solving_score", "sql_score"
    ],
    "AI Engineer": [
        "machine_learning_score", "coding_score", "problem_solving_score"
    ],
    "MLOps Engineer": [
        "machine_learning_score", "devops_score", "cloud_score"
    ],
    "DevOps Engineer": ["devops_score", "cloud_score", "backend_score"],
    "Cloud Engineer": ["cloud_score", "devops_score", "backend_score"],
    "Cybersecurity Analyst": [
        "problem_solving_score", "coding_score", "cloud_score"
    ],
}


def presentation_features(frame):
    result = pd.DataFrame(index=frame.index)
    technical = [
        "coding_score", "problem_solving_score", "data_structures_score",
        "sql_score", "machine_learning_score", "backend_score",
        "frontend_score", "cloud_score", "devops_score",
    ]
    soft = [
        "communication_score", "teamwork_score",
        "leadership_score", "presentation_score",
    ]
    profile = [
        "portfolio_score", "linkedin_profile_score",
        "cv_quality_score", "project_quality_score",
    ]
    result["technical_mean"] = frame[technical].mean(axis=1)
    result["technical_std"] = frame[technical].std(axis=1)
    result["soft_mean"] = frame[soft].mean(axis=1)
    result["profile_mean"] = frame[profile].mean(axis=1)
    result["interview_mean"] = frame[
        ["technical_interview_score", "hr_interview_score"]
    ].mean(axis=1)
    result["experience_total"] = frame[
        [
            "real_client_project_count", "internship_count",
            "freelance_project_count", "hackathon_count",
            "open_source_contribution_count",
        ]
    ].sum(axis=1)
    result["missing_count"] = frame.isna().sum(axis=1)
    result["grad_app_gap"] = frame[YEAR] - frame["graduation_year"]
    result["recent_year"] = frame[YEAR].ge(2024).astype(int)
    role_score = np.full(len(frame), np.nan)
    for role, columns in ROLE_SKILLS.items():
        mask = frame["target_role"].eq(role)
        role_score[mask] = frame.loc[mask, columns].mean(axis=1)
    result["role_skill_mean"] = role_score
    result["role_alignment_gap"] = (
        result["role_skill_mean"] - result["technical_mean"]
    )
    result["quality_synergy"] = (
        result["profile_mean"] * result["technical_mean"] / 100.0
    )
    return result


engineered = presentation_features(train)
engineered[TARGET] = y
correlations = (
    engineered.corr(numeric_only=True)[TARGET]
    .drop(TARGET).sort_values()
)

plt.figure(figsize=(10, 6))
colors = [
    "#d95f02" if value < 0 else "#1b9e77"
    for value in correlations.values
]
plt.barh(correlations.index, correlations.values, color=colors)
plt.title("Muhendislik Ozelliklerinin Hedef Korelasyonu")
plt.xlabel("Pearson korelasyonu")
plt.tight_layout()
plt.show()

display(engineered.describe().T.round(3))
"""


MODEL_RECIPES = r"""
model_lineage = pd.DataFrame(
    [
        {
            "Katman": "Rich-v3 Ridge stack",
            "Model/Aile": (
                "TabM, MLP-PLR, FT-Transformer, TabPFN-v2, "
                "CatBoost, XGBoost, LightGBM, Ridge"
            ),
            "Dogrulama": "OOF, 5 meta seed, Ridge alpha=3000",
        },
        {
            "Katman": "Native Turkish text",
            "Model/Aile": "CatBoost native text + tabular + LLM",
            "Dogrulama": "5-fold; final native agirligi %7.5",
        },
        {
            "Katman": "MediumData16",
            "Model/Aile": (
                "Fold-local LightGBM top-100 + TabPFN-3 "
                "mediumdata, n_estimators=16"
            ),
            "Dogrulama": "5-fold; nested final agirlik ~%11.96",
        },
        {
            "Katman": "Private hedge",
            "Model/Aile": "Ridge-prior residual MLP-PLR seed2",
            "Dogrulama": "5-fold; hedge agirligi %7.5",
        },
    ]
)
display(model_lineage)

# Exact training recipes used to create the attached honest OOF/test package.
# The final notebook consumes those cross-fitted artifacts so that all models
# fit in one Kaggle session and the submitted prediction is reproducible.
TRAINING_RECIPES = {
    "native_text_catboost": {
        "iterations": 2200,
        "learning_rate": 0.03,
        "depth": 6,
        "l2_leaf_reg": 10.0,
        "random_strength": 0.5,
        "bagging_temperature": 1.0,
        "folds": 5,
        "features": "native Turkish text + tabular + LLM",
    },
    "mediumdata_tabpfn": {
        "checkpoint": "tabpfn-v3-regressor-v3_20260417_mediumdata.ckpt",
        "n_estimators": 16,
        "feature_count": 100,
        "selector": "fold-local LightGBM gain with year-IWCV weights",
        "folds": 5,
    },
    "residual_mlp_plr_seed2": {
        "max_epochs": 200,
        "batch_size": 256,
        "es_patience": 20,
        "module_num_emb_dim": 24,
        "module_num_emb_hidden_dim": 48,
        "module_dropout": 0.16,
        "objective": "target - cross-fitted structured Ridge prior",
        "folds": 5,
    },
}
print(json.dumps(TRAINING_RECIPES, indent=2, ensure_ascii=False))

# Executable constructor templates. They are disabled in the exact
# reproduction run because their already cross-fitted OOF/test outputs are
# supplied as an audited input dataset.
FULL_RETRAIN = False
if FULL_RETRAIN:
    from catboost import CatBoostRegressor
    from pytabkit import MLP_PLR_D_Regressor
    from tabpfn import TabPFNRegressor

    def build_native_text_catboost(seed):
        return CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=2200,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=10.0,
            random_strength=0.5,
            bagging_temperature=1.0,
            random_seed=seed,
            early_stopping_rounds=180,
            allow_writing_files=False,
            verbose=False,
        )

    def build_mediumdata_tabpfn(checkpoint, seed):
        return TabPFNRegressor(
            model_path=str(checkpoint),
            n_estimators=16,
            random_state=seed,
            device="cuda",
            ignore_pretraining_limits=True,
            inference_precision="auto",
        )

    def build_residual_mlp_plr(seed):
        return MLP_PLR_D_Regressor(
            device="cuda",
            n_cv=1,
            n_refit=0,
            random_state=seed,
            max_epochs=200,
            batch_size=256,
            es_patience=20,
            module_num_emb_dim=24,
            module_num_emb_hidden_dim=48,
            module_dropout=0.16,
            verbosity=0,
        )

rich_v3_members = [
    "RealMLP", "CatBoost", "XGBoost", "LightGBM",
    "Ridge text", "Ridge tabular", "BERTurk",
    "TabM 5K", "EDA Formula LightGBM", "EDA Role LightGBM",
    "EDA10 TabM", "EDA10 CatBoost", "TabM v3 seed2 ncv4",
    "TabM v3 ncv8", "MLP-PLR v3 wide seed2",
    "MLP-PLR v3 wider", "FT-Transformer v3 seed2", "TabPFN-v2",
]
print("Rich-v3 level-1 members:", len(rich_v3_members))
print(rich_v3_members)
"""


STACK = r"""
def metric_report(prediction):
    prediction = np.clip(np.asarray(prediction, dtype="float64"), 0, 100)
    squared_error = (y - prediction) ** 2
    ratio = (
        test[YEAR].value_counts(normalize=True)
        / train[YEAR].value_counts(normalize=True)
    ).to_dict()
    year_weight = train[YEAR].map(ratio).fillna(0).to_numpy("float64")
    year_weight /= year_weight.mean()
    recent = train[YEAR].ge(2024).to_numpy()
    return {
        "MSE": float(squared_error.mean()),
        "RMSE": float(np.sqrt(squared_error.mean())),
        "Year-IWCV MSE": float(
            np.average(squared_error, weights=year_weight)
        ),
        "2024-2026 MSE": float(squared_error[recent].mean()),
    }


rich_oof = level1_oof["rich_v3_oof"].to_numpy("float64")
native_oof = level1_oof["native_text_catboost_oof"].to_numpy("float64")
medium_oof = level1_oof[
    "medium16_importance100_oof"
].to_numpy("float64")
mlp_oof = level1_oof["mlp_plr_residual_oof"].to_numpy("float64")

rich_test = level1_test["rich_v3_test"].to_numpy("float64")
native_test = level1_test["native_text_catboost_test"].to_numpy("float64")
medium_test = level1_test[
    "medium16_importance100_test"
].to_numpy("float64")
mlp_test = level1_test["mlp_plr_residual_test"].to_numpy("float64")

native_blend_oof = 0.925 * rich_oof + 0.075 * native_oof
native_blend_test = 0.925 * rich_test + 0.075 * native_test
assert np.max(
    np.abs(
        native_blend_test
        - level1_test["native_text_blend_test"].to_numpy("float64")
    )
) < 1e-10


def simplex_fit(x, target):
    result = minimize(
        lambda weights: np.mean((target - x @ weights) ** 2),
        np.array([0.88, 0.12]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * x.shape[1],
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        options={"maxiter": 3000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


fitted_weights = simplex_fit(
    np.column_stack([native_blend_oof, medium_oof]), y
)
# The frozen coefficient is the full-data fit from the five-seed nested audit.
MEDIUM_WEIGHT = 0.11964129290501636
BASE_WEIGHTS = np.array([1.0 - MEDIUM_WEIGHT, MEDIUM_WEIGHT])
base_fullfit_oof = (
    BASE_WEIGHTS[0] * native_blend_oof
    + BASE_WEIGHTS[1] * medium_oof
)
base_test = (
    BASE_WEIGHTS[0] * native_blend_test
    + BASE_WEIGHTS[1] * medium_test
)
base_nested_oof = level1_oof["base_nested_oof"].to_numpy("float64")

reference_base = level1_test["reference_base_test"].to_numpy("float64")
base_rebuild_error = float(np.max(np.abs(base_test - reference_base)))
assert base_rebuild_error < 1e-10, base_rebuild_error

print("OOF fitted weights:", fitted_weights)
print("Frozen final weights:", BASE_WEIGHTS)
print("Base rebuild max abs difference:", base_rebuild_error)

stage_metrics = pd.DataFrame(
    {
        "Rich-v3 stack": metric_report(rich_oof),
        "Native text blend": metric_report(native_blend_oof),
        "Medium16 standalone": metric_report(medium_oof),
        "Final nested base": metric_report(base_nested_oof),
        "Residual MLP-PLR": metric_report(mlp_oof),
    }
).T
display(stage_metrics.round(5))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
stage_metrics["MSE"].sort_values().plot(
    kind="barh", color="#386cb0", ax=axes[0]
)
axes[0].set_title("Model Katmanlarinin OOF MSE Karsilastirmasi")
axes[0].set_xlabel("MSE (dusuk daha iyi)")

correlation = pd.DataFrame(
    {
        "Rich-v3": rich_oof,
        "Native CatBoost": native_oof,
        "Medium16 TabPFN": medium_oof,
        "Residual MLP-PLR": mlp_oof,
    }
).corr()
sns.heatmap(correlation, annot=True, fmt=".3f", cmap="viridis", ax=axes[1])
axes[1].set_title("OOF Tahmin Korelasyonlari")
plt.tight_layout()
plt.show()
"""


def final_cell(hedge: bool) -> str:
    if hedge:
        selection = r"""
FINAL_NAME = "submission_CODEX_FINAL_SAFE_MLP075.csv"
final_oof = 0.925 * base_nested_oof + 0.075 * mlp_oof
final_test = 0.925 * base_test + 0.075 * mlp_test
reference = level1_test[
    "reference_safe_mlp075_test"
].to_numpy("float64")
high_level_weights = {
    "Rich-v3 stack": 0.925 * BASE_WEIGHTS[0] * 0.925,
    "Native text CatBoost": 0.925 * BASE_WEIGHTS[0] * 0.075,
    "Medium16 TabPFN": 0.925 * BASE_WEIGHTS[1],
    "Residual MLP-PLR": 0.075,
}
FINAL_DESCRIPTION = (
    "Private hedge: %92.5 honest base + %7.5 residual MLP-PLR seed2"
)
"""
    else:
        selection = r"""
FINAL_NAME = "submission_CODEX_NATIVE_MEDIUM16_IMPORTANCE100_HONEST.csv"
final_oof = base_nested_oof.copy()
final_test = base_test.copy()
reference = level1_test["reference_base_test"].to_numpy("float64")
high_level_weights = {
    "Rich-v3 stack": BASE_WEIGHTS[0] * 0.925,
    "Native text CatBoost": BASE_WEIGHTS[0] * 0.075,
    "Medium16 TabPFN": BASE_WEIGHTS[1],
}
FINAL_DESCRIPTION = (
    "Ana model: native Rich-v3 stack + MediumData16 Importance100 TabPFN"
)
"""
    return (
        selection
        + r"""
final_oof = np.clip(final_oof, 0, 100)
final_test = np.clip(final_test, 0, 100)
reproduction_error = float(np.max(np.abs(final_test - reference)))
assert reproduction_error < 1e-10, reproduction_error

print(FINAL_DESCRIPTION)
print("Exact reproduction max abs difference:", reproduction_error)
print(json.dumps(metric_report(final_oof), indent=2))

fig, axes = plt.subplots(2, 2, figsize=(15, 11))
sample = np.random.default_rng(SEED).choice(
    len(y), size=min(2500, len(y)), replace=False
)
axes[0, 0].scatter(
    y[sample], final_oof[sample], alpha=0.25, s=13, color="#386cb0"
)
axes[0, 0].plot([0, 100], [0, 100], "--", color="black")
axes[0, 0].set_title("Gercek Deger - OOF Tahmin")
axes[0, 0].set_xlabel("Gercek")
axes[0, 0].set_ylabel("Tahmin")

residual = y - final_oof
sns.histplot(residual, bins=40, kde=True, color="#7fc97f", ax=axes[0, 1])
axes[0, 1].axvline(0, color="black", linestyle="--")
axes[0, 1].set_title("OOF Residual Dagilimi")

year_error = pd.DataFrame(
    {YEAR: train[YEAR], "squared_error": residual ** 2}
).groupby(YEAR)["squared_error"].mean()
year_error.plot(kind="bar", color="#fdc086", ax=axes[1, 0])
axes[1, 0].set_title("Yila Gore OOF MSE")
axes[1, 0].tick_params(axis="x", rotation=0)

weight_series = pd.Series(high_level_weights).sort_values()
weight_series.plot(kind="barh", color="#beaed4", ax=axes[1, 1])
axes[1, 1].set_title("Final Tahminin Yuksek Seviye Model Agirliklari")
axes[1, 1].set_xlabel("Agirlik")

plt.tight_layout()
plt.show()

submission = pd.DataFrame(
    {
        ID: test[ID].to_numpy(),
        TARGET: final_test,
    }
)
assert len(submission) == 10000
assert submission[ID].is_unique
assert not submission.isna().any().any()
assert np.isfinite(submission[TARGET]).all()
submission.to_csv(f"/kaggle/working/{FINAL_NAME}", index=False)
display(submission.head())
print("Saved:", f"/kaggle/working/{FINAL_NAME}")
"""
    )


INPUT_LINEAGE = r"""
# Executable input lineage and leakage audit.
# This cell documents and validates every externally generated feature group.
EXTRA_FEATURE_GROUPS = {
    "single_llm_score": ["llm_score"],
    "120b_hybrid_dimensions": [
        column for column in extra_train.columns
        if column.startswith("hybrid_llm_")
    ],
    "embedding_student_dimensions": [
        column for column in extra_train.columns
        if column.startswith("student_llm_")
    ],
    "claude_distilled_dimensions": [
        column for column in extra_train.columns
        if column.startswith("claude_")
    ],
    "berturk_multitask_oof": [
        column for column in extra_train.columns
        if column.startswith("bert_")
    ],
}

extra_lineage = pd.DataFrame(
    [
        {
            "feature_group": "single_llm_score",
            "generator": "Local LLM score of mentor_feedback_text",
            "train_production": "Precomputed train text score; target not supplied",
            "test_production": "Same prompt and scale applied to test text",
        },
        {
            "feature_group": "120b_hybrid_dimensions",
            "generator": "gpt-oss 120B six-dimension text rubric",
            "train_production": "10,000 direct text evaluations",
            "test_production": (
                "5,348 direct evaluations; remaining 4,652 imputed by an "
                "externally validated text-embedding student"
            ),
        },
        {
            "feature_group": "embedding_student_dimensions",
            "generator": "Text-embedding student stack for six LLM dimensions",
            "train_production": "Five-fold OOF predictions",
            "test_production": "Train-only fitted fold models averaged on test",
        },
        {
            "feature_group": "claude_distilled_dimensions",
            "generator": "Student models distilled from 500 Claude pilot labels",
            "train_production": "Cross-validated student predictions",
            "test_production": "Train-only fitted student predictions",
        },
        {
            "feature_group": "berturk_multitask_oof",
            "generator": "BERTurk multi-task text encoder",
            "train_production": (
                "Target-aware outputs are strictly OOF: each train row was "
                "predicted by a model that did not train on that row"
            ),
            "test_production": "Five independently trained fold models averaged",
        },
    ]
)
extra_lineage["column_count"] = extra_lineage["feature_group"].map(
    {name: len(columns) for name, columns in EXTRA_FEATURE_GROUPS.items()}
)

expected_extra = {ID}
for columns in EXTRA_FEATURE_GROUPS.values():
    expected_extra.update(columns)

assert set(extra_train.columns) == expected_extra
assert list(extra_train.columns) == list(extra_test.columns)
assert TARGET not in extra_train.columns and TARGET not in extra_test.columns
assert extra_train[ID].is_unique and extra_test[ID].is_unique
assert not extra_train.isna().any().any()
assert not extra_test.isna().any().any()

display(extra_lineage)
display(
    pd.DataFrame(
        {
            "feature_group": list(EXTRA_FEATURE_GROUPS),
            "generated_columns": [
                ", ".join(columns)
                for columns in EXTRA_FEATURE_GROUPS.values()
            ],
        }
    )
)

LEVEL1_COLUMNS = {
    "rich_v3": ("rich_v3_oof", "rich_v3_test"),
    "native_text_catboost": (
        "native_text_catboost_oof",
        "native_text_catboost_test",
    ),
    "medium16_importance100": (
        "medium16_importance100_oof",
        "medium16_importance100_test",
    ),
    "residual_mlp_plr": (
        "mlp_plr_residual_oof",
        "mlp_plr_residual_test",
    ),
}

level1_lineage = pd.DataFrame(
    [
        {
            "component": "rich_v3",
            "training": (
                "Cross-fitted stack of 18 tree, neural, linear and text models"
            ),
            "OOF_test_rule": (
                "Train uses OOF predictions; test uses fold/refit averages; "
                "Ridge meta model is fitted only on the OOF matrix"
            ),
        },
        {
            "component": "native_text_catboost",
            "training": "Five-fold native Turkish text + tabular + LLM CatBoost",
            "OOF_test_rule": (
                "Validation-fold train predictions and five-fold test average"
            ),
        },
        {
            "component": "medium16_importance100",
            "training": (
                "Five-fold TabPFN-3 MediumData16; LightGBM selects the top "
                "100 features separately inside each training fold"
            ),
            "OOF_test_rule": (
                "Fold-local selection prevents validation leakage; test is "
                "the five-fold prediction average"
            ),
        },
        {
            "component": "residual_mlp_plr",
            "training": "Five-fold MLP-PLR on a cross-fitted Ridge residual",
            "OOF_test_rule": (
                "Audited hedge column; it is not used by Final Notebook 1"
            ),
        },
    ]
)

for component, (oof_column, test_column) in LEVEL1_COLUMNS.items():
    assert oof_column in level1_oof.columns, (component, oof_column)
    assert test_column in level1_test.columns, (component, test_column)
assert TARGET not in level1_oof.columns and TARGET not in level1_test.columns
assert not level1_oof.drop(columns=ID).isna().any().any()
assert not level1_test.drop(columns=ID).isna().any().any()

display(level1_lineage)
print(
    "Input audit passed: one-to-one IDs, no missing values, "
    "and no raw target column in either external input."
)
"""


def notebook(hedge: bool) -> list:
    if hedge:
        title = """# Datathon 2026 - Final Notebook 2

## Private-Safe Residual MLP Hedge

Bu notebook seçilen ikinci final submission'ı aynı tahminle yeniden üretir:
`submission_CODEX_FINAL_SAFE_MLP075.csv`.

Ana dürüst stack korunur ve yalnız `%7.5` Ridge-prior residual MLP-PLR
eklenir. Model ve ağırlık seçimi public leaderboard ile yapılmamıştır."""
    else:
        title = """# Datathon 2026 - Final Notebook 1

## Native + MediumData16 Importance100 Honest Stack

Bu notebook ana final submission'ı aynı tahminle yeniden üretir:
`submission_CODEX_NATIVE_MEDIUM16_IMPORTANCE100_HONEST.csv`.

Rich-v3 çoklu model stack, native Türkçe metin CatBoost ve fold-local
Importance100 TabPFN-3 MediumData16 katmanlarından oluşur."""

    return [
        md(title),
        md(
            """## Kaggle Inputları

Üç dataset ekleyin:

1. Yarışma verisi: `datathon-2026`
2. Daha önce yüklenen değişmemiş dataset:
   `datathon-final-extra-features`
3. Bu klasördeki `final_model_prediction_input` dosyalarıyla oluşturulan
   yeni dataset: `datathon-final-model-predictions`

Notebook tam model soyunu, eğitim tariflerini, EDA/NLP/FE analizini ve final
stack kodunu içerir. Dürüst OOF/test model çıktıları tek Kaggle oturumunun
süre sınırını aşmamak ve submission'ı birebir yeniden üretmek için üçüncü
inputtan okunur. Public LB skorları ağırlık eğitiminde kullanılmamıştır."""
        ),
        md("## 1. Kurulum ve Veri Kontrolleri"),
        code(SETUP),
        md("## 1.1 Calisan Veri Soyu ve Leakage Denetimi"),
        code(INPUT_LINEAGE),
        md("## 2. Keşifsel Veri Analizi"),
        code(EDA),
        md(
            """## 3. Mentor Geri Bildirimi ve NLP Görselleştirmesi

Mentor metinleri, dışarıdan hedef etiketi kullanmadan `llm_score`
üzerinden olumlu/nötr/olumsuz gruplara ayrılır. Her grup için ayırt edici
Türkçe kelime ve iki-kelimeli ifadeler TF-IDF ile gösterilir."""
        ),
        code(NLP),
        md("## 4. Özellik Mühendisliği Görünümü"),
        code(FEATURES),
        md("## 5. Model Mimarisi ve Eğitim Tarifleri"),
        code(MODEL_RECIPES),
        md("## 6. Dürüst OOF Stack ve Model Görselleri"),
        code(STACK),
        md("## 7. Final Tahmin, Tanı Grafikleri ve Submission"),
        code(final_cell(hedge)),
        md(
            """## Sonuç

Notebook, `student_id` sırasını ve satır sayısını doğrular; NaN/Inf
kontrollerinden sonra `/kaggle/working` altında final CSV'yi üretir.

Bu bir regresyon problemidir. Bu nedenle ROC-AUC kullanılmamıştır;
MSE/RMSE, residual dağılımı, gerçek-tahmin grafiği ve yıllara göre hata
analizi raporlanmıştır."""
        ),
    ]


def main() -> None:
    write(
        "FINAL_01_NATIVE_MEDIUM16_HONEST.ipynb",
        notebook(hedge=False),
    )
    write(
        "FINAL_02_SAFE_RESIDUAL_MLP075.ipynb",
        notebook(hedge=True),
    )


if __name__ == "__main__":
    main()
