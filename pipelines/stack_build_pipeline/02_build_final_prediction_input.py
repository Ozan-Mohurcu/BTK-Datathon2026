"""Build the transparent level-1 prediction input for final notebooks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODEX = ROOT / "codex"
ART = CODEX / "eda_signal_hunt" / "artifacts"
SONGUN = CODEX / "songun" / "outputs"
OUT = HERE / "final_model_prediction_input"
ID = "student_id"

MEDIUM = (
    SONGUN
    / "tabpfn3_mediumdata16_fold_importance100"
    / "songun_tabpfn3_mediumdata16_fold_importance100"
)
MLP2 = (
    SONGUN
    / "residual_prior_neural_seedbag"
    / "songun_residual_prior_neural_seedbag"
    / "mlp_plr_seed2"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> np.ndarray:
    values = np.load(path).astype("float64").reshape(-1)
    if len(values) != 10000 or not np.isfinite(values).all():
        raise ValueError(path)
    return values


def main() -> None:
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test_x.csv")

    rich_oof = load(ART / "honest_rich_v3_tabpfn_oof.npy")
    rich_test = load(ART / "honest_rich_v3_tabpfn_test.npy")
    native_oof = load(ART / "catboost_native_text" / "oof.npy")
    native_test = load(ART / "catboost_native_text" / "test.npy")
    medium_oof = load(MEDIUM / "oof.npy")
    medium_test = load(MEDIUM / "test.npy")
    mlp_oof = load(MLP2 / "oof.npy")
    mlp_test = load(MLP2 / "test.npy")
    nested_final_oof = load(ART / "medium_stacker_selected_oof.npy")
    reference_base_test = load(ART / "medium_stacker_selected_test.npy")

    native_blend_oof = 0.925 * rich_oof + 0.075 * native_oof
    native_blend_test = 0.925 * rich_test + 0.075 * native_test
    medium_weight = 0.11964129290501636
    base_fullfit_oof = (
        (1.0 - medium_weight) * native_blend_oof
        + medium_weight * medium_oof
    )
    rebuilt_base_test = (
        (1.0 - medium_weight) * native_blend_test
        + medium_weight * medium_test
    )
    reference_safe_test = 0.925 * reference_base_test + 0.075 * mlp_test

    max_difference = float(
        np.max(np.abs(rebuilt_base_test - reference_base_test))
    )
    if max_difference > 1e-5:
        raise AssertionError(max_difference)

    train_package = pd.DataFrame(
        {
            ID: train[ID].astype(str),
            "rich_v3_oof": rich_oof,
            "native_text_catboost_oof": native_oof,
            "native_text_blend_oof": native_blend_oof,
            "medium16_importance100_oof": medium_oof,
            "mlp_plr_residual_oof": mlp_oof,
            "base_fullfit_oof": base_fullfit_oof,
            "base_nested_oof": nested_final_oof,
        }
    )
    test_package = pd.DataFrame(
        {
            ID: test[ID].astype(str),
            "rich_v3_test": rich_test,
            "native_text_catboost_test": native_test,
            "native_text_blend_test": native_blend_test,
            "medium16_importance100_test": medium_test,
            "mlp_plr_residual_test": mlp_test,
            "reference_base_test": reference_base_test,
            "reference_safe_mlp075_test": reference_safe_test,
        }
    )

    OUT.mkdir(parents=True, exist_ok=True)
    train_path = OUT / "final_level1_oof.csv"
    test_path = OUT / "final_level1_test.csv"
    train_package.to_csv(train_path, index=False)
    test_package.to_csv(test_path, index=False)

    manifest = {
        "rows": {"train": len(train_package), "test": len(test_package)},
        "id_column": ID,
        "public_lb_used_for_weights": False,
        "weights": {
            "native_text_in_native_blend": 0.075,
            "medium16_in_base_stack": medium_weight,
            "mlp_plr_in_safe_hedge": 0.075,
        },
        "rebuild_max_abs_difference_vs_reference_base": max_difference,
        "sources": {
            "rich_v3": str(ART / "honest_rich_v3_tabpfn_oof.npy"),
            "native_text_catboost": str(ART / "catboost_native_text"),
            "medium16_importance100": str(MEDIUM),
            "mlp_plr_residual_seed2": str(MLP2),
        },
        "files": {
            train_path.name: sha256(train_path),
            test_path.name: sha256(test_path),
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
