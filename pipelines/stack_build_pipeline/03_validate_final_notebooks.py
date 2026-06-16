"""Validate the selected final notebook against its reference submission."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
import nbformat
import numpy as np
import pandas as pd


matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTRA = ROOT / "codex" / "final notebooklar" / "kaggle_final_feature_input"
PREDICTIONS = HERE / "final_model_prediction_input"
NOTEBOOKS = {
    "FINAL_01_NATIVE_MEDIUM16_HONEST.ipynb":
        ROOT / "submission_CODEX_NATIVE_MEDIUM16_IMPORTANCE100_HONEST.csv",
}

EXECUTION_MARKERS = (
    "def find_exact(name):",
    "def metric_report(prediction):",
    'FINAL_NAME = "submission_CODEX_NATIVE_MEDIUM16_IMPORTANCE100_HONEST.csv"',
)


def prepare_inputs(input_root: Path) -> None:
    competition = input_root / "datathon-2026"
    features = input_root / "datathon-final-extra-features"
    predictions = input_root / "datathon-final-model-predictions"
    competition.mkdir(parents=True)
    features.mkdir(parents=True)
    predictions.mkdir(parents=True)
    shutil.copy2(ROOT / "train.csv", competition / "train.csv")
    shutil.copy2(ROOT / "test_x.csv", competition / "test_x.csv")
    for name in [
        "final_extra_features_train.csv",
        "final_extra_features_test.csv",
    ]:
        shutil.copy2(EXTRA / name, features / name)
    for name in ["final_level1_oof.csv", "final_level1_test.csv"]:
        shutil.copy2(PREDICTIONS / name, predictions / name)


def run_notebook(path: Path, input_root: Path, working_root: Path) -> Path:
    notebook = nbformat.read(path, as_version=4)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        compile(cell.source, str(path), "exec")
        if not any(marker in cell.source for marker in EXECUTION_MARKERS):
            continue
        source = cell.source.replace(
            'Path("/kaggle/input")', f'Path(r"{input_root}")'
        ).replace("/kaggle/working", str(working_root).replace("\\", "/"))
        exec(compile(source, str(path), "exec"), namespace)
    return working_root / namespace["FINAL_NAME"]


def main() -> None:
    results = {}
    temporary_parent = Path("C:/tmp")
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_parent) as temporary:
        temporary_root = Path(temporary)
        input_root = temporary_root / "input"
        working_root = temporary_root / "working"
        working_root.mkdir(parents=True)
        prepare_inputs(input_root)

        for notebook_name, reference_path in NOTEBOOKS.items():
            output_path = run_notebook(
                HERE / notebook_name, input_root, working_root
            )
            output = pd.read_csv(output_path)
            reference = pd.read_csv(reference_path)
            if output[ID := "student_id"].tolist() != reference[ID].tolist():
                raise AssertionError(f"ID mismatch: {notebook_name}")
            difference = np.abs(
                output["career_success_score"].to_numpy()
                - reference["career_success_score"].to_numpy()
            )
            results[notebook_name] = {
                "rows": len(output),
                "max_abs_difference": float(difference.max()),
                "rmse_difference": float(np.sqrt(np.mean(difference ** 2))),
            }
            if difference.max() > 1e-10:
                raise AssertionError(results[notebook_name])

    (HERE / "validation_report.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
