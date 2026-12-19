import json
from hashlib import sha256
from subprocess import check_output

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import modeling, pipeline
from src.config import BASE_DIR, RANDOM_STATE, RAW_DATA_PATH, TARGET
from src.data_loader import load_raw_data


def test_pipeline_smoke(tmp_path, monkeypatch):
    raw = load_raw_data()
    sample, _ = train_test_split(
        raw, train_size=600, stratify=raw[TARGET], random_state=RANDOM_STATE
    )
    monkeypatch.setattr(pipeline, "load_raw_data", lambda: sample)
    monkeypatch.setattr(pipeline, "BASE_DIR", tmp_path)
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "src").symlink_to(BASE_DIR / "src", target_is_directory=True)
    git_dir = check_output(["git", "rev-parse", "--absolute-git-dir"], cwd=BASE_DIR, text=True)
    git_sha = check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True).strip()
    monkeypatch.setenv("GIT_DIR", git_dir.strip())

    monkeypatch.setattr(modeling, "CV_SPLITS", 2)
    monkeypatch.setattr(modeling, "CV_REPEATS", 1)
    monkeypatch.setattr(modeling, "BOOTSTRAP_SAMPLES", 20)

    test_indices = set()
    split = pipeline.get_train_test_splits

    def record_test_split(*args, **kwargs):
        partitions = split(*args, **kwargs)
        test_indices.update(partitions[1].index)
        return partitions

    monkeypatch.setattr(pipeline, "get_train_test_splits", record_test_split)

    def check_no_test_rows(estimator, *inputs):
        assert test_indices
        indexed = [rows for rows in inputs if isinstance(rows, (pd.DataFrame, pd.Series))]
        assert indexed, f"No row indices to check in {type(estimator).__name__}.fit"
        for rows in indexed:
            assert test_indices.isdisjoint(rows.index), f"Test rows in {type(estimator).__name__}.fit"

    def guard_fit(estimator_class):
        fit = estimator_class.fit

        def checked_fit(estimator, X, y=None, **kwargs):
            check_no_test_rows(estimator, X, y)
            return fit(estimator, X, y, **kwargs)

        monkeypatch.setattr(estimator_class, "fit", checked_fit)

    for estimator_class in (
        ColumnTransformer, StandardScaler, modeling.DummyClassifier, modeling.LogisticRegression
    ):
        guard_fit(estimator_class)

    xgb_fit = modeling.xgb.XGBClassifier.fit

    def checked_xgb_fit(model, X, y, *, eval_set=None, **kwargs):
        check_no_test_rows(model, X, y)
        for X_val, y_val in eval_set or ():
            check_no_test_rows(model, X_val, y_val)
        model.set_params(n_estimators=5, n_jobs=1)
        return xgb_fit(model, X, y, eval_set=eval_set, **kwargs)

    monkeypatch.setattr(modeling.xgb.XGBClassifier, "fit", checked_xgb_fit)

    with threadpool_limits(limits=1):
        pipeline.run_pipeline()

    models_dir = tmp_path / "models"
    metrics = json.loads((tmp_path / "results" / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metrics["git_sha"] == git_sha
    assert sum(map(sum, metrics["test"]["confusion_matrix"])) == len(test_indices) == 120
    for key in ("random_state", "decision_threshold", "model_file", "sha256"):
        assert metrics[key] == metadata[key]
    assert metadata["random_state"] == RANDOM_STATE
    assert 0 <= metadata["decision_threshold"] <= 1
    model_path = models_dir / metadata["model_file"]
    assert model_path.with_suffix(".preprocessor.joblib").is_file()
    assert metadata["sha256"]["dataset"] == sha256(RAW_DATA_PATH.read_bytes()).hexdigest()
    assert metadata["sha256"]["model"] == sha256(model_path.read_bytes()).hexdigest()
    assert metadata["sha256"]["source_files"]["src/pipeline.py"] == sha256(
        (BASE_DIR / "src" / "pipeline.py").read_bytes()
    ).hexdigest()
