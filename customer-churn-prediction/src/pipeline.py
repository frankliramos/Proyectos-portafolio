import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from subprocess import CalledProcessError, check_output
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
from xgboost import DMatrix

from src.business_metrics import calculate_business_impact, select_decision_threshold
from src.config import (
    BASE_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
    TEST_SIZE,
    VALIDATION_SHARE,
)
from src.data_loader import load_raw_data
from src.modeling import evaluate_cross_validation, evaluate_model, save_model, train_xgboost
from src.preprocessing import (
    fit_feature_encoder,
    get_train_test_splits,
    preprocess_data,
    save_preprocessor,
    split_train_validation,
)


def save_artifacts(model, encoder, data_hash, decision_threshold):
    model_path = save_model(model, f"xgboost_churn_v2_{uuid4().hex}.json")
    save_preprocessor(encoder, model_path)
    categorical = encoder.named_transformers_["categorical"]
    metadata = {
        "model_file": model_path.name,
        "target": TARGET,
        "input_columns": encoder.feature_names_in_.tolist(),
        "feature_columns": encoder.get_feature_names_out().tolist(),
        "category_mapping": {
            col: categories.tolist()
            for col, categories in zip(
                getattr(categorical, "feature_names_in_", ()),
                getattr(categorical, "categories_", ()),
            )
        },
        "unknown_category": "ignore",
        "decision_threshold": decision_threshold,
        "best_iteration": model.best_iteration,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "validation_share_of_development": VALIDATION_SHARE,
        "library_versions": {
            name: version(name)
            for name in ("numpy", "pandas", "openpyxl", "scikit-learn", "xgboost")
        },
        "sha256": {
            "dataset": data_hash,
            "model": sha256(model_path.read_bytes()).hexdigest(),
            "source_files": {
                str(path.relative_to(BASE_DIR)): sha256(path.read_bytes()).hexdigest()
                for path in sorted((BASE_DIR / "src").glob("*.py"))
            },
        },
    }
    metadata_path = model_path.with_name("metadata.json")
    with TemporaryDirectory(dir=model_path.parent) as staging_dir:
        staged_metadata = Path(staging_dir) / metadata_path.name
        staged_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged_metadata.replace(metadata_path)
    print(f"Metadata saved to: {metadata_path}")
    return metadata


def run_pipeline():
    print("Churn prediction pipeline")

    print("\nLoading data")
    data_hash = sha256(RAW_DATA_PATH.read_bytes()).hexdigest()
    try:
        git_sha = check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True
        ).strip()
    except (FileNotFoundError, CalledProcessError):
        git_sha = None
    df_raw = load_raw_data()

    print("\nPreprocessing data")
    df_ml = preprocess_data(df_raw, encode=False)
    X_dev, X_test, y_dev, y_test = get_train_test_splits(df_ml)
    X_train, X_val, y_train, y_val = split_train_validation(X_dev, y_dev)
    encoder = fit_feature_encoder(X_train)

    monthly_value_val = df_raw.loc[X_val.index, "Monthly Charges"].to_numpy()
    monthly_value_test = df_raw.loc[X_test.index, "Monthly Charges"].to_numpy()
    # Unverified assumptions (GrowSurf / Paylode).
    success_low, success_high = 0.15, 0.35
    cost_low, cost_high = 0.10, 0.25
    success_rate = (success_low + success_high) / 2
    offer_cost_share = (cost_low + cost_high) / 2

    print("\nTraining XGBoost on CPU")
    cv_metrics = evaluate_cross_validation(X_dev, y_dev)
    X_val_encoded = encoder.transform(X_val)
    model = train_xgboost(
        encoder.transform(X_train),
        y_train,
        validation=(X_val_encoded, y_val),
    )
    print(f"Boosting rounds selected by validation: {model.best_iteration + 1}")

    threshold = select_decision_threshold(
        y_val,
        model.predict_proba(X_val_encoded)[:, 1],
        monthly_value_val,
        offer_cost=monthly_value_val * offer_cost_share,
        success_rate=success_rate,
    )
    print(
        f"Validation decision threshold: {threshold:.8g} "
        f"(success {success_rate:.1%}, offer cost {offer_cost_share:.1%} of monthly charge)"
    )

    print("\nEvaluating on the test set")
    X_test_encoded = encoder.transform(X_test)
    preds, probs, test_metrics = evaluate_model(
        model, X_test_encoded, y_test, threshold=threshold, return_metrics=True
    )

    print("\nEstimating retention savings")
    low_impact = calculate_business_impact(
        y_test, preds, monthly_value_test,
        offer_cost=monthly_value_test * cost_high,
        success_rate=success_low,
    )
    high_impact = calculate_business_impact(
        y_test, preds, monthly_value_test,
        offer_cost=monthly_value_test * cost_low,
        success_rate=success_high,
    )

    print("\nRetention cost and savings")
    print(
        f"Unverified assumptions (GrowSurf / Paylode): {success_low:.0%}–{success_high:.0%} "
        f"success and {cost_low:.0%}–{cost_high:.0%} of monthly charge per offer."
    )
    print(f"Monthly revenue at risk: ${low_impact['revenue_at_risk_monthly']:,.2f}")
    for period in ("monthly", "annual"):
        key = f"potential_savings_{period}"
        label = "Monthly" if period == "monthly" else "Annualized (12 equivalent months)"
        print(f"{label} net savings: ${low_impact[key]:,.2f} to ${high_impact[key]:,.2f}")

    print("\nSegmenting customers by churn risk")
    risk_segments = pd.Series(
        pd.cut(
            probs,
            bins=[0, 0.3, 0.7, 1.0],
            labels=["Bajo", "Medio", "Alto"],
            include_lowest=True,
        ),
        name="SegmentoRiesgo",
    )

    print("\nCustomer distribution by segment:")
    risk_counts = risk_segments.value_counts().sort_index()
    print(risk_counts)

    # Use the same trees as predict_proba and omit the SHAP bias column.
    booster = model.get_booster()[:model.best_iteration + 1]
    booster.feature_names = X_test_encoded.columns.tolist()
    gain = booster.get_score(importance_type="gain")
    shap_values = booster.predict(DMatrix(X_test_encoded), pred_contribs=True)
    shap_importance = abs(shap_values[:, :-1]).mean(axis=0)

    metadata = save_artifacts(model, encoder, data_hash, threshold)
    results = {
        "model_file": metadata["model_file"],
        "random_state": RANDOM_STATE,
        "git_sha": git_sha,
        "sha256": metadata["sha256"],
        "decision_threshold": threshold,
        "test": {**test_metrics, "risk_segments": risk_counts.to_dict()},
        "cv": cv_metrics,
        "business_scenario": {
            "verified": False,
            "success_rate": [success_low, success_high],
            "offer_cost_share_of_monthly_charge": [cost_low, cost_high],
            "annualization_months": 12,
            "net_savings_monthly": [
                float(impact["potential_savings_monthly"]) for impact in (low_impact, high_impact)
            ],
            "net_savings_annualized": [
                float(impact["potential_savings_annual"]) for impact in (low_impact, high_impact)
            ],
            "revenue_at_risk_monthly": float(low_impact["revenue_at_risk_monthly"]),
        },
        "feature_importance": {
            "gain": sorted(gain.items(), key=lambda item: item[1], reverse=True),
            "shap_mean_abs_test": sorted(
                zip(X_test_encoded.columns, shap_importance.tolist()),
                key=lambda item: item[1], reverse=True,
            ),
        },
    }
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=results_dir) as staging_dir:
        staged_results = Path(staging_dir) / "metrics.json"
        staged_results.write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged_results.replace(results_dir / staged_results.name)
    print(f"Results saved to: {results_dir / 'metrics.json'}")

    print("\nPipeline complete.")


if __name__ == "__main__":
    run_pipeline()
