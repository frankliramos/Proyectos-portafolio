from math import ceil

import numpy as np
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BOOTSTRAP_SAMPLES,
    CV_REPEATS,
    CV_SPLITS,
    DECISION_THRESHOLD,
    EARLY_STOPPING_ROUNDS,
    MODELS_DIR,
    RANDOM_STATE,
    TOP_CUSTOMER_SHARE,
)
from src.preprocessing import fit_feature_encoder, split_train_validation


def train_xgboost(X_train, y_train, X_test=None, y_test=None, *, validation=None):
    """The test arguments are kept for compatibility."""
    model = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS if validation is not None else None,
        n_jobs=-1,
    )

    eval_set = [validation] if validation is not None else None
    return model.fit(X_train, y_train, eval_set=eval_set, verbose=False)


def evaluate_cross_validation(X, y):
    """Score outer folds after early stopping on a split of each fold's training data."""
    cv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )
    baselines = {
        "DummyClassifier": DummyClassifier(strategy="prior"),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression()),
    }
    scores = {name: [] for name in ("XGBoost", *baselines)}
    for train_idx, score_idx in cv.split(X, y):
        X_fit, X_val, y_fit, y_val = split_train_validation(
            X.iloc[train_idx], y.iloc[train_idx]
        )
        encoder = fit_feature_encoder(X_fit)
        X_fit = encoder.transform(X_fit)
        X_score = encoder.transform(X.iloc[score_idx])
        models = {
            "XGBoost": train_xgboost(
                X_fit, y_fit, validation=(encoder.transform(X_val), y_val)
            ),
            **{name: model.fit(X_fit, y_fit) for name, model in baselines.items()},
        }
        labels = y.iloc[score_idx]
        for name, model in models.items():
            probs = model.predict_proba(X_score)[:, 1]
            scores[name].append(
                (roc_auc_score(labels, probs), average_precision_score(labels, probs))
            )

    print(f"CV ({CV_SPLITS} folds × {CV_REPEATS} repeats, mean ± SD)")
    print(f"{'Model':<22} {'ROC-AUC':<17} PR-AUC (AP)")
    metrics = {}
    for name, values in scores.items():
        auc, ap = np.mean(values, axis=0)
        auc_sd, ap_sd = np.std(values, axis=0, ddof=1)
        print(f"{name:<22} {auc:.4f} ± {auc_sd:.4f}   {ap:.4f} ± {ap_sd:.4f}")
        metrics[name] = {
            "roc_auc": {"mean": float(auc), "std": float(auc_sd)},
            "pr_auc": {"mean": float(ap), "std": float(ap_sd)},
        }
    return {"folds": CV_SPLITS, "repeats": CV_REPEATS, "models": metrics}


def bootstrap_auc_intervals(y_true, probs):
    """Stratified percentile intervals for the fixed model's test scores."""
    rng = np.random.default_rng(RANDOM_STATE)
    class_indices = [np.flatnonzero(y_true == label) for label in (0, 1)]
    scores = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = np.concatenate(
            [rng.choice(indices, size=indices.size, replace=True) for indices in class_indices]
        )
        labels, sample_probs = y_true[sample], probs[sample]
        scores.append(
            (roc_auc_score(labels, sample_probs), average_precision_score(labels, sample_probs))
        )
    return np.percentile(scores, [2.5, 97.5], axis=0).T


def evaluate_model(model, X_test, y_test, *, threshold=None, return_metrics=False):
    probs = model.predict_proba(X_test)[:, 1]
    if threshold is None:
        preds = probs > DECISION_THRESHOLD
    else:
        preds = probs.astype(float) >= threshold
    preds = preds.astype(int)
    labels = np.asarray(y_test)
    k = ceil(TOP_CUSTOMER_SHARE * len(labels))
    top = np.argsort(-probs, kind="stable")[:k]
    observed, predicted = calibration_curve(labels, probs, n_bins=10)
    auc_ci, ap_ci = bootstrap_auc_intervals(labels, probs)
    classes = [0, 1]
    names = ["No Churn", "Churn"]
    auc = roc_auc_score(labels, probs)
    ap = average_precision_score(labels, probs)
    brier = brier_score_loss(labels, probs)
    precision_at_k = labels[top].mean()
    matrix = confusion_matrix(labels, preds, labels=classes)

    print("\nTest metrics")
    print(
        classification_report(
            labels, preds, labels=classes, target_names=names, zero_division=0
        )
    )
    print(
        f"ROC-AUC: {auc:.4f} "
        f"(95% CI {auc_ci[0]:.4f}–{auc_ci[1]:.4f})"
    )
    print(
        f"PR-AUC (AP): {ap:.4f} "
        f"(95% CI {ap_ci[0]:.4f}–{ap_ci[1]:.4f})"
    )
    print(f"Brier score: {brier:.4f}")
    print(f"Precision@{k} (top {TOP_CUSTOMER_SHARE:.0%}): {precision_at_k:.4f}")
    print("Confusion matrix (actual rows, predicted columns; class order 0, 1):")
    print(matrix)
    print("Calibration curve (mean predicted probability, observed churn rate):")
    for probability, rate in zip(predicted, observed):
        print(f"  {probability:.4f}  {rate:.4f}")

    if return_metrics:
        metrics = {
            "roc_auc": float(auc),
            "roc_auc_ci_95": auc_ci.tolist(),
            "pr_auc": float(ap),
            "pr_auc_ci_95": ap_ci.tolist(),
            "brier_score": float(brier),
            "precision_at_k": {"k": k, "value": float(precision_at_k)},
            "confusion_matrix": matrix.tolist(),
            "calibration_curve": {
                "mean_predicted_probability": predicted.tolist(),
                "observed_churn_rate": observed.tolist(),
            },
            "classification_report": classification_report(
                labels, preds, labels=classes, target_names=names, zero_division=0, output_dict=True
            ),
            "churn_rate": float(labels.mean()),
        }
        return preds, probs, metrics
    return preds, probs


def save_model(model, filename="xgboost_churn_v1.json"):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / filename
    model.save_model(str(path))
    print(f"Model saved to: {path}")
    return path
