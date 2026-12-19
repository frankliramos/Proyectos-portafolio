"""Model training and evaluation functions."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from .config import MODEL_CONFIG
import joblib


def train_xgboost(X_train, y_train, params=None):
    """Fit XGBoost with the supplied or default settings."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError("XGBoost not installed. Install with: pip install xgboost")
    
    if params is None:
        params = MODEL_CONFIG['xgboost']
    
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    return model


def train_random_forest(X_train, y_train, params=None):
    """Fit a random forest with the supplied or default settings."""
    if params is None:
        params = MODEL_CONFIG['random_forest']
    
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    return model


def train_logistic_regression(X_train, y_train, params=None):
    """Fit logistic regression with the supplied or default settings."""
    if params is None:
        params = MODEL_CONFIG['logistic_regression']
    
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    
    return model


def create_ensemble(models, voting='soft'):
    """Build a voting classifier from named estimators."""
    ensemble = VotingClassifier(estimators=models, voting=voting)
    return ensemble


def evaluate_model(model, X_test, y_test):
    """Calculate classification metrics for the test set."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics


def save_model(model, filepath):
    """Write the fitted model to disk."""
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath):
    """Read a fitted model from disk."""
    model = joblib.load(filepath)
    return model
