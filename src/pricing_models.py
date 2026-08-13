"""
End-to-end pricing models — Approach 2.
Each function trains a model and returns (model, val_metrics).
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from src.bsm_chooser import compute_error_metrics


def train_linear_pricing(X_train, y_train, X_val, y_val):
    model = LinearRegression()
    model.fit(X_train, y_train)
    metrics = compute_error_metrics(y_val, model.predict(X_val))
    return model, metrics


def train_gb_pricing(X_train, y_train, X_val, y_val,
                     n_estimators=300, max_depth=3,
                     learning_rate=0.05, random_state=0):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    metrics = compute_error_metrics(y_val, model.predict(X_val))
    return model, metrics


def train_mlp_pricing(X_train, y_train, X_val, y_val,
                      hidden_layer_sizes=(64, 32), max_iter=2000, random_state=0):
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes, activation="relu", solver="adam",
        max_iter=max_iter, random_state=random_state,
        early_stopping=True, validation_fraction=0.1,
    )
    model.fit(X_train, y_train)                    
    y_pred = model.predict(X_val)                  
    metrics = compute_error_metrics(y_val, y_pred)
    return model, metrics                          



def train_and_evaluate_pricing_model(trainer_fn, X_train, y_train,
                                      X_val, y_val, X_test, y_test, **kwargs):
    """
    Train a pricing model and return val and test metrics.
    """
    model, val_metrics = trainer_fn(X_train, y_train, X_val, y_val, **kwargs)
    y_pred_test = model.predict(X_test)
    test_metrics = compute_error_metrics(y_test, y_pred_test)
    return model, {"val": val_metrics, "test": test_metrics}