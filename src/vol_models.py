"""
Volatility forecasting models — Approach 1.
Each function trains a model and returns (model, val_metrics).
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from src.bsm_chooser import compute_error_metrics
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from xgboost import XGBRegressor


def train_rf_vol(X_train, y_train, X_val, y_val,
                 n_estimators=200, max_depth=None, random_state=0):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    metrics = compute_error_metrics(y_val, model.predict(X_val))
    return model, metrics


def train_gb_vol(X_train, y_train, X_val, y_val,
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


def train_xgb_vol(X_train, y_train, X_val, y_val, random_state=0, **kwargs):
    if XGBRegressor is None:
        raise RuntimeError("xgboost is not installed in this environment")
    params = {
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": random_state,
        "objective": "reg:squarederror",
        "nthread": 1,
        **kwargs,
    }
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    metrics = compute_error_metrics(y_val, model.predict(X_val))
    return model, metrics


class LSTMVolModel(nn.Module):
    """LSTM model for volatility forecasting."""
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_lstm_vol(X_train, y_train, X_val, y_val,
                   seq_len=21, hidden_size=64, num_layers=2,
                   epochs=50, batch_size=32, lr=0.001, random_state=42):
    """
    Train an LSTM model for volatility forecasting.
    Sequences of seq_len trading days used as input.

    Args:
        X_train: Training features, shape (n, features)
        y_train: Training target, shape (n,)
        X_val:   Validation features
        y_val:   Validation target
        seq_len: Lookback window in trading days
        hidden_size: LSTM hidden units
        num_layers: Number of LSTM layers
        epochs: Training epochs
        batch_size: Mini-batch size
        lr: Learning rate
        random_state: Seed

    Returns:
        (model, metrics)
    """
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    def make_sequences(X, y, seq_len):
        Xs, ys = [], []
        for i in range(len(X) - seq_len):
            Xs.append(X[i:i + seq_len])
            ys.append(y[i + seq_len])
        return np.array(Xs), np.array(ys)

    X_train_seq, y_train_seq = make_sequences(X_train, y_train, seq_len)
    X_val_seq, y_val_seq = make_sequences(X_val, y_val, seq_len)

    # Convert to tensors
    X_tr = torch.tensor(X_train_seq, dtype=torch.float32)
    y_tr = torch.tensor(y_train_seq, dtype=torch.float32)
    X_vl = torch.tensor(X_val_seq, dtype=torch.float32)
    y_vl = torch.tensor(y_val_seq, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr, y_tr),
                        batch_size=batch_size, shuffle=False)

    model = LSTMVolModel(input_size=X_train.shape[1],
                         hidden_size=hidden_size,
                         num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Training loop
    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 
            optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred = model(X_vl).numpy()

    metrics = compute_error_metrics(y_val_seq, y_pred)
    return model, metrics, seq_len

def predict_lstm(model, X, seq_len):
    """
    Generate predictions from a trained LSTM model.
    Creates sequences from input array and returns predictions.

    Args:
        model:   Trained LSTMVolModel
        X:       Feature array, shape (n, features)
        seq_len: Lookback window used during training

    Returns:
        Predictions array, shape (n - seq_len,)
    """
    sequences = []
    for i in range(len(X) - seq_len):
        sequences.append(X[i:i + seq_len])
    X_seq = torch.tensor(np.array(sequences), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(X_seq).numpy()
    
def train_and_evaluate_vol_model(trainer_fn, X_train, y_train,
                                  X_val, y_val, X_test, y_test, **kwargs):
    """
    Train a volatility model and return val and test metrics.
    """
    model, val_metrics = trainer_fn(X_train, y_train, X_val, y_val, **kwargs)
    test_metrics = compute_error_metrics(y_test, model.predict(X_test))
    return model, {"val": val_metrics, "test": test_metrics}