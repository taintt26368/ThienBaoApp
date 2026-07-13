import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import BUY_THRESHOLD, FEATURES, HORIZON, SELL_THRESHOLD


def add_indicators(data, horizon=HORIZON, target_cost=0.002):
    frame = data.copy()
    close = frame["Close"]
    frame["return_1"] = close.pct_change()
    frame["return_5"] = close.pct_change(5)
    frame["return_10"] = close.pct_change(10)

    for window in (5, 20, 50):
        frame[f"sma_{window}"] = close.rolling(window).mean()
        frame[f"sma_{window}_gap"] = close / frame[f"sma_{window}"] - 1

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    frame["ema_gap"] = ema_12 / ema_26 - 1
    frame["macd"] = ema_12 - ema_26
    frame["macd_signal"] = frame["macd"].ewm(span=9, adjust=False).mean()
    frame["macd_gap"] = (frame["macd"] - frame["macd_signal"]) / close

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    frame["rsi_14"] = (100 - 100 / (1 + rs)).fillna(50)

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()
    lower = middle - 2 * std
    upper = middle + 2 * std
    frame["bb_position"] = (close - lower) / (upper - lower).replace(0, np.nan)
    frame["bb_width"] = (upper - lower) / middle

    previous = close.shift(1)
    true_range = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - previous).abs(),
        (frame["Low"] - previous).abs(),
    ], axis=1).max(axis=1)
    frame["atr_14"] = true_range.rolling(14).mean()
    frame["atr_ratio"] = frame["atr_14"] / close
    frame["volume_ratio"] = frame["Volume"] / frame["Volume"].rolling(20).mean()
    frame["volatility_20"] = frame["return_1"].rolling(20).std()

    frame["future_return"] = close.shift(-horizon) / close - 1
    frame["target"] = np.where(
        frame["future_return"].isna(), np.nan,
        (frame["future_return"] > target_cost).astype(int),
    )
    return frame.replace([np.inf, -np.inf], np.nan)


def _models():
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=8,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=180, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=1.0, random_state=42,
        ),
    }


def _metrics(y_true, probability):
    predicted = (probability >= 0.5).astype(int)
    auc = roc_auc_score(y_true, probability) if len(np.unique(y_true)) == 2 else 0.5
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    }


def _split(frame, horizon=HORIZON):
    labeled = frame.dropna(subset=FEATURES + ["target"]).copy()
    if len(labeled) < 240:
        raise ValueError("Khong du du lieu sach de huan luyen mo hinh.")
    validation_start = int(len(labeled) * 0.70)
    test_start = int(len(labeled) * 0.85)
    train = labeled.iloc[:validation_start - horizon]
    validation = labeled.iloc[validation_start:test_start - horizon]
    final_train = labeled.iloc[:test_start - horizon]
    test = labeled.iloc[test_start:]
    if min(len(train), len(validation), len(test)) < 30:
        raise ValueError("Moi tap du lieu can it nhat 30 phien.")
    return train, validation, final_train, test


def signal_for_row(probability, row, buy=BUY_THRESHOLD, sell=SELL_THRESHOLD):
    positive_trend = row["Close"] > row["sma_20"] and row["macd"] > row["macd_signal"]
    negative_trend = row["Close"] < row["sma_20"] and row["macd"] < row["macd_signal"]
    if probability >= buy and positive_trend:
        return "MUA"
    if probability <= sell and negative_trend:
        return "BAN"
    return "GIU"


def _reasons(probability, row):
    reasons = [f"Xac suat tang trong {HORIZON} phien: {probability:.1%}"]
    reasons.append("Gia tren SMA20" if row["Close"] > row["sma_20"] else "Gia duoi SMA20")
    reasons.append("MACD tren duong tin hieu" if row["macd"] > row["macd_signal"] else "MACD duoi duong tin hieu")
    if row["rsi_14"] >= 70:
        reasons.append("RSI trong vung cao")
    elif row["rsi_14"] <= 30:
        reasons.append("RSI trong vung thap")
    else:
        reasons.append("RSI trong vung trung tinh")
    return reasons


def train_and_analyze(data, trading_cost=0.002):
    frame = add_indicators(data, target_cost=trading_cost)
    train, validation, final_train, test = _split(frame)
    comparison = []
    candidates = _models()

    for name, model in candidates.items():
        fitted = clone(model).fit(train[FEATURES], train["target"].astype(int))
        probability = fitted.predict_proba(validation[FEATURES])[:, 1]
        scores = _metrics(validation["target"].astype(int), probability)
        selection_score = 0.60 * scores["roc_auc"] + 0.40 * scores["balanced_accuracy"]
        comparison.append({"model": name, "selection_score": selection_score, **scores})

    best = max(comparison, key=lambda item: item["selection_score"])
    evaluation_model = clone(candidates[best["model"]]).fit(
        final_train[FEATURES], final_train["target"].astype(int)
    )
    test_probability = evaluation_model.predict_proba(test[FEATURES])[:, 1]
    test_metrics = _metrics(test["target"].astype(int), test_probability)

    operational_model = clone(candidates[best["model"]]).fit(
        frame.dropna(subset=FEATURES + ["target"])[FEATURES],
        frame.dropna(subset=FEATURES + ["target"])["target"].astype(int),
    )
    latest = frame.dropna(subset=FEATURES).iloc[-1]
    latest_probability = float(operational_model.predict_proba(latest[FEATURES].to_frame().T)[:, 1][0])
    signal = signal_for_row(latest_probability, latest)

    test_result = test.copy()
    test_result["probability"] = test_probability
    test_result["signal"] = [signal_for_row(p, row) for p, (_, row) in zip(test_probability, test.iterrows())]

    return {
        "frame": frame,
        "comparison": comparison,
        "selected_model": best["model"],
        "test_metrics": test_metrics,
        "test_result": test_result,
        "latest_probability": latest_probability,
        "latest_signal": signal,
        "latest_row": latest,
        "reasons": _reasons(latest_probability, latest),
        "split": {
            "train_end": str(train.index[-1].date()),
            "validation_start": str(validation.index[0].date()),
            "validation_end": str(validation.index[-1].date()),
            "test_start": str(test.index[0].date()),
            "test_end": str(test.index[-1].date()),
        },
    }

