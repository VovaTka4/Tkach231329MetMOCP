# models.py — обучение четырёх базовых моделей

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from evaluate import evaluate_model
from config import FEATURE_COLS, RANDOM_STATE, SEQ_LEN, LSTM_EPOCHS, LSTM_BATCH, LSTM_PATIENCE


def train_lr(X_train_sc, X_test_sc, y_train, y_test):
    """Линейная регрессия — baseline модель."""
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    pred = lr.predict(X_test_sc)
    evaluate_model('Линейная регрессия', y_test, pred)
    return lr, pred


def train_rf(X_train, X_test, y_train, y_test):
    """Random Forest — 200 деревьев, max_depth=10."""
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    evaluate_model('Random Forest', y_test, pred)

    # важность признаков
    feat_imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    feat_imp.plot(kind='bar', color='steelblue')
    plt.title('Random Forest — Важность признаков')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.savefig('rf_feature_importance.png', dpi=150)
    plt.show()

    return rf, pred


def train_xgb(X_train, X_test, y_train, y_test):
    """XGBoost — базовые параметры."""
    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=RANDOM_STATE,
        verbosity=0
    )
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    pred = xgb.predict(X_test)
    evaluate_model('XGBoost', y_test, pred)
    return xgb, pred


def make_sequences(X, y, seq_len):
    """Формирует последовательности для LSTM (3D вход)."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs), np.array(ys)


def train_lstm(X_train_sc, X_test_sc, y_train, y_test):
    """LSTM — два слоя, Dropout, EarlyStopping."""
    X_train_seq, y_train_seq = make_sequences(X_train_sc, y_train, SEQ_LEN)
    X_test_seq,  y_test_seq  = make_sequences(X_test_sc,  y_test,  SEQ_LEN)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, X_train_sc.shape[1])),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.summary()

    early_stop = EarlyStopping(monitor='val_loss', patience=LSTM_PATIENCE, restore_best_weights=True)
    history = model.fit(
        X_train_seq, y_train_seq,
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )

    pred = model.predict(X_test_seq).flatten()
    evaluate_model('LSTM', y_test_seq, pred)

    # кривая обучения
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('LSTM — Кривая обучения')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('lstm_learning_curve.png', dpi=150)
    plt.show()

    return model, pred, y_test_seq
