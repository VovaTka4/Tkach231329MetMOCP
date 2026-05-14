# optimize.py — Grid Search для XGBoost + отбор признаков

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from evaluate import evaluate_model
from models import make_sequences
from config import REDUCED_FEATURES, RANDOM_STATE, SEQ_LEN, LSTM_EPOCHS, LSTM_BATCH, LSTM_PATIENCE


def grid_search_xgb(X_train, X_test, y_train, y_test):
    """Grid Search по 24 комбинациям гиперпараметров XGBoost с cv=5."""
    param_grid = {
        'n_estimators': [100, 300],
        'max_depth': [4, 6],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 1.0]
    }
    gs = GridSearchCV(
        XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    gs.fit(X_train, y_train)
    print('Лучшие параметры:', gs.best_params_)

    pred = gs.best_estimator_.predict(X_test)
    evaluate_model('XGBoost (оптимизированный)', y_test, pred)
    return gs.best_estimator_, pred


def select_features(df, split):
    """
    Отбирает 5 признаков из 10 на основе корреляционного анализа.
    Убирает мультиколлинеарные MA и признаки с корреляцией ~0 с таргетом.
    Возвращает train/test массивы и нормализованные версии.
    """
    X_red = df[REDUCED_FEATURES].values
    y_red = df['Volatility'].values

    X_train_red = X_red[:split]
    X_test_red  = X_red[split:]
    y_train     = y_red[:split]
    y_test      = y_red[split:]

    scaler_red = StandardScaler()
    X_train_red_sc = scaler_red.fit_transform(X_train_red)
    X_test_red_sc  = scaler_red.transform(X_test_red)

    print(f'Признаков до отбора:    10')
    print(f'Признаков после отбора: {len(REDUCED_FEATURES)}')
    print(f'Отобранные признаки:    {REDUCED_FEATURES}')

    return X_train_red, X_test_red, y_train, y_test, X_train_red_sc, X_test_red_sc, scaler_red


def retrain_all_optimized(X_train_red, X_test_red, y_train, y_test,
                           X_train_red_sc, X_test_red_sc):
    """Переобучает все 4 модели на отобранных признаках."""

    # Линейная регрессия
    lr_opt = LinearRegression()
    lr_opt.fit(X_train_red_sc, y_train)
    pred_lr_opt = lr_opt.predict(X_test_red_sc)
    evaluate_model('Линейная регрессия (опт.)', y_test, pred_lr_opt)

    # Random Forest (не требует нормализации)
    rf_opt = RandomForestRegressor(
        n_estimators=200, max_depth=10,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_opt.fit(X_train_red, y_train)
    pred_rf_opt = rf_opt.predict(X_test_red)
    evaluate_model('Random Forest (опт.)', y_test, pred_rf_opt)

    # XGBoost с лучшими параметрами из Grid Search
    xgb_opt = XGBRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=4, subsample=1.0,
        random_state=RANDOM_STATE, verbosity=0
    )
    xgb_opt.fit(X_train_red_sc, y_train)
    pred_xgb_opt = xgb_opt.predict(X_test_red_sc)
    evaluate_model('XGBoost (опт.)', y_test, pred_xgb_opt)

    # LSTM на отобранных признаках
    X_train_seq, y_train_seq = make_sequences(X_train_red_sc, y_train, SEQ_LEN)
    X_test_seq,  y_test_seq  = make_sequences(X_test_red_sc,  y_test,  SEQ_LEN)

    lstm_opt = Sequential([
        LSTM(64, input_shape=(SEQ_LEN, len(REDUCED_FEATURES)), return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    lstm_opt.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(patience=LSTM_PATIENCE, restore_best_weights=True)
    lstm_opt.fit(
        X_train_seq, y_train_seq,
        epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0
    )
    pred_lstm_opt = lstm_opt.predict(X_test_seq).flatten()
    evaluate_model('LSTM (опт.)', y_test_seq, pred_lstm_opt)

    return pred_lr_opt, pred_rf_opt, pred_xgb_opt, pred_lstm_opt, y_test_seq
