# data.py — загрузка и подготовка данных

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from config import TICKER, START_DATE, END_DATE, FEATURE_COLS, TRAIN_RATIO


def load_data() -> pd.DataFrame:
    """Загружает дневные данные S&P 500 через yfinance."""
    df = yf.download(TICKER, start=START_DATE, end=END_DATE)
    print('Форма датасета:', df.shape)
    print('\nПервые строки:')
    print(df.head())
    print('\nОписание датасета:')
    print(df.describe())
    print('\nПропущенные значения:')
    print(df.isnull().sum())
    return df


def prepare_splits(df: pd.DataFrame):
    """
    Разбивает датасет на train/test 80/20 без перемешивания.
    Возвращает: X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler, split
    """
    # убираем inf и NaN
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    X = df[FEATURE_COLS].values
    y = df['Volatility'].values

    # разбивка без перемешивания — временной ряд!
    split = int(len(X) * TRAIN_RATIO)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # нормализация — scaler обучается только на train
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print(f'Обучающая выборка: {X_train.shape}')
    print(f'Тестовая выборка:  {X_test.shape}')

    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler, split
