# features.py — вычисление признаков и целевой переменной

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет все признаки и целевую переменную Volatility в датафрейм.
    """
    df = df.copy()

    # дневная доходность
    df['Return'] = df['Close'].pct_change()

    # ЦЕЛЕВАЯ ПЕРЕМЕННАЯ: историческая волатильность
    # скользящее стандартное отклонение доходности за 21 день × √252 (приведение к годовому)
    df['Volatility'] = df['Return'].rolling(window=21).std() * np.sqrt(252)

    # скользящие средние цены закрытия
    df['MA_5']  = df['Close'].rolling(5).mean()   # краткосрочный тренд
    df['MA_21'] = df['Close'].rolling(21).mean()  # среднесрочный тренд
    df['MA_63'] = df['Close'].rolling(63).mean()  # долгосрочный тренд (~3 мес)

    # стандартное отклонение доходности (краткосрочная и среднесрочная волатильность)
    df['STD_5']  = df['Return'].rolling(5).std()
    df['STD_21'] = df['Return'].rolling(21).std()

    # дополнительные признаки
    df['Volume_change'] = df['Volume'].pct_change()   # изменение объёма торгов
    df['High_Low']      = df['High'] - df['Low']      # дневной диапазон цен

    # лаговые значения доходности (память рынка)
    df['Return_lag1'] = df['Return'].shift(1)  # доходность вчера
    df['Return_lag5'] = df['Return'].shift(5)  # доходность 5 дней назад

    # убираем строки с NaN (появляются из-за rolling и shift)
    df.dropna(inplace=True)

    print('Датасет после добавления признаков:', df.shape)
    return df
