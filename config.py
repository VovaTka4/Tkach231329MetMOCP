# config.py — все константы проекта в одном месте

TICKER = '^GSPC'
START_DATE = '2010-01-01'
END_DATE = '2024-01-01'

FEATURE_COLS = [
    'Return', 'MA_5', 'MA_21', 'MA_63',
    'STD_5', 'STD_21',
    'Volume_change', 'High_Low',
    'Return_lag1', 'Return_lag5'
]

REDUCED_FEATURES = ['Return', 'MA_63', 'STD_5', 'STD_21', 'High_Low']

TRAIN_RATIO = 0.8
RANDOM_STATE = 42

# LSTM
SEQ_LEN = 10
LSTM_EPOCHS = 100
LSTM_BATCH = 32
LSTM_PATIENCE = 5

# XGBoost оптимальные параметры (после Grid Search)
XGB_BEST_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 4,
    'subsample': 1.0,
    'random_state': RANDOM_STATE,
    'verbosity': 0
}
