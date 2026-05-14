# evaluate.py — функция оценки моделей

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# глобальный словарь для хранения результатов всех моделей
results = {}


def evaluate_model(name: str, y_true, y_pred):
    """
    Считает MAE, RMSE, R² и сохраняет в results.
    Возвращает y_pred для дальнейшего использования.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}

    print(f'\n=== {name} ===')
    print(f'MAE:  {mae:.4f}')
    print(f'RMSE: {rmse:.4f}')
    print(f'R²:   {r2:.4f}')

    return y_pred
