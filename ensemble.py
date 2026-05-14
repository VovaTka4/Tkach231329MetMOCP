# ensemble.py — ансамблирование моделей

from evaluate import evaluate_model


def build_ensemble(pred_lr_opt, pred_rf_opt, pred_xgb_opt, pred_lstm_opt, y_test):
    """
    Строит два ансамбля:
    1. Равный — среднее всех четырёх моделей
    2. Взвешенный — XGBoost 0.6, LSTM 0.2, LR 0.1, RF 0.1
    Выравнивает длины (LSTM короче на SEQ_LEN из-за скользящего окна).
    """
    n = len(pred_lstm_opt)

    # выравниваем длины
    pred_xgb_aligned = pred_xgb_opt[-n:]
    pred_rf_aligned  = pred_rf_opt[-n:]
    pred_lr_aligned  = pred_lr_opt[-n:]
    y_test_aligned   = y_test[-n:]

    # равный ансамбль
    pred_equal = (pred_lr_aligned + pred_rf_aligned +
                  pred_xgb_aligned + pred_lstm_opt) / 4
    evaluate_model('Ансамбль (LR+RF+XGB+LSTM)', y_test_aligned, pred_equal)

    # взвешенный ансамбль
    pred_weighted = (0.1 * pred_lr_aligned +
                     0.1 * pred_rf_aligned +
                     0.6 * pred_xgb_aligned +
                     0.2 * pred_lstm_opt)
    evaluate_model('Ансамбль взвешенный (XGB+LSTM)', y_test_aligned, pred_weighted)

    return pred_equal, pred_weighted, y_test_aligned
