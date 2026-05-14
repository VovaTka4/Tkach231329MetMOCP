# main.py — точка входа, запускает весь пайплайн

import warnings
warnings.filterwarnings('ignore')

from data import load_data, prepare_splits
from features import add_features
from models import train_lr, train_rf, train_xgb, train_lstm
from optimize import grid_search_xgb, select_features, retrain_all_optimized
from ensemble import build_ensemble
from plots import (plot_eda, plot_correlation, plot_model_comparison_basic,
                   plot_full_comparison, plot_predictions)


def main():
    # ── 1. Загрузка данных ──────────────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 1: Загрузка данных S&P 500')
    print('='*60)
    df = load_data()

    # ── 2. Признаки и целевая переменная ────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 2: Вычисление признаков и волатильности')
    print('='*60)
    df = add_features(df)

    # ── 3. Визуализация EDA ─────────────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 3: Описательный анализ и визуализация')
    print('='*60)
    plot_eda(df)
    plot_correlation(df)

    # ── 4. Подготовка train/test ────────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 4: Подготовка обучающей и тестовой выборок (80/20)')
    print('='*60)
    X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler, split = prepare_splits(df)

    # ── 5. Обучение базовых моделей ─────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 5: Обучение базовых моделей')
    print('='*60)
    lr,   pred_lr   = train_lr(X_train_sc, X_test_sc, y_train, y_test)
    rf,   pred_rf   = train_rf(X_train, X_test, y_train, y_test)
    xgb,  pred_xgb  = train_xgb(X_train, X_test, y_train, y_test)
    lstm, pred_lstm, y_test_lstm = train_lstm(X_train_sc, X_test_sc, y_train, y_test)

    # сравнение базовых моделей
    plot_model_comparison_basic()

    # ── 6. Grid Search для XGBoost ──────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 6: Grid Search — оптимизация гиперпараметров XGBoost')
    print('='*60)
    xgb_gs, pred_xgb_gs = grid_search_xgb(X_train, X_test, y_train, y_test)

    # ── 7. Отбор признаков и переобучение ───────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 7: Отбор 5 признаков и переобучение всех моделей')
    print('='*60)
    (X_train_red, X_test_red, y_train_red, y_test_red,
     X_train_red_sc, X_test_red_sc, scaler_red) = select_features(df, split)

    (pred_lr_opt, pred_rf_opt,
     pred_xgb_opt, pred_lstm_opt, y_test_lstm_opt) = retrain_all_optimized(
        X_train_red, X_test_red, y_train_red, y_test_red,
        X_train_red_sc, X_test_red_sc
    )

    # ── 8. Ансамблирование ──────────────────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 8: Ансамблирование моделей')
    print('='*60)
    pred_equal, pred_weighted, y_test_aligned = build_ensemble(
        pred_lr_opt, pred_rf_opt, pred_xgb_opt, pred_lstm_opt, y_test_red
    )

    # ── 9. Итоговое сравнение и графики ─────────────────────────────────────
    print('\n' + '='*60)
    print('ШАГ 9: Итоговое сравнение всех моделей')
    print('='*60)
    plot_full_comparison()
    plot_predictions(df, split, pred_lr_opt, pred_rf_opt, pred_xgb_opt,
                     pred_lstm_opt, pred_weighted, y_test_red)

    print('\n' + '='*60)
    print('ГОТОВО! Все графики сохранены в текущую папку.')
    print('='*60)


if __name__ == '__main__':
    main()
