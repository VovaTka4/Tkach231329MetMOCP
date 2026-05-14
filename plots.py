# plots.py — все графики проекта

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np

from evaluate import results
from config import FEATURE_COLS, SEQ_LEN


def plot_eda(df):
    """График 1: цена закрытия, дневная доходность, историческая волатильность."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    axes[0].plot(df.index, df['Close'], color='steelblue', linewidth=1)
    axes[0].set_title('S&P 500 — Цена закрытия', fontsize=14)
    axes[0].set_ylabel('Цена ($)')
    axes[0].grid(alpha=0.3)

    axes[1].plot(df.index, df['Return'], color='orange', linewidth=0.8, alpha=0.8)
    axes[1].set_title('Дневная доходность (%)', fontsize=14)
    axes[1].set_ylabel('Доходность')
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].grid(alpha=0.3)

    axes[2].plot(df.index, df['Volatility'], color='crimson', linewidth=1)
    axes[2].set_title('Историческая волатильность (21 день, annualized)', fontsize=14)
    axes[2].set_ylabel('Волатильность')
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('volatility_analysis.png', dpi=150)
    plt.show()


def plot_correlation(df):
    """График 2: корреляционная матрица признаков."""
    features = FEATURE_COLS + ['Volatility']
    corr = df[features].corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5)
    plt.title('Корреляционная матрица признаков', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=150)
    plt.show()


def plot_model_comparison_basic():
    """График 3: сравнение 4 базовых моделей по MAE/RMSE/R²."""
    basic_models = ['Линейная регрессия', 'Random Forest', 'XGBoost', 'LSTM']
    res_df = pd.DataFrame({k: results[k] for k in basic_models if k in results}).T.sort_values('RMSE')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, color in zip(axes, ['MAE', 'RMSE', 'R2'], ['steelblue', 'crimson', 'green']):
        res_df[metric].plot(kind='bar', ax=ax, color=color, alpha=0.8)
        ax.set_title(f'Сравнение моделей — {metric}')
        ax.set_ylabel(metric)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.show()


def plot_full_comparison():
    """График 4: все модели до/после оптимизации + ансамбли."""
    order = [
        'Линейная регрессия', 'Random Forest', 'XGBoost', 'LSTM',
        'Линейная регрессия (опт.)', 'Random Forest (опт.)', 'XGBoost (опт.)', 'LSTM (опт.)',
        'Ансамбль (LR+RF+XGB+LSTM)', 'Ансамбль взвешенный (XGB+LSTM)',
    ]
    comp_df = pd.DataFrame({k: results[k] for k in order if k in results}).T

    bar_colors = (
        ['#aec6e8'] * 4 +
        ['#1f77b4'] * 4 +
        ['#ff7f0e', '#d62728']
    )

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2']):
        ax.bar(range(len(comp_df)), comp_df[metric], color=bar_colors, alpha=0.9)
        ax.set_title(f'Сравнение моделей — {metric}', fontsize=13)
        ax.set_ylabel(metric)
        ax.set_xticks(range(len(comp_df)))
        ax.set_xticklabels(comp_df.index, rotation=40, ha='right', fontsize=9)
        ax.axvline(x=3.5, color='black', linestyle='--', linewidth=1.2)
        ax.axvline(x=7.5, color='gray',  linestyle='--', linewidth=1.2)
        ax.grid(alpha=0.3)

    legend_elements = [
        mpatches.Patch(facecolor='#aec6e8', label='До оптимизации'),
        mpatches.Patch(facecolor='#1f77b4', label='После оптимизации'),
        mpatches.Patch(facecolor='#ff7f0e', label='Ансамбль равный'),
        mpatches.Patch(facecolor='#d62728', label='Ансамбль взвешенный'),
    ]
    fig.legend(handles=legend_elements, loc='upper center',
               ncol=4, fontsize=10, bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout()
    plt.savefig('full_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_predictions(df, split, pred_lr_opt, pred_rf_opt, pred_xgb_opt,
                     pred_lstm_opt, pred_ensemble_weighted, y_test):
    """График 5: предсказания всех оптимизированных моделей vs реальность."""
    test_dates = df.index[split:]
    test_dates_lstm = df.index[split + SEQ_LEN:]

    plt.figure(figsize=(16, 7))

    plt.plot(test_dates, y_test,
             label='Реальная волатильность', color='black', linewidth=1.8)
    plt.plot(test_dates, pred_lr_opt,
             label='Линейная регрессия (опт.)', color='green', linewidth=1, linestyle=':')
    plt.plot(test_dates, pred_rf_opt,
             label='Random Forest (опт.)', color='steelblue', linewidth=1, linestyle='--', alpha=0.8)
    plt.plot(test_dates, pred_xgb_opt,
             label='XGBoost (опт.)', color='crimson', linewidth=1.2, alpha=0.9)
    plt.plot(test_dates[-len(pred_ensemble_weighted):], pred_ensemble_weighted,
             label='Ансамбль взвешенный (XGB+LSTM)', color='orange', linewidth=1, linestyle='--', alpha=0.8)
    plt.plot(test_dates_lstm, pred_lstm_opt,
             label='LSTM (опт.)', color='purple', linewidth=1, linestyle='-.', alpha=0.8)

    plt.title('Предсказание волатильности S&P 500 — оптимизированные модели', fontsize=14)
    plt.xlabel('Дата')
    plt.ylabel('Волатильность')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_optimized.png', dpi=150)
    plt.show()
