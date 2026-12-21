"""Telco Customer Churn: функции проекта (загрузка, проверка, предобработка, модель, метрики).

Здесь собран тот же код, что в блокнотах 2 и 3: те же столбцы, та же предобработка
и та же лучшая модель (логистическая регрессия, C=10). Тесты (tests/test_telco_churn.py)
проверяют именно эти функции, а `python telco_churn.py` запускает весь пайплайн.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

RANDOM_STATE = 42
TARGET = 'Churn'
TARGET_LABELS = {'Yes', 'No'}

REQUIRED_COLUMNS = [
    'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
    'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn']
NUMERIC_COLUMNS = ['tenure', 'MonthlyCharges', 'TotalCharges']

SERVICE_COLS = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies']
BINARY_COLS = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling'] + SERVICE_COLS
NOMINAL_COLS = ['InternetService', 'PaymentMethod']
ORDINAL_COLS = ['Contract']
CONTRACT_ORDER = ['Month-to-month', 'One year', 'Two year']


# --------------------------------------------------------------------------- данные
def load_data(path):
    """Читает CSV. Если файла нет, сообщает об этом понятной ошибкой."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Файл данных не найден: {path}')
    return pd.read_csv(path)


def validate_data(df):
    """Проверяет столбцы и значения; при проблеме останавливает обработку и называет столбец."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Отсутствуют обязательные столбцы: {", ".join(missing)}')

    df = df.copy()
    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors='coerce')
        if converted.isna().any():
            row = converted.index[converted.isna()][0]
            raise ValueError(f'Столбец "{col}": нечисловое или пустое значение {df.loc[row, col]!r} (строка {row})')
        df[col] = converted

    unknown = set(df[TARGET].unique()) - TARGET_LABELS
    if unknown:
        raise ValueError(f'Столбец "{TARGET}": неизвестные метки {sorted(map(str, unknown))}, '
                         f'допустимы {sorted(TARGET_LABELS)}')
    return df


# --------------------------------------------------------------------------- предобработка
def semantic_cleanup(X):
    """Удаляет customerID и сводит «No internet service» / «No phone service» к «No»."""
    X = X.drop(columns=['customerID']).copy()
    X[SERVICE_COLS] = X[SERVICE_COLS].replace({'No internet service': 'No', 'No phone service': 'No'})
    return X


def prepare_xy(df):
    """Из проверенной таблицы делает признаки X и цель y (1 — клиент ушёл)."""
    y = (df[TARGET] == 'Yes').astype(int)
    X = semantic_cleanup(df.drop(columns=TARGET))
    return X, y


def build_preprocessor():
    """Предобработка из блокнота 2: бинарные и номинальные — one-hot, Contract — порядковое,
    tenure и MonthlyCharges — StandardScaler, TotalCharges — Yeo–Johnson."""
    return ColumnTransformer(
        transformers=[
            ('binary', OneHotEncoder(drop='if_binary', sparse_output=False, handle_unknown='ignore'), BINARY_COLS),
            ('nominal', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), NOMINAL_COLS),
            ('ordinal', OrdinalEncoder(categories=[CONTRACT_ORDER]), ORDINAL_COLS),
            ('num_std', StandardScaler(), ['tenure', 'MonthlyCharges']),
            ('num_power', PowerTransformer(method='yeo-johnson', standardize=True), ['TotalCharges']),
            ('passthrough', 'passthrough', ['SeniorCitizen']),
        ], verbose_feature_names_out=False)


# --------------------------------------------------------------------------- разбиение, модель, метрики
def split_data(X, y, test_size=0.2, random_state=RANDOM_STATE):
    """Стратифицированное разбиение на train и test."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def make_model(random_state=RANDOM_STATE):
    """Лучшая модель блокнота 3: предобработка + логистическая регрессия (C=10)."""
    return Pipeline([
        ('prep', build_preprocessor()),
        ('model', LogisticRegression(C=10, class_weight='balanced', max_iter=2000, random_state=random_state)),
    ])


def train_model(X_train, y_train, random_state=RANDOM_STATE):
    return make_model(random_state).fit(X_train, y_train)


def compute_metrics(y_true, y_pred, y_score=None):
    """Метрики класса «ушёл» (1). PR-AUC и ROC-AUC считаются, если переданы вероятности."""
    result = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    if y_score is not None:
        result['roc_auc'] = roc_auc_score(y_true, y_score)
        result['pr_auc'] = average_precision_score(y_true, y_score)
    return result


# --------------------------------------------------------------------------- весь пайплайн
def run_pipeline(path, test_size=0.2, random_state=RANDOM_STATE):
    """Загрузка → проверка → X/y → разбиение → обучение → прогноз → метрики."""
    df = validate_data(load_data(path))
    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    model = train_model(X_train, y_train, random_state)
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    return {'y_test': y_test, 'y_pred': y_pred, 'y_score': y_score,
            'metrics': compute_metrics(y_test, y_pred, y_score)}


if __name__ == '__main__':
    out = run_pipeline(Path(__file__).with_name('telco_clean.csv'))
    print(f'Объектов в тесте: {len(out["y_test"])}')
    for name, value in out['metrics'].items():
        print(f'{name:>10}: {value:.3f}')
