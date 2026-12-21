"""Автотесты проекта Telco Churn (pytest). Запуск из папки telco-churn: python -m pytest -v

Тестовые данные: tests/data/sample_telco.csv — 120 строк, взятых из telco_clean.csv
(32 ушедших и 88 оставшихся клиентов, seed = 42).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import telco_churn as tc

SAMPLE = Path(__file__).parent / 'data' / 'sample_telco.csv'


@pytest.fixture
def sample():
    return tc.load_data(SAMPLE)


# ------------------------------------------------------------- 1. чтение данных
def test_load_data_columns_rows_values(sample):
    assert list(sample.columns) == tc.REQUIRED_COLUMNS        # ожидаемые столбцы
    assert len(sample) == 120                                   # ожидаемое число строк
    assert sample[tc.TARGET].value_counts().to_dict() == {'No': 88, 'Yes': 32}
    first = sample.iloc[0]                                      # значения первой строки
    assert first['customerID'] == '4808-YNLEU'
    assert first['tenure'] == 35
    assert first['Contract'] == 'One year'
    assert first['MonthlyCharges'] == pytest.approx(62.15)
    assert first['TotalCharges'] == pytest.approx(2215.45)
    assert sample['tenure'].sum() == 3887                       # сумма проверена заранее


def test_load_data_missing_file_raises(tmp_path):
    missing = tmp_path / 'no_such_file.csv'
    with pytest.raises(FileNotFoundError, match='no_such_file.csv'):
        tc.load_data(missing)


# ------------------------------------------------------------- 2. столбцы и значения
def test_validate_accepts_correct_data(sample):
    assert len(tc.validate_data(sample)) == 120


def test_validate_missing_column_reports_name(sample):
    broken = sample.rename(columns={'tenure': 'tenure_months'})   # обязательный столбец переименован
    with pytest.raises(ValueError, match='tenure'):
        tc.validate_data(broken)


def test_validate_text_in_numeric_column_reports_name(sample):
    broken = sample.copy()
    broken['MonthlyCharges'] = broken['MonthlyCharges'].astype(object)
    broken.loc[broken.index[3], 'MonthlyCharges'] = 'abc'         # текст в числовом столбце
    with pytest.raises(ValueError, match='MonthlyCharges'):
        tc.validate_data(broken)


def test_validate_unknown_target_label_reports_name(sample):
    broken = sample.copy()
    broken.loc[broken.index[0], 'Churn'] = 'Maybe'                # неизвестная метка цели
    with pytest.raises(ValueError, match='Churn'):
        tc.validate_data(broken)


# ------------------------------------------------------------- 3. предобработка
def test_semantic_cleanup_merges_no_service_values(sample):
    X = tc.semantic_cleanup(sample.drop(columns=tc.TARGET))
    assert 'customerID' not in X.columns
    for col in tc.SERVICE_COLS:
        assert set(X[col].unique()) <= {'Yes', 'No'}
    # в исходнике «No phone service» встречается 11 раз, после замены это «No»
    assert (sample['MultipleLines'] == 'No phone service').sum() == 11
    assert (X['MultipleLines'] == 'No').sum() == 60 + 11


def test_standard_scaler_on_known_values(sample):
    # обучающий tenure = 2, 4, 6: среднее 4, std = sqrt(8/3); значение 6 → 2/std = 1.2247
    X, _ = tc.prepare_xy(sample)
    train = X.head(3).copy()
    train['tenure'] = [2, 4, 6]
    prep = tc.build_preprocessor().set_output(transform='pandas').fit(train)
    check = X.head(3).copy()
    check['tenure'] = [2, 4, 6]
    out = prep.transform(check)
    assert out['tenure'].tolist() == pytest.approx([-1.224745, 0.0, 1.224745], abs=1e-5)


def test_contract_ordinal_encoding(sample):
    X, _ = tc.prepare_xy(sample)
    prep = tc.build_preprocessor().set_output(transform='pandas').fit(X)
    out = prep.transform(X)
    expected = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    assert out['Contract'].tolist() == expected.tolist()


# ------------------------------------------------------------- 4. разбиение
def test_split_no_overlap_and_targets_preserved(sample):
    X, y = tc.prepare_xy(sample)
    X_train, X_test, y_train, y_test = tc.split_data(X, y, test_size=0.2)
    assert len(X_test) == 24 and len(X_train) == 96
    assert set(X_train.index).isdisjoint(X_test.index)           # ни одна строка не попала в обе выборки
    assert set(X_train.index) | set(X_test.index) == set(X.index)
    pd.testing.assert_series_equal(y_train, y.loc[y_train.index])  # цель осталась у своей строки
    pd.testing.assert_series_equal(y_test, y.loc[y_test.index])
    assert y_test.sum() == 6                                      # стратификация: 32 * 0.2 ≈ 6 ушедших


# ------------------------------------------------------------- 5. модель и прогноз
def test_model_predicts_valid_classes(sample):
    X, y = tc.prepare_xy(sample)
    X_train, X_test, y_train, _ = tc.split_data(X, y)
    model = tc.train_model(X_train, y_train)
    pred = model.predict(X_test)
    assert len(pred) == len(X_test)
    assert set(pred) <= {0, 1}                                    # допустимые классы
    proba = model.predict_proba(X_test)[:, 1]
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()


# ------------------------------------------------------------- 6. метрики
def test_metrics_hand_calculated():
    y_true, y_pred = [0, 1, 1, 0], [0, 1, 0, 0]
    m = tc.compute_metrics(y_true, y_pred)
    assert m['accuracy'] == pytest.approx(0.75)    # верных 3 из 4
    assert m['precision'] == pytest.approx(1.0)    # TP=1, FP=0
    assert m['recall'] == pytest.approx(0.5)       # TP=1, FN=1
    assert m['f1'] == pytest.approx(2 / 3)         # 2*1*0.5/(1+0.5)


def test_auc_metrics_hand_calculated():
    # классический пример: ROC-AUC = 3/4 (из 4 пар «ушёл–остался» верно упорядочены 3),
    # PR-AUC (average precision) = 1/2 * 1 + 1/2 * 2/3 = 5/6
    y_true, y_score = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    m = tc.compute_metrics(y_true, [int(s >= 0.5) for s in y_score], y_score)
    assert m['roc_auc'] == pytest.approx(0.75)
    assert m['pr_auc'] == pytest.approx(5 / 6)


# ------------------------------------------------------------- 7. весь пайплайн
def test_full_pipeline_on_sample_file():
    out = tc.run_pipeline(SAMPLE)                                 # те же функции, что при обычном запуске
    assert len(out['y_pred']) == len(out['y_test']) == 24         # прогноз для каждого объекта теста
    assert set(out['y_pred']) <= {0, 1}
    pr_auc = out['metrics']['pr_auc']                             # основная метрика посчитана
    assert np.isfinite(pr_auc) and 0.0 <= pr_auc <= 1.0
    assert out['metrics']['roc_auc'] > 0.5                        # лучше случайного угадывания


def test_pipeline_is_reproducible():
    a, b = tc.run_pipeline(SAMPLE), tc.run_pipeline(SAMPLE)       # random_state зафиксирован
    assert a['metrics'] == b['metrics']
    assert (a['y_pred'] == b['y_pred']).all()
