import numpy as np
import pandas as pd
import pytest

from data_prep import (DEFAULT_CSV, FEATURES, REQUIRED, SALARY_MAX, SALARY_MIN,
                       TARGET, add_salary, load_stats, prepare_training_data)


def test_load_stats_has_expected_columns():
    df = load_stats()
    for col in REQUIRED + ['SALARY']:
        assert col in df.columns
    assert len(df) > 0
    assert not df[REQUIRED].isna().any().any()
    assert df['Player'].is_unique


def test_prepare_training_data_shapes_and_types():
    df = load_stats()
    X, y = prepare_training_data(df)
    assert X.shape == (len(df), len(FEATURES))
    assert y.shape == (len(df),)
    assert X.dtype == np.float32 and y.dtype == np.float32
    np.testing.assert_allclose(y, df[TARGET].to_numpy(), rtol=1e-6)
    np.testing.assert_allclose(X[:, FEATURES.index('Min')], df['Min'].to_numpy(), rtol=1e-6)


def _sample_csv(tmp_path, drop=(), nan_row=False):
    df = pd.read_csv(DEFAULT_CSV, nrows=6)
    df = df.drop(columns=list(drop))
    if nan_row:
        df.loc[2, 'PTS'] = np.nan
    path = tmp_path / 'stats.csv'
    df.to_csv(path, index=False)
    return path


def test_missing_required_column_raises(tmp_path):
    path = _sample_csv(tmp_path, drop=['REB'])
    with pytest.raises(ValueError, match='REB'):
        load_stats(path)


def test_rows_with_missing_values_are_dropped(tmp_path):
    path = _sample_csv(tmp_path, nan_row=True)
    df = load_stats(path)
    assert len(df) == 5
    assert list(df.index) == list(range(5))


def test_salary_is_derived_without_touching_the_csv(tmp_path):
    path = _sample_csv(tmp_path, drop=['SALARY'])
    before = path.read_bytes()
    df = load_stats(path)
    assert path.read_bytes() == before
    expected = (df['FP'] * 500).clip(SALARY_MIN, SALARY_MAX).astype(int)
    pd.testing.assert_series_equal(df['SALARY'], expected, check_names=False)


def test_add_salary_keeps_existing_column():
    df = pd.DataFrame({'FP': [1.0], 'SALARY': [4321]})
    assert add_salary(df)['SALARY'].tolist() == [4321]
