"""Load the NBA stats CSV and turn it into model inputs.

Running this file directly writes ``training_data.pkl`` (a pickled ``(X, y)``
tuple) for inspection. Training does not need that file: ``model_train.py``
calls :func:`load_stats` and :func:`prepare_training_data` itself.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CSV = Path(__file__).with_name("nba_stats.csv")
DEFAULT_PICKLE = Path(__file__).with_name("training_data.pkl")

# Fields we need for modeling and for the app
REQUIRED = [
    'Player', 'Team', 'Age', 'GP', 'Min', 'PTS', 'AST', 'REB',
    'STL', 'BLK', 'TOV', '+/-', 'FP'
]

# Features used as input to the model (per-game averages plus games played)
FEATURES = ['PTS', 'AST', 'REB', 'STL', 'BLK', 'TOV', 'GP', 'Min']
TARGET = 'FP'

# Fallback salary when the CSV has no SALARY column: FP * 500, clipped
SALARY_PER_FP = 500
SALARY_MIN = 3000
SALARY_MAX = 12000

log = logging.getLogger(__name__)


def add_salary(df):
    """Return ``df`` with a SALARY column, deriving one from FP if missing."""
    if 'SALARY' in df.columns:
        return df
    df = df.copy()
    df['SALARY'] = (df[TARGET] * SALARY_PER_FP).clip(SALARY_MIN, SALARY_MAX).astype(int)
    return df


def load_stats(path=DEFAULT_CSV):
    """Read the stats CSV, validate it and drop incomplete rows.

    The input file is never modified.
    """
    df = pd.read_csv(path)
    log.info("Loaded %d rows from %s", len(df), path)

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {sorted(missing)}")

    df = df.dropna(subset=REQUIRED)
    df = add_salary(df)
    return df.reset_index(drop=True)


def prepare_training_data(df):
    """Return the feature matrix X and target vector y as float32 arrays."""
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy(dtype=np.float32)
    return X, y


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    df = load_stats()
    X, y = prepare_training_data(df)
    pd.to_pickle((X, y), DEFAULT_PICKLE)
    log.info("Saved %d training rows to %s", len(y), DEFAULT_PICKLE)
