import numpy as np
import pandas as pd
import pytest

from data_prep import FEATURES
from utils import N_COMPONENTS


class FakeModel:
    """Stand-in for the Keras MDN: every component is centred on PTS with sigma 1.

    Lets simulation, optimisation and the web app be tested without
    TensorFlow or a trained model.
    """

    def predict(self, X, verbose=0):
        X = np.asarray(X, dtype=np.float64)
        pts = X[:, FEATURES.index('PTS')][:, None]
        n = len(X)
        pi_logits = np.zeros((n, N_COMPONENTS))
        mu = np.repeat(pts, N_COMPONENTS, axis=1)
        log_sigma = np.zeros((n, N_COMPONENTS))
        return np.hstack([pi_logits, mu, log_sigma]).astype(np.float32)


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def small_df():
    """Five hand-made players; PTS doubles as expected FP under FakeModel."""
    rows = [
        # Player, PTS, GP, SALARY
        ('Alpha', 30.0, 20, 9000),
        ('Bravo', 25.0, 10, 8000),
        ('Charlie', 20.0, 30, 6000),
        ('Delta', 10.0, 25, 3000),
        ('Echo', 5.0, 15, 2000),
    ]
    df = pd.DataFrame(rows, columns=['Player', 'PTS', 'GP', 'SALARY'])
    for col in FEATURES:
        if col not in df:
            df[col] = 1.0
    df['Team'] = 'TST'
    df['FP'] = df['PTS']
    return df
