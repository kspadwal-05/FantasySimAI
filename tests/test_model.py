"""Model tests. These import TensorFlow but train only a tiny network briefly."""
import numpy as np
import pytest

tf = pytest.importorskip('tensorflow')

import simulate  # noqa: E402
from data_prep import FEATURES, load_stats, prepare_training_data  # noqa: E402
from model_train import build_model, mdn_loss, train_model  # noqa: E402
from utils import N_COMPONENTS  # noqa: E402


def _numpy_nll(y, pi_logits, mu, log_sigma):
    pi = np.exp(pi_logits) / np.exp(pi_logits).sum(axis=1, keepdims=True)
    sigma = np.exp(log_sigma) + 1e-6
    pdf = np.exp(-0.5 * ((y[:, None] - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return -np.mean(np.log((pi * pdf).sum(axis=1)))


def test_mdn_loss_matches_numpy_reference():
    rng = np.random.default_rng(0)
    batch, k = 6, N_COMPONENTS
    pi_logits, mu, log_sigma = rng.normal(size=(3, batch, k))
    mu = mu * 5 + 20
    y = rng.normal(20, 5, size=batch)
    y_pred = np.hstack([pi_logits, mu, log_sigma]).astype(np.float32)
    expected = _numpy_nll(y, pi_logits, mu, log_sigma)
    loss = mdn_loss(k)
    for y_true in (y, y.reshape(-1, 1)):  # either label shape gives the same loss
        got = float(loss(tf.constant(y_true, tf.float32), tf.constant(y_pred)))
        assert got == pytest.approx(expected, rel=1e-4)


def test_build_model_output_shape():
    X = np.random.default_rng(0).normal(size=(10, len(FEATURES))).astype(np.float32)
    model = build_model(X, hidden_units=4)
    assert model.output_shape == (None, 3 * N_COMPONENTS)


@pytest.fixture(scope='module')
def tiny_model_path(tmp_path_factory):
    df = load_stats()
    X, y = prepare_training_data(df)
    model, history = train_model(X, y, epochs=3, batch_size=128, hidden_units=8,
                                 log_dir=None, verbose=0)
    assert np.isfinite(history.history['loss']).all()
    path = tmp_path_factory.mktemp('model') / 'tiny.keras'
    model.save(path)
    return path


def test_saved_model_reloads_and_drives_simulation(tiny_model_path):
    df = load_stats()
    model = simulate.load_model(tiny_model_path)
    players = df['Player'].iloc[::40].head(10).tolist()  # spread of salaries
    pi, mu, sigma = simulate.predict_mixtures(model, df, players)
    assert pi.shape == (10, N_COMPONENTS)
    np.testing.assert_allclose(pi.sum(axis=1), 1.0, rtol=1e-6)
    assert (sigma > 0).all()

    result = simulate.run_simulation(df, players, budget=50_000, roster_size=5,
                                     n_sim=1000, seed=0, model=model)
    assert result['sims'].shape == (1000,)
    assert np.isfinite(result['sims']).all()
    assert len(result['lineup']) == 5
    assert df.set_index('Player').loc[result['lineup'], 'SALARY'].sum() <= 50_000
