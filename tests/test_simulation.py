import numpy as np
import pytest

import simulate
from utils import N_COMPONENTS, mdn_sample, mixture_mean, split_mdn_output


def test_split_mdn_output():
    y_pred = np.random.default_rng(0).normal(size=(4, 3 * N_COMPONENTS))
    pi, mu, sigma = split_mdn_output(y_pred, N_COMPONENTS)
    assert pi.shape == mu.shape == sigma.shape == (4, N_COMPONENTS)
    np.testing.assert_allclose(pi.sum(axis=1), 1.0)
    assert (sigma > 0).all()
    np.testing.assert_array_equal(mu, y_pred[:, N_COMPONENTS:2 * N_COMPONENTS])
    with pytest.raises(ValueError):
        split_mdn_output(y_pred[:, :-1], N_COMPONENTS)


def test_mdn_sample_is_reproducible_and_matches_mixture():
    pi, mu, sigma = np.array([0.25, 0.75]), np.array([0.0, 40.0]), np.array([1.0, 2.0])
    a = mdn_sample(pi, mu, sigma, 50_000, np.random.default_rng(1))
    b = mdn_sample(pi, mu, sigma, 50_000, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.mean() == pytest.approx(mixture_mean(pi, mu), abs=0.3)  # 30.0
    assert np.mean(a < 20) == pytest.approx(0.25, abs=0.01)


def test_simulate_totals_shape_and_statistics():
    # Player 0: one effective component N(20, 1) over 10 games -> mean 200, sd 10
    # Player 1: 50/50 mix of N(10, 1) and N(30, 1) over 5 games -> mean 100
    pi = np.array([[1.0, 0.0], [0.5, 0.5]])
    mu = np.array([[20.0, 0.0], [10.0, 30.0]])
    sigma = np.ones((2, 2))
    totals = simulate.simulate_totals(pi, mu, sigma, [10, 5], n_sim=20_000,
                                      rng=np.random.default_rng(42))
    assert totals.shape == (20_000, 2)
    assert np.isfinite(totals).all()
    assert totals[:, 0].mean() == pytest.approx(200, rel=0.01)
    assert totals[:, 0].std() == pytest.approx(10, rel=0.05)
    assert totals[:, 1].mean() == pytest.approx(100, rel=0.02)
    combined = totals.sum(axis=1)
    assert np.percentile(combined, 5) < combined.mean() < np.percentile(combined, 95)


def test_simulate_totals_is_deterministic_with_seed():
    pi, mu, sigma = np.full((3, 2), 0.5), np.arange(6.0).reshape(3, 2), np.ones((3, 2))
    a = simulate.simulate_totals(pi, mu, sigma, [1, 2, 3], 1000, np.random.default_rng(5))
    b = simulate.simulate_totals(pi, mu, sigma, [1, 2, 3], 1000, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_simulate_season_with_fake_model(small_df, fake_model):
    sims = simulate.simulate_season(small_df, ['Alpha', 'Delta'], model=fake_model,
                                    n_sim=5000, seed=0)
    assert sims.shape == (5000,)
    # Alpha: 30 FP x 20 GP, Delta: 10 FP x 25 GP
    assert sims.mean() == pytest.approx(30 * 20 + 10 * 25, rel=0.01)


def test_run_simulation_respects_cap_and_roster(small_df, fake_model):
    players = small_df['Player'].tolist()
    result = simulate.run_simulation(small_df, players, budget=18_000, roster_size=3,
                                     n_sim=2000, seed=0, model=fake_model)
    assert result['sims'].shape == (2000,)
    assert len(result['lineup']) == 3
    salary = small_df.set_index('Player').loc[result['lineup'], 'SALARY'].sum()
    assert salary <= 18_000
    # 30 + 20 + 10 = 60 FP for exactly 18,000; every other trio is worse or over the cap
    assert result['lineup'] == ['Alpha', 'Charlie', 'Delta']
    assert result['expected_fp']['Alpha'] == pytest.approx(30.0)


def test_run_simulation_is_reproducible(small_df, fake_model):
    kw = dict(n_sim=500, seed=123, model=fake_model)
    a = simulate.run_simulation(small_df, ['Alpha', 'Echo'], **kw)['sims']
    b = simulate.run_simulation(small_df, ['Alpha', 'Echo'], **kw)['sims']
    np.testing.assert_array_equal(a, b)


def test_unknown_player_raises(small_df, fake_model):
    with pytest.raises(ValueError, match='Zulu'):
        simulate.run_simulation(small_df, ['Alpha', 'Zulu'], model=fake_model)


def test_missing_model_gives_helpful_error(tmp_path):
    missing = tmp_path / 'nope.keras'
    assert not simulate.model_is_trained(missing)
    with pytest.raises(simulate.ModelNotTrainedError, match='python model_train.py'):
        simulate.load_model(missing)
