"""Monte Carlo simulation and salary-cap lineup optimisation.

Pipeline for a set of selected players:

1. The trained MDN turns each player's stat line into a Gaussian mixture over
   fantasy points per game (FP).
2. ``simulate_totals`` draws ``n_sim`` samples from each mixture and scales
   them by the player's games played (GP), giving simulated fantasy-point
   totals; ``simulate_season`` sums them across the selected players.
3. ``optimize_lineup`` solves a 0/1 integer program (OR-Tools CP-SAT) that
   maximises expected FP per game under a salary cap, an optional exact
   roster size and optional per-position limits.

Run ``python simulate.py "Player A" "Player B" ...`` for a command-line summary.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np

from data_prep import FEATURES, load_stats
from utils import N_COMPONENTS, mdn_sample, mixture_mean, split_mdn_output

MODEL_PATH = Path(__file__).with_name('mdn_model.keras')
DEFAULT_SIMS = 10_000
DEFAULT_BUDGET = 60_000
VALUE_SCALE = 100  # CP-SAT needs integer objective coefficients


class ModelNotTrainedError(RuntimeError):
    """Raised when the trained model file does not exist yet."""


_model_cache = {}


def model_is_trained(path=None):
    return Path(path or MODEL_PATH).exists()


def load_model(path=None):
    """Load (and cache) the trained MDN, without its training loss."""
    path = Path(path or MODEL_PATH)
    if not path.exists():
        raise ModelNotTrainedError(
            f"No trained model found at {path.name}. "
            "Train it first with: python model_train.py")
    key = (str(path.resolve()), path.stat().st_mtime)
    if key not in _model_cache:
        import tensorflow as tf  # imported lazily: slow, and only needed here
        _model_cache.clear()
        _model_cache[key] = tf.keras.models.load_model(path, compile=False)
    return _model_cache[key]


def player_rows(df, players):
    """Return the rows of ``df`` for ``players``, in the order given."""
    indexed = df.drop_duplicates('Player').set_index('Player')
    unknown = [p for p in players if p not in indexed.index]
    if unknown:
        raise ValueError(f"Unknown players: {', '.join(unknown)}")
    return indexed.loc[list(players)]


def predict_mixtures(model, df, players):
    """Predict ``(pi, mu, sigma)`` (each players x components) for players."""
    X = player_rows(df, players)[FEATURES].to_numpy(dtype=np.float32)
    y_pred = model.predict(X, verbose=0)
    return split_mdn_output(y_pred, N_COMPONENTS)


def simulate_totals(pi, mu, sigma, games, n_sim=DEFAULT_SIMS, rng=None):
    """Simulated fantasy-point totals, shape (n_sim, n_players).

    Column ``i`` is ``n_sim`` draws of player ``i``'s FP per game from the
    mixture, multiplied by that player's games played.
    """
    rng = np.random.default_rng() if rng is None else rng
    pi, mu, sigma = (np.atleast_2d(a) for a in (pi, mu, sigma))
    games = np.asarray(games, dtype=np.float64).reshape(-1)
    if not (len(pi) == len(mu) == len(sigma) == len(games)):
        raise ValueError("pi, mu, sigma and games must have one row per player")
    totals = np.empty((n_sim, len(games)))
    for i in range(len(games)):
        totals[:, i] = mdn_sample(pi[i], mu[i], sigma[i], n_sim, rng) * games[i]
    return totals


def simulate_season(df, players, model=None, n_sim=DEFAULT_SIMS, seed=None):
    """Simulated combined totals for ``players``, shape (n_sim,)."""
    model = load_model() if model is None else model
    pi, mu, sigma = predict_mixtures(model, df, players)
    games = player_rows(df, players)['GP'].to_numpy()
    return simulate_totals(pi, mu, sigma, games, n_sim, np.random.default_rng(seed)).sum(axis=1)


def optimize_lineup(values, salaries, budget, roster_size=None,
                    positions=None, position_min=None, position_max=None):
    """Pick the subset of players with the highest total value.

    Constraints: total salary <= ``budget``; exactly ``roster_size`` players
    if given; and, if ``positions`` (one label per player) is given, at least
    ``position_min[pos]`` and at most ``position_max[pos]`` players per label.

    Returns the sorted indices of the chosen players. Raises ``ValueError``
    if no lineup satisfies the constraints.
    """
    from ortools.sat.python import cp_model

    n = len(values)
    if len(salaries) != n:
        raise ValueError("values and salaries must be the same length")
    if positions is not None and len(positions) != n:
        raise ValueError("positions must have one entry per player")
    if (position_min or position_max) and positions is None:
        raise ValueError("position limits need a positions list")

    m = cp_model.CpModel()
    pick = [m.NewBoolVar(f"pick_{i}") for i in range(n)]
    m.Add(sum(int(salaries[i]) * pick[i] for i in range(n)) <= int(budget))
    if roster_size is not None:
        m.Add(sum(pick) == int(roster_size))
    for pos, lo in (position_min or {}).items():
        m.Add(sum(pick[i] for i in range(n) if positions[i] == pos) >= int(lo))
    for pos, hi in (position_max or {}).items():
        m.Add(sum(pick[i] for i in range(n) if positions[i] == pos) <= int(hi))
    m.Maximize(sum(int(round(values[i] * VALUE_SCALE)) * pick[i] for i in range(n)))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1  # deterministic
    status = solver.Solve(m)
    if status != cp_model.OPTIMAL:
        raise ValueError("No lineup satisfies the salary cap and roster rules")
    return [i for i in range(n) if solver.BooleanValue(pick[i])]


def run_simulation(df, players, budget=DEFAULT_BUDGET, roster_size=None,
                   n_sim=DEFAULT_SIMS, seed=None, model=None):
    """Simulate the selected players and pick the best lineup from them.

    Returns a dict with the combined simulated totals (``sims``), per-player
    expected FP per game (``expected_fp``) and the chosen ``lineup`` names.
    """
    players = list(dict.fromkeys(players))  # drop duplicates, keep order
    if not players:
        raise ValueError("Select at least one player")
    model = load_model() if model is None else model
    rows = player_rows(df, players)
    pi, mu, sigma = predict_mixtures(model, df, players)
    totals = simulate_totals(pi, mu, sigma, rows['GP'].to_numpy(), n_sim,
                             np.random.default_rng(seed))
    expected = mixture_mean(pi, mu)
    picked = optimize_lineup(expected, rows['SALARY'].to_numpy(), budget, roster_size)
    return {
        'players': players,
        'sims': totals.sum(axis=1),
        'expected_fp': dict(zip(players, expected.round(1).tolist())),
        'lineup': [players[i] for i in picked],
    }


def main(argv=None):
    players = list(sys.argv[1:] if argv is None else argv)
    df = load_stats()
    if not players:
        players = df.nlargest(10, 'FP')['Player'].tolist()
    result = run_simulation(df, players, seed=0)
    sims = result['sims']
    print(f"{len(players)} players, {len(sims)} simulations of combined fantasy points")
    print(f"mean {sims.mean():.1f}  5th pct {np.percentile(sims, 5):.1f}  "
          f"95th pct {np.percentile(sims, 95):.1f}")
    print(f"Best lineup under ${DEFAULT_BUDGET:,}: {', '.join(result['lineup'])}")


if __name__ == '__main__':
    main()
