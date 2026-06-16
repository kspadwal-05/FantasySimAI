# FantasySim AI for NBA Fantasy Leagues

A small Flask app that predicts a distribution of fantasy points for NBA
players, runs a Monte Carlo simulation over the players you pick, and chooses
the best lineup from them under a salary cap.

![Results page](docs/results.png)

## How it works

The pipeline has three stages:

1. **Mixture Density Network** (`model_train.py`). A Keras network maps a
   player's stat line (`PTS, AST, REB, STL, BLK, TOV, GP, Min`) to a mixture
   of 5 Gaussians over fantasy points per game (`FP`). The inputs are
   normalised, go through two 128-unit ReLU layers, and the output holds the
   mixture weights, means and log standard deviations. It is trained on the
   negative log-likelihood of the actual `FP` (Adam, 80 epochs, batch 64, 10%
   of rows held out for validation, seed 42). Because the training data is
   season averages, the mixture describes uncertainty in a player's average
   FP per game given their stat line, not game-to-game variation.
2. **Monte Carlo simulation** (`simulate.py`). For each selected player the
   app draws 10,000 samples from their mixture and multiplies each by the
   player's games played (`GP`). Summing across players gives 10,000
   simulated totals; the results page shows the mean, 5th and 95th
   percentiles and a Plotly histogram.
3. **Lineup optimizer** (`simulate.optimize_lineup`). A 0/1 integer program
   solved with OR-Tools CP-SAT picks the subset of your selection with the
   highest total expected FP per game (the mixture mean) such that total
   salary is within the cap (default $60,000) and, if you set one, the lineup
   has exactly the requested number of players. The function also supports
   per-position minimum/maximum counts, but `nba_stats.csv` has no position
   column, so the web app does not use them.

## Data

`nba_stats.csv` is the only input: one row per player (511 rows) with
per-game averages, `GP` (games played), `FP` (fantasy points per game) and
`SALARY`. `data_prep.py` checks for the required columns and drops incomplete
rows. If a CSV has no `SALARY` column, one is derived in memory as
`FP * 500`, clipped to $3,000–$12,000; the file itself is never modified.

Some player names in the CSV lost their accented letters before it was added
to the repo (they show as `?` or `�`, e.g. `Nikola Joki?`).

## Setup

Requires Python 3.12 (the pinned versions in `requirements.txt` were tested
on 3.12 on Windows).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
```

## Train

The trained model is not committed. Create it from `nba_stats.csv` with:

```bash
python model_train.py
```

This writes `mdn_model.keras`. Options: `--epochs`, `--batch-size`,
`--seed`, `--csv`, `--out`, and `--log-dir DIR` to write TensorBoard logs
(needs `pip install tensorboard`). `python data_prep.py` optionally writes
the processed `(X, y)` arrays to `training_data.pkl` for inspection; training
does not need it.

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000, tick the players to consider, set the salary cap
and (optionally) the lineup size, and click **Run Simulation**. If the model
has not been trained yet, the page says so and tells you the command to run.

There is also a command-line summary:

```bash
python simulate.py "Giannis Antetokounmpo" "LaMelo Ball" "Jamal Shead"
python simulate.py              # uses the 10 players with the highest FP
```

## Tests

```bash
pytest
```

The tests do not need a trained model. They cover the optimizer (salary cap,
roster size and position rules on small hand-made player pools, plus a
brute-force check), the simulation statistics with a fixed seed, data prep,
the MDN loss against a NumPy reference, a 3-epoch tiny model that is saved and
reloaded, and the Flask routes.

## Screenshots

| Pick players | Model not trained yet |
| --- | --- |
| ![Player selection](docs/select-players.png) | ![Model missing notice](docs/model-not-trained.png) |

## Project layout

```
app.py           Flask routes
data_prep.py     load and validate nba_stats.csv, build X / y
model_train.py   MDN definition, loss and training CLI
simulate.py      model loading, Monte Carlo simulation, lineup optimizer
utils.py         NumPy helpers for MDN outputs (split, mean, sampling)
templates/       Jinja templates (Bootstrap 5 from a CDN)
tests/           pytest suite
docs/            screenshots
```

## License

MIT. See [LICENSE](LICENSE).
