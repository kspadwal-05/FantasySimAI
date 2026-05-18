import numpy as np
import plotly.graph_objects as go
from flask import Flask, render_template, request

import simulate
from data_prep import load_stats

DEFAULT_ROSTER_SIZE = None  # blank = any number of players

app = Flask(__name__)
df = load_stats()
player_info = df.drop_duplicates('Player').set_index('Player')


def _int_field(name, default):
    raw = request.form.get(name, '').strip()
    if raw == '':
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name.replace('_', ' ').capitalize()} must be a whole number")


def _render_index(error=None, selected=(), budget=simulate.DEFAULT_BUDGET,
                  roster_size=DEFAULT_ROSTER_SIZE, status=200):
    players = df[['Player', 'Team', 'SALARY']].to_dict('records')
    return render_template(
        'index.html',
        players=players,
        selected=set(selected),
        budget=budget,
        roster_size=roster_size,
        model_ready=simulate.model_is_trained(),
        n_sim=simulate.DEFAULT_SIMS,
        error=error,
    ), status


def _histogram(sims):
    fig = go.Figure(go.Histogram(x=sims, nbinsx=50, marker_color='#0d6efd'))
    fig.update_layout(
        xaxis_title='Combined fantasy points (selected players)',
        yaxis_title='Simulations',
        margin=dict(l=40, r=20, t=20, b=40),
        height=320,
        bargap=0.05,
    )
    return fig.to_html(full_html=False, include_plotlyjs='cdn')


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'GET':
        return _render_index()

    roster = request.form.getlist('players')
    try:
        budget = _int_field('budget', simulate.DEFAULT_BUDGET)
        roster_size = _int_field('roster_size', None)
    except ValueError as exc:
        return _render_index(str(exc), roster, status=400)
    form_state = dict(selected=roster, budget=budget, roster_size=roster_size)

    if not roster:
        return _render_index("Please select at least one player", status=400, **form_state)
    if roster_size is not None and len(set(roster)) < roster_size:
        return _render_index(
            f"Select at least {roster_size} players to fill a {roster_size}-player lineup "
            f"(you selected {len(set(roster))}), or leave lineup size blank.",
            status=400, **form_state)

    try:
        result = simulate.run_simulation(df, roster, budget=budget, roster_size=roster_size)
    except simulate.ModelNotTrainedError as exc:
        return _render_index(str(exc), status=503, **form_state)
    except ValueError as exc:
        message = str(exc)
        if roster_size and message.startswith('No lineup'):
            cheapest = player_info.loc[list(set(roster)), 'SALARY'].nsmallest(roster_size).sum()
            message += (f": the {roster_size} cheapest players you selected cost "
                        f"${cheapest:,} against a ${budget:,} cap.")
        return _render_index(message, status=400, **form_state)

    sims = result['sims']
    summary = {
        'mean': round(float(np.mean(sims)), 1),
        '5th': round(float(np.percentile(sims, 5)), 1),
        '95th': round(float(np.percentile(sims, 95)), 1),
    }
    lineup = [
        {
            'name': p,
            'team': player_info.at[p, 'Team'],
            'salary': int(player_info.at[p, 'SALARY']),
            'expected_fp': result['expected_fp'][p],
        }
        for p in result['lineup']
    ]
    return render_template(
        'results.html',
        summary=summary,
        n_sim=len(sims),
        n_players=len(result['players']),
        histogram=_histogram(sims),
        lineup=lineup,
        total_salary=sum(p['salary'] for p in lineup),
        total_fp=round(sum(p['expected_fp'] for p in lineup), 1),
        budget=budget,
        roster_size=roster_size,
    )


if __name__ == '__main__':
    app.run(debug=True)
