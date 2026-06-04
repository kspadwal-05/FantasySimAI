import pytest

import app as app_module
import simulate


@pytest.fixture
def client():
    app_module.app.config['TESTING'] = True
    return app_module.app.test_client()


@pytest.fixture
def no_model(monkeypatch, tmp_path):
    monkeypatch.setattr(simulate, 'MODEL_PATH', tmp_path / 'missing.keras')


@pytest.fixture
def with_fake_model(monkeypatch, fake_model, tmp_path):
    path = tmp_path / 'present.keras'
    path.write_bytes(b'')
    monkeypatch.setattr(simulate, 'MODEL_PATH', path)
    monkeypatch.setattr(simulate, 'load_model', lambda path=None: fake_model)


def _top_players(n):
    return app_module.df['Player'].head(n).tolist()


def _mixed_players(n):
    # every 40th row of the points-sorted CSV: a spread of salaries
    return app_module.df['Player'].iloc[::40].head(n).tolist()


def test_index_warns_when_model_missing(client, no_model):
    resp = client.get('/')
    assert resp.status_code == 200
    assert b'has not been trained yet' in resp.data
    assert b'python model_train.py' in resp.data


def test_post_without_model_explains_how_to_train(client, no_model):
    resp = client.post('/', data={'players': _top_players(3), 'roster_size': ''})
    assert resp.status_code == 503
    assert b'python model_train.py' in resp.data


def test_post_without_players_shows_error(client, with_fake_model):
    resp = client.post('/', data={})
    assert resp.status_code == 400
    assert b'select at least one player' in resp.data


def test_post_with_too_few_players_for_lineup(client, with_fake_model):
    resp = client.post('/', data={'players': _top_players(2), 'roster_size': '5'})
    assert resp.status_code == 400
    assert b'Select at least 5 players' in resp.data


def test_post_renders_results(client, with_fake_model):
    resp = client.post('/', data={'players': _mixed_players(12), 'budget': '60000',
                                  'roster_size': '8'})
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'Simulation Results' in body
    assert 'Total (8 players)' in body
    assert '10,000 Monte Carlo runs' in body


def test_infeasible_cap_is_explained(client, with_fake_model):
    resp = client.post('/', data={'players': _top_players(8), 'budget': '60000',
                                  'roster_size': '8'})
    assert resp.status_code == 400
    assert b'No lineup satisfies' in resp.data
    assert b'cheapest players you selected cost' in resp.data


def test_blank_lineup_size_allows_any_count(client, with_fake_model):
    resp = client.post('/', data={'players': _top_players(8), 'budget': '60000',
                                  'roster_size': ''})
    assert resp.status_code == 200
    assert b'Total (5 players)' in resp.data  # five $12,000 players fit under $60,000
