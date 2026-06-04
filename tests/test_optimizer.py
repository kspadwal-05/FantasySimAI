import itertools

import numpy as np
import pytest

from simulate import optimize_lineup


def test_picks_best_combination_under_cap():
    values = [10, 9, 8, 3]
    salaries = [6000, 5000, 5000, 1000]
    picked = optimize_lineup(values, salaries, budget=10_000)
    assert picked == [1, 2]  # 17 points for exactly 10,000


def test_exact_roster_size():
    values = [20, 18, 15, 10, 5]
    salaries = [9000, 8000, 6000, 3000, 2000]
    picked = optimize_lineup(values, salaries, budget=17_000, roster_size=3)
    assert picked == [1, 2, 3]
    assert len(picked) == 3
    assert sum(salaries[i] for i in picked) <= 17_000


# G1, G2, F1, C1, C2
POS_VALUES = [30, 28, 10, 12, 9]
POS_SALARIES = [8000, 8000, 4000, 5000, 3000]
POSITIONS = ['G', 'G', 'F', 'C', 'C']


def test_without_position_rules_takes_both_guards():
    picked = optimize_lineup(POS_VALUES, POS_SALARIES, 20_000, roster_size=3)
    assert picked == [0, 1, 2]


def test_position_minimum_is_respected():
    picked = optimize_lineup(POS_VALUES, POS_SALARIES, 20_000, roster_size=3,
                             positions=POSITIONS, position_min={'C': 1})
    assert picked == [0, 1, 4]


def test_one_of_each_position():
    picked = optimize_lineup(POS_VALUES, POS_SALARIES, 20_000, roster_size=3,
                             positions=POSITIONS, position_min={'G': 1, 'F': 1, 'C': 1})
    assert picked == [0, 2, 3]
    assert sorted(POSITIONS[i] for i in picked) == ['C', 'F', 'G']


def test_position_maximum_is_respected():
    picked = optimize_lineup(POS_VALUES, POS_SALARIES, 20_000, roster_size=3,
                             positions=POSITIONS, position_max={'G': 1})
    assert [POSITIONS[i] for i in picked].count('G') == 1
    assert picked == [0, 2, 3]


@pytest.mark.parametrize('kwargs', [
    dict(budget=1_000),                    # nobody affordable for a 2-man roster
    dict(budget=100_000, roster_size=10),  # more slots than players
])
def test_infeasible_raises(kwargs):
    kwargs.setdefault('roster_size', 2)
    with pytest.raises(ValueError, match='No lineup'):
        optimize_lineup([5, 4, 3], [2000, 2000, 2000], **kwargs)


def test_position_limits_need_positions():
    with pytest.raises(ValueError):
        optimize_lineup([1, 2], [1, 1], 10, position_min={'G': 1})


def test_matches_brute_force_on_random_pools():
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = 9
        values = rng.integers(1, 60, size=n).tolist()
        salaries = (rng.integers(3, 13, size=n) * 1000).tolist()
        budget, size = 30_000, 4
        best = max(
            (sum(values[i] for i in combo) for combo in itertools.combinations(range(n), size)
             if sum(salaries[i] for i in combo) <= budget),
            default=None,
        )
        if best is None:
            with pytest.raises(ValueError):
                optimize_lineup(values, salaries, budget, roster_size=size)
            continue
        picked = optimize_lineup(values, salaries, budget, roster_size=size)
        assert len(picked) == size
        assert sum(salaries[i] for i in picked) <= budget
        assert sum(values[i] for i in picked) == best
