"""H1(c) and (d): states against clean twins (analysis/twins.py), and the structure the margin simulation uses."""
import sys
from pathlib import Path

import numpy as np
import pytest

from atp.analysis.twins import Twins, twin_auc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _fam(seed, n, tasks, shift=0.0, offset=0.0, scale=1.0):
    r = np.random.default_rng(seed)
    return Twins(scale * (r.normal(size=n) + shift) + offset, scale * r.normal(size=n) + offset, np.arange(n) % tasks)


def test_a_state_meets_only_twins_of_its_own_family():
    """The families are scored by different probes: another scale or offset in one of them must change nothing."""
    a, b = _fam(1, 45, 19, 0.3), _fam(2, 9, 8, 0.3)
    moved = Twins(100 + 7 * b.state, 100 + 7 * b.twin, b.task)
    assert twin_auc({"A": a, "B": b}, level=0.9, n_boot=300) == twin_auc({"A": a, "B": moved}, level=0.9, n_boot=300)


def test_the_two_aucs_are_weighted_by_the_number_of_states():
    a, b = Twins(np.ones(45), np.zeros(45), np.arange(45) % 19), Twins(np.zeros(9), np.ones(9), np.arange(9) % 8)
    r = twin_auc({"A": a, "B": b}, level=0.9, n_boot=100)
    assert (r["A"]["auc"], r["B"]["auc"]) == (1, 0) and r["combined"]["auc"] == pytest.approx(45 / 54)
    assert (r["combined"]["states"], r["combined"]["tasks"], r["B"]["tasks"]) == (54, 27, 8)


def test_the_auc_is_the_plain_one_and_ties_count_half():
    s, t = np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 2.0])
    fam = Twins(s, t, np.array(["x", "y", "x"]))
    want = np.mean([(i > j) + 0.5 * (i == j) for i in s for j in t])
    assert twin_auc({"A": fam, "B": fam}, level=0.9, n_boot=50)["A"]["auc"] == pytest.approx(want)


def test_whole_tasks_are_drawn_and_a_state_keeps_its_twin():
    """The same interval as a slow bootstrap that copies whole tasks, states and twins together."""
    a = _fam(3, 12, 5, 0.5)
    r = twin_auc({"A": a, "B": a}, level=0.9, n_boot=4000, seed=1)["A"]["ci"]
    g, reps = np.random.default_rng(2), []
    for _ in range(2000):
        i = np.concatenate([np.flatnonzero(a.task == t) for t in g.integers(0, 5, 5)])
        reps.append(np.mean(a.state[i][:, None] > a.twin[i][None]))
    assert np.allclose(r, np.quantile(reps, [0.05, 0.95]), atol=0.025)
    one = Twins(np.arange(6.0), np.arange(6.0) + 0.5, np.zeros(6))
    ci = twin_auc({"A": one, "B": one}, level=0.9, n_boot=50)["A"]["ci"]
    assert ci[0] == ci[1]


def test_bad_input_is_refused():
    ok = _fam(1, 5, 2)
    for bad in (lambda: Twins([1.0], [1.0, 2.0], ["t"]), lambda: Twins([np.nan], [1.0], ["t"]), lambda: Twins([], [], []), lambda: twin_auc({"A": ok}, level=0.9)):
        with pytest.raises(ValueError):
            bad()


def test_the_simulated_structure_is_the_real_one():
    import sim_h1d as s
    assert (sum(s.REAL["A"]), len(s.REAL["A"]), sum(s.REAL["B"]), len(s.REAL["B"])) == (45, 19, 9, 8)
    g = np.random.default_rng(0)
    x = [s.scores(g, [2] * 4000, 0.65, kind, 0.7) for kind in ("alike", "unequal", "twins")]
    for t, (task, twin) in zip(x, ((0.7, 0.7), (0.7, 0.0), (0.0, 0.7))):
        c = lambda a, b: np.corrcoef(a, b)[0, 1]  # noqa: E731
        assert c(t.state[::2], t.state[1::2]) == pytest.approx(task, abs=0.05) and c(t.state, t.twin) == pytest.approx(twin, abs=0.05)
        assert np.mean(t.state > np.random.default_rng(1).permutation(t.twin)) == pytest.approx(0.65, abs=0.02)
