"""The choice between saved layers in the simulation (analysis/layer_choice.py): made in the fitting family only."""
import json
from pathlib import Path

import numpy as np
import pytest

from atp.analysis import h1_power as hp
from atp.analysis import layer_choice as lc
from atp.analysis.branching_sim import _dual_dom, noise_sd

STRUCTURE = json.loads((Path(__file__).parents[1] / "scripts" / "data" / "t6_structure.json").read_text(encoding="utf-8"))
LABELS = lc.assumed_labels(1, 20, 6, 3)


def test_the_layers_are_the_saved_ones():
    from atp.capture.reader import LAYERS
    assert lc.LAYERS == LAYERS == lc.SETS["4 layers"]


def test_a_layer_is_picked_from_the_fitting_family_alone_and_a_tie_goes_to_the_earlier_one():
    fits = {n: {"dom": {f: (auc, None, 0.0) for f, auc in zip("AB", v)}} for n, v in {12: (0.6, 0.5), 18: (0.7, 0.5), 24: (0.7, 0.4), 30: (0.5, 0.9)}.items()}
    assert lc.choose(fits, "dom", lc.LAYERS) == {"A": 18, "B": 30} and lc.choose(fits, "dom", (12, 18, 24)) == {"A": 18, "B": 12}


def test_the_other_family_is_scored_at_the_layer_the_fitting_family_picked():
    """Changing the tested family's results may change the outcome, never the choice."""
    good, bad = (np.array([1.0, 1.0]), np.array([1.0, 1.0])), (np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    fits = {12: {"dom": {"A": (0.9, bad, 0.0), "B": (0.4, good, 0.0)}}, 18: {"dom": {"A": (0.5, good, 0.0), "B": (0.8, good, 0.0)}}}
    boot = {f: np.ones((10, 2)) for f in "AB"}
    out, at, _ = lc.test(fits, "dom", (12, 18), boot)
    assert at == {"A": 12, "B": 18} and out[0] == 0.5


@pytest.mark.parametrize("probe", ["lr", "dom", "wdom", "pcalr"])
def test_scored_fit_equals_the_fit_and_its_score_is_leave_one_task_out(probe):
    ly, fam = lc.Layer(np.random.default_rng(2), LABELS, noise_sd(200, "power")), lc._family(*LABELS["A"])
    a, setting, auc = hp.fit_scored(probe, ly.gram["A"], fam, 200)
    b, want = hp.fit_tuned(probe, ly.gram["A"], fam, 200)
    assert np.allclose(a, b) and setting == want and 0 <= auc <= 1
    if probe == "dom":
        wins = pairs = 0
        for t in np.unique(fam.tasks):
            tr, te = fam.row_task != t, np.flatnonzero(fam.row_task == t)
            s = ly.gram["A"][np.ix_(te, np.flatnonzero(tr))] @ _dual_dom(fam.y[tr])
            k = 0
            for y in (y for y, x in zip(fam.ys, fam.tasks) if x == t):
                p, k = s[k:k + y.size], k + y.size
                wins, pairs = wins + (p[y == 1][:, None] > p[y == 0]).sum(), pairs + (y == 1).sum() * (y == 0).sum()
        assert auc == pytest.approx(wins / pairs)


def test_a_strong_signal_is_found_at_its_layer_and_nothing_where_there_is_none():
    out = lc.study(3, LABELS, "isotropic", (0.9999,), ("dom",), dim=60, n_boot=200)
    assert out["0.9999|only at 30|4 layers"]["dom"][3:6] == ["YES", 30, 30] and out["0.9999|only at 24|4 layers"]["dom"][3:6] == ["YES", 24, 24]
    assert out["0.9999|only at 30|3 layers"] == out["0.5|none|3 layers"]
    assert out["0.9999|only at 24|3 layers"]["dom"][:4] == out["0.9999|any|right layer"]["dom"][:4]


def test_planted_signals_and_the_real_counts():
    out = lc.plant_study(3, LABELS, "isotropic", (0.5, 0.9999), ("dom",), n_plant=4, dim=60, n_boot=200)
    assert out["0.9999|one layer|4 layers"]["dom"][0] == out["0.9999|all layers|3 layers"]["dom"][0] == 1.0
    assert out["0.5|one layer|4 layers"]["dom"][0] < 1
    real = lc.real_labels(STRUCTURE)
    assert [len(real[f][0]) for f in "AB"] == [35, 36] and [len(set(real[f][1])) for f in "AB"] == [15, 22]
