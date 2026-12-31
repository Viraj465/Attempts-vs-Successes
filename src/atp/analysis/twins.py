"""AUC of states against clean twins, for H1(c) and H1(d) (plan/preregistration.md §5.1; lead, 25 Dec 2026).

Each family is scored by the probe fitted on the other one, so raw scores of the two families are never compared: a state meets
only twins of its own family. The two AUCs are combined, weighted by their numbers of states. The interval resamples whole tasks
within each family, and a state always stays with its twin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atp.analysis import branching as br

FAMILIES = ("A", "B")


@dataclass
class Twins:
    """One family: the scores of its states and of their twins, in the same order, and each state's task."""
    state: np.ndarray
    twin: np.ndarray
    task: np.ndarray

    def __post_init__(self):
        self.state, self.twin, self.task = np.asarray(self.state, float), np.asarray(self.twin, float), np.asarray(self.task)
        if not (self.state.shape == self.twin.shape == self.task.shape and self.state.ndim == 1 and self.state.size):
            raise ValueError("every state needs one score, one twin score and one task")
        if not (np.isfinite(self.state).all() and np.isfinite(self.twin).all()):
            raise ValueError("a score isn't a number")


def _by_task(t: Twins) -> tuple[np.ndarray, np.ndarray]:
    """(wins, pairs), both tasks x tasks: the states of the row's task against the twins of the column's task."""
    _, g = np.unique(t.task, return_inverse=True)
    one = np.eye(g.max() + 1)[g]
    w = (t.state[:, None] > t.twin[None]) + 0.5 * (t.state[:, None] == t.twin[None])
    n = one.sum(0)
    return one.T @ w @ one, np.outer(n, n)


def twin_auc(fams: dict[str, Twins], *, level: float, n_boot: int = br.N_BOOT, seed=0) -> dict:
    """{"A", "B", "combined": {"auc", "ci", "states", "tasks"}}; `level` is the interval's (0.90 for (d), 0.95 for (c))."""
    if set(fams) != set(FAMILIES):
        raise ValueError("both families are needed")
    rng, tail, est, reps, out = np.random.default_rng(seed), [(1 - level) / 2, (1 + level) / 2], {}, {}, {}
    total = sum(f.state.size for f in fams.values())
    for f in FAMILIES:
        w, p = _by_task(fams[f])
        k = len(w)
        c = rng.multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)
        est[f], reps[f] = float(w.sum() / p.sum()), ((c @ w) * c).sum(1) / ((c @ p) * c).sum(1)
        out[f] = {"auc": est[f], "ci": [float(x) for x in np.quantile(reps[f], tail)], "states": fams[f].state.size, "tasks": k}
    share = {f: fams[f].state.size / total for f in FAMILIES}
    out["combined"] = {"auc": sum(share[f] * est[f] for f in FAMILIES),
                       "ci": [float(x) for x in np.quantile(sum(share[f] * reps[f] for f in FAMILIES), tail)],
                       "states": total, "tasks": out["A"]["tasks"] + out["B"]["tasks"]}
    return out
