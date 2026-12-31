"""Power of H1(a) on the real t6 structure, with simulated activations only (notes/h1-power-t6.md).

Every study keeps the real usable states: their tasks, and how many branches adopted and didn't (scripts/data/t6_structure.json).
Only the activations are invented: x = noise + (adopted) * delta * w, in 4,096 dimensions. For K = 60 each state gets 40
more branches, whose outcomes are drawn from what its first 20 say about its adoption rate.

  oracle   the perfect probe: it knows the direction whose within-state AUC is the stated one, and fits nothing
  fitted   the real procedure: fitted on the other family, tuned by leave-one-task-out inside it, features centred within state

The 95% CI resamples tasks within each family (lead, 25 Dec); the pre-registered state bootstrap is returned next to it.

A state with `prefix_sizes` (scripts/t6_first_moves.py) has branches that did the same so far: they get one row of noise and one value
of the signal, the share of adopters among them. Fixed before the real sizes were seen (28 Dec 2026): the sizes don't say which first
move went with which outcome, so both ends are simulated. ORDERS: "pure" = each first move leads to one outcome, as far as the counts
allow (the most a probe could hope for); "random" = the first move says nothing beyond chance. The stated AUC is that of two branches
with different first moves and different outcomes in a pure state. Both ends are reported (lead, 28 Dec 2026): the worse one decides K = 60
only (`worse_end`), and the better one can stop the GPU runs (`stop_before_gpu`). The real outcomes are never used to choose between them.

What the end "random" really holds: the signal follows the share of adopters that each first move got BY CHANCE. So a perfect probe
reads more than 0.5 there, and how much depends only on the number of different first moves m: that chance share carries
(m - 1) / (n - 1) of the outcomes' variance in a state of n branches. The stated AUC isn't reached at that end. In UNRELATED the signal
follows another random split instead: the first move shows in the activations just as strongly, but says nothing about the outcome.
There every YES is false (notes/worse-end-sim.md). With K = 60 a new branch does something new with the probability
(moves seen once) / (branches), else what an earlier one did.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import PROBE_GRIDS, _dual_dom, _dual_pcalr, _ws_parts, noise_sd

ND = NormalDist()
FAMILIES = ("A", "B")
NOISES = ("even", "uneven", "uneven, best")
ORDERS = ("pure", "random")
UNRELATED = "unrelated"
STOP_BELOW = 0.80


def usable_structure(doc) -> list[dict]:
    """The states to simulate: the old list of counts, or from the count of first moves those that pass at the read point it gave."""
    if isinstance(doc, list):
        return doc
    if doc["result"][1] is None:
        raise ValueError(f"the count gave no read point: {doc['result'][2]}")
    return [s for s in doc["read_points"][str(doc["result"][1])] if s["passes"]]


def worse_end(yes: dict[str, float], auc: float) -> float:
    """The YES rate the K = 60 decision uses: the lower one of the two ends, or with no signal the higher one, because a YES is then false."""
    if set(yes) != set(ORDERS):
        raise ValueError(f"needs both ends: {', '.join(ORDERS)}")
    return (max if auc <= 0.5 else min)(yes.values())


def stop_before_gpu(yes: dict[str, dict[str, float]]) -> list[str]:
    """The noise settings in which even the better end says YES in under 80% of studies: any one stops everything until the lead has seen
    it. `yes`: {noise: {end: YES rate at a true 0.90}}, at K = 20, with the locked probe and the registered interval, for "even" and "uneven"."""
    if set(yes) != {"even", "uneven"} or any(set(v) != set(ORDERS) for v in yes.values()):
        raise ValueError("needs both ends under both approved noise settings")
    return [n for n in ("even", "uneven") if max(yes[n].values()) < STOP_BELOW - 1e-9]


def first_moves(rng: np.random.Generator, y: np.ndarray, sizes: list[int], order: str) -> np.ndarray:
    """Which first move each branch made. `sizes`: of the first sum(sizes) branches; any further ones are drawn (K = 60)."""
    sizes, once = list(sizes), sum(k == 1 for k in sizes) / sum(sizes)
    while sum(sizes) < y.size:
        if rng.random() < once:
            sizes.append(1)
        else:
            sizes[rng.choice(len(sizes), p=np.array(sizes) / sum(sizes))] += 1
    move = np.repeat(rng.permutation(len(sizes)), np.array(sizes))
    move = move[np.argsort(rng.permutation(len(sizes))[move], kind="stable")]
    out = np.empty(y.size, int)
    out[np.argsort(-y, kind="stable") if order == "pure" else rng.permutation(y.size)] = move
    return out


def best_direction(w: np.ndarray, var: np.ndarray) -> np.ndarray:
    v = w / var
    return v / np.linalg.norm(v)


def separation(auc: float, w: np.ndarray, var: np.ndarray, read: np.ndarray) -> float:
    """The signal size delta at which a probe along `read` has within-state AUC `auc`, for a signal along w."""
    return math.sqrt(2 * float(read @ (var * read))) * ND.inv_cdf(auc) / float(read @ w)


@dataclass
class Family:
    """One family's rows, state after state. `n` = N N', `nw` = N w, `nr` = N read, for the centred noise N; `c` = centred outcomes."""
    ys: list[np.ndarray]
    tasks: np.ndarray
    c: np.ndarray
    x: np.ndarray | None = None
    same: np.ndarray | None = None

    @property
    def y(self) -> np.ndarray:
        return np.concatenate(self.ys)

    @property
    def row_task(self) -> np.ndarray:
        return np.concatenate([np.full(y.size, t) for y, t in zip(self.ys, self.tasks)])


def _centre(x: np.ndarray, sizes: list[int]) -> np.ndarray:
    out, k = np.array(x, dtype=np.float32), 0
    for n in sizes:
        out[k:k + n] -= out[k:k + n].mean(axis=0)
        k += n
    return out


def draw_noise(seed: int, structure: list[dict], k: int, sd: np.ndarray, skip=lambda s: False, order: str = "pure") -> dict[str, Family]:
    """Outcomes and centred noise for both families. The first 20 branches are the same for every k at the same seed.
    States for which `skip` is true are drawn and then left out, so the others stay the same as without `skip`.
    `order`: one of ORDERS, or UNRELATED."""
    if order not in (*ORDERS, UNRELATED):
        raise ValueError(order)
    sd = sd.astype(np.float32)
    fams = {}
    for n_f, f in enumerate(FAMILIES):
        states = [s for s in structure if s["family"] == f]
        first, more = np.random.default_rng([seed, n_f, 0]), np.random.default_rng([seed, n_f, 1])
        moves, ys, xs, cs, same = np.random.default_rng([seed, n_f, 2]), [], [], [], []
        for s in states:
            y = np.r_[np.ones(s["yes"], int), np.zeros(s["no"], int)]
            x = first.standard_normal((y.size, sd.size), dtype=np.float32) * sd
            if k > 20:
                n = y.size
                valid = more.binomial(k - 20, more.beta(n + 0.5, s["lost"] + 0.5))
                y2 = (more.random(valid) < more.beta(s["yes"] + 0.5, s["no"] + 0.5)).astype(int)
                y, x = np.r_[y, y2], np.vstack([x, more.standard_normal((valid, sd.size), dtype=np.float32) * sd])
            says, twin_of = moves.permutation(y) if order == UNRELATED else y, np.arange(y.size)
            c = says - y.mean()
            if "prefix_sizes" in s:
                m = first_moves(moves, y, s["prefix_sizes"], "pure" if order == "pure" else "random")
                _, at, g = np.unique(m, return_index=True, return_inverse=True)
                x, c, twin_of = x[at][g], (np.bincount(g, says) / np.bincount(g))[g] - y.mean(), at[g]
            if not skip(s):
                same.append(twin_of + sum(map(len, ys)))
                ys.append(y), xs.append(x), cs.append(c)
        fams[f] = Family(ys, np.array([s["task_id"] for s in states if not skip(s)]), np.concatenate(cs),
                         _centre(np.vstack(xs), [y.size for y in ys]), np.concatenate(same) if any("prefix_sizes" in s for s in states) else None)
    return fams


def _eig(gram: np.ndarray, rank: int, same: np.ndarray | None = None):
    """Eigenpairs of a Gram matrix of `rank` (centring removes one dimension per state), zero ones left out. With fewer
    dimensions than rows more of them are zero, up to rounding; those are left out too. `same` (as in Family): the same result from
    the different rows alone, each weighted by how often it occurs."""
    if same is not None:
        _, at, g, n = np.unique(same, return_index=True, return_inverse=True, return_counts=True)
        root, rank = np.sqrt(n), min(rank, at.size)
        lam, v = np.linalg.eigh(gram[np.ix_(at, at)] * np.outer(root, root))
        lam, u = lam[-rank:], (v / root[:, None])[g][:, -rank:]
        real = lam > 1e-6 * lam[-1]                              # these Gram matrices were computed in single precision
        return lam[real], u[:, real]
    lam, u = np.linalg.eigh(gram)
    lam, u = lam[-rank:], u[:, -rank:]
    real = lam > 1e-12 * lam[-1]
    return lam[real], u[:, real]


def _wdom(eig, y: np.ndarray, tr: np.ndarray, te: np.ndarray, gammas, trace: np.ndarray, dim: int) -> list[np.ndarray]:
    """Whitened DoM fitted on rows `tr` only, for every gamma: branching_sim._dual_wdom without refactorising each fold.
    Solves (G_tr + r I) b = a from the full matrix: b = P_tt a - P_te (P_ee)^-1 P_et a, with P = (G + r I)^-1."""
    lam, u = eig
    n, a = tr.size, _dual_dom(y[tr])
    ua, out = u[tr].T @ a, []
    for g in gammas:
        r = g / (1 - g) * float(trace[tr].sum()) / dim
        d = 1 / (lam + r) - 1 / r
        b = u[tr] @ (d * ua) + a / r
        if te.size:
            p_ee = (u[te] * d) @ u[te].T + np.eye(te.size) / r
            b -= u[tr] @ (d * (u[te].T @ np.linalg.solve(p_ee, u[te] @ (d * ua))))
        out.append(b * n / (1 - g))
    return out


class _LR:
    """Balanced L2 logistic regression in the coordinates z = u sqrt(lam), z z' = G: the same optimum as in all 4,096
    dimensions. Folds start from the all-rows solution and use single precision, which changes the speed, not the optimum."""

    def __init__(self, eig, y: np.ndarray, c: float):
        self.z, self.y, self.c = (eig[1] * np.sqrt(eig[0])).astype(np.float32), y, c
        self.start = None
        self.start = self.fit(np.arange(y.size))

    def fit(self, tr: np.ndarray):
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(C=self.c, class_weight="balanced", max_iter=5000, warm_start=True)
        if self.start is not None:
            m.coef_, m.intercept_, m.classes_ = self.start[0].copy(), self.start[1].copy(), np.array([0, 1])
        m.fit(self.z[tr], self.y[tr])
        return m.coef_, m.intercept_


def fit_tuned(probe: str, gram: np.ndarray, fam: Family, dim: int):
    """(dual weights a, with direction X' a; the chosen parameter). Same result as branching_sim._fit_tuned."""
    if probe == "dom":
        return _dual_dom(fam.y), None
    return fit_scored(probe, gram, fam, dim)[:2]


def fit_scored(probe: str, gram: np.ndarray, fam: Family, dim: int, eig=None):
    """fit_tuned, and the leave-one-task-out AUC of the chosen parameter: what a choice between layers compares."""
    y, grid, every = fam.y, PROBE_GRIDS[probe], np.arange(fam.y.size)
    rank = y.size - len(fam.ys)
    eig, trace = eig if eig is not None or probe == "dom" else _eig(gram, rank, fam.same), np.diag(gram)
    lrs = [_LR(eig, y, c) for c in grid] if probe == "lr" else None
    wins, pairs, row_task = np.zeros(len(grid)), 0.0, fam.row_task
    for t in np.unique(fam.tasks):
        tr, te = np.flatnonzero(row_task != t), np.flatnonzero(row_task == t)
        ys_te = [v for v, k in zip(fam.ys, fam.tasks) if k == t]
        if probe == "dom":
            scores = [gram[np.ix_(te, tr)] @ _dual_dom(y[tr])]
        elif probe == "wdom":
            scores = [gram[np.ix_(te, tr)] @ b for b in _wdom(eig, y, tr, te, grid, trace, dim)]
        elif probe == "lr":
            scores = [m.z[te] @ m.fit(tr)[0].ravel() for m in lrs]
        else:
            g_tr = gram[np.ix_(tr, tr)]
            e = np.linalg.eigh(g_tr) if fam.same is None else _eig(g_tr, tr.size, fam.same[tr])
            scores = [gram[np.ix_(te, tr)] @ _dual_pcalr(g_tr, y[tr], c, eig=e) for c in grid]
        for g, s in enumerate(scores):
            w, p = _ws_parts(s, ys_te, 6 if probe == "lr" else 10)
            wins[g] += w.sum()
        pairs += p.sum()
    best = int(np.argmax(wins / pairs))
    auc = float(wins[best] / pairs)
    if probe == "dom":
        return _dual_dom(y), None, auc
    if probe == "wdom":
        return _wdom(eig, y, every, every[:0], [grid[best]], trace, dim)[0], grid[best], auc
    if probe == "lr":
        return eig[1] @ (lrs[best].start[0].ravel() / np.sqrt(eig[0])), grid[best], auc
    return _dual_pcalr(gram, y, grid[best]), grid[best], auc


def bootstrap_counts(groups: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, states): how often each state is drawn when whole groups (tasks, or single states) are resampled."""
    _, g = np.unique(groups, return_inverse=True)
    n = g.max() + 1
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot)[:, g].astype(float)


def outcome(parts: dict[str, tuple], boot: dict[str, np.ndarray], threshold: float = 0.60) -> dict:
    """Estimate, 95% CI and YES / NO / CAN'T TELL for each tested family and for both pooled (the registered test)."""
    out = {}
    for name, fs in (("A", "A"), ("B", "B"), ("pooled", "AB")):
        w, p = (sum(parts[f][i].sum() for f in fs) for i in (0, 1))
        reps = sum(boot[f] @ parts[f][0] for f in fs) / np.maximum(sum(boot[f] @ parts[f][1] for f in fs), 1e-9)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        out[name] = [round(float(w / p), 4), round(float(lo), 4), round(float(hi), 4), br.decide(w / p, (lo, hi), threshold, null=0.5)]
    return out


def study(seed: int, structure: list[dict], k: int, noise: str, aucs: tuple[float, ...], probes: tuple[str, ...],
          *, dim: int = 4096, n_boot: int = br.N_BOOT, skip=lambda s: False, order: str = "pure") -> dict:
    """One simulated study at each true AUC, all on the same noise: {auc: {probe: {"task": outcome, "state": outcome}}}."""
    if noise not in NOISES:
        raise ValueError(noise)
    sd = noise_sd(dim, "isotropic" if noise == "even" else "power")
    var = sd ** 2
    w = np.random.default_rng([seed, 9]).standard_normal(dim)
    w /= np.linalg.norm(w)
    read = best_direction(w, var) if noise == "uneven, best" else w
    fams = draw_noise(seed, structure, k, sd, skip, order)
    a, b = fams["A"], fams["B"]
    noise_gram = {f: (v.x @ v.x.T).astype(np.float64) for f, v in fams.items()}
    noise_cross = (b.x @ a.x.T).astype(np.float64)
    nw, nr = ({f: (v.x @ d.astype(np.float32)).astype(np.float64) for f, v in fams.items()} for d in (w, read))
    if a.same is not None:                                           # single precision gives identical rows other last digits
        noise_gram, noise_cross = {f: noise_gram[f][np.ix_(v.same, v.same)] for f, v in fams.items()}, noise_cross[np.ix_(b.same, a.same)]
        nw, nr = ({f: v[fams[f].same] for f, v in n.items()} for n in (nw, nr))
    a.x = b.x = None
    rng = np.random.default_rng([seed, 8])
    boots = {"task": {f: bootstrap_counts(v.tasks, n_boot, rng) for f, v in fams.items()},
             "state": {f: bootstrap_counts(np.arange(len(v.ys)), n_boot, rng) for f, v in fams.items()}}
    out = {}
    for auc in aucs:
        d = separation(auc, w, var, read)
        plant = lambda left, l, r: left + d * (np.outer(nw[l], fams[r].c) + np.outer(fams[l].c, nw[r])) + d * d * np.outer(fams[l].c, fams[r].c)  # noqa: E731, E741
        cross = plant(noise_cross, "B", "A")
        gram = {f: plant(noise_gram[f], f, f) for f in FAMILIES} if set(probes) - {"oracle"} else {}
        out[auc] = {}
        for probe in probes:
            if probe == "oracle":
                score = {f: nr[f] + d * float(read @ w) * fams[f].c for f in FAMILIES}
            else:
                on_a, on_b = (fit_tuned(probe, gram[f], fams[f], dim)[0] for f in FAMILIES)
                score = {"B": cross @ on_a, "A": cross.T @ on_b}
            parts = {f: _ws_parts(score[f], fams[f].ys) for f in FAMILIES}
            out[auc][probe] = {b_: outcome(parts, boots[b_]) for b_ in boots}
    return out
