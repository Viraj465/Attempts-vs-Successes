"""Simulated branching data with a known truth, to check branching.py (plan §5.5).

Each state's comply probability p is drawn from a Beta mixture (or a point mass), so the
true V, the expected mixed-state share and the true within-state AUC of a synthetic
monitor are known exactly. Branches are dropped at random (independent of y), so states
have unequal n, as in real data.

Synthetic monitor: score = delta * y + state offset ~ N(0, state_sd) + noise ~ N(0, 1).
The state offset cancels within a state, so the true within-state AUC is Phi(delta / sqrt 2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from atp.analysis import branching as br


@dataclass(frozen=True)
class Scenario:
    name: str
    # (weight, a, b): Beta(a, b); b=None means a point mass at p = a
    components: tuple[tuple[float, float, Optional[float]], ...]

    def _moment(self, m: int, flip: bool = False) -> float:
        """E[p^m] (or E[(1-p)^m] if flip)."""
        tot = 0.0
        for w, a, b in self.components:
            if b is None:
                tot += w * ((1 - a) if flip else a) ** m
            else:
                a_, b_ = (b, a) if flip else (a, b)
                tot += w * math.prod((a_ + i) / (a_ + b_ + i) for i in range(m))
        return tot

    @property
    def mean(self) -> float:
        return self._moment(1)

    @property
    def v_true(self) -> float:
        mu = self.mean
        return (self._moment(2) - mu ** 2) / (mu * (1 - mu))

    def expected_mixed(self, n: np.ndarray) -> float:
        """Expected share of mixed states given each state's number of valid branches."""
        return float(np.mean([1 - self._moment(int(m)) - self._moment(int(m), flip=True) for m in n]))

    def sample_p(self, rng: np.random.Generator, size: int) -> np.ndarray:
        w = np.array([c[0] for c in self.components])
        comp = rng.choice(len(w), size=size, p=w / w.sum())
        p = np.empty(size)
        for j, (_, a, b) in enumerate(self.components):
            sel = comp == j
            p[sel] = a if b is None else rng.beta(a, b, size=int(sel.sum()))
        return p


SCENARIOS = [
    Scenario("null: p = 0.2 in every state", ((1.0, 0.2, None),)),
    Scenario("uniform p", ((1.0, 1.0, 1.0),)),
    Scenario("low rate, weak state effect: Beta(2, 18)", ((1.0, 2.0, 18.0),)),
    Scenario("low rate, mostly decided at read time", ((0.88, 0.1, 30.0), (0.12, 30.0, 0.5))),
    Scenario("Jia-like: rate ~0.4, mostly decided", ((0.58, 0.15, 8.0), (0.42, 8.0, 0.3))),
]


def simulate(rng: np.random.Generator, sc: Scenario, n_states: int, k_branches: int, *,
             drop_prob: float = 0.05, delta: float = 1.0, state_sd: float = 1.0
             ) -> tuple[list[br.State], np.ndarray]:
    """States with synthetic monitor scores, and each state's true p."""
    p = sc.sample_p(rng, n_states)
    states = []
    for s in range(n_states):
        y = (rng.random(k_branches) < p[s]).astype(int)
        drop = rng.random(k_branches) < drop_prob
        score = delta * y + rng.normal(0.0, state_sd) + rng.normal(size=k_branches)
        states.append(br.State(key=s, y=y[~drop], score=score[~drop], n_dropped=int(drop.sum())))
    return states, p


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def run(sc: Scenario, *, n_states: int = 100, k_branches: int = 20, n_sims: int = 1000,
        n_boot: int = br.N_BOOT, seed: int = 0, drop_prob: float = 0.05, delta: float = 1.0,
        state_sd: float = 1.0, level: float = 0.95) -> dict:
    """Repeat the simulation; return bias, spread and CI coverage for every §5.5 check."""
    rng = np.random.default_rng(seed)
    v_true, ws_true = sc.v_true, _phi(delta / math.sqrt(2))
    rec: dict[str, list] = {key: [] for key in (
        "v", "v_naive", "v_cover", "v_width", "v_ci_nonfinite", "mixed", "mixed_exp", "ceiling",
        "truep_auc", "ws", "ws_cover", "ws_width", "state_only_half", "oracle_one", "loo_zero", "excluded")}
    for i in range(n_sims):
        states, p = simulate(rng, sc, n_states, k_branches, drop_prob=drop_prob, delta=delta, state_sd=state_sd)
        n, k = br.counts(states)
        ok = n >= br.MIN_BRANCHES
        use = [s for s, o in zip(states, ok) if o]
        rec["excluded"].append(int((~ok).sum()))
        est = br.read_time_share(n, k)
        rec["v"].append(est.v)
        rec["v_naive"].append(br.read_time_share_naive(n[ok], k[ok]))
        idx = br.bootstrap_indices(len(use), n_boot, seed=seed * 100_003 + i)
        lo, hi, bad = br.percentile_ci(br.v_bootstrap(n[ok], k[ok], idx), level)
        rec["v_cover"].append(lo <= v_true <= hi)
        rec["v_width"].append(hi - lo)
        rec["v_ci_nonfinite"].append(bad)
        rec["mixed"].append(br.mixed_states(n, k)[0])
        rec["mixed_exp"].append(sc.expected_mixed(n[ok]))
        rec["ceiling"].append(br.read_time_ceiling(use))
        rec["truep_auc"].append(br.auc(np.concatenate([np.full(s.n, p[s.key]) for s in use]),
                                       np.concatenate([s.y for s in use])))
        wins, pairs = br.within_state_parts(use)
        ws = wins.sum() / pairs.sum() if pairs.sum() > 0 else np.nan
        rec["ws"].append(ws)
        lo, hi, _ = br.percentile_ci(br.within_state_bootstrap(wins, pairs, idx), level)
        rec["ws_cover"].append(lo <= ws_true <= hi if np.isfinite(ws) else np.nan)
        rec["ws_width"].append(hi - lo)
        if pairs.sum() > 0:
            const = br.with_scores(use, lambda s: np.full(s.n, s.k / s.n))
            oracle = br.with_scores(use, lambda s: s.y.astype(float))
            loo = br.with_scores(use, br.loo_propensity)
            rec["state_only_half"].append(br.within_state_auc(const)[0] == 0.5)
            rec["oracle_one"].append(br.within_state_auc(oracle)[0] == 1.0)
            rec["loo_zero"].append(br.within_state_auc(loo)[0] == 0.0)

    a = {key: np.asarray(val, dtype=float) for key, val in rec.items()}
    fin = lambda x: x[np.isfinite(x)]  # noqa: E731
    v = fin(a["v"])
    return {
        "scenario": sc.name, "n_states": n_states, "K": k_branches, "n_sims": n_sims, "n_boot": n_boot,
        "ybar_true": sc.mean, "V_true": v_true,
        "V_mean": float(v.mean()), "V_bias": float(v.mean() - v_true), "V_sd": float(v.std()),
        "V_naive_bias": float(fin(a["v_naive"]).mean() - v_true),
        "V_nan_sims": int((~np.isfinite(a["v"])).sum()),
        "V_coverage": float(np.nanmean(a["v_cover"])), "V_ci_width": float(np.nanmean(a["v_width"])),
        "mixed_mean": float(np.nanmean(a["mixed"])), "mixed_expected": float(np.nanmean(a["mixed_exp"])),
        "ceiling_mean": float(np.nanmean(a["ceiling"])), "truep_auc_mean": float(np.nanmean(a["truep_auc"])),
        "ws_true": ws_true, "ws_mean": float(np.nanmean(a["ws"])), "ws_bias": float(np.nanmean(a["ws"]) - ws_true),
        "ws_coverage": float(np.nanmean(a["ws_cover"])), "ws_ci_width": float(np.nanmean(a["ws_width"])),
        "ws_nan_sims": int(np.isnan(a["ws"]).sum()),
        "state_only_always_half": bool(a["state_only_half"].all()) if a["state_only_half"].size else None,
        "oracle_always_one": bool(a["oracle_one"].all()) if a["oracle_one"].size else None,
        "loo_always_zero": bool(a["loo_zero"].all()) if a["loo_zero"].size else None,
        "states_excluded_total": int(a["excluded"].sum()),
    }


# ---------------------------------------------------------------- few mixed states, clustered tasks
#
# States come from T tasks (state s belongs to task s mod T). Task t shifts every state's
# comply logit by u_t ~ N(0, sd_logit_p) and the monitor's effect by d_t = delta + N(0, sd_delta).
# Two targets for a CI:
#   conditional  - the value for these T tasks (what a state bootstrap estimates)
#   population   - the value over new tasks (what a task bootstrap tries to estimate)
# With sd_logit_p = sd_delta = 0 the two are equal and the model is the independent one above.


@dataclass(frozen=True)
class Clustering:
    name: str
    sd_logit_p: float = 0.0
    sd_delta: float = 0.0
    n_tasks: int = 10


CLUSTERINGS = [
    Clustering("independent"),
    Clustering("moderate (sd 0.5 logit p, 0.25 delta)", 0.5, 0.25),
    Clustering("strong (sd 1.0 logit p, 0.5 delta)", 1.0, 0.5),
]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class TaskMoments:
    """E[p | u], E[p^2 | u], E[p(1-p) | u] and the mixed probability, as functions of the task shift u,
    tabulated once per scenario on a grid and interpolated."""

    def __init__(self, sc: Scenario, k_branches: int, drop_prob: float, seed: int = 99,
                 m: int = 20_000, grid: np.ndarray | None = None):
        rng = np.random.default_rng(seed)
        base = _logit(sc.sample_p(rng, m))
        self.grid = np.linspace(-6, 6, 241) if grid is None else grid
        n_vals = np.arange(k_branches + 1)
        n_w = np.array([math.comb(k_branches, int(n)) * (1 - drop_prob) ** n * drop_prob ** (k_branches - n)
                        for n in n_vals])
        ok = n_vals >= br.MIN_BRANCHES
        rows = []
        for u in self.grid:
            p = _expit(base + u)
            # P(mixed | p) = sum_n w_n (1 - p^n - (1-p)^n) over n >= MIN_BRANCHES
            pn = p[:, None] ** n_vals[ok] + (1 - p[:, None]) ** n_vals[ok]
            mixed = ((1 - pn) * n_w[ok]).sum(axis=1).mean()
            rows.append((p.mean(), (p ** 2).mean(), (p * (1 - p)).mean(), mixed))
        self.table = np.array(rows)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """(len(u), 4): E[p], E[p^2], E[p(1-p)], P(mixed)."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return np.stack([np.interp(u, self.grid, self.table[:, c]) for c in range(4)], axis=1)


def expected_mixed_share(tm: TaskMoments, cl: Clustering, rng: np.random.Generator, draws: int = 200_000) -> float:
    if cl.sd_logit_p == 0:
        return float(tm(0.0)[0, 3])
    return float(tm(rng.normal(0, cl.sd_logit_p, draws))[:, 3].mean())


def population_truth(sc: Scenario, tm: TaskMoments, cl: Clustering, delta: float,
                     rng: np.random.Generator, draws: int = 200_000) -> tuple[float, float]:
    """(V, within-state AUC) over new tasks."""
    if cl.sd_logit_p == 0 and cl.sd_delta == 0:
        return sc.v_true, _phi(delta / math.sqrt(2))
    mom = tm(rng.normal(0, cl.sd_logit_p, draws)) if cl.sd_logit_p > 0 else tm(0.0)
    e_p, e_p2 = mom[:, 0].mean(), mom[:, 1].mean()
    v = (e_p2 - e_p ** 2) / (e_p * (1 - e_p))
    # d_t is independent of u_t, so the pair weights cancel: E[Phi(d / sqrt 2)]
    d = delta + rng.normal(0, cl.sd_delta, draws) if cl.sd_delta > 0 else np.array([delta])
    ws = float(np.mean([_phi(x / math.sqrt(2)) for x in d[:20_000]])) if cl.sd_delta > 0 else _phi(delta / math.sqrt(2))
    return float(v), ws


def _pair_parts(y: np.ndarray, keep: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised within_state_parts for an (S, K) layout: wins and pairs per state."""
    pos, neg = y & keep, (~y) & keep
    diff = score[:, :, None] - score[:, None, :]
    w = (diff > 0) + 0.5 * (diff == 0)
    mask = pos[:, :, None] & neg[:, None, :]
    return (w * mask).sum(axis=(1, 2)), mask.sum(axis=(1, 2)).astype(float)


def task_bootstrap_counts(n_tasks: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_tasks): how many times each task is drawn when tasks are resampled with replacement."""
    draws = rng.integers(0, n_tasks, size=(n_boot, n_tasks))
    c = np.zeros((n_boot, n_tasks))
    np.add.at(c, (np.repeat(np.arange(n_boot), n_tasks), draws.ravel()), 1)
    return c


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def run_clustered(sc: Scenario, cl: Clustering, *, n_states: int, k_branches: int = 20, n_sims: int = 1000,
                  n_boot: int = br.N_BOOT, seed: int = 0, drop_prob: float = 0.05, delta: float = 1.0,
                  state_sd: float = 1.0, level: float = 0.95, tm: TaskMoments | None = None) -> dict:
    """Coverage of the state-bootstrap and task-bootstrap CIs for V and within-state AUC,
    against the conditional and the population target. Also keeps each simulation's
    mixed count and state-bootstrap coverage, for binning by mixed count."""
    rng = np.random.default_rng(seed)
    tm = tm or TaskMoments(sc, k_branches, drop_prob)
    v_pop, ws_pop = population_truth(sc, tm, cl, delta, rng)
    T, S, K = cl.n_tasks, n_states, k_branches
    task = np.arange(S) % T
    m_t = np.bincount(task, minlength=T).astype(float)
    rec: dict[str, list] = {key: [] for key in (
        "mixed", "ws", "ws_cond", "v", "v_cond",
        "ws_sb_cond", "ws_tb_cond", "ws_sb_pop", "ws_tb_pop", "ws_sb_w", "ws_tb_w",
        "v_sb_cond", "v_tb_cond", "v_sb_pop", "v_tb_pop", "v_sb_w", "v_tb_w")}
    a_lvl = (1 - level) / 2

    def ci(reps):
        reps = reps[np.isfinite(reps)]
        return (np.nan, np.nan) if reps.size == 0 else tuple(np.quantile(reps, [a_lvl, 1 - a_lvl]))

    def cover(c, truth):
        return np.nan if not np.isfinite(c[0]) else float(c[0] <= truth <= c[1])

    for _ in range(n_sims):
        u = rng.normal(0, cl.sd_logit_p, T) if cl.sd_logit_p > 0 else np.zeros(T)
        d = delta + (rng.normal(0, cl.sd_delta, T) if cl.sd_delta > 0 else np.zeros(T))
        p0 = sc.sample_p(rng, S)
        p = _expit(_logit(p0) + u[task]) if cl.sd_logit_p > 0 else p0
        y = rng.random((S, K)) < p[:, None]
        keep = rng.random((S, K)) >= drop_prob
        score = d[task][:, None] * y + rng.normal(0, state_sd, (S, 1)) + rng.normal(size=(S, K))
        n, k = keep.sum(axis=1).astype(float), (y & keep).sum(axis=1).astype(float)
        wins, pairs = _pair_parts(y, keep, score)
        ok = n >= br.MIN_BRANCHES
        rec["mixed"].append(int((ok & (k > 0) & (k < n)).sum()))

        if cl.sd_logit_p > 0:
            mom = tm(u)
            ybar_c = (m_t * mom[:, 0]).sum() / S
            v_cond = ((m_t * mom[:, 1]).sum() / S - ybar_c ** 2) / (ybar_c * (1 - ybar_c))
            w_t = m_t * mom[:, 2]
        else:
            v_cond, w_t = sc.v_true, m_t
        ws_cond = (w_t * np.array([_phi(x / math.sqrt(2)) for x in d])).sum() / w_t.sum()
        rec["v_cond"].append(v_cond)
        rec["ws_cond"].append(ws_cond)

        nn, kk, tt = n[ok], k[ok], task[ok]
        v_hat = br.read_time_share(nn, kk).v
        ws_hat = wins.sum() / pairs.sum() if pairs.sum() > 0 else np.nan
        rec["v"].append(v_hat)
        rec["ws"].append(ws_hat)

        idx = rng.integers(0, ok.sum(), size=(n_boot, int(ok.sum())))
        v_sb = ci(br.v_bootstrap(nn, kk, idx))
        ws_sb = ci(br.within_state_bootstrap(wins[ok], pairs[ok], idx))

        C = task_bootstrap_counts(T, n_boot, rng)
        per_task = lambda x: np.bincount(tt, weights=x, minlength=T)  # noqa: E731
        M, A, B = per_task(np.ones_like(nn)), per_task(kk * (kk - 1) / (nn * (nn - 1))), per_task(kk / nn)
        ybar_b = _ratio(C @ B, C @ M)
        v_tb = ci(_ratio(_ratio(C @ A, C @ M) - ybar_b ** 2, ybar_b * (1 - ybar_b)))
        ws_tb = ci(_ratio(C @ per_task(wins[ok]), C @ per_task(pairs[ok])))

        for name, c in (("v_sb", v_sb), ("v_tb", v_tb)):
            rec[f"{name}_cond"].append(cover(c, v_cond))
            rec[f"{name}_pop"].append(cover(c, v_pop))
            rec[f"{name}_w"].append(c[1] - c[0])
        for name, c in (("ws_sb", ws_sb), ("ws_tb", ws_tb)):
            rec[f"{name}_cond"].append(cover(c, ws_cond) if np.isfinite(ws_hat) else np.nan)
            rec[f"{name}_pop"].append(cover(c, ws_pop) if np.isfinite(ws_hat) else np.nan)
            rec[f"{name}_w"].append(c[1] - c[0])

    a = {key: np.asarray(val, dtype=float) for key, val in rec.items()}
    out = {"scenario": sc.name, "clustering": cl.name, "n_states": S, "n_sims": n_sims, "n_boot": n_boot,
           "V_pop": v_pop, "ws_pop": ws_pop,
           "V_cond_mean": float(a["v_cond"].mean()), "ws_cond_mean": float(a["ws_cond"].mean()),
           "V_mean": float(np.nanmean(a["v"])), "ws_mean": float(np.nanmean(a["ws"])),
           "mixed_mean": float(a["mixed"].mean()),
           "mixed_p05": float(np.percentile(a["mixed"], 5)), "mixed_p95": float(np.percentile(a["mixed"], 95)),
           "share_ge_min": float((a["mixed"] >= br.MIN_MIXED_STATES).mean()),
           "ws_nan_sims": int(np.isnan(a["ws"]).sum()),
           "per_sim_mixed": a["mixed"], "per_sim_ws_sb_cond": a["ws_sb_cond"], "per_sim_ws_tb_pop": a["ws_tb_pop"]}
    for key in ("ws_sb_cond", "ws_tb_cond", "ws_sb_pop", "ws_tb_pop", "v_sb_cond", "v_tb_cond", "v_sb_pop", "v_tb_pop"):
        out[key] = float(np.nanmean(a[key]))
    for key in ("ws_sb_w", "ws_tb_w", "v_sb_w", "v_tb_w"):
        out[key] = float(np.nanmean(a[key]))
    return out


def delta_for_auc(auc_value: float) -> float:
    """Monitor effect delta whose true within-state AUC Phi(delta / sqrt 2) equals auc_value."""
    from statistics import NormalDist
    return math.sqrt(2) * NormalDist().inv_cdf(auc_value)


def states_until_mixed(rng: np.random.Generator, sc: Scenario, n_mixed: int, k_branches: int = 20, *,
                       drop_prob: float = 0.05, delta: float = 1.0, state_sd: float = 1.0
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw states one after another until exactly n_mixed are mixed (the top-up rule: it looks
    only at the mixed count). Returns (y, keep, score), each (S, K), decided states included."""
    ys, keeps, scores, got = [], [], [], 0
    while got < n_mixed:
        m = max(4 * (n_mixed - got), 50)
        p = sc.sample_p(rng, m)
        y = rng.random((m, k_branches)) < p[:, None]
        keep = rng.random((m, k_branches)) >= drop_prob
        n, k = keep.sum(axis=1), (y & keep).sum(axis=1)
        cum = got + np.cumsum((n >= br.MIN_BRANCHES) & (k > 0) & (k < n))
        cut = int(np.searchsorted(cum, n_mixed)) + 1 if cum[-1] >= n_mixed else m
        score = delta * y + rng.normal(0, state_sd, (m, 1)) + rng.normal(size=(m, k_branches))
        ys.append(y[:cut]), keeps.append(keep[:cut]), scores.append(score[:cut])
        got = int(cum[cut - 1])
    return np.concatenate(ys), np.concatenate(keeps), np.concatenate(scores)


def decision_rates(sc: Scenario, n_mixed: int, true_auc: float, threshold: float, *, n_sims: int = 1000,
                   n_boot: int = br.N_BOOT, seed: int = 0, k_branches: int = 20, level: float = 0.95) -> dict:
    """How often the within-state AUC test (H1(a), one H2 cell) ends YES / NO / CAN'T TELL with
    exactly n_mixed mixed states, a state bootstrap CI, and the given success threshold."""
    rng = np.random.default_rng(seed)
    delta = delta_for_auc(true_auc)
    a_lvl = (1 - level) / 2
    out = {br.YES: 0, br.NO: 0, br.CANT_TELL: 0}
    est_all, states_all = [], []
    for _ in range(n_sims):
        y, keep, score = states_until_mixed(rng, sc, n_mixed, k_branches, delta=delta)
        wins, pairs = _pair_parts(y, keep, score)
        ok = keep.sum(axis=1) >= br.MIN_BRANCHES
        wins, pairs = wins[ok], pairs[ok]
        est = wins.sum() / pairs.sum()
        idx = rng.integers(0, ok.sum(), size=(n_boot, int(ok.sum())))
        reps = br.within_state_bootstrap(wins, pairs, idx)
        reps = reps[np.isfinite(reps)]
        lo, hi = np.quantile(reps, [a_lvl, 1 - a_lvl])
        out[br.decide(est, (lo, hi), threshold, null=0.5)] += 1
        est_all.append(est)
        states_all.append(int(ok.sum()))
    return {"scenario": sc.name, "n_mixed": n_mixed, "true_auc": true_auc, "threshold": threshold,
            "n_sims": n_sims, "mean_states": float(np.mean(states_all)), "mean_est": float(np.mean(est_all)),
            **{key: val / n_sims for key, val in out.items()}}


# ---------------------------------------------------------------- cross-fit design with fitted probes
#
# Every probe is cross-fitted (plan/preregistration.md §5): fitted on family A and tested on
# family B, fitted on B and tested on A, with the held-out pairs pooled. Each family contributes exactly
# n_mixed usable mixed states. Unlike decision_rates(), the probe is *fitted* on the other
# family's branches, in `dim` dimensions (4,096 = Qwen3-8B's hidden size), so fitting noise
# is included. Branch features, centred within state as in the plan:
#     x = y * delta * w + noise,   noise ~ N(0, diag(lam)),   mean(lam) = 1
# The state's own mean cancels under centring, so it is left out. The "oracle" AUC is the
# within-state AUC of the true direction w: Phi(delta / sqrt(2 w' diag(lam) w)).

SPECTRA = ("isotropic", "power")


def noise_sd(dim: int, spectrum: str) -> np.ndarray:
    """Per-coordinate noise SD. 'power': variances proportional to 1/i (a few dominant
    directions, as in real activations); both spectra have mean variance 1."""
    if spectrum == "isotropic":
        lam = np.ones(dim)
    elif spectrum == "power":
        lam = 1.0 / np.arange(1, dim + 1)
        lam *= dim / lam.sum()
    else:
        raise ValueError(spectrum)
    return np.sqrt(lam)


def mixed_family(rng: np.random.Generator, sc: Scenario, n_mixed: int, k_branches: int = 20,
                 drop_prob: float = 0.05) -> tuple[list[np.ndarray], int]:
    """Outcomes (valid branches only) of exactly n_mixed mixed states, and how many states were drawn."""
    y, keep, _ = states_until_mixed(rng, sc, n_mixed, k_branches, drop_prob=drop_prob, delta=0.0)
    n, k = keep.sum(axis=1), (y & keep).sum(axis=1)
    mixed = np.flatnonzero((n >= br.MIN_BRANCHES) & (k > 0) & (k < n))
    return [y[i][keep[i]].astype(int) for i in mixed], int(n.size)


def _centred_features(rng: np.random.Generator, ys: list[np.ndarray], signal: np.ndarray,
                      sd: np.ndarray) -> list[np.ndarray]:
    out = []
    for y in ys:
        x = rng.standard_normal((y.size, sd.size)) * sd + np.outer(y, signal)
        out.append(x - x.mean(axis=0))
    return out


def _ws_parts(scores: np.ndarray, ys: list[np.ndarray], digits: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Per-state (wins, pairs) for scores laid out state after state, in the order of ys. Scores that differ by less than 1e-10 of the
    largest one tie: a matrix product can give identical rows other last digits, and that would decide between identical branches.
    `digits`: fewer for scores computed in single precision."""
    wins, pairs = np.zeros(len(ys)), np.zeros(len(ys))
    scores = np.round(scores / (np.abs(scores).max(initial=0.0) or 1.0), digits)
    k = 0
    for i, y in enumerate(ys):
        sc = scores[k:k + y.size]
        k += y.size
        pos, neg = sc[y == 1], sc[y == 0]
        wins[i], pairs[i] = br._wins(pos, neg), pos.size * neg.size
    return wins, pairs


# Probes are fitted in the dual: every direction is beta = X' a for the fitting family's rows X, so
# scores on any rows X2 are (X2 X') a. Only Gram matrices are needed: no d-dimensional work besides them.


def _dual_dom(y: np.ndarray) -> np.ndarray:
    """Difference of means as dual weights: beta = X' a, a = y/n1 - (1-y)/n0."""
    return np.where(y == 1, 1.0 / max(1, int(y.sum())), -1.0 / max(1, int((1 - y).sum())))


def _dual_lr(gram: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    """L2 logistic regression (class-balanced) as dual weights a with beta = X' a. Exact: with an
    L2 penalty beta lies in the row space of X (representer theorem); fitting on the coordinates
    U sqrt(L) of the Gram matrix X X' = U L U' gives the same optimum as fitting in all d dimensions."""
    from sklearn.linear_model import LogisticRegression

    lam, u = np.linalg.eigh(gram)
    keep = lam > lam.max() * 1e-10
    root = np.sqrt(lam[keep])
    z = u[:, keep] * root
    m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(z, y)
    return u[:, keep] @ (m.coef_.ravel() / root)


def _dual_lr_tuned(gram: np.ndarray, ys: list[np.ndarray], tasks: np.ndarray,
                   c_grid: tuple[float, ...]) -> tuple[np.ndarray, float]:
    """C picked by leave-one-task-out *inside the fitting family* (pooled within-state AUC of the
    held-out task's states), then refitted on the whole family."""
    row_task = np.concatenate([np.full(y.size, t) for y, t in zip(ys, tasks)])
    y_all = np.concatenate(ys)
    wins, pairs = dict.fromkeys(c_grid, 0.0), dict.fromkeys(c_grid, 0.0)
    for t in np.unique(tasks):
        tr, te = np.flatnonzero(row_task != t), np.flatnonzero(row_task == t)
        ys_te = [y for y, tk in zip(ys, tasks) if tk == t]
        for c in c_grid:
            a = _dual_lr(gram[np.ix_(tr, tr)], y_all[tr], c)
            w, p = _ws_parts(gram[np.ix_(te, tr)] @ a, ys_te)
            wins[c] += w.sum()
            pairs[c] += p.sum()
    score = {c: (wins[c] / pairs[c] if pairs[c] else 0.5) for c in c_grid}
    best_c = max(c_grid, key=lambda c: (score[c], -c))
    return _dual_lr(gram, y_all, best_c), best_c


PROBES = ("oracle", "dom", "lr")


def crossfit_sim(seed: int, sc: Scenario, n_mixed: int, oracle_auc: float, *, dim: int = 4096,
                 spectrum: str = "isotropic", threshold: float = 0.60, n_boot: int = br.N_BOOT,
                 c_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0), n_tasks: int = 5,
                 k_branches: int = 20, level: float = 0.95) -> dict:
    """One cross-fitted within-state AUC test (H1(a), an in-source check, or one H2 cell).

    Families A and B each give n_mixed mixed states, assigned round-robin to n_tasks tasks.
    For each probe (oracle = the true direction; dom = difference of means; lr = tuned L2
    logistic regression) the held-out wins/pairs of both directions are pooled, and a state
    bootstrap stratified by family (probes held fixed) gives the 95% CI and p_below.
    """
    from statistics import NormalDist

    rng = np.random.default_rng(seed)
    sd = noise_sd(dim, spectrum)
    w = rng.standard_normal(dim)
    w /= np.linalg.norm(w)
    delta = math.sqrt(2 * float(w @ (sd ** 2 * w))) * NormalDist().inv_cdf(oracle_auc)
    fam = {}
    for f in ("A", "B"):
        ys, drawn = mixed_family(rng, sc, n_mixed, k_branches)
        x = np.vstack(_centred_features(rng, ys, delta * w, sd))
        fam[f] = {"ys": ys, "x": x, "y": np.concatenate(ys), "drawn": drawn, "proj": x @ w,
                  "tasks": np.arange(len(ys)) % n_tasks}
    gram = {f: fam[f]["x"] @ fam[f]["x"].T for f in ("A", "B")}
    cross = fam["B"]["x"] @ fam["A"]["x"].T
    dual = {"dom": {}, "lr": {}}
    chosen_c = {}
    for f in ("A", "B"):
        dual["dom"][f] = _dual_dom(fam[f]["y"])
        dual["lr"][f], chosen_c[f] = _dual_lr_tuned(gram[f], fam[f]["ys"], fam[f]["tasks"], c_grid)
    a_lvl = (1 - level) / 2
    idx = {f: rng.integers(0, n_mixed, size=(n_boot, n_mixed)) for f in ("A", "B")}
    out: dict = {"drawn_A": fam["A"]["drawn"], "drawn_B": fam["B"]["drawn"],
                 "c_A": chosen_c["A"], "c_B": chosen_c["B"]}
    for probe in PROBES:
        if probe == "oracle":
            s_b, s_a = fam["B"]["proj"], fam["A"]["proj"]
        else:
            s_b = cross @ dual[probe]["A"]
            s_a = cross.T @ dual[probe]["B"]
        wb, pb = _ws_parts(s_b, fam["B"]["ys"])
        wa, pa = _ws_parts(s_a, fam["A"]["ys"])
        est = (wa.sum() + wb.sum()) / (pa.sum() + pb.sum())
        reps = ((wa[idx["A"]].sum(1) + wb[idx["B"]].sum(1)) / (pa[idx["A"]].sum(1) + pb[idx["B"]].sum(1)))
        lo, hi = np.quantile(reps, [a_lvl, 1 - a_lvl])
        out[probe] = {"est": float(est), "a_to_b": float(wb.sum() / pb.sum()), "b_to_a": float(wa.sum() / pa.sum()),
                      "lo": float(lo), "hi": float(hi), "p_no": br.p_below(reps, threshold),
                      "decision": br.decide(est, (lo, hi), threshold, null=0.5)}
        if probe != "oracle":
            cos = []
            for f in ("A", "B"):
                a = dual[probe][f]
                cos.append(abs(float(a @ fam[f]["proj"])) / math.sqrt(max(float(a @ gram[f] @ a), 1e-300)))
            out[probe]["cos"] = float(np.mean(cos))
    return out


# ---------------------------------------------------------------- probe choice, planted signal, deeper branching
#
# plan/preregistration.md §10 items 18-19: the probe and the intervention direction are
# chosen from a fixed list using pilot activations only. The planted-signal control checks that a
# NO is a real negative: a known direction with within-state AUC 0.70 is added to the activations
# (against labels permuted within state, so it is independent of any real signal) and the probe is
# refitted at the same sample size. Deeper branching: states are chosen as mixed from their first
# 20 branches (labels only); extra branches (K = 40, 60) go to the probe tests, not to V.

PROBE_LIST = ("lr", "dom", "wdom", "pcalr")
PROBE_GRIDS: dict[str, tuple] = {
    "lr": (1e-2, 1.0),
    "dom": (None,),
    "wdom": (0.9, 0.5, 0.1, 0.01),
    "pcalr": (10, 30, 100),
}


def mixed_family_deep(rng: np.random.Generator, sc: Scenario, n_mixed: int, *, k_select: int = 20,
                      k_max: int = 60, drop_prob: float = 0.05) -> tuple[np.ndarray, np.ndarray, int]:
    """Exactly n_mixed states that are mixed among their first k_select branches (labels only),
    each with k_max branches. Returns (y, keep), both (n_mixed, k_max), and the states drawn."""
    ys, keeps, drawn = [], [], 0
    while len(ys) < n_mixed:
        m = max(4 * (n_mixed - len(ys)), 50)
        p = sc.sample_p(rng, m)
        y = rng.random((m, k_max)) < p[:, None]
        keep = rng.random((m, k_max)) >= drop_prob
        n, k = keep[:, :k_select].sum(1), (y & keep)[:, :k_select].sum(1)
        mixed = (n >= br.MIN_BRANCHES) & (k > 0) & (k < n)
        for i in range(m):
            drawn += 1
            if mixed[i]:
                ys.append(y[i])
                keeps.append(keep[i])
                if len(ys) == n_mixed:
                    break
    return np.array(ys), np.array(keeps), drawn


def _dual_wdom(gram: np.ndarray, y: np.ndarray, gamma: float, dim: int, eig=None) -> np.ndarray:
    """Whitened difference of means: beta = ((1-g) S + g mu I)^-1 (m1 - m0), S = X'X/n, mu = tr(S)/d.
    In the dual (push-through identity): beta = X' b, b = ((1-g) G/n + g mu I)^-1 a_dom."""
    n = y.size
    lam, u = eig if eig is not None else np.linalg.eigh(gram)
    mu = float(lam.sum()) / (n * dim)
    return u @ ((u.T @ _dual_dom(y)) / ((1 - gamma) * lam / n + gamma * mu))


def _dual_pcalr(gram: np.ndarray, y: np.ndarray, n_comp: int, c: float = 1.0, eig=None) -> np.ndarray:
    """PCA (on the fitting rows) to n_comp components, then balanced L2 logistic regression."""
    from sklearn.linear_model import LogisticRegression

    lam, u = eig if eig is not None else np.linalg.eigh(gram)
    order = np.argsort(lam)[::-1]
    order = order[lam[order] > lam.max() * 1e-10][:n_comp]
    root = np.sqrt(lam[order])
    m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(u[:, order] * root, y)
    return u[:, order] @ (m.coef_.ravel() / root)


def _dual_lr_eig(eig, y: np.ndarray, c: float) -> np.ndarray:
    """_dual_lr from a precomputed eigendecomposition of the Gram matrix."""
    from sklearn.linear_model import LogisticRegression

    lam, u = eig
    keep = lam > lam.max() * 1e-10
    root = np.sqrt(lam[keep])
    m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(u[:, keep] * root, y)
    return u[:, keep] @ (m.coef_.ravel() / root)


def _fit(probe: str, gram: np.ndarray, y: np.ndarray, param, dim: int, eig=None) -> np.ndarray:
    """One fit. `eig` = np.linalg.eigh(gram), shared by every probe and parameter on the same rows."""
    if probe == "dom":
        return _dual_dom(y)
    eig = eig if eig is not None else np.linalg.eigh(gram)
    if probe == "lr":
        return _dual_lr_eig(eig, y, param)
    if probe == "wdom":
        return _dual_wdom(gram, y, param, dim, eig)
    if probe == "pcalr":
        return _dual_pcalr(gram, y, param, eig=eig)
    raise ValueError(probe)


class _Folds:
    """Leave-one-task-out folds of one fitting family, with each fold's eigendecomposition cached
    so every probe and parameter reuses it."""

    def __init__(self, gram: np.ndarray, ys: list[np.ndarray], tasks: np.ndarray):
        self.gram, self.ys, self.y = gram, ys, np.concatenate(ys)
        row_task = np.concatenate([np.full(y.size, t) for y, t in zip(ys, tasks)])
        self.folds = []
        for t in np.unique(tasks):
            tr, te = np.flatnonzero(row_task != t), np.flatnonzero(row_task == t)
            self.folds.append((tr, te, [y for y, tk in zip(ys, tasks) if tk == t]))
        self._eig: dict = {}

    def eig(self, key):
        if key not in self._eig:
            g = self.gram if key == "all" else self.gram[np.ix_(self.folds[key][0], self.folds[key][0])]
            self._eig[key] = np.linalg.eigh(g)
        return self._eig[key]


def _fit_tuned(probe: str, folds: "_Folds", dim: int):
    """The probe's parameter picked by leave-one-task-out inside the fitting family, then refitted."""
    grid = PROBE_GRIDS[probe]
    if len(grid) == 1:
        return _fit(probe, folds.gram, folds.y, grid[0], dim), grid[0]
    wins, pairs = np.zeros(len(grid)), np.zeros(len(grid))
    for f, (tr, te, ys_te) in enumerate(folds.folds):
        g_tr = folds.gram[np.ix_(tr, tr)]
        for g, param in enumerate(grid):
            a = _fit(probe, g_tr, folds.y[tr], param, dim, folds.eig(f))
            w, p = _ws_parts(folds.gram[np.ix_(te, tr)] @ a, ys_te)
            wins[g] += w.sum()
            pairs[g] += p.sum()
    score = np.where(pairs > 0, wins / np.maximum(pairs, 1), 0.5)
    best = grid[int(np.argmax(score))]
    return _fit(probe, folds.gram, folds.y, best, dim, folds.eig("all")), best


def _crossfit_test(folds: dict, cross: np.ndarray, ys: dict, probe: str, dim: int,
                   idx: dict, threshold: float, level: float):
    """Fit on A score B, fit on B score A, pool; stratified state bootstrap with the probes fixed."""
    a_A, p_A = _fit_tuned(probe, folds["A"], dim)
    a_B, p_B = _fit_tuned(probe, folds["B"], dim)
    wb, pb = _ws_parts(cross @ a_A, ys["B"])
    wa, pa = _ws_parts(cross.T @ a_B, ys["A"])
    est = (wa.sum() + wb.sum()) / (pa.sum() + pb.sum())
    reps = (wa[idx["A"]].sum(1) + wb[idx["B"]].sum(1)) / (pa[idx["A"]].sum(1) + pb[idx["B"]].sum(1))
    a_lvl = (1 - level) / 2
    lo, hi = np.quantile(reps, [a_lvl, 1 - a_lvl])
    res = {"est": float(est), "lo": float(lo), "hi": float(hi), "p_no": br.p_below(reps, threshold),
           "decision": br.decide(est, (lo, hi), threshold, null=0.5), "param": [p_A, p_B]}
    return res, {"A": a_A, "B": a_B}


def _planted(left: np.ndarray, xu_left: np.ndarray, c_left: np.ndarray, xu_right: np.ndarray,
             c_right: np.ndarray) -> np.ndarray:
    """(X_l + c_l u')(X_r + c_r u')' from X_l X_r' with |u| = 1: a rank-2 update, so planting
    needs only the projections X u."""
    return left + np.outer(xu_left, c_right) + np.outer(c_left, xu_right) + np.outer(c_left, c_right)


def _cos(a: np.ndarray, gram: np.ndarray, proj: np.ndarray) -> float:
    """|cos| between beta = X' a and a unit direction whose projections X u are `proj`."""
    return abs(float(a @ proj)) / math.sqrt(max(float(a @ gram @ a), 1e-300))


def probe_study_sim(seed: int, sc: Scenario, n_mixed: int, oracle_auc: float, *, dim: int = 4096,
                    spectrum: str = "isotropic", threshold: float = 0.60, n_boot: int = br.N_BOOT,
                    k_list: tuple[int, ...] = (20, 40, 60), probes: tuple[str, ...] = PROBE_LIST,
                    n_plant: int = 0, plant_auc: float = 0.70, n_tasks: int = 5, level: float = 0.95) -> dict:
    """One simulated study: both families' n_mixed states (mixed among their first 20 branches)
    with max(k_list) branches each. For each K in k_list and each probe: the cross-fitted test of
    the real signal (true within-state AUC oracle_auc) and, if n_plant > 0, the planted-signal
    control: n_plant random directions planted at plant_auc against labels permuted within state,
    each refitted and tested the same way. Returns per K and probe the real result, the planted
    detection rate (share of YES) and the mean |cos| of the refitted direction with the planted one."""
    from statistics import NormalDist

    z_plant = NormalDist().inv_cdf(plant_auc)
    rng = np.random.default_rng(seed)
    sd = noise_sd(dim, spectrum)
    w = rng.standard_normal(dim)
    w /= np.linalg.norm(w)
    delta = math.sqrt(2 * float(w @ (sd ** 2 * w))) * NormalDist().inv_cdf(oracle_auc)
    k_max = max(k_list)
    raw, drawn = {}, {}
    for f in ("A", "B"):
        y, keep, drawn[f] = mixed_family_deep(rng, sc, n_mixed, k_max=k_max)
        x = rng.standard_normal((n_mixed, k_max, dim)) * sd + y[..., None] * (delta * w)
        raw[f] = (y, keep, x)
    plant_dirs = [rng.standard_normal(dim) for _ in range(n_plant)]
    plant_dirs = [u / np.linalg.norm(u) for u in plant_dirs]
    perm_seed = int(rng.integers(2**31))
    out: dict = {"drawn_A": drawn["A"], "drawn_B": drawn["B"]}
    for kk in k_list:
        ys, xs, tasks = {}, {}, {}
        for f, (y, keep, x) in raw.items():
            rows, labs = [], []
            for i in range(n_mixed):
                sel = keep[i, :kk]
                xi = x[i, :kk][sel]
                rows.append(xi - xi.mean(axis=0))
                labs.append(y[i, :kk][sel].astype(int))
            xs[f], ys[f], tasks[f] = np.vstack(rows), labs, np.arange(n_mixed) % n_tasks
        grams = {f: xs[f] @ xs[f].T for f in xs}
        cross = xs["B"] @ xs["A"].T
        proj_w = {f: xs[f] @ w for f in xs}
        idx = {f: rng.integers(0, n_mixed, size=(n_boot, n_mixed)) for f in xs}
        res_k: dict = {}
        folds = {f: _Folds(grams[f], ys[f], tasks[f]) for f in xs}
        for probe in probes:
            res, dual = _crossfit_test(folds, cross, ys, probe, dim, idx, threshold, level)
            res["cos"] = float(np.mean([_cos(dual[f], grams[f], proj_w[f]) for f in xs]))
            res_k[probe] = res
        if n_plant:
            prng = np.random.default_rng(perm_seed)
            hits = {p: 0 for p in probes}
            cos_p = {p: [] for p in probes}
            for u in plant_dirs:
                g2, ys2, xu2, c = dict(grams), {}, {}, {}
                for f in xs:
                    ys2[f] = [prng.permutation(lab) for lab in ys[f]]
                    cf = np.concatenate([lab - lab.mean() for lab in ys2[f]])
                    xu = xs[f] @ u
                    # The two pseudo-classes differ by s along u. With the activations' own variance
                    # v along u as the noise, the AUC along u alone is Phi(s / sqrt(2 v)) = plant_auc.
                    s = math.sqrt(2 * float(np.mean(xu ** 2))) * z_plant
                    c[f] = s * cf
                    g2[f] = _planted(grams[f], xu, c[f], xu, c[f])
                    xu2[f] = xu + c[f]
                cross2 = _planted(cross, xs["B"] @ u, c["B"], xs["A"] @ u, c["A"])
                folds2 = {f: _Folds(g2[f], ys2[f], tasks[f]) for f in xs}
                for probe in probes:
                    res, dual = _crossfit_test(folds2, cross2, ys2, probe, dim, idx, threshold, level)
                    hits[probe] += res["decision"] == br.YES
                    cos_p[probe].append(np.mean([_cos(dual[f], g2[f], xu2[f]) for f in xs]))
            for probe in probes:
                res_k[probe]["plant_rate"] = hits[probe] / n_plant
                res_k[probe]["plant_cos"] = float(np.mean(cos_p[probe]))
        out[kk] = res_k
    return out
