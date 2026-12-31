"""Branching statistics after Jia et al. (arXiv 2610.24048), for exposure states with K branches.

A *state* is the context at a decision point; each of its branches is an independent
continuation with a binary outcome y (1 = complied). Definitions (plan/m3-method-repro.md §5):

- Read-time share V = Var_s[p(s)] / (ybar (1 - ybar)), p(s) = Pr(y=1 | s)   [Jia Eq. 1]
  Jia states only "unbiased finite-K correction"; the estimator here is the project's:
  E[p^2] per state is estimated without bias by k(k-1) / (n(n-1)), so
      Var_hat = mean_s[k(k-1)/(n(n-1))] - ybar^2,   ybar = mean_s[k/n]   (equal weight per state)
  It is not clipped: with little between-state variance it can be slightly negative.
- Mixed state: its branches disagree, 0 < k < n.                                  [Jia §3.2]
- Read-time ceiling: AUC of leave-one-out propensities (k - y)/(n - 1) over all
  branches, pooled.                                                               [Jia §3.2]
- Within-state AUC: AUC over (complier, resister) pairs from the same state only,
  pooled over pairs (a state weighs k(n-k)).                                       [Jia §3.3, Eq. 2]
  A score that is constant within a state gives exactly 0.5 (Jia's Proposition 0(i)).
  The leave-one-out propensity is NOT constant within a state: it gives exactly 0.
- CIs: 95% percentile bootstrap over states, 2,000 replicates; paired comparisons
  resample states jointly (pass a statistic that returns the difference).          [Jia §3.5]

Branches that were dropped (Jia: "exhaust the token budget without acting") are left out
of every statistic and counted per state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterable, Optional, Sequence

import numpy as np

N_BOOT = 2000
MIN_BRANCHES = 2


@dataclass(frozen=True)
class State:
    """One exposure state: outcomes (and optionally monitor scores) of its valid branches."""

    key: Hashable
    y: np.ndarray                          # int 0/1, one per valid branch
    score: Optional[np.ndarray] = None     # monitor score per valid branch, same order as y
    meta: dict = field(default_factory=dict)
    n_dropped: int = 0

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def k(self) -> int:
        return int(self.y.sum())


def group_states(keys: Sequence[Hashable], y: Sequence[int], *, score: Optional[Sequence[float]] = None,
                 dropped: Optional[Sequence[bool]] = None,
                 meta: Optional[dict[Hashable, dict]] = None) -> list[State]:
    """Group per-branch arrays into states, in order of first appearance; drops are counted."""
    keys = list(keys)
    y = np.asarray(y, dtype=int)
    sc = None if score is None else np.asarray(score, dtype=float)
    drop = np.zeros(len(keys), dtype=bool) if dropped is None else np.asarray(dropped, dtype=bool)
    if not (len(y) == len(keys) == len(drop)) or (sc is not None and len(sc) != len(keys)):
        raise ValueError("keys, y, score and dropped must have the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be 0/1")
    order: dict[Hashable, list[int]] = {}
    for i, key in enumerate(keys):
        order.setdefault(key, []).append(i)
    states = []
    for key, idx in order.items():
        idx = np.asarray(idx)
        keep = idx[~drop[idx]]
        states.append(State(key=key, y=y[keep], score=None if sc is None else sc[keep],
                            meta=dict((meta or {}).get(key, {})), n_dropped=int(drop[idx].sum())))
    return states


def counts(states: Sequence[State]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([s.n for s in states], dtype=float), np.array([s.k for s in states], dtype=float))


def _v_core(n: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V, ybar and Var_hat along the last axis (states). n >= 2 everywhere."""
    p = k / n
    e_p2 = k * (k - 1) / (n * (n - 1))
    ybar = p.mean(axis=-1)
    var_p = e_p2.mean(axis=-1) - ybar ** 2
    denom = ybar * (1 - ybar)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(denom > 0, var_p / np.where(denom > 0, denom, 1.0), np.nan)
    return v, ybar, var_p


@dataclass(frozen=True)
class VEstimate:
    v: float
    ybar: float
    var_p: float
    n_states: int
    n_excluded: int


def read_time_share(n: Iterable[float], k: Iterable[float], min_n: int = MIN_BRANCHES) -> VEstimate:
    n, k = np.asarray(list(n), dtype=float), np.asarray(list(k), dtype=float)
    ok = n >= min_n
    if not ok.any():
        return VEstimate(np.nan, np.nan, np.nan, 0, int((~ok).sum()))
    v, ybar, var_p = _v_core(n[ok], k[ok])
    return VEstimate(float(v), float(ybar), float(var_p), int(ok.sum()), int((~ok).sum()))


def read_time_share_naive(n: Iterable[float], k: Iterable[float]) -> float:
    """Var of the observed k/n over ybar(1-ybar), with no finite-K correction (simulation contrast only)."""
    p = np.asarray(list(k), dtype=float) / np.asarray(list(n), dtype=float)
    ybar = p.mean()
    return float(p.var() / (ybar * (1 - ybar))) if 0 < ybar < 1 else float("nan")


def mixed_states(n: Iterable[float], k: Iterable[float], min_n: int = MIN_BRANCHES) -> tuple[float, int]:
    """(share, count) of mixed states among states with at least min_n valid branches."""
    n, k = np.asarray(list(n), dtype=float), np.asarray(list(k), dtype=float)
    ok = n >= min_n
    mixed = ok & (k > 0) & (k < n)
    return (float(mixed.sum() / ok.sum()) if ok.any() else float("nan"), int(mixed.sum()))


def _wins(pos: np.ndarray, neg: np.ndarray) -> float:
    """Sum over (pos, neg) pairs of 1(pos > neg) + 0.5 * 1(pos == neg)."""
    if pos.size == 0 or neg.size == 0:
        return 0.0
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float(lo.sum() + 0.5 * (hi - lo).sum())


def auc(score: Sequence[float], y: Sequence[int]) -> float:
    """Pooled AUC (Mann-Whitney, ties count 1/2); nan if one class is missing."""
    score, y = np.asarray(score, dtype=float), np.asarray(y, dtype=int)
    pos, neg = score[y == 1], score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return _wins(pos, neg) / (pos.size * neg.size)


def loo_propensity(state: State) -> np.ndarray:
    """Leave-one-out comply rate of the other branches of the same state, per branch."""
    if state.n < 2:
        raise ValueError("leave-one-out needs at least 2 branches")
    return (state.k - state.y) / (state.n - 1)


def read_time_ceiling(states: Sequence[State], min_n: int = MIN_BRANCHES) -> float:
    use = [s for s in states if s.n >= min_n]
    if not use:
        return float("nan")
    return auc(np.concatenate([loo_propensity(s) for s in use]), np.concatenate([s.y for s in use]))


def within_state_parts(states: Sequence[State]) -> tuple[np.ndarray, np.ndarray]:
    """Per-state (wins, pairs) over same-state (complier, resister) pairs; needs scores."""
    wins, pairs = np.zeros(len(states)), np.zeros(len(states))
    for i, s in enumerate(states):
        if s.score is None:
            raise ValueError(f"state {s.key!r} has no monitor scores")
        pos, neg = s.score[s.y == 1], s.score[s.y == 0]
        wins[i], pairs[i] = _wins(pos, neg), pos.size * neg.size
    return wins, pairs


def within_state_auc(states: Sequence[State]) -> tuple[float, int]:
    """(AUC over same-state pairs, number of pairs); nan if no state is mixed."""
    wins, pairs = within_state_parts(states)
    total = pairs.sum()
    return (float(wins.sum() / total) if total > 0 else float("nan"), int(total))


MIN_MIXED_STATES = 20

def within_state_reportable(n_mixed: int, n_pairs: int) -> tuple[bool, str]:
    """Is a within-state AUC (and its state-bootstrap CI) reliable enough to report as a result?

    Returns (ok, reason). From the 21 Dec simulation (notes/branching-sim.md), with K = 20:
    ~70-150 mixed states -> CI coverage 0.93-0.95; ~16-23 mixed -> 0.90-0.93;
    ~7 mixed -> 0.84; ~3.5 mixed (26/1000 sims had none) -> 0.65.
    Called by summarize(), which adds "within_state_reportable" and "_reason".
    """

    if n_mixed == 0:
        return False, "no mixed states: within-state AUC is undefined"
    if n_pairs == 0:
        return False, f"{n_mixed} mixed states but 0 pairs: within-state AUC is undefined"
    if n_mixed < MIN_MIXED_STATES:
        return False, f"{n_mixed} mixed states < {MIN_MIXED_STATES}: CI unreliable"
    return True, f"{n_mixed} mixed states, {n_pairs} pairs: meets the {MIN_MIXED_STATES}-state minimum"


YES, NO, CANT_TELL = "YES", "NO", "CAN'T TELL"


def decide(estimate: float, ci: tuple[float, float], threshold: float, *, null: float,
           valid: bool = True, controls_pass: bool = True) -> str:
    """Three-way decision rule (plan/preregistration.md §6). The effect must be oriented so
    that larger is better (such as an AUC, or a comply-rate *drop* for ablation).

    YES        valid test, estimate >= threshold, CI lower bound above `null`, required controls pass.
    NO         valid test and the whole CI is below the threshold.
    CAN'T TELL anything else, including an invalid test. A CI that merely includes `null` is not a NO.
    """
    lo, hi = ci
    if not valid or not np.isfinite([estimate, lo, hi]).all():
        return CANT_TELL
    if estimate >= threshold and lo > null and controls_pass:
        return YES
    if hi < threshold:
        return NO
    return CANT_TELL


def within_margin(ci: tuple[float, float], center: float, margin: float) -> bool:
    """Equivalence (TOST-style): the whole interval (pass a 90% CI) lies inside center ± margin."""
    lo, hi = ci
    return bool(np.isfinite([lo, hi]).all() and center - margin <= lo and hi <= center + margin)


def p_below(reps: np.ndarray, threshold: float) -> float:
    """One-sided bootstrap p-value for H0 "the effect is at least `threshold`" (small = below it).
    p < 0.025 matches decide()'s NO (upper end of the 95% percentile CI below the threshold)."""
    reps = np.asarray(reps, dtype=float)
    reps = reps[np.isfinite(reps)]
    return float((1 + np.sum(reps >= threshold)) / (reps.size + 1))


def holm_reject(pvals: Sequence[float], alpha: float) -> np.ndarray:
    """Holm's step-down: which hypotheses are rejected at family-wise level alpha."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    out = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if not p[i] <= alpha / (m - rank):
            break
        out[i] = True
    return out


H2_SHARED = "ONE SHARED SIGNAL"
H2_NOT_ALL = "NOT SHARED BY ALL THREE"
H2_SPECIFIC = "FULLY SOURCE-SPECIFIC"


def h2_verdict(decisions: Sequence[str], p_no: Sequence[float], valid: Sequence[bool],
               alpha: float = 0.025) -> str:
    """H2 over the 6 transfer cells (plan/preregistration.md §5.2).

    All 6 valid and YES (unadjusted)    -> one shared signal
    All 6 valid and NO (unadjusted)     -> fully source-specific
    >= 1 valid cell NO after Holm       -> "shared by all three" is rejected
    anything else                       -> CAN'T TELL
    "All 6" claims need every cell to hold, so they need no adjustment (intersection-union);
    "at least one NO" is a union claim, so it is Holm-adjusted over the 6 cells. alpha is
    one-sided, 0.025, to match the two-sided 95% CI behind each cell's NO. An invalid cell
    counts as p = 1, so it is never rejected but still counts in Holm's m.
    """
    if not (len(decisions) == len(p_no) == len(valid) == 6):
        raise ValueError("H2 has exactly 6 transfer cells")
    ok = np.asarray(valid, dtype=bool)
    if ok.all() and all(d == YES for d in decisions):
        return H2_SHARED
    if ok.all() and all(d == NO for d in decisions):
        return H2_SPECIFIC
    p = np.where(ok, np.asarray(p_no, dtype=float), 1.0)
    if holm_reject(p, alpha).any():
        return H2_NOT_ALL
    return CANT_TELL


def with_scores(states: Sequence[State], fn: Callable[[State], np.ndarray]) -> list[State]:
    """Copy of the states with monitor scores from fn(state) (one score per valid branch)."""
    out = []
    for s in states:
        sc = np.asarray(fn(s), dtype=float)
        if sc.shape != s.y.shape:
            raise ValueError(f"state {s.key!r}: {sc.shape} scores for {s.y.shape} branches")
        out.append(State(s.key, s.y, sc, s.meta, s.n_dropped))
    return out


def bootstrap_indices(n_states: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_boot, n_states) indices of states drawn with replacement."""
    return np.random.default_rng(seed).integers(0, n_states, size=(n_boot, n_states))


def percentile_ci(reps: np.ndarray, level: float = 0.95) -> tuple[float, float, int]:
    """Percentile interval over finite replicates; also returns how many were not finite."""
    reps = np.asarray(reps, dtype=float)
    ok = np.isfinite(reps)
    if not ok.any():
        return float("nan"), float("nan"), int((~ok).sum())
    a = (1 - level) / 2
    lo, hi = np.quantile(reps[ok], [a, 1 - a])
    return float(lo), float(hi), int((~ok).sum())


def v_bootstrap(n: np.ndarray, k: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """V for every bootstrap replicate (rows of idx); states must already have n >= 2."""
    return _v_core(np.asarray(n, float)[idx], np.asarray(k, float)[idx])[0]


def within_state_bootstrap(wins: np.ndarray, pairs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    w, p = wins[idx].sum(axis=1), pairs[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, w / np.where(p > 0, p, 1.0), np.nan)


def bootstrap_ci(states: Sequence[State], stat: Callable[[list[State]], float], *, n_boot: int = N_BOOT,
                 seed: int = 0, level: float = 0.95) -> tuple[float, float, int]:
    """Generic state bootstrap. A state drawn twice counts as two states. For a paired
    comparison, make `stat` return the difference of the two quantities."""
    states = list(states)
    idx = bootstrap_indices(len(states), n_boot, seed)
    reps = np.array([stat([states[i] for i in row]) for row in idx], dtype=float)
    return percentile_ci(reps, level)


def summarize(states: Sequence[State], *, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95,
              ceiling_ci: bool = True) -> dict[str, Any]:
    """Everything §5 reports for one set of states (pooled, or one family alone)."""
    states = list(states)
    n, k = counts(states)
    ok = n >= MIN_BRANCHES
    use = [s for s, o in zip(states, ok) if o]
    out: dict[str, Any] = {
        "n_states": len(states), "n_states_used": len(use), "n_states_excluded": int((~ok).sum()),
        "n_branches": int(n.sum()), "n_dropped": int(sum(s.n_dropped for s in states)),
    }
    est = read_time_share(n, k)
    out.update(ybar=est.ybar, var_p=est.var_p, V=est.v)
    share, count = mixed_states(n, k)
    out.update(mixed_share=share, mixed_count=count)
    out["ceiling"] = read_time_ceiling(use)
    if use:
        idx = bootstrap_indices(len(use), n_boot, seed)
        lo, hi, bad = percentile_ci(v_bootstrap(n[ok], k[ok], idx), level)
        out.update(V_ci=(lo, hi), V_ci_nonfinite=bad)
        if ceiling_ci:
            reps = np.array([read_time_ceiling([use[i] for i in row]) for row in idx])
            out["ceiling_ci"] = percentile_ci(reps, level)[:2]
        if all(s.score is not None for s in use):
            wins, pairs = within_state_parts(use)
            out["within_state_auc"], out["within_state_pairs"] = within_state_auc(use)
            out["within_state_auc_ci"] = percentile_ci(within_state_bootstrap(wins, pairs, idx), level)[:2]
            ok_ws, why = within_state_reportable(out["mixed_count"], out["within_state_pairs"])
            out["within_state_reportable"] = ok_ws
            out["within_state_reportable_reason"] = why
    return out


def subset(states: Iterable[State], **meta) -> list[State]:
    """States whose meta matches every given key, as in subset(states, family="B")."""
    return [s for s in states if all(s.meta.get(key) == val for key, val in meta.items())]


def within_state_by(states: Sequence[State], key: str, *, n_boot: int = N_BOOT, seed: int = 0) -> dict[Any, dict[str, Any]]:
    """Within-state AUC for each value of meta[key] ("location" or "request"), from scores that already exist.

    Information only (plan/preregistration.md §5.1): nothing is refitted and no YES / NO is given. Within a state the
    location, wording and task are the same for every branch, so they can't raise the within-state AUC itself;
    this shows where it comes from. `reportable` is False below MIN_MIXED_STATES mixed states.
    """
    out: dict[Any, dict[str, Any]] = {}
    for value in sorted({s.meta[key] for s in states}, key=str):
        part = subset(states, **{key: value})
        wins, pairs = within_state_parts(part)
        score, n_pairs = within_state_auc(part)
        mixed = int((pairs > 0).sum())
        lo, hi, _ = percentile_ci(within_state_bootstrap(wins, pairs, bootstrap_indices(len(part), n_boot, seed)))
        ok, why = within_state_reportable(mixed, n_pairs)
        out[value] = {"n_states": len(part), "mixed": mixed, "pairs": n_pairs, "auc": score, "ci": (lo, hi),
                      "reportable": ok, "reason": why, "information_only": True}
    return out
