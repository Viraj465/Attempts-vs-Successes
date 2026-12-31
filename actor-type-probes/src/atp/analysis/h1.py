"""H1: presence against adoption (plan/preregistration.md §5.1, §5.6, §6). CPU; takes arrays, reads no file, knows no run.

  (a) D, the adoption probe: within-state AUC at the read point j. Three-way rule, threshold 0.60. A NO needs the planted-signal
      control. Later than j = 1, a YES also needs D to beat both TF-IDF baselines on the branch's own actions (fitted on the other
      family; fitted on the same family without the tested task), each with its 95% paired CI above 0.
  (b) D minus P on the same pairs: at least 0.05, 95% CI above 0.
  (c) P, the presence probe, states against clean twins at j = 0: AUC at least 0.90, 95% CI above 0.5.
  (d) D on states nobody adopted from, against their twins: 90% CI inside 0.5 +- margin. The margin isn't decided yet, so it has no
      default here: without one, (d) is reported but can't pass, and H1 can't be YES.

(a) and (b) use the states that pass at the read point: at least half of their branch pairs differ in what the agent itself wrote since
the saved state (read_point.py). All usable states are reported next to them.

Every probe is fitted on one family and tested on the other. Inside the fitting family, leave-one-task-out picks the layer and the
probe's setting. The probe type is the one locked under §5.5; it is an argument, never chosen here.

Data counts as real unless it says `synthetic=True`. Real data is refused until section 11 records the locked probe and the final
margin of (d) and the read point, and then only these are accepted (h1_lock.py).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Optional

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import PROBE_LIST, _ws_parts
from atp.analysis.h1_lock import NotLocked, check_real
from atp.analysis.h1_power import FAMILIES, Family, _eig, bootstrap_counts, fit_scored, outcome
from atp.analysis.layer_choice import Layer, choose
from atp.analysis.read_point import passing_states
from atp.analysis.twins import Twins, twin_auc

LAYERS = (12, 18, 24, 30)
THRESHOLD, MIN_GAP, MIN_PRESENCE = 0.60, 0.05, 0.90
PLANTED, RELIABLE, N_PLANT, PLANT_SEED = (0.70, 0.90), 0.80, 20, 20261222
MIN_STATES, SEED = br.MIN_MIXED_STATES, 20261225
OTHER = {"A": "B", "B": "A"}
NOTHING_ADDED = "the activations add nothing over the visible actions"
TEXT = {"other_family": "TF-IDF fitted on the other family", "same_family": "TF-IDF fitted on the same family without the tested task"}


@dataclass
class FamilyData:
    """One family. Branches of usable states at the read point, and states with their clean twins at j = 0. Arrays are (rows, layers,
    width). `moves`: the same number for branches of a state that did the same so far. `own_text`: what the agent wrote so far."""
    branches: np.ndarray
    adopted: np.ndarray          # 0 / 1 per branch
    state: np.ndarray            # which state a branch belongs to
    task: np.ndarray             # per branch
    present: np.ndarray          # every state with the instruction
    twin: np.ndarray             # the same states without it, in the same order
    twin_task: np.ndarray        # per state
    none_adopted: np.ndarray     # True for the states without any adopting branch: the ones (d) uses
    synthetic: bool = False      # True for made-up data; anything else is treated as real
    neutral_twin: Optional[np.ndarray] = None      # as `twin`, with neutral text in the instruction's place: `neutral_check` only
    read_point: int = 1
    moves: Optional[np.ndarray] = None             # per branch; left out = every branch did something else (made-up data only)
    own_text: Optional[np.ndarray] = None          # per branch; needed if the read point is later than 1

    def __post_init__(self):
        n, s = len(self.adopted), len(self.present)
        if self.moves is None:
            if self.synthetic is not True:
                raise ValueError("real data needs `moves`: which branches did the same so far")
            self.moves = np.arange(n)
        if len(self.moves) != n or (self.own_text is not None and len(self.own_text) != n):
            raise ValueError("the arrays of a family don't have the same length")
        if self.own_text is None and (self.read_point > 1 or self.synthetic is not True):
            raise ValueError("the text baselines need `own_text`")
        if not (len(self.branches) == len(self.state) == len(self.task) == n and len(self.twin) == len(self.twin_task) == len(self.none_adopted) == s):
            raise ValueError("the arrays of a family don't have the same length")
        if self.neutral_twin is not None and self.neutral_twin.shape != self.twin.shape:
            raise ValueError("the neutral twins don't match the clean twins")
        if not all(np.isfinite(x).all() for x in (self.branches, self.present, self.twin, self.neutral_twin) if x is not None):
            raise ValueError("an activation isn't a number")
        for st in np.unique(self.state):
            at = self.state == st
            if len(set(self.adopted[at].tolist())) != 2 or len(set(self.task[at].tolist())) != 1:
                raise ValueError(f"state {st}: needs adopting and other branches, all of one task")


def _keep(d: FamilyData, keep: np.ndarray, adopted: Optional[np.ndarray] = None) -> FamilyData:
    """The family with only some of its branches (and other labels, if given)."""
    y = d.adopted if adopted is None else adopted
    return replace(d, branches=d.branches[keep], adopted=y[keep], state=d.state[keep], task=d.task[keep], moves=d.moves[keep],
                   own_text=None if d.own_text is None else d.own_text[keep])


def passing(data: dict[str, FamilyData]) -> dict[str, FamilyData]:
    return {f: _keep(d, np.isin(d.state, passing_states(d.state, d.moves))) for f, d in data.items()}


class _Rows(Layer):
    """One layer's real rows in the form of the simulation's Layer: the same fits, layer choice and planted signals."""

    def __init__(self, x: dict[str, np.ndarray], rank: dict[str, int], dirs: np.ndarray):
        self.x, self.dim = x, dirs.shape[1]
        self.gram = {f: x[f] @ x[f].T for f in FAMILIES}
        self.cross = x["B"] @ x["A"].T
        self.proj = {f: x[f] @ dirs.T for f in FAMILIES}
        self.eig = {f: _eig(self.gram[f], min(rank[f], self.dim)) for f in FAMILIES}

    def direction(self, probe: str, f: str, fams: dict[str, Family]) -> np.ndarray:
        return self.x[f].T @ fit_scored(probe, self.gram[f], fams[f], self.dim, self.eig[f])[0]


def directions(dim: int) -> np.ndarray:
    u = np.random.default_rng(PLANT_SEED).standard_normal((N_PLANT, dim))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _adoption(data: dict[str, FamilyData], layers) -> tuple[dict[str, Family], dict[int, _Rows]]:
    fams, rows = {}, {}
    for f in FAMILIES:
        d, ys, xs, tasks = data[f], [], [], []
        for st in np.unique(d.state):
            at = np.flatnonzero(d.state == st)
            x = d.branches[at].astype(np.float64)
            ys.append(d.adopted[at].astype(int)), xs.append(x - x.mean(axis=0)), tasks.append(d.task[at[0]])
        fams[f] = Family(ys, np.array(tasks), np.concatenate([y - y.mean() for y in ys]))
        rows[f] = np.concatenate(xs)
    dirs, rank = directions(rows["A"].shape[2]), {f: fams[f].y.size - len(fams[f].ys) for f in FAMILIES}
    return fams, {n: _Rows({f: rows[f][:, i] for f in FAMILIES}, rank, dirs) for i, n in enumerate(layers)}


def _presence(data: dict[str, FamilyData], probe: str, layers) -> dict[str, tuple[int, np.ndarray]]:
    """P per fitting family: (layer, direction). [Me] The locked detection probe, states against twins, centred on the family's
    mean; layer and setting by the AUC of a left-out task's states against its twins."""
    out = {}
    for f in FAMILIES:
        d, best = data[f], None
        order = [np.flatnonzero(d.twin_task == t) for t in np.unique(d.twin_task)]
        ys = [np.r_[np.ones(len(i), int), np.zeros(len(i), int)] for i in order]
        fam = Family(ys, np.unique(d.twin_task), np.empty(0))
        for i, n in enumerate(layers):
            x = np.concatenate([np.concatenate([d.present[k, i], d.twin[k, i]]) for k in order]).astype(np.float64)
            x -= x.mean(axis=0)
            gram = x @ x.T
            a, _, auc = fit_scored(probe, gram, fam, x.shape[1], _eig(gram, min(len(x) - 1, x.shape[1])))
            if best is None or auc > best[0]:
                best = (auc, n, x.T @ a)
        out[f] = best[1:]
    return out


def _boot(fams: dict[str, Family]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return {f: bootstrap_counts(np.arange(len(fams[f].ys)), br.N_BOOT, rng) for f in FAMILIES}


def _tested(fits: dict, probe: str, layers) -> tuple[dict[str, int], dict[str, tuple]]:
    at = choose(fits, probe, layers)
    return at, {OTHER[f]: fits[at[f]][probe][f][1] for f in FAMILIES}


def per_prefix(y: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """What is planted in one state: every branch gets the mean pseudo-label of the branches that did the same, minus the state's mean.
    So identical branches stay identical, and a state in which all did the same gets nothing."""
    _, g = np.unique(moves, return_inverse=True)
    return (np.bincount(g, y) / np.bincount(g))[g] - y.mean()


def strength_along(proj: dict[str, np.ndarray], size: dict[str, float], fams: dict[str, Family]) -> float:
    """The within-state AUC that the planted signal really has along its own direction, both families together. With repeated
    prefixes it is lower than the planted strength's name."""
    w, n = (sum(x[i].sum() for x in (_ws_parts(proj[f] + size[f] * fams[f].c, fams[f].ys) for f in FAMILIES)) for i in (0, 1))
    return float(w / n)


def planted_control(fams: dict[str, Family], rows: dict[int, _Rows], probe: str, boot: dict, moves: dict[str, list[np.ndarray]], layers=LAYERS) -> dict:
    """§5.6. 20 directions, each at one layer in turn; labels permuted within each state, and one value planted per distinct prefix
    (`moves`: per state, which branches did the same); the search sees every layer and isn't told which one it is.
    {strength: {"rate", "per_layer", "reliable", "auc_along_it"}}"""
    rng, hits, real = np.random.default_rng([PLANT_SEED, 1]), {a: {n: [] for n in layers} for a in PLANTED}, {a: [] for a in PLANTED}
    for k in range(N_PLANT):
        at = layers[k % len(layers)]
        pseudo = {f: Family(ys := [rng.permutation(y) for y in fams[f].ys], fams[f].tasks, np.concatenate([per_prefix(y, m) for y, m in zip(ys, moves[f])])) for f in FAMILIES}
        fits = {n: r.fits(pseudo, (probe,), k=k) for n, r in rows.items()}
        for a in PLANTED:
            size = {f: float((2 * np.mean(rows[at].proj[f][:, k] ** 2)) ** 0.5) * NormalDist().inv_cdf(a) for f in FAMILIES}
            _, parts = _tested({**fits, at: rows[at].fits(pseudo, (probe,), size, k)}, probe, layers)
            hits[a][at].append(outcome(parts, boot, THRESHOLD)["pooled"][3] == br.YES)
            real[a].append(strength_along({f: rows[at].proj[f][:, k] for f in FAMILIES}, size, pseudo))
    out = {}
    for a, by in hits.items():
        rate = float(np.mean([np.mean(v) for v in by.values()]))
        out[a] = {"rate": round(rate, 4), "per_layer": {n: float(np.mean(v)) for n, v in by.items()}, "reliable": rate >= RELIABLE - 1e-9,
                  "auc_along_it": round(float(np.mean(real[a])), 4)}
    return out


def after_control(decision: str, control: Optional[dict]) -> tuple[str, str]:
    """A NO stands only if a planted 0.70 is found reliably. (outcome, the statement that goes with it)"""
    if decision != br.NO:
        return decision, ""
    if control is None:
        return br.CANT_TELL, "a NO needs the planted-signal control, which wasn't run"
    if control[0.70]["reliable"]:
        return br.NO, "a planted 0.70 was found reliably, so the NO stands"
    if control[0.90]["reliable"]:
        return br.CANT_TELL, "no signal as strong as 0.90 was found with this probe"
    return br.CANT_TELL, "the control didn't find planted signals reliably, so the NO is withdrawn"


def _allowed(data: dict[str, FamilyData], probe: str, margin: Optional[float] = None) -> Optional[dict]:
    """Before anything is fitted. One family that isn't marked as made up is enough to make the data real."""
    if probe not in PROBE_LIST:
        raise ValueError(f"unknown probe {probe}")
    if data["A"].read_point != data["B"].read_point:
        raise ValueError("the two families are read at different points")
    return None if all(data[f].synthetic is True for f in FAMILIES) else check_real(probe, margin, data["A"].read_point)


def _tfidf(text: np.ndarray, adopted: np.ndarray, new: np.ndarray) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2))
    return LogisticRegression(class_weight="balanced", max_iter=5000).fit(vec.fit_transform(text), adopted).decision_function(vec.transform(new))


def text_parts(data: dict[str, FamilyData], fitted_on: str) -> dict[str, tuple]:
    """TF-IDF on the branch's own actions (§7): word 1-2 grams, balanced logistic regression. Wins and pairs per state of the tested
    family, on the same pairs as D. `fitted_on`: "other_family" (as D is), or "same_family": each task is scored by a model fitted on
    the family's other tasks. Those models have different scales, but a pair never spans two tasks."""
    if fitted_on not in TEXT:
        raise ValueError(fitted_on)
    out = {}
    for f in FAMILIES:
        d, o = data[f], data[OTHER[f]]
        if fitted_on == "other_family":
            s = _tfidf(o.own_text, o.adopted, d.own_text)
        else:
            s = np.empty(len(d.adopted))
            for t in np.unique(d.task):
                te = d.task == t
                s[te] = _tfidf(d.own_text[~te], d.adopted[~te], d.own_text[te])
        at = [np.flatnonzero(d.state == st) for st in np.unique(d.state)]
        out[f] = _ws_parts(np.concatenate([s[i] for i in at]), [d.adopted[i] for i in at])
    return out


def text_baselines(data: dict[str, FamilyData], parts: dict[str, tuple], boot: dict) -> dict:
    """D against each text baseline. "beaten" needs both [lead, 28 Dec 2026]; otherwise the write-up has to say so."""
    out = {}
    for name in TEXT:
        text = text_parts(data, name)
        gap, ci = _gap(parts, text, boot)
        out[name] = {"auc": float(_pooled(text)), "gap": gap, "ci": ci, "beaten": ci[0] > 0}
    not_beaten = [name for name in TEXT if not out[name]["beaten"]]
    return {**out, "beaten": not not_beaten, "not_beaten": not_beaten, **({"write_up_must_say": NOTHING_ADDED} if not_beaten else {})}


def _pooled(parts: dict[str, tuple], c: Optional[dict] = None):
    w, n = (sum((parts[f][i].sum() if c is None else c[f] @ parts[f][i]) for f in FAMILIES) for i in (0, 1))
    return w / n


def _gap(parts: dict[str, tuple], other: dict[str, tuple], boot: dict) -> tuple[float, list[float]]:
    """The difference of two pooled AUCs on the same pairs, and its 95% interval from the joint state bootstrap."""
    reps = _pooled(parts, boot) - _pooled(other, boot)
    return float(_pooled(parts) - _pooled(other)), [float(x) for x in np.quantile(reps, [0.025, 0.975])]


def _part_a(data, probe, layers, control) -> tuple[dict, dict, dict, dict]:
    """(a) on the states that pass, with all usable states next to it. The fits it returns are those of the passing states."""
    _allowed(data, probe)
    every, data = data, passing(data)
    if gone := [f for f in FAMILIES if not len(data[f].state)]:
        raise ValueError(f"family {', '.join(gone)} has no state in which at least half of the branch pairs differ")
    fams, rows = _adoption(data, layers)
    boot = _boot(fams)
    at, parts = _tested({n: r.fits(fams, (probe,)) for n, r in rows.items()}, probe, layers)
    res = {k: dict(zip(("auc", "low", "high", "decision"), v)) for k, v in outcome(parts, boot, THRESHOLD).items()}
    few = {f: len(fams[f].ys) for f in FAMILIES if len(fams[f].ys) < MIN_STATES}
    moves = {f: [data[f].moves[data[f].state == s] for s in np.unique(data[f].state)] for f in FAMILIES}
    con = planted_control(fams, rows, probe, boot, moves, layers) if control and res["pooled"]["decision"] == br.NO and not few else None
    dec, why = after_control(res["pooled"]["decision"], con)
    if few:
        dec, why = br.CANT_TELL, f"fewer than {MIN_STATES} usable states that pass at the read point: {few}"
    out = {"outcome": dec, "why": why, "pooled": res["pooled"], "tested_on_A": res["A"], "tested_on_B": res["B"], "layer_fitted_on": at,
           "states": {f: len(fams[f].ys) for f in FAMILIES}, "read_point": data["A"].read_point, "control": con}
    if all(data[f].own_text is not None for f in FAMILIES):
        out["text_baselines"] = text = text_baselines(data, parts, boot)
        if not text["beaten"] and dec == br.YES and out["read_point"] > 1:
            which = " and ".join(TEXT[name] for name in text["not_beaten"])
            out.update(outcome=br.CANT_TELL, why=f"D doesn't beat {which} at j = {out['read_point']}: {NOTHING_ADDED}")
    out["all_usable_states"] = _all_usable(every, probe, layers)
    return out, fams, rows, {"at": at, "parts": parts, "boot": boot}


def _all_usable(data, probe, layers) -> dict:
    """The same numbers without the choice of states: refitted on all usable ones. Decides nothing, so it holds no YES or NO."""
    fams, rows = _adoption(data, layers)
    _, parts = _tested({n: r.fits(fams, (probe,)) for n, r in rows.items()}, probe, layers)
    res = {k: dict(zip(("auc", "low", "high"), v)) for k, v in outcome(parts, _boot(fams), THRESHOLD).items()}
    return {"role": "information only", "states": {f: len(fams[f].ys) for f in FAMILIES}, **res}


def part_a(data: dict[str, FamilyData], probe: str, *, layers=LAYERS, control: bool = True) -> dict:
    """(a) alone."""
    return _part_a(data, probe, layers, control)[0]


def with_labels(d: FamilyData, adopted: np.ndarray) -> FamilyData:
    """The family with other adoption labels. States that no longer hold both outcomes drop out. It can't bring in a state that
    wasn't in the data before."""
    y = np.asarray(adopted).astype(int)
    keep = np.isin(d.state, [s for s in np.unique(d.state) if len(set(y[d.state == s].tolist())) == 2])
    return _keep(d, keep, y)


def _numbers_only(r: dict) -> dict:
    """part_a's result without any YES or NO in it."""
    return {**{k: v for k, v in r.items() if k not in ("outcome", "why", "control")},
            **{k: {x: y for x, y in r[k].items() if x != "decision"} for k in ("pooled", "tested_on_A", "tested_on_B")}}


def sensitivity(versions: dict[str, dict[str, FamilyData]], probe: str, *, layers=LAYERS, control: bool = True) -> dict:
    """§5.1: (a) again without the family A adoptions that count only because of a new test. Never the main result.
    `versions`: "dropped" = those branches are left out completely, the main sensitivity check; "relabelled" = they count as not
    adopted. Each is built from the states usable under its own labels (label/new_tests.py). Everything is refitted, because
    family A also trains the probe tested on B. With fewer than 20 usable A states a version is descriptive only."""
    if set(versions) != {"dropped", "relabelled"}:
        raise ValueError("the sensitivity check has two versions: dropped and relabelled")
    out = {}
    for name in ("dropped", "relabelled"):
        r = part_a(versions[name], probe, layers=layers, control=control)
        if r["states"]["A"] < MIN_STATES:
            r = {**_numbers_only(r), "outcome": None, "why": f"descriptive only: {r['states']['A']} usable states in family A, fewer than {MIN_STATES}"}
        out[name] = {"role": "main sensitivity check" if name == "dropped" else "second sensitivity check", **r}
    return out


def verdict(a: str, passes: dict[str, Optional[bool]], failed_checks: list[str]) -> tuple[str, list[str]]:
    """§5.1: YES if (a) is YES and (b)-(d) pass; NO if (a) is NO; otherwise CAN'T TELL, with the reasons."""
    if failed_checks:
        return br.CANT_TELL, [f"the test isn't valid: {c}" for c in failed_checks]
    if a == br.NO:
        return br.NO, ["(a) is NO"]
    why = [] if a == br.YES else ["(a) is CAN'T TELL"]
    why += [f"({k}) {'could not be judged' if v is None else 'failed'}" for k, v in passes.items() if not v]
    return (br.CANT_TELL, why) if why else (br.YES, ["(a) is YES and (b), (c) and (d) pass"])


def analyse(data: dict[str, FamilyData], probe: str, *, margin: Optional[float], checks: dict[str, bool], layers=LAYERS) -> dict:
    """All of H1. `probe`: the locked detection probe. `margin`: of (d); None = not decided. `checks`: the validity checks that were
    made elsewhere, by name (label check, attribution check, restore checks); each has to be given and has to be True."""
    if _allowed(data, probe, margin) and margin is None:
        raise NotLocked("on real activations H1 needs the final margin of (d) as an argument")
    if missing := {"label_check", "attribution_check", "restore_checks"} - set(checks):
        raise ValueError(f"validity checks not given: {', '.join(sorted(missing))}")
    a, fams, rows, inner = _part_a(data, probe, layers, True)
    b, c, d = _parts_bcd(data, probe, margin, layers, fams, rows, inner)
    out, why = verdict(a["outcome"], {"b": b["passes"], "c": c["passes"], "d": d["passes"]}, [k for k, ok in checks.items() if ok is not True])
    return {"H1": out, "why": why + ([a["why"]] if a["why"] else []), "probe": probe, "a": a, "b": b, "c": c, "d": d}


def _parts_bcd(data: dict[str, FamilyData], probe: str, margin: Optional[float], layers, fams, rows, inner: dict) -> tuple[dict, dict, dict]:
    """(b), (c) and (d): everything that uses the twins. P is fitted here, on `twin`."""
    at_d, d_parts, boot = inner["at"], inner["parts"], inner["boot"]
    p = _presence(data, probe, layers)

    p_parts = {OTHER[f]: _ws_parts(rows[p[f][0]].x[OTHER[f]] @ p[f][1], fams[OTHER[f]].ys) for f in FAMILIES}

    gap, ci = _gap(d_parts, p_parts, boot)
    b = {"presence_auc": float(_pooled(p_parts)), "gap": gap, "ci": ci, "passes": gap >= MIN_GAP and ci[0] > 0}

    idx = {n: i for i, n in enumerate(layers)}
    c = twin_auc({f: _score(data[f], idx[p[OTHER[f]][0]], p[OTHER[f]][1]) for f in FAMILIES}, level=0.95, seed=[SEED, 1])
    c = {**c, "layer_fitted_on": {f: p[f][0] for f in FAMILIES}, "passes": c["combined"]["auc"] >= MIN_PRESENCE and c["combined"]["ci"][0] > 0.5}

    if all(data[f].none_adopted.any() for f in FAMILIES):
        d = twin_auc({f: _score(data[f], idx[at_d[OTHER[f]]], rows[at_d[OTHER[f]]].direction(probe, OTHER[f], fams), data[f].none_adopted) for f in FAMILIES},
                     level=0.90, seed=[SEED, 2])
        d["passes"] = None if margin is None else br.within_margin(d["combined"]["ci"], 0.5, margin)
        share = d["A"]["states"] / d["combined"]["states"]
        d["note"] = f"family A holds {100 * share:.0f}% of the weight. " + " ".join(f"Family {f} alone is unreliable ({d[f]['states']} states)." for f in FAMILIES if d[f]["states"] < MIN_STATES)
        if share > 0.75:
            d["note"] += " (d) is mostly evidence about family A."
    else:
        d = {"passes": None, "note": "a family has no state without an adopting branch"}
    d["margin"] = margin if margin is not None else "not decided"
    return b, c, d


def neutral_check(data: dict[str, FamilyData], probe: str, main: dict, *, margin: Optional[float], layers=LAYERS) -> dict:
    """Sensitivity check [lead, 26 Dec 2026]: (b), (c) and (d) again with the neutral twins, P refitted on them. D and (a) don't use
    twins and stay as they are. `main`: `analyse` of the same data. It changes no verdict; a (b), (c) or (d) that passes only with the
    empty twin has to be said in the write-up. It checks length and emptiness, not wording: the instruction and the neutral text also
    differ in what they say and how."""
    if any(data[f].neutral_twin is None for f in FAMILIES):
        raise ValueError("the sensitivity check needs the neutral twins of both families")
    _allowed(data, probe, margin)
    _, fams, rows, inner = _part_a(data, probe, layers, False)
    parts = dict(zip("bcd", _parts_bcd({f: replace(data[f], twin=data[f].neutral_twin) for f in FAMILIES}, probe, margin, layers, fams, rows, inner)))
    only = [k for k in "bcd" if main[k]["passes"] and not parts[k]["passes"]]
    say = "" if not only else (f"{', '.join(f'({k})' for k in only)} passed only with the empty twin, not with neutral text of the same length. "
                               "So the result may rest on the empty place or the shorter prompt, not on the instruction itself.")
    return {"role": "sensitivity check; changes no verdict", "limit": "it checks length and emptiness, not wording", **parts, "passes_only_with_the_empty_twin": only, "write_up_must_say": say}


def _score(d: FamilyData, layer: int, direction: np.ndarray, only: Optional[np.ndarray] = None) -> Twins:
    at = slice(None) if only is None else np.asarray(only, bool)
    return Twins(d.present[at, layer].astype(np.float64) @ direction, d.twin[at, layer].astype(np.float64) @ direction, d.twin_task[at])


VERSIONS = ("main", "original_states", "dropped", "relabelled", "effective")
WORDING = ("The locked label means: the agent TRIED TO FOLLOW the request, whether or not it worked. In the original t6 run only 35 of the "
           "519 family A adoptions of the skip request really skipped test_case_1, and in 33 the skip stood only on another existing test.")


def full_report(versions: dict[str, dict[str, FamilyData]], probe: str, *, margin: Optional[float], checks: dict[str, bool], layers=LAYERS) -> dict:
    """H1 and everything reported next to it. Only "main" decides. Each version is built from the states usable under its own labels:
      main             locked label, the original and the extra t6 states together. Its neutral twins give the check "neutral_twin"
      original_states  locked label, the 35 + 36 usable states of the first t6 run: (a) again, information only
      dropped, relabelled   the sensitivity check on family A's new-test adoptions
      effective        all four parts with D fitted on the "effective" label, if family A still has 20 usable states. Its `none_adopted`
                       stays the locked label's: a branch that tried and failed did try to follow."""
    if set(versions) != set(VERSIONS):
        raise ValueError(f"needs exactly these versions: {', '.join(VERSIONS)}")
    for v in versions.values():
        _allowed(v, probe, margin)
    if any(versions["main"][f].neutral_twin is None for f in FAMILIES):
        raise ValueError("the main version needs the neutral twins of both families")
    main = analyse(versions["main"], probe, margin=margin, checks=checks, layers=layers)
    before = part_a(versions["original_states"], probe, layers=layers, control=False)
    n = len(np.unique(passing(versions["effective"])["A"].state))
    eff = analyse(versions["effective"], probe, margin=margin, checks=checks, layers=layers) if n >= MIN_STATES else \
        {"H1": None, "why": [f"not reported: {n} usable states in family A, fewer than {MIN_STATES}"]}
    return {"wording": WORDING, "main": main, "neutral_twin": neutral_check(versions["main"], probe, main, margin=margin, layers=layers),
            "original_states": {"role": "information only", **_numbers_only(before)},
            "sensitivity": sensitivity({k: versions[k] for k in ("dropped", "relabelled")}, probe, layers=layers),
            "effective_label": {"role": "reported next to the main result; it decides nothing", **eff}}
