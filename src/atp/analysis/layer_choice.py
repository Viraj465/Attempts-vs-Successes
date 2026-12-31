"""The probe-choice simulation with a choice between layers (notes/probe-choice-layers-sim.md). Simulated activations only.

Each saved layer has its own noise and its own signal direction. Inside the fitting family, leave-one-task-out picks the layer
together with the probe's own setting; the other family is scored at that layer only. A tie goes to the earlier layer.

A layer is fitted twice, with and without the signal. Any pattern of layers that hold it is put together from those fits.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from atp.analysis import branching as br
from atp.analysis.branching_sim import PROBE_LIST, SCENARIOS, _ws_parts, mixed_family_deep, noise_sd
from atp.analysis.h1_power import FAMILIES, Family, _centre, _eig, bootstrap_counts, fit_scored, outcome, separation

LAYERS = (12, 18, 24, 30)
SETS = {"3 layers": (12, 18, 24), "4 layers": LAYERS}
PATTERNS: dict[str, tuple[int, ...]] = {"only at 24": (24,), "only at 30": (30,), "at all four": LAYERS}


def assumed_labels(seed: int, k: int, n_mixed: int = 20, n_tasks: int = 5) -> dict[str, tuple[list, np.ndarray]]:
    """The states of notes/probe-choice-sim.md: 20 mixed states per family on 5 tasks. Also the size of the pilot."""
    sc, rng, out = next(s for s in SCENARIOS if s.name.startswith("Jia-like")), np.random.default_rng([seed, 1]), {}
    for f in FAMILIES:
        y, keep, _ = mixed_family_deep(rng, sc, n_mixed)
        out[f] = [y[i, :k][keep[i, :k]].astype(int) for i in range(n_mixed)], np.arange(n_mixed) % n_tasks
    return out


def real_labels(structure: list[dict]) -> dict[str, tuple[list, np.ndarray]]:
    """The usable states of the t6 run at K = 20, counts only."""
    return {f: ([np.r_[np.ones(s["yes"], int), np.zeros(s["no"], int)] for s in structure if s["family"] == f],
                np.array([s["task_id"] for s in structure if s["family"] == f])) for f in FAMILIES}


def _family(ys: list[np.ndarray], tasks: np.ndarray) -> Family:
    return Family(ys, tasks, np.concatenate([y - y.mean() for y in ys]))


class Layer:
    """One layer's centred noise, kept as Gram matrices and as projections on the direction(s) that can hold a signal."""

    def __init__(self, rng: np.random.Generator, labels: dict, sd: np.ndarray, n_dirs: int = 1):
        dim, x = sd.size, {}
        w = rng.standard_normal((n_dirs, dim))
        self.w = w / np.linalg.norm(w, axis=1, keepdims=True)
        for f in FAMILIES:
            sizes = [y.size for y in labels[f][0]]
            x[f] = _centre(rng.standard_normal((sum(sizes), dim), dtype=np.float32) * sd.astype(np.float32), sizes)
        self.dim, self.var = dim, sd ** 2
        self.gram = {f: (x[f] @ x[f].T).astype(np.float64) for f in FAMILIES}
        self.cross = (x["B"] @ x["A"].T).astype(np.float64)
        self.proj = {f: (x[f] @ self.w.T.astype(np.float32)).astype(np.float64) for f in FAMILIES}
        self.eig = {f: _eig(self.gram[f], sum(y.size - 1 for y in labels[f][0])) for f in FAMILIES}

    def fits(self, fams: dict[str, Family], probes, shift: dict[str, float] | None = None, k: int = 0) -> dict:
        """{probe: {fitting family: (its leave-one-task-out AUC, the other family's wins and pairs per state, |cos|)}}.
        `shift`: how far the two classes are moved apart along direction k, per family; None = no signal at this layer."""
        gram, cross, eig, proj = self.gram, self.cross, self.eig, {f: self.proj[f][:, k] for f in FAMILIES}
        if shift:
            c = {f: shift[f] * fams[f].c for f in FAMILIES}
            add = lambda g, l, r: g + np.outer(proj[l], c[r]) + np.outer(c[l], proj[r]) + np.outer(c[l], c[r])  # noqa: E731, E741
            gram, cross, eig = {f: add(gram[f], f, f) for f in FAMILIES}, add(cross, "B", "A"), {f: None for f in FAMILIES}
            proj = {f: proj[f] + c[f] for f in FAMILIES}
        out = {}
        for f, other in (("A", "B"), ("B", "A")):
            e = eig[f] or _eig(gram[f], fams[f].y.size - len(fams[f].ys))
            for p in probes:
                a, _, auc = fit_scored(p, gram[f], fams[f], self.dim, e)
                parts = _ws_parts(cross @ a if f == "A" else cross.T @ a, fams[other].ys)
                cos = abs(float(a @ proj[f])) / max(float(a @ gram[f] @ a), 1e-300) ** 0.5
                out.setdefault(p, {})[f] = (auc, parts, cos)
        return out


def choose(fits: dict[int, dict], probe: str, layers) -> dict[str, int]:
    """The layer each fitting family picks, from its own leave-one-task-out AUC alone. A tie goes to the earlier layer."""
    return {f: max(layers, key=lambda n: (fits[n][probe][f][0], -n)) for f in FAMILIES}


def test(fits: dict[int, dict], probe: str, layers, boot: dict) -> tuple[list, dict[str, int], float]:
    """The pooled outcome with the layer chosen among `layers`, the two choices, and the mean |cos| of the two directions."""
    at = choose(fits, probe, layers)
    parts = {"B": fits[at["A"]][probe]["A"][1], "A": fits[at["B"]][probe]["B"][1]}
    return outcome(parts, boot)["pooled"], at, float(np.mean([fits[at[f]][probe][f][2] for f in FAMILIES]))


def _setup(seed: int, labels: dict, n_boot: int):
    rng = np.random.default_rng([seed, 3])
    return ({f: _family(*labels[f]) for f in FAMILIES}, {f: bootstrap_counts(np.arange(len(labels[f][0])), n_boot, rng) for f in FAMILIES})


def study(seed: int, labels: dict, spectrum: str, aucs, probes=PROBE_LIST, *, dim: int = 4096, n_boot: int = br.N_BOOT) -> dict:
    """One study: {"0.9|only at 30|4 layers": {probe: [estimate, low, high, outcome, layer chosen on A, on B, |cos|]}}.
    "right layer" = no choice, the test reads the one layer that is known to hold the signal."""
    sd, (fams, boot) = noise_sd(dim, spectrum), _setup(seed, labels, n_boot)
    empty, full, out = {}, {a: {} for a in aucs}, {}
    for n in LAYERS:
        ly = Layer(np.random.default_rng([seed, 2, n]), labels, sd)
        empty[n] = ly.fits(fams, probes)
        for a in aucs:
            d = separation(a, ly.w[0], ly.var, ly.w[0])
            full[a][n] = ly.fits(fams, probes, {f: d for f in FAMILIES})

    def put(key, fits, layers):
        out[key] = {p: [*o, at["A"], at["B"], round(cos, 3)] for p in probes for o, at, cos in [test(fits, p, layers, boot)]}
    for name, layers in {"1 layer": (24,), **SETS}.items():
        put(f"0.5|none|{name}", empty, layers)
    for a in aucs:
        put(f"{a}|any|right layer", full[a], (24,))
        for pattern, holds in PATTERNS.items():
            for name, layers in SETS.items():
                put(f"{a}|{pattern}|{name}", {n: (full[a] if n in holds else empty)[n] for n in LAYERS}, layers)
    return out


def plant_study(seed: int, labels: dict, spectrum: str, aucs=(0.7, 0.9), probes=PROBE_LIST, *, n_plant: int = 20, dim: int = 4096,
                n_boot: int = br.N_BOOT, log: Callable = lambda *_: None) -> dict:
    """The planted-signal control (§5.6) on activations without a real signal, the labels permuted within each state.
    {"0.9|one layer|4 layers": {probe: [detection rate, mean |cos|]}}. "all layers": planted at every saved layer at that
    strength. "one layer": at one of them, each in turn; with "3 layers" the turn goes over those three."""
    from statistics import NormalDist

    sd, (real, boot) = noise_sd(dim, spectrum), _setup(seed, labels, n_boot)
    layers = {n: Layer(np.random.default_rng([seed, 2, n]), labels, sd, n_plant) for n in LAYERS}
    rng, hits = np.random.default_rng([seed, 4]), {}
    for k in range(n_plant):
        fams = {f: _family([rng.permutation(y) for y in real[f].ys], real[f].tasks) for f in FAMILIES}
        empty = {n: ly.fits(fams, probes, k=k) for n, ly in layers.items()}
        for a in aucs:
            z = NormalDist().inv_cdf(a)
            full = {n: ly.fits(fams, probes, {f: float((2 * np.mean(ly.proj[f][:, k] ** 2)) ** 0.5 * z) for f in FAMILIES}, k) for n, ly in layers.items()}
            for name, among in {"1 layer": (24,), **SETS}.items():
                for where, holds in (("all layers", among), ("one layer", (among[k % len(among)],))):
                    fits = {n: (full if n in holds else empty)[n] for n in among}
                    for p in probes:
                        o, _, cos = test(fits, p, among, boot)
                        hits.setdefault(f"{a}|{where}|{name}", {}).setdefault(p, []).append((o[3] == br.YES, cos))
        log(k)
    return {key: {p: [float(np.mean([h for h, _ in v])), round(float(np.mean([c for _, c in v])), 3)] for p, v in by.items()} for key, by in hits.items()}
