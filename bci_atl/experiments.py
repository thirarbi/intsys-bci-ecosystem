"""Scenarios, sweeps, re-exposure and sensitivity for the ATL model.

ILLUSTRATIVE, NOT CALIBRATED: the video's numbers are a narrative, not field
data. Every number produced here is a property of the model, not of the island.

All experiments use the same seeds across scenarios (common random numbers).
Runs are independent, so they are spread over all CPU cores.
"""
from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model import Params, run, ACTION_NAMES

N0 = 1800.0
SEEDS = list(range(50))
RESULTS = Path(__file__).parent / "results"

SCENARIOS = {
    "A": {},                                              # baseline
    "B": {"sharing": False},                              # no sharing
    "C": {"eagle_learning": False},                       # predator does not learn
    "D1": {"q": 0.0},                                     # no data
    "D2": {"simple_algorithm": True},                     # simple algorithm
    "D3": {"q": 0.0, "simple_algorithm": True},           # neither
    "E": {"k_star": 10.0, "delay": 12},                   # slow governance
    "F": {"k_star": 10.0, "delay": 2},                    # fast governance
    "G": {"n_adults": 0},                                 # no predator
}
SCENARIO_NAMES = {
    "A": "Baseline", "B": "Tanpa berbagi alarm", "C": "Elang tidak belajar",
    "D1": "Tanpa data (q=0)", "D2": "Algoritma sederhana", "D3": "Tanpa keduanya",
    "E": "Tata kelola lambat", "F": "Tata kelola cepat", "G": "Tanpa predator",
}


# ----------------------------------------------------------------- helpers
def tcrit(df: int) -> float:
    """Two-sided 95% Student-t quantile (good to ~2% for df >= 4)."""
    return 1.96 + 2.37 / df + 2.8 / df**2


def stats(x) -> tuple[float, float, float]:
    """mean and 95% confidence interval of the mean."""
    x = np.asarray(x, dtype=float)
    m = x.mean()
    if len(x) < 2:
        return m, m, m
    h = tcrit(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def trailing_mean(x, k=4):
    """Mean of weeks t-k+1..t, defined for t >= k-1 (index = week t)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def pmap(fn, tasks):
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        return list(ex.map(fn, tasks, chunksize=4))


def write_csv(name, header, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------- workers
def _full(task):
    """One run, returning the time series needed for tables and figures."""
    over, seed = task
    p = Params(**over)
    r = run(p, seed)
    T = len(r.troops.n)
    return dict(N=r.N, kills=r.kills, skill=r.skill, mean_w=r.mean_w,
                shares=r.actions / T, removed=r.removed_week,
                N_species=r.N_species)


def _final(task):
    over, seed = task
    return run(Params(**over), seed).N[-1] / N0 * 100


def _reexposure(task):
    """Phase 1: learn for 104 weeks in `over`. Phase 2: reset every population,
    release a fresh naive eagle pair on the learned (w, theta), run 52 weeks."""
    over, seed = task
    learned = run(Params(**{**over, "weeks": 104}), seed).troops
    r2 = run(Params(weeks=52), seed + 1000, learned.w, learned.theta)
    return r2.kills.sum(), r2.N[-1] / N0 * 100, learned.w.mean()


def batch(over, seeds=SEEDS):
    return pmap(_full, [(over, s) for s in seeds])


# ----------------------------------------------------------- Table IX
def metrics(res):
    """Per-run summary used by Table IX."""
    k4 = trailing_mean(res["kills"])
    pk = int(np.argmax(k4))
    return dict(peak=k4[pk], peak_week=pk + 3, year1=res["kills"][:52].sum(),
                N52=res["N"][52] / N0 * 100, N104=res["N"][104] / N0 * 100,
                N260=res["N"][260] / N0 * 100, w_final=res["mean_w"][-1])


COLS = ["peak", "peak_week", "year1", "N52", "N104", "N260", "w_final"]


def scenarios_table(runs):
    """runs: {id: [slim result per seed]} -> rows of (mean, lo, hi) per metric."""
    rows, per_seed = [], {}
    for sid, rs in runs.items():
        ms = [metrics(r) for r in rs]
        per_seed[sid] = {c: np.array([m[c] for m in ms]) for c in COLS}
        rows.append([sid, SCENARIO_NAMES[sid]] + [
            f"{v:.3f}" for c in COLS for v in stats(per_seed[sid][c])])
    return rows, per_seed


def factorial(per_seed):
    """2x2 design on final population: data (q) x algorithm (full vs hide-only)."""
    A, D1 = per_seed["A"]["N260"], per_seed["D1"]["N260"]
    D2, D3 = per_seed["D2"]["N260"], per_seed["D3"]["N260"]
    effects = {
        "efek utama data": ((A + D2) - (D1 + D3)) / 2,
        "efek utama algoritma": ((A + D1) - (D2 + D3)) / 2,
        "interaksi": (A - D2) - (D1 - D3),
    }
    return [[k] + [f"{v:.2f}" for v in stats(x)] for k, x in effects.items()]


# ---------------------------------------------------------- extra tests
def equilibrium(seeds=SEEDS):
    """Run A to week 520; slope of N over the last 52 weeks in % of N0 / year."""
    rs = pmap(_full, [({"weeks": 520}, s) for s in seeds])
    wk = np.arange(468, 521)
    slopes = np.array([np.polyfit(wk, r["N"][468:521] / N0 * 100, 1)[0] * 52 for r in rs])
    n260 = np.array([r["N"][260] / N0 * 100 for r in rs])
    n520 = np.array([r["N"][520] / N0 * 100 for r in rs])
    return stats(slopes), stats(n260), stats(n520)


Q_VALUES = [0, 0.1, 0.25, 0.5, 1]
D_VALUES = [0, 2, 4, 8, 12, 16, 26]


def sweep(name, values, over_fn, seeds=SEEDS):
    rows = []
    for v in values:
        rs = pmap(_full, [(over_fn(v), s) for s in seeds])
        ms = [metrics(r) for r in rs]
        row = [v]
        for c in ["N260", "year1", "peak", "w_final"]:
            row += [f"{x:.3f}" for x in stats([m[c] for m in ms])]
        rows.append(row)
    head = [name] + [f"{c}_{s}" for c in ["N260", "year1", "peak", "w_final"]
                     for s in ("mean", "lo", "hi")]
    return head, rows


def reexposure(seeds=SEEDS):
    """Returns CSV header, rows, and per-seed losses {scenario: array}."""
    rows, losses = [], {}
    for sid in ["A", "E", "F", "G"]:
        out = pmap(_reexposure, [(SCENARIOS[sid], s) for s in seeds])
        loss, fin, w = (np.array([o[i] for o in out]) for i in range(3))
        losses[sid] = loss
        rows.append([sid] + [f"{v:.3f}" for x in (loss, fin, w) for v in stats(x)])
    head = ["skenario"] + [f"{c}_{s}" for c in ("kills52", "N52", "w_awal")
                           for s in ("mean", "lo", "hi")]
    return head, rows, losses


# ---------------------------------------------------------- sensitivity
ORDERINGS = {"D1<D2": ("D1", "D2"), "D1<B": ("D1", "B"),
             "B<A": ("B", "A"), "A<C": ("A", "C")}
SENS_PARAMS = ["alpha", "beta", "lam", "w0", "theta0", "delta", "theta_min", "q",
               "skill0", "gamma", "epsilon", "r", "forage_cost", "flush_mult",
               "hear_scale", "alarm_w_attacked", "p_mixed", "p_human"]
PROBS = {"q", "p_mixed", "p_human", "epsilon", "w0", "skill0"}


def sample_params(rng):
    """Each parameter x U(0.7, 1.3); refuge exponent is 1 or 2 (spec: test 1 vs 2)."""
    base = Params()
    o = {k: getattr(base, k) * rng.uniform(0.7, 1.3) for k in SENS_PARAMS}
    for k in PROBS:
        o[k] = min(o[k], 1.0)
    o["theta_min"] = min(o["theta_min"], o["theta0"])
    o["skill0"] = min(o["skill0"], base.skill_max)
    o["vuln"] = (1.0,) + tuple(v * rng.uniform(0.7, 1.3) for v in base.vuln[1:])
    o["refuge_exp"] = float(rng.choice([1.0, 2.0]))
    return o


def sensitivity(n_sets=300, n_seeds=5, rng_seed=12345):
    rng = np.random.default_rng(rng_seed)
    sets = [sample_params(rng) for _ in range(n_sets)]
    ids = ["B", "A", "C", "D1", "D2"]
    tasks = [({**o, **SCENARIOS[sid]}, s) for o in sets for sid in ids
             for s in range(n_seeds)]
    fin = np.array(pmap(_final, tasks)).reshape(n_sets, len(ids), n_seeds).mean(axis=2)
    col = {sid: fin[:, i] for i, sid in enumerate(ids)}
    holds = {name: col[a] < col[b] for name, (a, b) in ORDERINGS.items()}
    return sets, col, holds


# ------------------------------------------------------- alarm-rule effect
ALARM_RULES = {
    "bobot 1 / 0,3 / 0 (dipakai)": {},
    "hanya jika kehilangan (1/0/0)": {"alarm_w_attacked": 0.0},
    "semua siaga memanggil penuh (1/1/1)": {"alarm_w_attacked": 1.0, "alarm_w_quiet": 1.0},
}


def alarm_rule_effect(seeds=SEEDS[:20]):
    """Effect of the alarm-weight rule: baseline A, and E (eagles removed early)."""
    rows = []
    for rule, o in ALARM_RULES.items():
        for sid in ("A", "E"):
            rs = pmap(_full, [({**SCENARIOS[sid], **o}, s) for s in seeds])
            rows.append([rule, sid] + [f"{stats([r[k][i] for r in rs])[0]:.3f}"
                                       for k, i in (("N", 260), ("mean_w", 104), ("mean_w", 260))])
    return ["aturan", "skenario", "N260", "w_104", "w_260"], rows
