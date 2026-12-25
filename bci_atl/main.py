"""Regenerates every result and figure:  python -m bci_atl.main

ILLUSTRATIVE, NOT CALIBRATED. Writes CSV, NPZ and PNG into bci_atl/results/.
"""
from __future__ import annotations

import time

import numpy as np

from . import experiments as E
from . import figures


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def ci_cell(row, i):
    return f"{float(row[2 + 3 * i]):.1f} [{float(row[3 + 3 * i]):.1f}, {float(row[4 + 3 * i]):.1f}]"


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    log("scenarios A-G, 50 seeds")
    runs = {sid: E.batch(o) for sid, o in E.SCENARIOS.items()}
    for sid, rs in runs.items():
        np.savez_compressed(
            E.RESULTS / f"ts_{sid}.npz" if E.RESULTS.exists() else _mk() / f"ts_{sid}.npz",
            N=np.array([r["N"] for r in rs]), kills=np.array([r["kills"] for r in rs]),
            skill=np.array([r["skill"] for r in rs]), mean_w=np.array([r["mean_w"] for r in rs]),
            shares=np.array([r["shares"] for r in rs]))
    rows, per_seed = E.scenarios_table(runs)
    head = ["id", "skenario"] + [f"{c}_{s}" for c in E.COLS for s in ("mean", "lo", "hi")]
    E.write_csv("table_ix.csv", head, rows)
    short = ["id", "skenario", "kill puncak/minggu", "minggu puncak", "kill tahun 1",
             "N52 (%)", "N104 (%)", "N260 (%)", "w akhir"]
    E.write_csv("table_ix_ringkas.md", short, [])  # placeholder replaced below
    with open(E.RESULTS / "table_ix.md", "w") as f:
        f.write(md_table(short, [r[:2] + [ci_cell(r, i) for i in range(7)] for r in rows]) + "\n")
    (E.RESULTS / "table_ix_ringkas.md").unlink()

    log("2x2 factorial")
    E.write_csv("factorial.csv", ["efek", "mean", "lo", "hi"], E.factorial(per_seed))

    log("equilibrium (A to week 520)")
    sl, n260, n520 = E.equilibrium()
    E.write_csv("equilibrium.csv", ["ukuran", "mean", "lo", "hi"],
                [["slope_%N0_per_tahun_minggu468-520", *map(lambda v: f"{v:.3f}", sl)],
                 ["N260_%", *map(lambda v: f"{v:.3f}", n260)],
                 ["N520_%", *map(lambda v: f"{v:.3f}", n520)]])

    log("q sweep")
    h, r = E.sweep("q", E.Q_VALUES, lambda q: {"q": float(q)})
    E.write_csv("q_sweep.csv", h, r)
    log("delay sweep")
    h, r = E.sweep("d", E.D_VALUES, lambda d: {"k_star": 10.0, "delay": int(d)})
    E.write_csv("d_sweep.csv", h, r)

    log("re-exposure")
    h, r, losses = E.reexposure()
    E.write_csv("reexposure.csv", h, r)

    log("alarm-rule effect")
    h, r = E.alarm_rule_effect()
    E.write_csv("alarm_rule.csv", h, r)

    log("refuge exponent 1 vs 2 (50 seeds)")
    rows = []
    for ex in (1.0, 2.0):
        for sid, o in E.SCENARIOS.items():
            fin = E.pmap(E._final, [({**o, "refuge_exp": ex}, s) for s in E.SEEDS])
            rows.append([ex, sid, *[f"{v:.2f}" for v in E.stats(fin)]])
    E.write_csv("refuge.csv", ["refuge_exp", "skenario", "N260_mean", "lo", "hi"], rows)

    log("sensitivity: 300 parameter sets x 5 scenarios x 5 seeds")
    sets, col, holds = E.sensitivity()
    exps = np.array([s["refuge_exp"] for s in sets])
    srows = []
    for name, ok in holds.items():
        srows.append([name, f"{ok.mean() * 100:.1f}", f"{ok[exps == 1].mean() * 100:.1f}",
                      f"{ok[exps == 2].mean() * 100:.1f}"])
    E.write_csv("sensitivity_summary.csv",
                ["urutan", "persen_berlaku", "refuge=1", "refuge=2"], srows)
    keys = E.SENS_PARAMS + ["refuge_exp"]
    E.write_csv("sensitivity_sets.csv",
                keys + [f"N260_{s}" for s in col] + list(holds),
                [[f"{s[k]:.5g}" for k in keys] + [f"{col[c][i]:.2f}" for c in col]
                 + [int(holds[h][i]) for h in holds] for i, s in enumerate(sets)])

    log("figures")
    figures.make_all()
    log("done")


def _mk():
    E.RESULTS.mkdir(exist_ok=True)
    return E.RESULTS


if __name__ == "__main__":
    main()
