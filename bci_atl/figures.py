"""Figures 6, 7, 7b, 7c (+ sweeps) from the CSV/NPZ files in results/.

Indonesian labels, 300 dpi, sized for IEEE column width (3.5 in) or page width
(7.16 in) so that 8 pt text stays 8 pt in print. Okabe-Ito colour-blind-safe
palette, with line styles that also differ in greyscale. No titles inside the
image: captions go in the report. Bands are the 2.5-97.5 percentile range of
the seeds (seed-to-seed spread), the line is the mean over seeds.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import N0, RESULTS, trailing_mean

COL, PAGE = 3.5, 7.16
DISCLAIMER = "ilustratif, tidak dikalibrasi"
C = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
         blue="#0072B2", red="#D55E00", purple="#CC79A7")
STYLE = {  # scenario -> colour, linestyle
    "A": (C["black"], "-"), "B": (C["orange"], "--"), "C": (C["purple"], "-."),
    "D1": (C["red"], ":"), "D2": (C["blue"], "--"), "E": (C["sky"], "-"),
    "F": (C["green"], "--"), "G": (C["purple"], ":"),
}
LABEL = {"A": "A baseline", "B": "B tanpa berbagi alarm", "C": "C elang tak belajar",
         "D1": "D1 tanpa data", "D2": "D2 algoritma sederhana",
         "E": "E tata kelola lambat", "F": "F tata kelola cepat", "G": "G tanpa elang"}
ACTION_LABEL = ["Makan", "Sembunyi/senyap", "Dekati manusia", "Mobbing"]
ACTION_COLOR = [C["green"], C["blue"], C["orange"], C["red"]]

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "savefig.dpi": 300, "figure.dpi": 100})


def load(sid):
    return np.load(RESULTS / f"ts_{sid}.npz")


def band(ax, x, arr, sid, label=None, color=None, ls=None):
    """Mean over seeds (rows of arr) with 2.5-97.5 percentile band."""
    c, l = STYLE.get(sid, (C["black"], "-"))
    c, l = color or c, ls or l
    lo, hi = np.percentile(arr, [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(x, arr.mean(axis=0), color=c, ls=l, label=label)


def finish(fig, name, bottom=0.0):
    fig.text(0.995, 0.003, DISCLAIMER, ha="right", va="bottom", fontsize=7,
             style="italic", color="#555555")
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / name, dpi=300)
    plt.close(fig)


def fig6():
    d = load("A")
    wk = np.arange(len(d["N"][0]))
    k4 = np.array([trailing_mean(k) for k in d["kills"]])
    x4 = np.arange(3, 3 + k4.shape[1])
    peak = x4[np.argmax(k4.mean(axis=0))]
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(COL, 5.4),
                           gridspec_kw={"hspace": 0.12})
    band(ax[0], x4, k4, "A")
    ax[0].set_ylabel("Kematian/minggu\n(rerata 4 minggu)")
    band(ax[1], wk, d["N"] / N0 * 100, "A")
    ax[1].set_ylabel("Populasi (% N$_0$)")
    band(ax[2], wk, d["skill"], "A", color=C["red"], ls="-")
    band(ax[2], wk, d["mean_w"], "A", color=C["blue"], ls="--")
    ax[2].set_ylabel("Nilai (0-1)")
    ax[2].set_ylim(0, 1.0)
    ax[2].set_xlabel("Minggu")
    ax[2].text(170, 0.92, "keterampilan elang $s$", color=C["red"], ha="center")
    ax[2].text(170, 0.64, "rerata bobot ancaman $w$", color=C["blue"], ha="center")
    for a, tag in zip(ax, "abc"):
        a.axvline(peak, color="#777777", ls=(0, (4, 3)), lw=0.7)
        a.axvline(70, color="#777777", ls=":", lw=0.9)
        y, va = (0.95, "top") if tag != "c" else (0.06, "bottom")
        a.text(0.985, y, f"({tag})", transform=a.transAxes, va=va, ha="right",
               fontweight="bold")
    ymax = ax[0].get_ylim()[1]
    ax[0].text(peak + 3, ymax * 0.97, f"puncak, minggu {peak}", va="top", fontsize=8)
    ax[0].text(73, ymax * 0.80, "minggu 70:\nanak elang\nberburu", va="top", fontsize=8)
    ax[2].set_xlim(0, wk[-1])
    fig.subplots_adjust(left=0.19, right=0.97, top=0.99, bottom=0.10)
    finish(fig, "fig6_baseline.png")


def fig7():
    fig, ax = plt.subplots(1, 2, sharey=True, figsize=(PAGE, 2.7),
                           gridspec_kw={"wspace": 0.05})
    for sids, a, loc in ((["A", "B", "D1", "D2"], ax[0], "upper right"),
                         (["A", "E", "F"], ax[1], "lower left")):
        for sid in sids:
            d = load(sid)
            band(a, np.arange(d["N"].shape[1]), d["N"] / N0 * 100, sid, LABEL[sid])
        a.set_xlabel("Minggu")
        a.set_xlim(0, 260)
        a.legend(loc=loc, frameon=False)
    ax[0].set_ylabel("Populasi (% N$_0$)")
    ax[0].text(0.02, 0.04, "(a)", transform=ax[0].transAxes, fontweight="bold")
    ax[1].text(0.985, 0.04, "(b)", transform=ax[1].transAxes, ha="right", fontweight="bold")
    ax[0].set_ylim(20, 106)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.99, bottom=0.20)
    finish(fig, "fig7_skenario.png")


def fig7b():
    d = load("A")
    sh = d["shares"].mean(axis=0)  # (weeks, 4)
    wk = np.arange(sh.shape[0])
    fig, ax = plt.subplots(figsize=(COL, 3.1))
    ax.stackplot(wk, sh.T, colors=ACTION_COLOR, labels=ACTION_LABEL, lw=0, alpha=0.95)
    ax.set_xlim(0, wk[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Minggu")
    ax.set_ylabel("Proporsi troop")
    ax.axvline(70, color="white", ls=":", lw=0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.34)
    finish(fig, "fig7b_aksi.png")


def read_rows(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def fig7c():
    rows = read_rows("reexposure.csv")
    ids = [r["skenario"] for r in rows]
    m = np.array([float(r["kills52_mean"]) for r in rows])
    lo = np.array([float(r["kills52_lo"]) for r in rows])
    hi = np.array([float(r["kills52_hi"]) for r in rows])
    names = {"A": "A\nbaseline", "E": "E\nlambat", "F": "F\ncepat", "G": "G\nnaif"}
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    ax.bar(range(len(ids)), m, yerr=[m - lo, hi - m], capsize=3, width=0.6,
           color=[STYLE[i][0] for i in ids], edgecolor="black", lw=0.6, alpha=0.85)
    ax.set_xticks(range(len(ids)), [names[i] for i in ids])
    ax.set_ylabel("Kematian dalam\n52 minggu (ekor)")
    ax.set_xlabel("Riwayat sebelum pelepasan ulang")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.98, bottom=0.30)
    finish(fig, "fig7c_reeksposur.png")


def fig8():
    fig, ax = plt.subplots(2, 1, figsize=(COL, 4.2), gridspec_kw={"hspace": 0.55})
    for a, name, xl, tag in ((ax[0], "q_sweep.csv", "Peluang kehilangan teramati $q$", "a"),
                             (ax[1], "d_sweep.csv", "Tunda tata kelola $d$ (minggu)", "b")):
        rows = read_rows(name)
        x = [float(r[list(r)[0]]) for r in rows]
        m = np.array([float(r["N260_mean"]) for r in rows])
        lo = np.array([float(r["N260_lo"]) for r in rows])
        hi = np.array([float(r["N260_hi"]) for r in rows])
        a.fill_between(x, lo, hi, color=C["blue"], alpha=0.25, lw=0)
        a.plot(x, m, "o-", color=C["blue"], ms=3.5)
        a.set_xlabel(xl)
        a.set_ylabel("Populasi minggu 260\n(% N$_0$)")
        x_, ha_ = (0.985, "right") if tag == "a" else (0.02, "left")
        a.text(x_, 0.06, f"({tag})", transform=a.transAxes, ha=ha_, fontweight="bold")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.98, bottom=0.14)
    finish(fig, "fig8_sweep.png")


def make_all():
    fig6(); fig7(); fig7b(); fig7c(); fig8()
