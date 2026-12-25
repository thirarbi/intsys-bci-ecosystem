from dataclasses import replace

import numpy as np
import pytest

from bci_atl.model import (Params, Troops, EaglePair, Supervisor, run,
                           MAKAN, SEMBUNYI_SENYAP)

SEED = 7


@pytest.fixture(scope="module")
def base():
    return run(Params(), SEED)


def naive_week(p, skill, t=0, alert=False, action=MAKAN, seed=0):
    tr = Troops.create(p)
    T = len(tr.n)
    eagles = EaglePair(skill)
    kills, attacked = eagles.berburu(
        t, tr, np.full(T, alert), np.full(T, action), p, np.random.default_rng(seed))
    return eagles, kills, attacked


# ---------------------------------------------------------------- eagles
def test_hunt_counts():
    p = Params()
    e = EaglePair(0.3)
    assert e.n_hunts(0, p) == (24, 0)
    assert e.n_hunts(69, p) == (24, 0)
    assert e.n_hunts(70, p) == (24, 8)          # int(2*12*0.35) = 8 [20:11]
    e.present = False
    assert e.n_hunts(100, p) == (0, 0)


def test_zero_skill_no_kills():
    _, kills, attacked = naive_week(Params(), skill=0.0)
    assert kills.sum() == 0 and attacked.any()


def test_certain_skill_kills_every_hunt():
    _, kills, _ = naive_week(Params(), skill=1.0)
    assert kills.sum() == 24                     # naive troops: vulnerability 1.0


def test_skill_update_r1():
    p = Params(skill0=0.5)
    e, kills, _ = naive_week(p, skill=0.5)
    expected = 0.5 + p.gamma * (kills.sum() / 2) * (1 - 0.5 / p.skill_max) * 0.5
    assert e.skill == pytest.approx(expected)


def test_skill_fixed_when_eagle_learning_off():
    p = Params(eagle_learning=False)
    e, _, _ = naive_week(p, skill=0.5)
    assert e.skill == 0.5


def test_skill_never_exceeds_max():
    r = run(Params(skill0=0.84, weeks=120), SEED)
    assert r.skill.max() <= Params().skill_max + 1e-12


def test_flush_ambush_needs_pair_and_alert_target():
    big = replace(Params(), flush_mult=1000.0)
    # alert troops hiding (vulnerability 0.25): the multiplier makes every pair hunt succeed
    _, k, _ = naive_week(big, 0.5, alert=True, action=SEMBUNYI_SENYAP)
    assert k.sum() == 24
    # same, but a lone eagle cannot flush-ambush
    _, k, _ = naive_week(replace(big, n_adults=1), 0.5, alert=True, action=SEMBUNYI_SENYAP)
    assert k.sum() < 12
    # fledglings hunt solitary: 24 certain pair kills + 8 hunts at 0.5*0.25
    _, k, _ = naive_week(big, 0.5, t=70, alert=True, action=SEMBUNYI_SENYAP)
    assert 24 <= k.sum() < 32


# ------------------------------------------------------------ supervisor
def test_supervisor_delay():
    e = EaglePair(0.3)
    s = Supervisor(k_star=10, delay=2)
    s.evaluasi(4, 10, e)                         # kills == K*: not a breach
    assert e.present and s.breach_week is None
    s.evaluasi(5, 11, e)
    s.evaluasi(6, 0, e)                          # later quiet week does not cancel
    assert e.present
    s.evaluasi(7, 0, e)
    assert not e.present


def test_supervisor_no_delay_and_no_limit():
    e = EaglePair(0.3)
    Supervisor(10, 0).evaluasi(3, 11, e)
    assert not e.present
    e2 = EaglePair(0.3)
    Supervisor(float("inf"), 0).evaluasi(3, 1e9, e2)
    assert e2.present


# ------------------------------------------------------------ invariants
def test_same_seed_same_result():
    a, b = run(Params(weeks=60), 3), run(Params(weeks=60), 3)
    assert np.array_equal(a.N, b.N) and np.array_equal(a.kills, b.kills)


def test_different_seed_differs():
    assert not np.array_equal(run(Params(weeks=60), 3).kills, run(Params(weeks=60), 4).kills)


def test_state_bounds(base):
    tr, p = base.troops, Params()
    assert np.all((tr.w >= 0) & (tr.w <= 1))
    assert np.all(tr.theta >= p.theta_min)
    assert np.all(tr.n >= 0)
    assert np.all(tr.n <= p.cap_factor * tr.n_start + 1e-9)
    assert np.all(base.N_species.sum(axis=1) == pytest.approx(base.N))


def test_bookkeeping(base):
    assert np.allclose(base.N[1:], base.N[:-1] + base.growth - base.kills)


def test_no_predator_no_kills():
    r = run(Params(n_adults=0, weeks=100), SEED)
    assert r.kills.sum() == 0 and r.N[-1] > r.N[0]


def test_no_data_means_w_never_rises():
    r = run(Params(q=0.0, weeks=100), SEED)
    assert np.all(np.diff(r.mean_w) <= 1e-12)


def test_every_flowchart_branch_reached_in_A(base):
    assert all(v > 0 for v in base.branches.values()), base.branches


def test_removed_eagles_stop_killing():
    r = run(Params(k_star=10, delay=2, weeks=80), SEED)
    assert r.removed_week is not None
    assert r.kills[r.removed_week + 1:].sum() == 0
