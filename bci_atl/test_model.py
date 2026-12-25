import numpy as np
import pytest

from bci_atl.model import Params, Troops, SPECIES

def test_start_population_is_1800():
    t = Troops.create(Params())
    assert t.n.sum() == 1800
    for k, sp in enumerate(SPECIES):
        assert t.n[t.species == k].sum() == sp.population

from bci_atl.model import (Params, Troops, SPECIES, amati, pilih_aksi,
                           siarkan_alarm, belajar, MAKAN, SEMBUNYI_SENYAP,
                           DEKATI_MANUSIA, MOBBING)

CAP, HOW, SPI = 0, 40, 65  # index of one capuchin, howler, spider-monkey troop


def alert_troops(w):
    p = Params()
    tr = Troops.create(p)
    tr.w[:] = w
    return p, tr


def test_species_index_layout():
    _, tr = alert_troops(0.0)
    assert (tr.species[[CAP, HOW, SPI]] == [0, 1, 2]).all()


def test_naive_troops_eat():
    p, tr = alert_troops(0.0)
    T = len(tr.n)
    alert, act = pilih_aksi(tr, np.ones(T, bool), tr.column("near_humans"), p)
    assert not alert.any() and (act == MAKAN).all()


def test_action_branches_when_alert():
    p, tr = alert_troops(1.0)
    T = len(tr.n)
    human = tr.column("near_humans")
    _, act = pilih_aksi(tr, np.ones(T, bool), human, p)        # mixed encounter
    assert act[CAP] == MOBBING and act[HOW] == MOBBING
    assert act[SPI] == SEMBUNYI_SENYAP                          # cannot mob
    _, act = pilih_aksi(tr, np.zeros(T, bool), human, p)        # not mixed
    assert act[CAP] == DEKATI_MANUSIA and act[HOW] == SEMBUNYI_SENYAP
    tr.n[CAP] = 5                                               # too small to mob
    _, act = pilih_aksi(tr, np.ones(T, bool), human, p)
    assert act[CAP] == DEKATI_MANUSIA


def test_simple_algorithm_only_hides():
    p, tr = alert_troops(1.0)
    p.simple_algorithm = True
    T = len(tr.n)
    _, act = pilih_aksi(tr, np.ones(T, bool), tr.column("near_humans"), p)
    assert (act == SEMBUNYI_SENYAP).all()


def test_alarm_weights():
    p = Params()
    alert = np.array([True, True, True, False])
    kills = np.array([1, 0, 0, 1])
    attacked = np.array([True, True, False, True])
    # loss 1.0 + attacked-no-loss 0.3 + quiet 0.0; non-alert troop is silent
    assert siarkan_alarm(alert, kills, attacked, p) == pytest.approx(1.3)


def test_b1_and_habituation():
    p, tr = alert_troops(0.02)
    kills = np.zeros(len(tr.n), dtype=int)
    kills[0] = 1
    obs = belajar(tr, kills, p, np.random.default_rng(0))
    assert obs[0] and not obs[1:].any()
    assert tr.w[0] == pytest.approx(0.02 + 0.25 * 0.98)
    assert tr.theta[0] == pytest.approx(0.45 - 0.03)
    assert tr.w[1] == pytest.approx(0.02 * 0.99)               # habituation
    assert tr.theta[1] == pytest.approx(0.45)


def test_theta_has_floor():
    p, tr = alert_troops(0.1)
    tr.theta[:] = 0.26
    belajar(tr, np.ones(len(tr.n), dtype=int), p, np.random.default_rng(0))
    assert (tr.theta == p.theta_min).all()


def test_no_data_no_learning():
    p, tr = alert_troops(0.3)
    p.q = 0.0
    belajar(tr, np.ones(len(tr.n), dtype=int), p, np.random.default_rng(0))
    assert np.allclose(tr.w, 0.3 * 0.99) and (tr.theta == 0.45).all()


def test_no_sharing_nobody_hears():
    p = Params(sharing=False)
    tr = Troops.create(p)
    heard, _, _ = amati(tr, 1e6, p, np.random.default_rng(0))
    assert not heard.any()


def test_humans_only_near_capuchins():
    p = Params(p_human=1.0)
    tr = Troops.create(p)
    _, _, human = amati(tr, 0.0, p, np.random.default_rng(0))
    assert (human == (tr.species == 0)).all()