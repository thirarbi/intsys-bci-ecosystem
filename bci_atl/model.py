"""
Agent-based model of Adaptive Threat Learning (ATL) on Barro Colorado Island

Two harpy eagles are released on an island whose monkeys have never met an
aerial predator. Each monkey troop is an agent that runs the ATL algorithm.
The eagle pair runs PREDATOR, and a human SUPERVISOR may withdraw the eagles.

Params are guesses chosen to shown mechanism.

TIMESTEP: 1 Week, synchronous updates. Actions are chosen form the start of week.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ===================================================
# ACTIONS
# ===================================================
MAKAN, SEMBUNYI_SENYAP, DEKATI_MANUSIA, MOBBING = 0,1,2,3
ACTION_NAMES = ("MAKAN", "SEMBUNYI_SENYAP", "DEKATI_MANUSIA", "MOBBING")

@dataclass(frozen=True)
class Species:
    name: str
    population: int # Init population
    troop_size: int
    preference: float # Eagle's prey preference
    can_mob: bool # Mobbing seen only in Capuchin and Howler
    near_humans: bool # Only Capuchins approach humans

SPECIES = (
    Species("kapusin", 800, 20, 1.00, True, True),
    Species("howler", 400, 16, 1.00, True, False),
    Species("laba-laba", 250, 20, 0.80, False, False),    # assumption
    Species("tamarin", 200, 8, 0.15, False, False),       # assumption; late target
    Species("monyet malam", 150, 5, 0.05, False, False),  # assumption
)

@dataclass
class Params:
    # --- prey: ATL learning rule (Fig. 5)
    alpha: float = 0.25        # B1: learning from own loss
    beta: float = 0.06         # R2: social learning from alarms
    lam: float = 0.01          # habituation per week
    w0: float = 0.02           # naive start
    theta0: float = 0.45
    delta: float = 0.03        # threshold drop per observed loss
    theta_min: float = 0.25
    q: float = 1.0             # chance that a loss is observed (data quality)
    # --- alarms
    hear_scale: float = 10.0       # P(hear) = 1 - exp(-weighted_broadcasts / hear_scale)
    alarm_w_loss: float = 1.0      # alert troop that lost a member
    alarm_w_attacked: float = 0.3  # alert troop attacked, no loss
    alarm_w_quiet: float = 0.0     # alert troop not attacked this week
    # --- prey: situations
    p_mixed: float = 0.5       # mixed-species encounter per week
    mob_min_size: float = 10.0
    p_human: float = 0.15      # human nearby per week (capuchin)
    # --- prey: growth
    r: float = 0.0035          # logistic rate per week
    cap_factor: float = 1.05   # capacity = cap_factor * start size
    forage_cost: float = 0.30  # growth penalty while alert
    # --- predator (R1)
    n_adults: int = 2
    attempts: int = 12         # hunts per eagle per week
    fledge_week: int = 70
    chick_eff: float = 0.35
    skill0: float = 0.30
    skill_max: float = 0.85
    gamma: float = 0.05
    epsilon: float = 0.10 # random target choice
    flush_mult: float = 1.4 # flush-ambush tactic
    refuge_exp: float = 2.0 # (n/n_start)^refuge_exp, assumption
    vuln: tuple = (1.0, 0.25, 0.25, 0.08)  # indexed by action
    # --- supervisor (B4)
    k_star: float = float("inf")  # weekly kill limit
    delay: int = 0                # review delay in weeks
    # --- scenario switches
    sharing: bool = True            # False: alarms are not transmitted (B)
    eagle_learning: bool = True     # False: skill fixed (C)
    simple_algorithm: bool = False  # True: alert troops can only hide (D2)
    weeks: int = 260


@dataclass
class Troops:
    """State of all troops, one array entry per troop (troop i = index i)."""
    species: np.ndarray   # index into SPECIES
    n: np.ndarray         # current size (float)
    n_start: np.ndarray
    w: np.ndarray         # threat weight in [0, 1]
    theta: np.ndarray     # alert threshold
    action: np.ndarray

    @classmethod
    def create(cls, p: Params) -> "Troops":
        species, sizes = [], []
        for k, sp in enumerate(SPECIES):
            m = round(sp.population / sp.troop_size)
            base, extra = divmod(sp.population, m)  # spread members evenly
            sizes += [base + 1] * extra + [base] * (m - extra)
            species += [k] * m
        n = np.array(sizes, dtype=float)
        T = len(n)
        return cls(np.array(species), n, n.copy(), np.full(T, p.w0),
                   np.full(T, p.theta0), np.full(T, MAKAN))

    def column(self, attr: str) -> np.ndarray:
        """Per-troop copy of a species attribute, e.g. column('can_mob')."""
        return np.array([getattr(SPECIES[k], attr) for k in self.species])

# ===================================================
# PREY: ATL
# ===================================================
def amati(troops, alarm_in, p, rng):
    """AMATI(Lingkungan): Whicih troops hear an alarm, meet another species, or have
    humans nearby this week"""

    T = len(troops.n)
    p_hear = 1 - np.exp(-alarm_in / p.hear_scale) if p.sharing else 0.0
    heard = rng.random(T) < p_hear
    mixed = rng.random(T) < p.p_mixed
    human = (rng.random(T) < p.p_human) & troops.column("near_humans")
    return heard, mixed, human


def pilih_aksi(troops, mixed, human, p):
    """Decision part of ATL: threshold test w >= theta, then the branches."""
    alert = troops.w >= troops.theta
    action = np.full(len(troops.n), MAKAN)
    if p.simple_algorithm:# Hide only
        action[alert] = SEMBUNYI_SENYAP
        return alert, action
    mob = alert & troops.column("can_mob") & (troops.n >= p.mob_min_size) & mixed
    near = alert & ~mob & human
    action[alert] = SEMBUNYI_SENYAP
    action[near] = DEKATI_MANUSIA
    action[mob] = MOBBING
    return alert, action


def siarkan_alarm(alert, kills, attacked, p):
    """SIARKAN_ALARM(): weighted number of broadcasts heard next week.
    Only alert troops call. A call backed by a loss counts fully, a call after
    an attack without loss counts less, and an alert troop that saw no eagle
    has nothing to call about. This stops alarms from triggering alarms
    forever once the eagles are gone."""
    lost = kills > 0
    weight = np.where(lost, p.alarm_w_loss,
                      np.where(attacked, p.alarm_w_attacked, p.alarm_w_quiet))
    return float(np.sum(weight[alert]))


def belajar(troops, kills, p, rng):
    """B1 [08:07] if a loss is observed (chance q), otherwise habituation."""
    observed = (kills > 0) & (rng.random(len(kills)) < p.q)
    w = troops.w
    troops.w = np.where(observed, w + p.alpha * (1 - w), (1 - p.lam) * w)
    troops.theta = np.where(observed,
                            np.maximum(p.theta_min, troops.theta - p.delta),
                            troops.theta)
    return observed

# ===================================================
# PREDATOR: EaglePair (R1)
# ===================================================
@dataclass
class EaglePair:
    skill: float
    present: bool = True

    def n_hunts(self, t, p):
        """(adult hunts, fledgling hunts) this week [20:11]."""
        if not self.present:
            return 0, 0
        adult = p.n_adults * p.attempts
        fledge = int(p.n_adults * p.attempts * p.chick_eff) if (
            t >= p.fledge_week and p.n_adults > 0) else 0
        return adult, fledge

    def berburu(self, t, troops, alert, action, p, rng):
        """PREDATOR: one week of hunting. Returns kills and attacked per troop.
        Sequential on purpose: each kill shrinks the troop, which lowers the
        next hunt's success through the refuge term (n/n_start)^refuge_exp."""
        T = len(troops.n)
        kills = np.zeros(T, dtype=int)
        attacked = np.zeros(T, dtype=bool)
        adult, fledge = self.n_hunts(t, p)
        n_now = troops.n.copy()
        pref = troops.column("preference")
        vuln = np.asarray(p.vuln)
        for h in range(adult + fledge):
            idx = np.flatnonzero(n_now >= 1)           # only troops with members
            if idx.size == 0:
                break
            if rng.random() < p.epsilon:                # random target [10:41]
                i = rng.choice(idx)
            else:                                       # preference * n/n_start
                wt = pref[idx] * n_now[idx] / troops.n_start[idx]
                i = rng.choice(idx, p=wt / wt.sum())
            # FLUSH_AMBUSH needs an alert target and both adults [15:04];
            # fledgling hunts are solitary
            pair_hunt = h < adult and p.n_adults >= 2
            mult = p.flush_mult if (alert[i] and pair_hunt) else 1.0
            ps = self.skill * vuln[action[i]] * mult * (
                n_now[i] / troops.n_start[i]) ** p.refuge_exp
            attacked[i] = True
            if rng.random() < min(1.0, ps):
                kills[i] += 1
                n_now[i] -= 1
        if p.eagle_learning and adult + fledge > 0:     # R1 [06:07]
            per_eagle = kills.sum() / ((adult + fledge) / p.attempts)
            self.skill += p.gamma * per_eagle * (1 - self.skill / p.skill_max) * 0.5
        return kills, attacked


# ===================================================
# SUPERVISOR (B4)
# ===================================================
@dataclass
class Supervisor:
    k_star: float          # weekly kill limit, fixed BEFORE release [22:55]
    delay: int             # review delay d in weeks [13:00]
    breach_week: int | None = None

    def evaluasi(self, t, total_kills, eagles):
        """If kills > K*, wait `delay` weeks, then withdraw the eagles."""
        if self.breach_week is None and total_kills > self.k_star:
            self.breach_week = t
        if self.breach_week is not None and t >= self.breach_week + self.delay:
            eagles.present = False


# ===================================================
# RUN
# ===================================================
@dataclass
class Result:
    p: Params
    N: np.ndarray            # total population at the start of week t, len weeks+1
    N_species: np.ndarray    # (weeks+1, n_species)
    kills: np.ndarray        # kills during week t
    growth: np.ndarray       # births minus nothing: logistic growth during week t
    skill: np.ndarray        # eagle skill at the start of week t
    mean_w: np.ndarray
    actions: np.ndarray      # (weeks, 4) troops per action during week t
    removed_week: int | None
    troops: Troops           # final state
    branches: dict = field(default_factory=dict)


def run(p: Params, seed: int, w_init=None, theta_init=None) -> Result:
    """One simulation. w_init/theta_init let the re-exposure test start
    from learned troop states (populations always start at their start size)."""
    rng = np.random.default_rng(seed)
    troops = Troops.create(p)
    if w_init is not None:
        troops.w = np.array(w_init, dtype=float)
        troops.theta = np.array(theta_init, dtype=float)
    cap = p.cap_factor * troops.n_start
    eagles = EaglePair(p.skill0, present=p.n_adults > 0)
    sup = Supervisor(p.k_star, p.delay)
    W, S = p.weeks, len(SPECIES)
    N = np.empty(W + 1)
    Nsp = np.empty((W + 1, S))
    skill = np.empty(W + 1)
    mw = np.empty(W + 1)
    kills_t = np.zeros(W)
    growth_t = np.zeros(W)
    acts = np.zeros((W, 4), dtype=int)
    branches = dict.fromkeys(["alarm", "makan", "mobbing", "dekati_manusia",
                              "sembunyi", "siarkan", "belajar", "habituasi"], 0)
    removed_week = None
    alarm_in = 0.0
    for t in range(W + 1):
        N[t] = troops.n.sum()
        Nsp[t] = np.bincount(troops.species, troops.n, minlength=S)
        skill[t] = eagles.skill
        mw[t] = troops.w.mean()
        if t == W:
            break
        heard, mixed, human = amati(troops, alarm_in, p, rng)
        troops.w = np.where(heard, troops.w + p.beta * (1 - troops.w), troops.w)  # R2 [08:15]
        alert, troops.action = pilih_aksi(troops, mixed, human, p)
        kills, attacked = eagles.berburu(t, troops, alert, troops.action, p, rng)
        alarm_in = siarkan_alarm(alert, kills, attacked, p)
        observed = belajar(troops, kills, p, rng)
        g = p.r * troops.n * (1 - troops.n / cap) * np.where(alert, 1 - p.forage_cost, 1.0)
        troops.n = np.maximum(troops.n + g - kills, 0.0)
        was_present = eagles.present
        sup.evaluasi(t, kills.sum(), eagles)
        if was_present and not eagles.present:
            removed_week = t
        kills_t[t], growth_t[t] = kills.sum(), g.sum()
        acts[t] = np.bincount(troops.action, minlength=4)
        branches["alarm"] += int(heard.sum())
        branches["makan"] += int(acts[t, MAKAN])
        branches["sembunyi"] += int(acts[t, SEMBUNYI_SENYAP])
        branches["dekati_manusia"] += int(acts[t, DEKATI_MANUSIA])
        branches["mobbing"] += int(acts[t, MOBBING])
        branches["siarkan"] += int(alert.sum())
        branches["belajar"] += int(observed.sum())
        branches["habituasi"] += int((~observed).sum())
    return Result(p, N, Nsp, kills_t, growth_t, skill, mw, acts,
                  removed_week, troops, branches)
