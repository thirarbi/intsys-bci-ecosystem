"""
Agent-based model of Adaptive Threat Learning (ATL) on Barro Colorado Island

Two harpy eagles are released on an island whose monkeys have never met an
aerial predator. Each monkey troop is an agent that runs the ATL algorithm.
The eagle pair runs PREDATOR, and a human SUPERVISOR may withdraw the eagles.

Params are guesses chosen to shown mechanism.

TIMESTEP: 1 Week, synchronous updates. Actions are chosen form the start of week.
"""

import numpy as np
from __future__ import annotations
from dataclasses import dataclass, field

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
    Species("kapusin", 800, 20, 1.00, True, True),        # [13:39]
    Species("howler", 400, 16, 1.00, True, False),        # [13:48]
    Species("laba-laba", 250, 20, 0.80, False, False),    # assumption
    Species("tamarin", 200, 8, 0.15, False, False),       # assumption; late target [09:47]
    Species("monyet malam", 150, 5, 0.05, False, False),  # assumption
)

@dataclass
class Params:
    # --- prey: ATL learning rule (Fig. 5)
    alpha: float = 0.25        # B1: learning from own loss [08:07]
    beta: float = 0.06         # R2: social learning from alarms [08:15]
    lam: float = 0.01          # habituation per week
    w0: float = 0.02           # naive start [07:27]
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
    fledge_week: int = 70      # [20:11]
    chick_eff: float = 0.35
    skill0: float = 0.30
    skill_max: float = 0.85
    gamma: float = 0.05        # [06:07]
    epsilon: float = 0.10      # random target choice [10:41]
    flush_mult: float = 1.4    # flush-ambush tactic [15:04]
    refuge_exp: float = 2.0    # (n/n_start)^refuge_exp, assumption
    vuln: tuple = (1.0, 0.25, 0.25, 0.08)  # indexed by action
    # --- supervisor (B4)
    k_star: float = float("inf")  # weekly kill limit [22:55]
    delay: int = 0                # review delay in weeks [13:00]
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