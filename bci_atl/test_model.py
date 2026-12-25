import numpy as np
import pytest

from bci_atl.model import Params, Troops, SPECIES

def test_start_population_is_1800():
    t = Troops.create(Params())
    assert t.n.sum() == 1800
    for k, sp in enumerate(SPECIES):
        assert t.n[t.species == k].sum() == sp.population