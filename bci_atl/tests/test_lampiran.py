import numpy as np
import pytest

from bci_atl import lampiran
from bci_atl.experiments import SCENARIOS
from bci_atl.model import Params, run

MAP = {"sharing": "share", "eagle_learning": "learn", "simple_algorithm": "simple",
       "q": "q", "k_star": "k_star", "delay": "delay", "n_adults": "n_ad"}


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_lampiran_matches_model(sid):
    """The one-file appendix version must reproduce the full model exactly."""
    over = SCENARIOS[sid]
    a = run(Params(**over, weeks=120), 5)
    N, K = lampiran.run(5, weeks=120, **{MAP[k]: v for k, v in over.items()})
    assert np.allclose(a.N, N) and np.allclose(a.kills, K)
