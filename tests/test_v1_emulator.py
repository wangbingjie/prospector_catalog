# =============================================================================
# test_v1_emulator.py
# v1-only tests (skipped under prospector v2 or without jax) for emulator.EmulatorBeta.
#
# - v1_emulator(monkeypatch): imports emulator.py; its import-time data path
#   is absent off-cluster, so os.path.isdir reports the pirate nn dir present.
# - test_emulator_beta_loads_and_predicts: a synthetic emulator dict saved to
#   tmp_path loads (numpy 2: .item(), not .all()) and predict_phot is finite.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n p-dev-bw python -m pytest tests/test_v1_emulator.py -v
# =============================================================================
import os
import sys

import numpy as np
import pytest

from conftest import IS_V2

pytestmark = pytest.mark.skipif(IS_V2, reason="v1 emulator needs prospector v1 api")
pytest.importorskip("jax")

from prospect.models import priors
from sedpy.observate import load_filters

FILTERS = ["jwst_f200w", "jwst_f444w"]


@pytest.fixture
def v1_emulator(monkeypatch):
    isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: p.endswith("/nn/") or isdir(p))
    monkeypatch.delitem(sys.modules, "emulator", raising=False)
    import emulator
    return emulator


def fake_emulator():
    W = np.array([[0.5, 2.0], [-0.3, 2.5]])
    b = np.array([1.0, -2.0])
    net = ([np.zeros(2), np.ones(2)], [np.zeros(2), np.ones(2)], [W], [b], "relu")
    return {"zred_index": 0,
            "filter_redir": {"jwst_f200w": 0, "jwst_f444w": 1},
            "emulator_limits": [(-1., 0.1, 100., 0.1)],
            "nets": [net]}


def params_1d():
    return {"zred": {"N": 1, "isfree": True, "init": 2.0,
                     "prior": priors.TopHat(mini=0.0, maxi=20.0)},
            "logmass": {"N": 1, "isfree": True, "init": 9.0,
                        "prior": priors.TopHat(mini=6.0, maxi=13.0)}}


def test_emulator_beta_loads_and_predicts(v1_emulator, tmp_path):
    fp = tmp_path / "fake.npy"
    np.save(fp, fake_emulator(), allow_pickle=True)
    obs = {"filters": load_filters(FILTERS)}
    model = v1_emulator.EmulatorBeta(params_1d(), fp=str(fp), obs=obs,
                                     param_order=["zred", "logmass"])
    phot = np.asarray(model.predict_phot(np.array([2.0, 9.0])))
    assert phot.shape == (2,)
    assert np.all(np.isfinite(phot))
