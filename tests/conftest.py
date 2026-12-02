# =============================================================================
# conftest.py
# shared pytest setup for the prospector_catalog tests.
#
# usage:
#   def test_x(stub_lens_maps):
#       import postprocess_parrot
# =============================================================================
import inspect
import os
import sys
import types

import pytest
import prospect.fitting.fitting

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# true only under prospector v2 (lnprobfn takes `observations`, v1 takes `obs`)
IS_V2 = "observations" in inspect.signature(prospect.fitting.fitting.lnprobfn).parameters
requires_v2 = pytest.mark.skipif(not IS_V2, reason="needs prospector v2 api")


@pytest.fixture
def stub_lens_maps(monkeypatch):
    stub = types.ModuleType('mu_from_maps')
    stub.scale_mu = lambda zred, px, py, **kw: 1.0
    stub.xy_in_kappa_and_gamma = lambda ra, dec: (-1, -1)
    monkeypatch.setitem(sys.modules, 'mu_from_maps', stub)
    return stub


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs FSPS / real data")
