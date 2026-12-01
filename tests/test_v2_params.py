# =============================================================================
# test_v2_params.py
# v2-only tests (skipped via requires_v2): the v1 model-parameter builders build under prospector v2.
#
# - patched_prior(monkeypatch): saves/restores priors_beta.z_to_agebins_rescale.
# - test_fsps_params_build_specmodel: fsps builders give a SpecModel with a
#   finite prior product.
# - test_parrot_params_build: parrot builders give a ProspectorParams with a
#   finite prior product.
# - test_fixzred_prior_pins_redshift: v2 fixzred builder pins zred at zspec,
#   nzsfh has 8 entries, logmass reads nzsfh[0].
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_params.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import requires_v2

pytestmark = requires_v2

from prospect.models import priors_beta as PZ
from prospect.models import SpecModel
from prospect.models.sedmodel import ProspectorParams

import params_prosp_fsps
import params_prosp_parrot
import params_prosp_parrot_v2


@pytest.fixture(autouse=True)
def patched_prior(monkeypatch):
    # builders patch priors_beta globally; restore after each test
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)


@pytest.mark.parametrize("fn", ["params_fsps_phisfh", "params_fsps_alpha"])
def test_fsps_params_build_specmodel(fn):
    params, order = getattr(params_prosp_fsps, fn)(obs=None, free_gas_logu=True)
    model = SpecModel(params, param_order=order)
    u = np.random.default_rng(1).uniform(size=model.ndim)
    theta = model.prior_transform(u)
    assert np.isfinite(model.prior_product(theta))


def build_parrot(fn, obs):
    mod = params_prosp_parrot_v2 if fn == "params_parrot_phisfhfixzred" else params_prosp_parrot
    params, order = getattr(mod, fn)(obs=obs)
    return ProspectorParams(params, param_order=order)


@pytest.mark.parametrize("fn,obs", [("params_parrot_phisfh", None),
                                    ("params_parrot_phisfhfixzred", {"zspec": 2.4}),
                                    ("params_parrot_alpha", None)])
def test_parrot_params_build(fn, obs):
    model = build_parrot(fn, obs)
    theta = model.prior_transform(np.full(model.ndim, 0.5))
    assert np.isfinite(model.prior_product(theta))


def test_fixzred_prior_pins_redshift():
    model = build_parrot("params_parrot_phisfhfixzred", {"zspec": 2.4})
    theta = model.prior_transform(np.full(model.ndim, 0.3))
    model.set_parameters(theta)
    assert len(model.params["nzsfh"]) == 8
    assert model.params["zred"][0] == pytest.approx(2.4)
    assert model.params["logmass"][0] == pytest.approx(theta[model.theta_index["nzsfh"]][0])
