# =============================================================================
# test_param_inits.py
# every model-parameter builder starts inside its prior (runs in both envs).
#
# - restore_prior_bins: saves/restores priors_beta.z_to_agebins_rescale (the
#   builders patch it globally).
# - builder_cases(): (label, callable) pairs; the v2 fixzred builder is used
#   under v2, the v1 one under v1.
# - test_init_inside_prior: prior_product(model.theta) is finite. parrot_alpha
#   is a strict xfail under v1: the installed v1 student-t prior reads np.NINF.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_param_inits.py -v
#   PYTHONNOUSERSITE=1 conda run -n p-dev-bw python -m pytest tests/test_param_inits.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import IS_V2

from prospect.models import priors_beta as PZ
from prospect.models.sedmodel import ProspectorParams

import params_prosp_fsps
import params_prosp_parrot

ZSPEC_OBS = {'zspec': 2.4}

# p-dev-bw's installed FastTruncatedEvenStudentTFreeDeg2.__call__ reads np.NINF
# (removed in numpy 2) on every array call; env bug, not an init problem
V1_NINF_XFAIL = pytest.mark.xfail(not IS_V2, raises=AttributeError, strict=True,
                                  reason="p-dev-bw prospector priors use np.NINF (numpy 2)")


def fixzred_builder():
    if IS_V2:
        import params_prosp_parrot_v2
        return params_prosp_parrot_v2.params_parrot_phisfhfixzred(obs=ZSPEC_OBS)
    return params_prosp_parrot.params_parrot_phisfhfixzred(obs=ZSPEC_OBS)


def builder_cases():
    return [
        ('fsps_phisfh_gaslogu', lambda: params_prosp_fsps.params_fsps_phisfh(free_gas_logu=True)),
        ('fsps_phisfh', lambda: params_prosp_fsps.params_fsps_phisfh(free_gas_logu=False)),
        ('fsps_alpha_gaslogu', lambda: params_prosp_fsps.params_fsps_alpha(free_gas_logu=True)),
        ('fsps_alpha', lambda: params_prosp_fsps.params_fsps_alpha(free_gas_logu=False)),
        ('parrot_phisfh', lambda: params_prosp_parrot.params_parrot_phisfh()),
        pytest.param('parrot_alpha', lambda: params_prosp_parrot.params_parrot_alpha(),
                     marks=V1_NINF_XFAIL),
        ('parrot_phisfhfixzred', fixzred_builder),
    ]


@pytest.fixture(autouse=True)
def restore_prior_bins(monkeypatch):
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)


@pytest.mark.parametrize("label,build", builder_cases())
def test_init_inside_prior(label, build):
    params, order = build()
    model = ProspectorParams(params, param_order=order + [k for k in params if k not in order])
    assert np.isfinite(model.prior_product(model.theta))
