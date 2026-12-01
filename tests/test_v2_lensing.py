# =============================================================================
# test_v2_lensing.py
# v2-only tests (skipped via requires_v2) for the lensed posterior in v2_lensing.py.
#
# - const_model_t: ProspectorParams; predict returns theta[0] in every band
#   of a photometry obs, None for other kinds (as the emulator does).
# - const_model / phot_obs: one free zred (TopHat(0, 10)); three-band photometry.
# - test_lensed_equals_unlensed_when_mu_is_one: mu = 1 reproduces upstream lnprobfn.
# - test_lensed_mu2_matches_demagnified_data: mu = 2 equals fitting data / 2,
#   up to the jacobian term -n ln 2.
# - test_magnification_called_with_model_zred: mu is evaluated at params["zred"].
# - test_lensed_outside_prior_is_minus_inf: prior -inf returns -inf before predict.
# - test_lensed_nonfinite_mu_*: nan or inf mu returns -inf for negative=False
#   and negative=True (as outside the prior), -1e18 per dof in residuals mode.
# - test_lensed_residuals_are_scaled_chi: residuals use the magnified prediction.
# - test_lensed_negative_flips_sign / test_lensed_nested_drops_prior.
# - test_lensed_keeps_none_predictions: a None prediction (emulator, no-data
#   spectrum) passes through unscaled.
# - test_magnification_outside_fov_is_one: px or py < 0 never touches the maps.
# - test_magnification_inside_fov_calls_scale_mu: forwards zred, px, py.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_lensing.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import IS_V2, requires_v2

pytestmark = requires_v2

if IS_V2:
    from prospect.fitting import fitting
    from prospect.models import ProspectorParams, priors
    from prospect.observation import Spectrum
    from v2_lensing import lnprobfn_lensed, magnification_fn
    from v2_obs import build_phot_obs

    class const_model_t(ProspectorParams):

        def predict(self, theta, observations, sps=None, **extras):
            self.set_parameters(theta)
            preds = [np.full(len(obs.flux), theta[0]) if obs.kind == "photometry" else None
                     for obs in observations]
            return preds, 1.0

FILTERS = ["jwst_f150w", "jwst_f277w", "jwst_f444w"]


@pytest.fixture
def const_model():
    params = {"zred": {"N": 1, "isfree": True, "init": 2.0,
                       "prior": priors.TopHat(mini=0.0, maxi=10.0)}}
    return const_model_t(params)


@pytest.fixture
def phot_obs():
    flux = np.array([3.0, 4.5, 5.0])
    unc = np.array([0.5, 0.7, 1.1])
    return build_phot_obs(flux, unc, FILTERS)


def test_lensed_equals_unlensed_when_mu_is_one(const_model, phot_obs):
    a = lnprobfn_lensed(np.array([2.]), model=const_model, observations=[phot_obs],
                        magnification=lambda z: 1.0)
    b = fitting.lnprobfn(np.array([2.]), model=const_model, observations=[phot_obs])
    assert np.isfinite(a)
    assert a == pytest.approx(b)


def test_lensed_mu2_matches_demagnified_data(const_model, phot_obs):
    n = phot_obs.mask.sum()
    lensed = lnprobfn_lensed(np.array([2.]), model=const_model, observations=[phot_obs],
                             magnification=lambda z: 2.0)
    half = build_phot_obs(phot_obs.flux / 2, phot_obs.uncertainty / 2,
                          phot_obs.filternames, err_floor=0.0)
    ref = fitting.lnprobfn(np.array([2.]), model=const_model, observations=[half])
    assert lensed == pytest.approx(ref - n * np.log(2.0))


def test_magnification_called_with_model_zred(const_model, phot_obs):
    seen = []
    lnprobfn_lensed(np.array([3.5]), model=const_model, observations=[phot_obs],
                    magnification=lambda z: seen.append(z) or 1.0)
    assert seen == [3.5]


def test_lensed_outside_prior_is_minus_inf(const_model, phot_obs):
    lnp = lnprobfn_lensed(np.array([20.]), model=const_model, observations=[phot_obs],
                          magnification=lambda z: pytest.fail("mu evaluated outside prior"))
    assert lnp == -np.inf


@pytest.mark.parametrize("mu", [np.nan, np.inf])
@pytest.mark.parametrize("negative", [False, True])
def test_lensed_nonfinite_mu_matches_outside_prior(const_model, phot_obs, mu, negative):
    kw = dict(model=const_model, observations=[phot_obs], negative=negative)
    bad = lnprobfn_lensed(np.array([2.]), magnification=lambda z: mu, **kw)
    outside = lnprobfn_lensed(np.array([20.]), magnification=lambda z: 1.0, **kw)
    assert bad == outside == -np.inf


def test_lensed_nonfinite_mu_residuals_mode(const_model, phot_obs):
    kw = dict(model=const_model, observations=[phot_obs], residuals=True)
    bad = lnprobfn_lensed(np.array([2.]), magnification=lambda z: np.nan, **kw)
    outside = lnprobfn_lensed(np.array([20.]), magnification=lambda z: 1.0, **kw)
    assert np.array_equal(bad, outside) and np.all(bad == -1e18)


def test_lensed_residuals_are_scaled_chi(const_model, phot_obs):
    chi = lnprobfn_lensed(np.array([2.]), model=const_model, observations=[phot_obs],
                          magnification=lambda z: 2.0, residuals=True)
    expected = (4.0 - phot_obs.flux) / phot_obs.uncertainty
    assert np.allclose(chi, expected[phot_obs.mask])


def test_lensed_negative_flips_sign(const_model, phot_obs):
    kw = dict(model=const_model, observations=[phot_obs], magnification=lambda z: 1.5)
    pos = lnprobfn_lensed(np.array([2.]), **kw)
    neg = lnprobfn_lensed(np.array([2.]), negative=True, **kw)
    assert neg == pytest.approx(-pos)


def test_lensed_nested_drops_prior(const_model, phot_obs):
    kw = dict(model=const_model, observations=[phot_obs], magnification=lambda z: 1.5)
    full = lnprobfn_lensed(np.array([2.]), **kw)
    nested = lnprobfn_lensed(np.array([2.]), nested=True, **kw)
    assert full - nested == pytest.approx(const_model.prior_product(np.array([2.])))


def test_lensed_keeps_none_predictions(const_model, phot_obs):
    # upstream Spectrum() holds flux = array(None); set None so it counts as no data
    nodata = Spectrum()
    nodata.flux, nodata.uncertainty = None, None
    a = lnprobfn_lensed(np.array([2.]), model=const_model,
                        observations=[nodata, phot_obs], magnification=lambda z: 2.0)
    b = lnprobfn_lensed(np.array([2.]), model=const_model,
                        observations=[phot_obs], magnification=lambda z: 2.0)
    assert a == pytest.approx(b)


def test_magnification_outside_fov_is_one():
    f = magnification_fn(-1, 5, scale_mu=lambda **kw: pytest.fail("maps touched"))
    assert f(3.0) == 1.0
    g = magnification_fn(5, -1, scale_mu=lambda **kw: pytest.fail("maps touched"))
    assert g(3.0) == 1.0


def test_magnification_inside_fov_calls_scale_mu():
    calls = []

    def scale_mu(zred, px, py, verbose=True):
        calls.append((zred, px, py, verbose))
        return 4.0

    f = magnification_fn(10, 20, scale_mu=scale_mu)
    assert f(2.5) == 4.0
    assert calls == [(2.5, 10, 20, False)]
