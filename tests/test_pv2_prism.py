# =============================================================================
# test_pv2_prism.py
# tests for pv2_prism_fsps_gal_params.py (v2-only; skipped under prospector v1).
#
# - restore_prior_bins: module fixture; saves and restores
#   priors_beta.z_to_agebins_rescale (the model builders patch it globally).
# - sps: module fixture; one FastStepBasis shared by all slow tests.
# - observations: module fixture; build_obs on the local catalog and spectrum.
# - built, built_palpha: (observations, model, sps) per pmodel.
# - test_config_*, test_output_name_*, test_parse_args_*: cli and config;
#   nautilus is the default sampler, dynesty via --nested_sampler dynesty.
# - test_build_obs_* (slow): spectrum first, photometry second, f480m kept,
#   polynomial order from --npoly and --rm_cont.
# - test_lnprob_finite_both_models (slow): lnprobfn finite at model.theta.
# - test_pbeta_zred_fixed_at_zspec (slow): zred not free, equals zspec.
# - test_eline_width_is_quadrature_sum (slow): line width = hypot(eline_sigma,
#   instrumental).
# - test_eline_width_outside_miles_ignores_library (slow): pa-beta, he i 1.083
#   width = hypot(eline_sigma, inst) although fsps |lib| > inst there.
# - test_eline_fix_keeps_continuum_library_resolution (slow): the signed
#   library resolution is restored after the line-width step.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_pv2_prism.py -v
# =============================================================================
import os

import numpy as np
import pytest

from conftest import IS_V2, requires_v2

pytestmark = requires_v2

if IS_V2:
    import prospect.fitting
    from prospect.models import priors_beta as PZ
    from v2_obs import poly_spectrum_t
    from pv2_prism_fsps_gal_params import (build_config, build_model, build_obs,
                                           build_sps, output_name,
                                           parse_args)

CAT_PHOT = '/Users/bwang/research/data/uncover/UNCOVER_v5.4.1_LW_SUPER_CATALOG.fits'
SPEC_FITS = '/Users/bwang/research/data/dja/uncover-61-v4_prism-clear_2561_27482.spec.fits'
DISP_FITS = '/Users/bwang/research/data/jdox/jwst_nirspec_prism_disp.fits'
OBJID, ZSPEC = 27482, 2.660909
HALPHA = 'Ba-alpha 6563'

needs_data = pytest.mark.skipif(
    not all(os.path.exists(f) for f in (CAT_PHOT, SPEC_FITS, DISP_FITS)),
    reason='local test data missing')


def test_config_has_nested_sampler():
    cfg = build_config(parse_args(["--dyn", "2", "--nested_sampler", "dynesty"]))
    assert cfg["nested_sampler"] == "dynesty" and cfg["maxcall"] == 2000 and "nested_bound" not in cfg


def test_config_std_run_uses_v2_dynesty_names():
    cfg = build_config(parse_args(["--nested_sampler", "dynesty"]))
    assert cfg["nested_nlive"] == cfg["nlive_init"] == 1600
    assert cfg["nlive_batch"] == 400 and cfg["wt_kwargs"] == {"pfrac": 1.0}
    assert cfg["bound"] == "multi" and cfg["sample"] == "rwalk"
    assert cfg["dlogz_init"] == 0.01 and cfg["maxcall"] is None
    assert cfg["first_update"] == {"min_ncall": 20000, "min_eff": 7.5}
    assert not any(k.startswith("nested_") and k not in
                   ("nested_sampler", "nested_nlive", "nested_target_n_effective")
                   for k in cfg)


def test_config_quick_run():
    cfg = build_config(parse_args(["--dyn", "1", "--nested_sampler", "dynesty"]))
    assert cfg["nested_nlive"] == cfg["nlive_init"] == 600
    assert cfg["dlogz_init"] == 0.1 and cfg["maxcall"] == cfg["maxcall_init"] == 500000


@pytest.mark.parametrize("dyn,nlive,nmax", [(0, 2000, None), (1, 1000, None), (2, 500, 2000)])
def test_config_nautilus_default(dyn, nlive, nmax):
    cfg = build_config(parse_args(["--dyn", str(dyn)]))
    assert cfg["nested_sampler"] == "nautilus" and cfg["discard_exploration"] is True
    assert cfg["nested_nlive"] == nlive and cfg["nested_target_n_effective"] == 10000
    assert cfg.get("n_like_max") == nmax
    # bound/sample come from the prospect parser defaults; nautilus ignores them
    assert not any(k in cfg for k in ("nlive_init", "nlive_batch", "wt_kwargs", "maxcall",
                                      "first_update"))


def test_config_unknown_sampler_raises():
    with pytest.raises(ValueError):
        build_config(parse_args(["--nested_sampler", "ultranest"]))


def test_config_casts_switches_to_bool():
    cfg = build_config(parse_args(["--neb_marg", "0", "--rm_cont", "0"]))
    assert cfg["neb_marg"] is False and cfg["rm_cont"] is False


def test_output_name_includes_pmodel():
    assert output_name(27482, "pbeta", "phisfh") == "id_27482_mcmc_pbeta_phisfh.h5"


def test_parse_args_rejects_unknown_pmodel():
    with pytest.raises(SystemExit):
        parse_args(["--pmodel", "pgamma"])


def test_parse_args_disp_fits_default():
    assert parse_args([]).disp_fits == "data/jwst_nirspec_prism_disp.fits"


@pytest.fixture(scope="module")
def restore_prior_bins():
    saved = PZ.z_to_agebins_rescale
    yield
    PZ.z_to_agebins_rescale = saved


@pytest.fixture(scope="module")
def sps():
    return build_sps(zcontinuous=2)


@pytest.fixture(scope="module")
def observations():
    return build_obs(OBJID, ZSPEC, CAT_PHOT, SPEC_FITS, DISP_FITS, npoly=7, rm_cont=True)


def build_all(pmodel, observations, sps):
    model = build_model(observations, pmodel=pmodel, zspec=ZSPEC, neb_marg=True)
    return observations, model, sps


@pytest.fixture(scope="module", params=["palpha", "pbeta"])
def built(request, restore_prior_bins, observations, sps):
    return build_all(request.param, observations, sps)


@pytest.fixture(scope="module")
def built_palpha(restore_prior_bins, observations, sps):
    return build_all("palpha", observations, sps)


@pytest.mark.slow
@needs_data
def test_build_obs_spectrum_then_photometry(observations):
    spec, phot = observations
    assert isinstance(spec, poly_spectrum_t) and spec.polynomial_order == 7
    assert spec.noise is not None
    assert 'jwst_f480m' in phot.filternames
    import sedpy.observate
    if '1d3mm' not in sedpy.observate.list_available_filters():
        assert '1d3mm' not in phot.filternames


@pytest.mark.slow
@needs_data
def test_build_obs_rm_cont_off_sets_order_zero():
    spec, _ = build_obs(OBJID, ZSPEC, CAT_PHOT, SPEC_FITS, DISP_FITS, npoly=7, rm_cont=False)
    assert spec.polynomial_order == 0


@pytest.mark.slow
@needs_data
def test_lnprob_finite_both_models(built):
    obs, model, sps = built
    assert np.isfinite(prospect.fitting.lnprobfn(model.theta, model=model, observations=obs, sps=sps))


@pytest.mark.slow
@needs_data
def test_pbeta_zred_fixed_at_zspec(restore_prior_bins, observations, sps):
    _, model, _ = build_all("pbeta", observations, sps)
    assert "zred" not in model.free_params
    model.set_parameters(model.theta)
    assert model.params["zred"][0] == pytest.approx(ZSPEC)


@pytest.mark.slow
@needs_data
def test_eline_width_is_quadrature_sum(built_palpha):
    obs, model, sps = built_palpha
    model.predict(model.theta, obs, sps=sps)
    k = list(model.emline_info["name"]).index(HALPHA)
    sig_inst = np.interp(model._ewave_obs[k], obs[0].wavelength, obs[0].resolution)
    assert model._eline_sigma_kms[k] == pytest.approx(np.hypot(model.params["eline_sigma"][0], sig_inst), rel=0.05)


@pytest.mark.slow
@needs_data
@pytest.mark.parametrize("line", ["Pa-beta 1.28181um", "He I 1.08303um"])
def test_eline_width_outside_miles_ignores_library(built_palpha, line):
    # fsps |lib| > prism width here; v1 parity is hypot(eline_sigma, inst)
    obs, model, sps = built_palpha
    model.predict(model.theta, obs, sps=sps)
    k = list(model.emline_info["name"]).index(line)
    sig_inst = np.interp(model._ewave_obs[k], obs[0].wavelength, obs[0].resolution)
    assert model._eline_sigma_kms[k] == pytest.approx(np.hypot(model.params["eline_sigma"][0], sig_inst), rel=0.02)


@pytest.mark.slow
@needs_data
def test_eline_fix_keeps_continuum_library_resolution(built_palpha):
    obs, model, sps = built_palpha
    model.predict(model.theta, obs, sps=sps)
    assert np.any(model._library_resolution < 0)
