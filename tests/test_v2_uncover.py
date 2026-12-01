# =============================================================================
# test_v2_uncover.py
# v2-only tests (skipped via requires_v2) for v2_uncover.py and the five
# uncover_gen1_*_params_v2.py scripts.
#
# - test_base_config_v2_names: dyn=2 debug run, only v2 dynesty names.
# - test_base_config_std_run / test_base_config_quick_run: v1 settings renamed.
# - test_base_config_default_is_nautilus / test_base_config_nautilus_presets:
#   nautilus is the default sampler; no dynesty-only keys; per-dyn presets.
# - test_base_config_unknown_sampler_raises: sampler outside
#   nautilus/dynesty raises ValueError.
# - test_parse_args_sampler: every script defaults to nautilus and accepts
#   --nested_sampler dynesty.
# - test_alpha_config_nautilus_has_no_dynesty_limits: maxcall/maxiter are
#   dynesty-only.
# - test_nautilus_debug_run_end_to_end: fit_model runs nautilus with the
#   dyn=2 config on a 2-d toy posterior (kwargs reach nautilus).
# - test_base_config_outdir_trailing_slash: outdir ends with '/'.
# - test_object_config_*: copy of base plus object fields; base untouched.
# - test_catalog_path_*: absolute paths kept, names joined to the gen1 folder.
# - test_parse_args_*: each script parses its v1 cli defaults.
# - test_output_names_match_v1: h5 file names per script.
# - test_zspec_clip_follows_v1 / test_zspec_model_prior_spans_clip: v1 clip
#   and the nzsfh PhiSFH redshift range.
# - test_parrot_*_model_*: parrot build_model on a fake emulator; zred free
#   (lnprobfn_lensed finite), fixed at zspec, or bounded by the zspec clip.
# - test_zspec_init_is_zspec_inside_prior: nzsfh zred init = zspec.
# - test_alpha_emulator_file_matches_phisfh: no doubled pirate/data/nn path.
# - test_fsps_catalog_default_matches_parrot: fsps --catalog default.
# - test_fixzred_skips_nan_zspec: main skips nan and masked z_spec rows,
#   fits the rest.
# - test_alpha_config_keeps_v1_parser_limits: maxcall 5e7, maxiter 1e6.
# - test_is_missing: masked or non-finite values count as missing.
# - test_zspec_skips_missing_zspec_or_bounds: main skips rows whose z_spec,
#   z_spec16 or z_spec84 is masked or non-finite.
# - test_base_config_unknown_dyn_raises: dyn outside 0-2 raises KeyError.
# - test_fit_one_writes_normalized_h5: fit_one on a toy model with a stub
#   fit_model and [no-data spectrum, photometry]; h5 weights sum to 1, config
#   and both observations are stored (read order is not the write order).
# - test_empty_spectrum_*: no-data spectrum passes rectify, lnlike 0.
# - test_fsps_lnprob_finite_real_object (slow): obs + model + sps for uncover
#   27482, lnprobfn_lensed with mu = 1 is finite; predictions are finite.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_uncover.py -v
# =============================================================================
import importlib
import os

import numpy as np
import pytest

from conftest import IS_V2, requires_v2

pytestmark = requires_v2

if IS_V2:
    from prospect.models import ProspectorParams, priors
    from prospect.models import priors_beta as PZ
    import v2_uncover
    from v2_uncover import base_config, catalog_path, object_config
    from v2_obs import build_phot_obs

CAT_PHOT = '/Users/bwang/research/data/uncover/UNCOVER_v5.4.1_LW_SUPER_CATALOG.fits'

SCRIPTS = ['uncover_gen1_parrot_phisfh_params_v2',
           'uncover_gen1_parrot_phisfhfixzred_params_v2',
           'uncover_gen1_parrot_phisfhzspec_params_v2',
           'uncover_gen1_parrot_alpha_params_v2',
           'uncover_gen1_fsps_phisfh_params_v2']


@pytest.fixture
def restore_prior_bins(monkeypatch):
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)


def load_script(name):
    return importlib.import_module(name)


def test_base_config_v2_names():
    cfg = base_config(dyn=2, outdir="x/", sampler="dynesty")
    assert cfg["nested_sampler"] == "dynesty" and cfg["maxcall"] == 1100
    assert cfg["maxcall_init"] == 1100
    assert not any(k.startswith("nested_") and k not in
                   ("nested_sampler", "nested_nlive", "nested_target_n_effective")
                   for k in cfg)


NAUTILUS_PRESETS_EXPECTED = {0: (2000, 20000, None), 1: (1000, 10000, None),
                             2: (500, 10000, 1100)}
DYNESTY_ONLY = ("bound", "sample", "nlive_init", "nlive_batch", "wt_kwargs",
                "dlogz_init", "maxcall", "maxcall_init", "maxiter", "maxbatch")


def test_base_config_default_is_nautilus():
    cfg = base_config(dyn=0, outdir="x/")
    assert cfg["nested_sampler"] == "nautilus" and cfg["discard_exploration"] is True
    assert not any(k in cfg for k in DYNESTY_ONLY)


@pytest.mark.parametrize("dyn", [0, 1, 2])
def test_base_config_nautilus_presets(dyn):
    cfg = base_config(dyn=dyn, outdir="x/")
    nlive, neff, nmax = NAUTILUS_PRESETS_EXPECTED[dyn]
    assert cfg["nested_nlive"] == nlive and cfg["nested_target_n_effective"] == neff
    assert cfg.get("n_like_max") == nmax


def test_base_config_unknown_sampler_raises():
    with pytest.raises(ValueError):
        base_config(dyn=0, outdir="x/", sampler="ultranest")


def test_nautilus_debug_run_end_to_end(tmp_path):
    from prospect.fitting import fit_model
    # nautilus needs at least 2 free parameters
    model = ProspectorParams({"zred": {"N": 2, "isfree": True, "init": np.array([2.0, 2.0]),
                                       "prior": priors.TopHat(mini=0.0, maxi=10.0)}})

    def toy_lnprobfn(theta, model=None, observations=None, sps=None, nested=False, **kw):
        return -0.5 * np.sum(((theta - 2.0) / 0.1)**2)

    cfg = base_config(dyn=2, outdir=str(tmp_path))
    cfg["verbose"] = False
    out = fit_model([], model, None, lnprobfn=toy_lnprobfn, **cfg)["sampling"]
    assert len(out["points"]) > 0 and np.all(np.isfinite(out["log_like"]))


def test_base_config_std_run():
    cfg = base_config(dyn=0, outdir="x/", sampler="dynesty")
    assert cfg["nested_nlive"] == cfg["nlive_init"] == 1600
    assert cfg["nlive_batch"] == 400 and cfg["wt_kwargs"] == {"pfrac": 1.0}
    assert cfg["bound"] == "multi" and cfg["sample"] == "rwalk"
    assert cfg["dlogz_init"] == 0.01 and cfg["nested_target_n_effective"] == 20000
    assert cfg["maxcall"] is None and cfg["zcontinuous"] == 2


def test_alpha_config_keeps_v1_parser_limits(stub_lens_maps):
    # v1 alpha never set nested_maxcall / nested_maxiter: v1 parser defaults applied
    cfg = load_script(SCRIPTS[3]).alpha_config("x/", sampler="dynesty")
    assert cfg["maxcall"] == 50000000 and cfg["maxiter"] == 1000000
    assert cfg["maxcall_init"] is None and cfg["nested_nlive"] == 1600


def test_is_missing():
    from astropy.table import MaskedColumn
    col = MaskedColumn([1.0, np.nan, np.inf, 2.0], mask=[False, False, False, True])
    assert [v2_uncover.is_missing(v) for v in col] == [False, True, True, True]


def test_base_config_quick_run():
    cfg = base_config(dyn=1, outdir="x/", sampler="dynesty")
    assert cfg["nested_nlive"] == cfg["nlive_init"] == 800
    assert cfg["nested_target_n_effective"] == 10000
    assert cfg["maxcall"] == cfg["maxcall_init"] == 500000
    assert cfg["dlogz_init"] == 0.01


def test_base_config_unknown_dyn_raises():
    with pytest.raises(KeyError):
        base_config(dyn=3, outdir="x/")


def test_base_config_outdir_trailing_slash():
    assert base_config(dyn=0, outdir="chains")["outdir"] == "chains/"
    assert base_config(dyn=0, outdir="chains/")["outdir"] == "chains/"


def test_object_config_adds_fields_and_copies():
    base = base_config(dyn=0, outdir="x/")
    cfg = object_config(base, objid=7, ra=3.5, dec=-30.4, px=10, py=-1, zspec=2.4)
    assert (cfg["objid"], cfg["ra"], cfg["dec"]) == (7, 3.5, -30.4)
    assert (cfg["x_lensmap"], cfg["y_lensmap"], cfg["zspec"]) == (10, -1, 2.4)
    assert "objid" not in base


def test_object_config_deep_copies_nested_values():
    base = base_config(dyn=0, outdir="x/", sampler="dynesty")
    cfg = object_config(base, objid=1, ra=0., dec=0., px=0, py=0)
    cfg["wt_kwargs"]["pfrac"] = 0.5
    assert base["wt_kwargs"]["pfrac"] == 1.0


def test_catalog_path_keeps_absolute():
    assert catalog_path("/a/b.fits", "phot_catalog") == "/a/b.fits"


def test_catalog_path_joins_gen1(monkeypatch):
    monkeypatch.setattr(v2_uncover.ut, "data_dir", lambda data='cwd': "/root/gen1/")
    assert catalog_path("c.fits", "phot_catalog") == "/root/gen1/phot_catalog/c.fits"


@pytest.mark.parametrize("name,catalog,outdir", [
    (SCRIPTS[0], "UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits", "chains_parrot/"),
    (SCRIPTS[1], "zspec_UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits", "chains_parrot_zspec/"),
    (SCRIPTS[2], "UNCOVER_v5.2.0_LW_SUPER_CATALOG.fits", "chains_parrot_zspec/"),
    (SCRIPTS[3], "UNCOVER_v3.0.0_LW_SUPER_CATALOG.fits", "chains_parrot/"),
    (SCRIPTS[4], "UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits", "chains_fsps/"),
])
def test_parse_args_v1_defaults(stub_lens_maps, name, catalog, outdir):
    args = load_script(name).parse_args([])
    assert args.catalog == catalog and args.outdir == outdir
    assert (args.idx0, args.idx1) == (0, 1)


@pytest.mark.parametrize("name", SCRIPTS)
def test_parse_args_sampler(stub_lens_maps, name):
    mod = load_script(name)
    assert mod.parse_args([]).nested_sampler == "nautilus"
    assert mod.parse_args(["--nested_sampler", "dynesty"]).nested_sampler == "dynesty"


def test_alpha_config_nautilus_has_no_dynesty_limits(stub_lens_maps):
    cfg = load_script(SCRIPTS[3]).alpha_config("x/")
    assert cfg["nested_sampler"] == "nautilus"
    assert "maxcall" not in cfg and "maxiter" not in cfg


def test_parse_args_zspec_catalog(stub_lens_maps):
    args = load_script(SCRIPTS[2]).parse_args([])
    assert args.catalog_zspec == "uncover-msa-default_drz-DR4-zspec.fits"


@pytest.mark.parametrize("name", [SCRIPTS[0], SCRIPTS[1], SCRIPTS[2], SCRIPTS[4]])
def test_parse_args_dyn(stub_lens_maps, name):
    assert load_script(name).parse_args(["--dyn", "2"]).dyn == 2


def test_parse_args_fsps_outdir_const(stub_lens_maps):
    assert load_script(SCRIPTS[4]).parse_args(["--outdir"]).outdir == "chains_parrot/"


@pytest.mark.parametrize("name,fname", [
    (SCRIPTS[0], "id_5_mcmc_phisfh.h5"),
    (SCRIPTS[1], "id_5_mcmc_phisfhzfixed.h5"),
    (SCRIPTS[2], "id_5_mcmc_phisfhzspec.h5"),
    (SCRIPTS[3], "id_5_mcmc_alpha.h5"),
    (SCRIPTS[4], "id_5_mcmc_phisfh.h5"),
])
def test_output_names_match_v1(stub_lens_maps, name, fname):
    assert load_script(name).output_name(5) == fname


def test_zspec_clip_follows_v1(stub_lens_maps):
    mod = load_script(SCRIPTS[2])
    assert mod.zspec_clip(2.0, 1.99, 2.2) == pytest.approx((1.95, 2.2))
    assert mod.zspec_clip(2.0, 1.9, 2.01) == pytest.approx((1.9, 2.05))


def test_zspec_model_prior_spans_clip(stub_lens_maps, restore_prior_bins):
    mod = load_script(SCRIPTS[2])
    params, order = mod.zspec_params(zspec=2.0, zspec_16_clip=1.9, zspec_84_clip=2.05)
    prior = params['nzsfh']['prior']
    assert (prior.params['zred_mini'], prior.params['zred_maxi']) == (1.9, 2.05)
    assert params['nzsfh']['N'] == 9


FAKE_FILTERS = ["jwst_f150w", "jwst_f277w", "jwst_f444w"]


def fake_emulator(nin):
    nf = len(FAKE_FILTERS)
    net = ([np.zeros(nin), np.ones(nin)], [np.zeros(nf), np.ones(nf)],
           [np.full((nf, nin), 0.01)], [np.full(nf, 25.)], "relu")
    return {"zred_index": 0, "filter_redir": {f: jj for jj, f in enumerate(FAKE_FILTERS)},
            "emulator_limits": [(-1., 0.1, 100., 0.1)], "nets": [net]}


def build_with_fake(build, *args):
    # emulator input = theta with zred at zred_index, so its size depends on the model
    model = build(FAKE_FILTERS, fake_emulator(1), *args)
    nin = len(model.theta) + (0 if model.theta_has_zred else 1)
    return build(FAKE_FILTERS, fake_emulator(nin), *args)


@pytest.mark.parametrize("name", [SCRIPTS[0], SCRIPTS[3]])
def test_parrot_free_zred_model_lnprob_finite(stub_lens_maps, restore_prior_bins, name):
    from v2_lensing import lnprobfn_lensed
    model = build_with_fake(load_script(name).build_model)
    assert model.theta_has_zred
    phot = build_phot_obs(np.full(3, 1e-10), np.full(3, 1e-11), FAKE_FILTERS)
    lnp = lnprobfn_lensed(model.theta, model=model, observations=[phot],
                          magnification=lambda z: 2.0)
    assert np.isfinite(lnp)


def test_parrot_fixzred_model_fixes_zspec(stub_lens_maps, restore_prior_bins):
    model = build_with_fake(load_script(SCRIPTS[1]).build_model, 2.4)
    assert "zred" not in model.free_params and not model.theta_has_zred
    assert model.params["zred"][0] == 2.4
    assert np.all(np.isfinite(model.predict_phot(model.theta)))


def test_parrot_zspec_model_zred_in_theta(stub_lens_maps, restore_prior_bins):
    model = build_with_fake(load_script(SCRIPTS[2]).build_model, 2.0, 1.9, 2.05)
    assert model.theta_has_zred
    theta = model.theta.copy()
    theta[0] = 2.0
    assert np.isfinite(model.prior_product(theta))
    theta[0] = 2.1
    assert model.prior_product(theta) == -np.inf


def test_zspec_init_is_zspec_inside_prior(stub_lens_maps, restore_prior_bins):
    model = build_with_fake(load_script(SCRIPTS[2]).build_model, 2.0, 1.9, 2.05)
    assert model.theta[0] == 2.0
    assert np.isfinite(model.prior_product(model.theta))


def test_alpha_emulator_file_matches_phisfh(stub_lens_maps):
    alpha = load_script(SCRIPTS[3]).EMULATOR_FILE
    assert alpha == load_script(SCRIPTS[0]).EMULATOR_FILE
    assert "pirate/data/nn/parrot" not in alpha


def test_fsps_catalog_default_matches_parrot(stub_lens_maps):
    assert (load_script(SCRIPTS[4]).parse_args([]).catalog
            == load_script(SCRIPTS[0]).parse_args([]).catalog)


def test_fixzred_skips_nan_zspec(stub_lens_maps, monkeypatch, tmp_path, capsys):
    from astropy.table import MaskedColumn, Table
    mod = load_script(SCRIPTS[1])
    # missing z_spec is masked in the uncover catalogs, nan elsewhere
    cat = Table({'id': [1, 2, 3], 'ra': [3.58, 3.59, 3.6], 'dec': [-30.4, -30.4, -30.4],
                 'z_spec': MaskedColumn([np.nan, 2.4, 1.0], mask=[False, False, True])})
    phot = build_phot_obs(np.full(3, 1e-10), np.full(3, 1e-11), FAKE_FILTERS)
    fitted = []
    monkeypatch.setattr(mod.Table, "read", lambda path: cat)
    monkeypatch.setattr(mod, "load_phot_obs", lambda cat, idx, mb: phot)
    monkeypatch.setattr(mod, "load_emulator", lambda fp: fake_emulator(1))
    monkeypatch.setattr(mod, "build_model", lambda *args: None)
    monkeypatch.setattr(mod, "fit_one", lambda obs, model, sps, config, mu, hfile:
                        fitted.append((config['objid'], config['zspec'])))
    mod.main(["--idx0", "0", "--idx1", "3", "--outdir", str(tmp_path)])
    assert fitted == [(2, 2.4)]
    assert capsys.readouterr().out.count("no z_spec") == 2


def test_zspec_skips_missing_zspec_or_bounds(stub_lens_maps, monkeypatch, tmp_path, capsys):
    from astropy.table import MaskedColumn, Table
    mod = load_script(SCRIPTS[2])
    cat = Table({'id': [11, 12, 13, 14], 'id_msa': [1, 2, 3, 4]})
    cat_zspec = Table({'id_msa': [1, 2, 3, 4], 'ra': [3.58] * 4, 'dec': [-30.4] * 4,
                       'z_spec': [2.0, 2.0, 2.0, np.nan],
                       'z_spec16': MaskedColumn([1.98, 1.98, 1.98, 1.98], mask=[False, True, False, False]),
                       'z_spec84': [2.02, 2.02, np.nan, 2.02]})
    phot = build_phot_obs(np.full(3, 1e-10), np.full(3, 1e-11), FAKE_FILTERS)
    fitted = []
    monkeypatch.setattr(mod.Table, "read", lambda path: cat_zspec if "zspec" in path else cat)
    monkeypatch.setattr(mod, "load_phot_obs", lambda cat, idx, mb: phot)
    monkeypatch.setattr(mod, "load_emulator", lambda fp: fake_emulator(1))
    monkeypatch.setattr(mod, "build_model", lambda *args: None)
    monkeypatch.setattr(mod, "fit_one", lambda obs, model, sps, config, mu, hfile:
                        fitted.append((config['objid'], config['zspec_16_clip'],
                                       config['zspec_84_clip'])))
    mod.main(["--catalog", "/x/phot.fits", "--catalog_zspec", "/x/zspec.fits",
              "--idx0", "0", "--idx1", "4", "--outdir", str(tmp_path)])
    assert fitted == [(11, pytest.approx(1.95), pytest.approx(2.05))]
    assert capsys.readouterr().out.count("no z_spec") == 3


def test_empty_spectrum_rectifies_without_data():
    spec = v2_uncover.empty_spectrum()
    spec.rectify()
    assert spec.flux is None and spec.ndof == 0


def test_empty_spectrum_lnlike_zero():
    from prospect.likelihood.likelihood import compute_lnlike
    assert compute_lnlike(np.ones(4), v2_uncover.empty_spectrum()) == 0


def toy_sampling(n):
    log_weight = np.linspace(1e4, 1e4 + 5., n)
    return {"points": np.random.default_rng(1).uniform(0, 10, (n, 1)),
            "log_weight": log_weight, "log_like": np.zeros(n), "duration": 1.0}


def test_fit_one_writes_normalized_h5(monkeypatch, tmp_path):
    from prospect.io.read_results import results_from
    flux = np.array([3.0, 4.5])
    phot = build_phot_obs(flux, flux / 10, ["jwst_f150w", "jwst_f444w"])
    model = ProspectorParams({"zred": {"N": 1, "isfree": True, "init": 2.0,
                                       "prior": priors.TopHat(mini=0.0, maxi=10.0)}})
    seen = {}

    def fake_fit_model(observations, model, sps, lnprobfn=None, **kw):
        seen["mu"] = lnprobfn.keywords["magnification"](1.0)
        seen["kw"] = kw
        return {"sampling": toy_sampling(50), "optimization": None}

    monkeypatch.setattr(v2_uncover, "fit_model", fake_fit_model)
    cfg = object_config(base_config(dyn=2, outdir=str(tmp_path), sampler="dynesty"), objid=5, ra=1., dec=2.,
                        px=3, py=4)
    hfile = str(tmp_path / "id_5.h5")
    v2_uncover.fit_one([v2_uncover.empty_spectrum(), phot], model, None, cfg,
                       lambda z: 7.0, hfile)
    assert seen["mu"] == 7.0 and seen["kw"]["maxcall"] == 1100
    res, obs, _ = results_from(hfile)
    assert np.isclose(np.sum(res["weights"]), 1.0)
    assert res["run_params"]["objid"] == 5 and res["run_params"]["x_lensmap"] == 3
    assert sorted(o.kind for o in obs) == ["photometry", "spectrum"]


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(CAT_PHOT), reason='local catalog missing')
def test_fsps_lnprob_finite_real_object(stub_lens_maps, restore_prior_bins):
    from astropy.table import Table
    from v2_lensing import lnprobfn_lensed
    mod = load_script(SCRIPTS[4])
    cat = Table.read(CAT_PHOT)
    idx = int(np.where(cat['id'] == 27482)[0][0])
    observations = mod.build_obs(cat, idx)
    model = mod.build_model()
    sps = mod.build_sps()
    assert [obs.kind for obs in observations] == ["spectrum", "photometry"]
    lnp = lnprobfn_lensed(model.theta, model=model, observations=observations, sps=sps,
                          magnification=lambda z: 1.0)
    assert np.isfinite(lnp)
    preds, _ = model.predict(model.theta, observations=observations, sps=sps)
    assert np.all(np.isfinite(preds[0])) and np.all(np.isfinite(preds[1]))
