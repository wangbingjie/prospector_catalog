# =============================================================================
# test_postprocess_v2.py
# tests (v2 ones marked requires_v2; the rest run in both envs) for postprocess_parrot_v2.py,
# save_spec_v2.py and the run_all_v2 call in uncover_gen1_fsps_phisfh_params_v2.py.
#
# - restore_prior_bins: autouse; undoes the builders' global priors_beta patch.
# - test_lens_coords_survive_h5_roundtrip: x_lensmap, y_lensmap come back from
#   run_params; the max-lnlike sample is the last chain row.
# - test_unstructured_chain_column_order: v1 parrot model (nzsfh N=9) maps onto
#   the v1 'fid' columns; dtype-derived theta_index equals model.theta_index.
# - test_fixz_chain_inserts_zspec_column: fixed-z model (nzsfh N=8) gets a
#   constant zred = zspec column, other columns shift by one.
# - test_to_v1_layout_missing_param_raises: a v1 column absent from the chain
#   raises KeyError.
# - test_model_theta_*: theta for the prediction model assembled by v1 column
#   name; an N=9 model takes zred = zspec from a fixed-z chain; extra chain
#   params dropped; a model param absent from the layout raises KeyError.
# - test_alpha_chain_maps_to_v1_layout: p-alpha chain (free zred, logmass,
#   logsfr_ratios vector) maps to v1 zred, total_mass, logsfr_ratios_k and back.
# - test_model_theta_fixz_model_rejects_other_zred: an N=8 model raises
#   ValueError for a row whose zred differs from its fixed zred.
# - test_mu_fn_*: lens coords outside the fov or absent give mu = 1; absent
#   coords print a one-line lowercase notice once per call.
# - test_run_all_v2_outputs: toy fixed-z h5 + stub N=8 or N=9 prediction
#   model; three npz files,
#   stellar_mass = total_mass + log10(mfrac), model photometry magnified.
#   synthetic_u/g/i (absent from the local sedpy) replaced by sdss_u0/g0/i0.
# - test_band_columns_follow_filternames: catalog columns reordered to the
#   h5 photometry filters; other bands dropped.
# - test_fsps_script_calls_run_all_v2: main post-processes each fitted h5.
# - test_wrap_parse_args_v1_defaults: wrapper cli defaults as v1.
# - test_wrap_skips_finished_ids: wrapper runs only ids without a spec file.
# - test_fsps_phisfh_fixed_gas_logu_matches_fid (both envs): fsps phisfh
#   free params with free_gas_logu=False expand to the v1 'fid' columns.
# - test_v1_fsps_script_postprocesses_with_fid (both envs): v1 fsps script
#   calls run_all with fit='fid'.
# - test_mu_at_* (both envs): postprocess_parrot.mu_at is 1 outside the fov
#   without calling scale_mu, else scale_mu(zred, px, py, verbose=False).
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_postprocess_v2.py -v
# =============================================================================
import importlib
import os

import numpy as np
import pytest

from conftest import IS_V2, requires_v2

if IS_V2:
    from prospect.io.write_results import write_hdf5
    from prospect.models import ProspectorParams, priors
    import params_prosp_parrot
    import params_prosp_parrot_v2
    from v2_obs import build_phot_obs
    from v2_uncover import base_config, object_config

FAKE_FILTERS = ["jwst_f150w", "jwst_f277w", "jwst_f444w"]
V1_SCALARS = ['dust2', 'dust_index', 'dust1_fraction', 'log_fagn', 'log_agn_tau',
              'gas_logz', 'duste_qpah', 'duste_umin', 'log_duste_gamma']


@pytest.fixture(autouse=True)
def restore_prior_bins(monkeypatch):
    # the param builders patch priors_beta globally; undo after each test
    import prospect.models.priors_beta as PZ
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)


@pytest.fixture
def pp2(stub_lens_maps):
    return importlib.import_module("postprocess_parrot_v2")


@pytest.fixture
def pp1(stub_lens_maps):
    return importlib.import_module("postprocess_parrot")


@pytest.fixture
def phot_obs():
    return build_phot_obs(np.full(3, 1e-10), np.full(3, 1e-11), FAKE_FILTERS)


@pytest.fixture
def const_model():
    return ProspectorParams({"mass": {"N": 1, "isfree": True, "init": 1.0,
                                      "prior": priors.TopHat(mini=0.0, maxi=10.0)}})


def fixz_model():
    params, order = params_prosp_parrot_v2.params_parrot_phisfhfixzred(obs={'zspec': 2.4})
    return ProspectorParams(params, param_order=order)


def fake_sampling(points, log_like):
    n = len(points)
    return {"points": points, "log_weight": np.log(np.full(n, 1.0 / n)), "log_like": log_like}


@requires_v2
def test_lens_coords_survive_h5_roundtrip(pp2, tmp_path, const_model, phot_obs):
    cfg = object_config(base_config(dyn=2, outdir=str(tmp_path)), 7, 3.5, -30.4, 12, 34)
    fake = {"points": np.array([[1.], [2.]]), "log_weight": np.log([.5, .5]),
            "log_like": np.array([-2., -1.])}
    write_hdf5(str(tmp_path / "a.h5"), cfg, const_model, [phot_obs], fake, None)
    chain, res, _ = pp2.read_v2(str(tmp_path / "a.h5"))
    assert (res["run_params"]["x_lensmap"], res["run_params"]["y_lensmap"]) == (12, 34)
    assert chain[-1, 0] == 2.0


@requires_v2
def test_unstructured_chain_column_order(pp1, pp2, tmp_path, phot_obs):
    params, order = params_prosp_parrot.params_parrot_phisfh(obs=None)
    model = ProspectorParams(params, param_order=order)
    pts = np.tile(np.arange(model.ndim, dtype=float), (2, 1))
    write_hdf5(str(tmp_path / "b.h5"), {"nested_sampler": "dynesty"}, model, [phot_obs],
               fake_sampling(pts, np.array([-2., -1.])), None)
    chain, res, _ = pp2.read_v2(str(tmp_path / "b.h5"))
    theta_index = pp2.theta_index_from_dtype(res["chain"].dtype)
    assert theta_index == model.theta_index
    chain_v1 = pp2.to_v1_layout(chain, theta_index, res["run_params"], "fid")
    idx = pp1.theta_dict_from_run("fid")
    assert chain_v1[0, idx["dust2"]] == 9.0 and chain_v1[0, idx["zred"]] == 0.0
    assert chain_v1[0, idx["logsfr_ratios_6"]] == 8.0


@requires_v2
def test_fixz_chain_inserts_zspec_column(pp1, pp2, tmp_path, phot_obs):
    model = fixz_model()
    pts = np.tile(np.arange(model.ndim, dtype=float), (2, 1))
    write_hdf5(str(tmp_path / "c.h5"), {"nested_sampler": "dynesty", "zspec": 2.4}, model,
               [phot_obs], fake_sampling(pts, np.array([-2., -1.])), None)
    chain, res, _ = pp2.read_v2(str(tmp_path / "c.h5"))
    theta_index = pp2.theta_index_from_dtype(res["chain"].dtype)
    chain_v1 = pp2.to_v1_layout(chain, theta_index, res["run_params"], "fid")
    idx = pp1.theta_dict_from_run("fid")
    assert chain.shape[1] == 17 and chain_v1.shape[1] == 18
    assert (chain_v1[:, idx["zred"]] == 2.4).all()
    assert chain_v1[0, idx["total_mass"]] == 0.0 and chain_v1[0, idx["logzsol"]] == 1.0
    assert chain_v1[0, idx["logsfr_ratios_1"]] == 2.0 and chain_v1[0, idx["dust2"]] == 8.0
    assert chain_v1[0, idx["log_duste_gamma"]] == 16.0


@requires_v2
def test_to_v1_layout_missing_param_raises(pp2):
    model = fixz_model()
    chain = np.zeros((2, model.ndim))
    with pytest.raises(KeyError):
        pp2.to_v1_layout(chain, model.theta_index, {"zspec": 2.4}, "fsps_sfhgas")


def v1_named_row(pp1, pp2, chain, model_theta_index, fit):
    chain_v1 = pp2.to_v1_layout(chain, model_theta_index, {"zspec": 2.4}, fit)
    return dict(zip(pp1.theta_dict_from_run(fit), chain_v1[0]))


@requires_v2
def test_model_theta_n9_model_from_fixz_chain(pp1, pp2):
    model_n8 = fixz_model()
    params, order = params_prosp_parrot.params_parrot_phisfh(obs=None)
    model_n9 = ProspectorParams(params, param_order=order)
    chain = np.arange(model_n8.ndim, dtype=float)[None, :]
    theta = pp2.model_theta(v1_named_row(pp1, pp2, chain, model_n8.theta_index, "fid"), model_n9)
    assert len(theta) == model_n9.ndim
    assert theta[0] == 2.4 and np.array_equal(theta[1:], chain[0])


@requires_v2
def test_model_theta_n8_model_drops_extra_params(pp1, pp2):
    model = fixz_model()
    chain = np.arange(model.ndim + 2, dtype=float)[None, :]
    theta_index = dict(model.theta_index, spec_jitter=slice(model.ndim, model.ndim + 1),
                       eline_sigma=slice(model.ndim + 1, model.ndim + 2))
    theta = pp2.model_theta(v1_named_row(pp1, pp2, chain, theta_index, "fid"), model)
    assert np.array_equal(theta, chain[0, :model.ndim])


@requires_v2
def test_model_theta_missing_param_raises(pp1, pp2):
    import params_prosp_fsps
    model = fixz_model()
    chain = np.zeros((1, model.ndim))
    params, order = params_prosp_fsps.params_fsps_phisfh(free_gas_logu=True)
    with pytest.raises(KeyError):
        pp2.model_theta(v1_named_row(pp1, pp2, chain, model.theta_index, "fid"),
                        ProspectorParams(params, param_order=order))


@requires_v2
def test_alpha_chain_maps_to_v1_layout(pp1, pp2):
    params, order = params_prosp_parrot.params_parrot_alpha(obs=None)
    model = ProspectorParams(params, param_order=order)
    chain = np.tile(np.arange(model.ndim, dtype=float), (2, 1))
    chain_v1 = pp2.to_v1_layout(chain, model.theta_index, {}, "fid")
    idx = pp1.theta_dict_from_run("fid")
    assert chain_v1[0, idx["zred"]] == chain[0, model.theta_index["zred"]][0]
    assert chain_v1[0, idx["total_mass"]] == chain[0, model.theta_index["logmass"]][0]
    ratios = [chain_v1[0, idx["logsfr_ratios_{}".format(kk)]] for kk in range(1, 7)]
    assert ratios == chain[0, model.theta_index["logsfr_ratios"]].tolist()
    named_row = dict(zip(idx, chain_v1[0]))
    assert np.array_equal(pp2.model_theta(named_row, model), chain[0])


@requires_v2
def test_model_theta_fixz_model_rejects_other_zred(pp1, pp2):
    model = fixz_model()
    named_row = v1_named_row(pp1, pp2, np.zeros((1, model.ndim)), model.theta_index, "fid")
    assert len(pp2.model_theta(named_row, model)) == model.ndim
    with pytest.raises(ValueError):
        pp2.model_theta(dict(named_row, zred=3.0), model)


@requires_v2
def test_mu_fn_outside_fov_is_one(pp2):
    mu = pp2.mu_fn({"x_lensmap": -1, "y_lensmap": 5}, lambda **kw: 3.0)
    assert mu(2.0) == 1.0


@requires_v2
def test_mu_fn_without_coords_is_one(pp2):
    assert pp2.mu_fn({}, lambda **kw: 3.0)(2.0) == 1.0


@requires_v2
@pytest.mark.parametrize("run_params", [{}, {"x_lensmap": 4}, {"y_lensmap": 5}])
def test_mu_fn_missing_coords_prints_notice_once(pp2, capsys, run_params):
    mu = pp2.mu_fn(run_params, lambda **kw: 3.0)
    assert mu(2.0) == 1.0 and mu(3.0) == 1.0
    out = capsys.readouterr().out
    assert out.count("falls back to 1") == 1 and out == out.lower()


@requires_v2
def test_mu_fn_with_coords_prints_nothing(pp2, capsys):
    pp2.mu_fn({"x_lensmap": -1, "y_lensmap": 5}, lambda **kw: 3.0)
    assert capsys.readouterr().out == ""


@requires_v2
def test_mu_fn_inside_fov_calls_scale_mu(pp2):
    seen = {}

    def scale_mu(**kw):
        seen.update(kw)
        return 3.0

    assert pp2.mu_fn({"x_lensmap": 4, "y_lensmap": 5}, scale_mu)(2.0) == 3.0
    assert (seen["zred"], seen["px"], seen["py"]) == (2.0, 4, 5)


NWAVE = 3000


def stub_model(params, order):
    # prediction stand-in: flat spectrum on the sps grid, constant photometry
    class stub_model_t(ProspectorParams):
        def predict(self, theta, observations=None, sps=None, **extras):
            self.thetas = getattr(self, "thetas", []) + [np.array(theta)]
            nband = len(observations[1].filternames)
            return [np.full(NWAVE, 1e-9), np.full(nband, 2e-9)], 0.5
    return stub_model_t(params, param_order=order)


class stub_sps_t:
    wavelengths = np.logspace(2.5, 5.5, NWAVE)


def toy_fit_h5(tmp_path, phot_obs, nsamp=1200):
    model = fixz_model()
    rng = np.random.default_rng(3)
    pts = np.zeros((nsamp, model.ndim))
    pts[:, 0] = rng.uniform(9.0, 10.0, nsamp)
    pts[:, 1] = rng.uniform(-1.0, 0.0, nsamp)
    pts[:, 2:8] = rng.normal(0.0, 0.3, (nsamp, 6))
    pts[:, 8:] = rng.uniform(0.1, 0.5, (nsamp, model.ndim - 8))
    cfg = object_config(base_config(dyn=2, outdir=str(tmp_path)), 7, 3.5, -30.4, 12, 34,
                        zspec=2.4)
    hfile = tmp_path / "id_7_mcmc_phisfhfixzred.h5"
    write_hdf5(str(hfile), cfg, model, [phot_obs],
               fake_sampling(pts, rng.normal(size=nsamp)), None)
    return model, hfile


# synthetic_u/g/i are not in the local sedpy; sdss stand-ins keep the 6-band layout
LOCAL_UVJ = ['bessell_U', 'bessell_V', 'twomass_J', 'sdss_u0', 'sdss_g0', 'sdss_i0']


@requires_v2
@pytest.mark.parametrize("nzsfh_n", [8, 9])
def test_run_all_v2_outputs(pp2, tmp_path, phot_obs, monkeypatch, nzsfh_n):
    monkeypatch.setattr(pp2, "UVJ_NAMES", LOCAL_UVJ)
    if nzsfh_n == 8:
        params, order = params_prosp_parrot_v2.params_parrot_phisfhfixzred(obs={'zspec': 2.4})
    else:
        params, order = params_prosp_parrot.params_parrot_phisfh(obs=None)
    mod = stub_model(params, order)
    _, hfile = toy_fit_h5(tmp_path, phot_obs)
    pp2.run_all_v2(hfile.name, "fid", mod, stub_sps_t(), str(tmp_path), str(tmp_path),
                   lambda **kw: 3.0)

    perc = np.load(tmp_path / "id_7_perc_phisfhfixzred.npz", allow_pickle=True)
    unw = np.load(tmp_path / "id_7_unw_phisfhfixzred.npz", allow_pickle=True)
    spec = np.load(tmp_path / "id_7_spec_phisfhfixzred.npz", allow_pickle=True)
    percentiles, chains = perc["percentiles"].item(), unw["chains"].item()

    assert np.allclose(chains["stellar_mass"], chains["total_mass"] + np.log10(0.5))
    assert (percentiles["zred"] == 2.4).all() and (percentiles["mu"] == 3.0).all()
    assert np.isfinite(percentiles["stellar_mass"]).all()
    assert np.isfinite(percentiles["sfr"]).all() and (percentiles["sfr"] > 0).all()
    assert np.allclose(spec["modmags_perc"], 6e-9) and np.allclose(spec["modmags_map"], 2e-9)
    assert spec["mu_map"] == 3.0
    assert len(mod.thetas[-1]) == mod.ndim
    if nzsfh_n == 9:
        assert all(theta[0] == 2.4 for theta in mod.thetas)


@requires_v2
def test_band_columns_follow_filternames():
    import save_spec_v2
    names = ['a', 'b', 'c', 'd']
    flux = np.array([1., 2., 3., 4.])
    assert save_spec_v2.band_columns(flux, names, ['c', 'a']).tolist() == [3., 1.]


@requires_v2
def test_fsps_script_calls_run_all_v2(stub_lens_maps, monkeypatch, tmp_path):
    from astropy.table import Table
    mod = importlib.import_module("uncover_gen1_fsps_phisfh_params_v2")
    cat = Table({'id': [5], 'ra': [3.58], 'dec': [-30.4]})
    calls = []
    monkeypatch.setattr(mod.Table, "read", lambda path: cat)
    monkeypatch.setattr(mod, "load_phot_obs", lambda cat, idx, mb: "phot")
    monkeypatch.setattr(mod, "build_sps", lambda zcontinuous: "sps")
    monkeypatch.setattr(mod, "build_model", lambda free_gas_logu: "model")
    monkeypatch.setattr(mod, "fit_one", lambda *args: None)
    monkeypatch.setattr(mod, "run_all_v2", lambda *args: calls.append(args))
    mod.main(["--idx0", "0", "--idx1", "1", "--outdir", str(tmp_path)])
    outdir = str(tmp_path) + '/'
    assert calls == [("id_5_mcmc_phisfh.h5", "fid", "model", "sps", outdir, outdir,
                      mod.lens_mu.scale_mu)]


@requires_v2
def test_wrap_parse_args_v1_defaults(stub_lens_maps):
    wrap = importlib.import_module("postprocess_parrot_wrap_v2")
    args = wrap.parse_args([])
    assert (args.prior, args.fit, args.indir, args.outdir, args.narr, args.iarr,
            args.ids_file, args.free_gas_logu) == ('phisfh', 'fid', 'chains', 'chains',
                                                   70, 0, 'None', 0)


@requires_v2
def test_wrap_skips_finished_ids(stub_lens_maps, monkeypatch, tmp_path):
    wrap = importlib.import_module("postprocess_parrot_wrap_v2")
    calls = []
    done = {str(tmp_path / "out"): [2], str(tmp_path / "in"): [1, 2, 3]}
    monkeypatch.setattr(wrap.ut_cwd, "data_dir", lambda data: str(tmp_path))
    monkeypatch.setattr(wrap.ut_cwd, "finished_id", lambda indir, prior, dtype: done[indir])
    monkeypatch.setattr(wrap, "build_model", lambda free_gas_logu: "model")
    monkeypatch.setattr(wrap, "build_sps", lambda: "sps")
    monkeypatch.setattr(wrap, "run_all_v2", lambda *args: calls.append(args[:6]))
    wrap.main(["--indir", "in", "--outdir", "out", "--narr", "1"])
    indir, outdir = str(tmp_path / "in"), str(tmp_path / "out")
    assert calls == [("id_1_mcmc_phisfh.h5", "fid", "model", "sps", indir, outdir),
                     ("id_3_mcmc_phisfh.h5", "fid", "model", "sps", indir, outdir)]


def test_fsps_phisfh_fixed_gas_logu_matches_fid(pp1):
    # both envs: v1 PolySpecModel(model_params) has no param_order, so dict order counts too
    import params_prosp_fsps
    from prospect.models import ProspectorParams
    params, fit_order = params_prosp_fsps.params_fsps_phisfh(free_gas_logu=False)
    model = ProspectorParams(params)
    assert list(model.free_params) == [name for name in fit_order if params[name]['isfree']]
    nzsfh = ['zred', 'total_mass', 'logzsol'] + ['logsfr_ratios_{}'.format(kk) for kk in range(1, 7)]
    columns = [col for name in model.free_params
               for col in (nzsfh if name == 'nzsfh' else [name])]
    assert model.theta_index['nzsfh'] == slice(0, 9)
    assert columns == list(pp1.theta_dict_from_run('fid'))


def test_v1_fsps_script_postprocesses_with_fid():
    # v1 script runs at import; read the run_all call from its source
    import ast
    tree = ast.parse(open(os.path.join(os.path.dirname(__file__), '..',
                                       'uncover_gen1_fsps_phisfh_params.py')).read())
    fits = [kw.value.value for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'run_all'
            for kw in node.keywords if kw.arg == 'fit']
    assert fits == ['fid']


def test_mu_at_outside_fov_skips_scale_mu(pp1):
    def scale_mu(**kw):
        raise AssertionError("scale_mu called outside the fov")

    assert pp1.mu_at(2.0, -1, 5, scale_mu) == 1.0
    assert pp1.mu_at(2.0, 5, -1, scale_mu) == 1.0


def test_mu_at_inside_fov_calls_scale_mu(pp1):
    seen = {}

    def scale_mu(**kw):
        seen.update(kw)
        return 3.0

    assert pp1.mu_at(2.0, 4, 5, scale_mu) == 3.0
    assert seen == {'zred': 2.0, 'px': 4, 'py': 5, 'verbose': False}
