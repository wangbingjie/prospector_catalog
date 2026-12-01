# =============================================================================
# test_v1_fixes.py
# regression tests for the in-place v1 fixes in postprocess_parrot.py and
# pv1_prism_fsps_gal_params.py.
# stepInterp/getSFH tests run in both p-dev-bw (v1) and pv2-main (v2); pv1
# tests skip when the v1-only prospector api is missing.
#
# - constant_sfh_chain(zred, logmass): one 'fid' chain row with all
#   logsfr_ratios = 0 (constant sfr); returns (chain, theta_index).
# - test_step_interp_includes_oldest_edge: last bin covers its upper edge.
# - test_getsfh_sfr_constant_sfh: sfr10/30/100 equal c*(t-1)/t exactly.
# - test_pv1_output_name_includes_pmodel: output file name carries pmodel.
# - test_pv1_rejects_unknown_pmodel: --pmodel outside choices exits.
# - test_pv1_accepts_known_pmodel: palpha and pbeta parse.
# - test_pv1_build_obs_real_files (slow): build_obs on the local catalog and
#   spectrum, no module globals; f480m kept; 1d3mm dropped with a notice when sedpy lacks it.
# - test_pv1_build_obs_missing_filter_raises (slow): a missing non-alma sedpy
#   filter still raises.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n p-dev-bw python -m pytest tests/test_v1_fixes.py
# =============================================================================
import importlib
import os

import numpy as np
import pytest

CAT_PHOT = '/Users/bwang/research/data/uncover/UNCOVER_v5.4.1_LW_SUPER_CATALOG.fits'
SPEC_FITS = '/Users/bwang/research/data/dja/uncover-61-v4_prism-clear_2561_27482.spec.fits'
PRISM_DISP = '/Users/bwang/research/data/jdox/jwst_nirspec_prism_disp.fits'


def _pp1():
    return importlib.import_module('postprocess_parrot')


def _pv1():
    try:
        from prospect.models.sedmodel import PolySpecModel  # noqa: F401
        from prospect.likelihood import NoiseModel  # noqa: F401
    except ImportError:
        pytest.skip('v1-only prospector api (PolySpecModel, NoiseModel) missing')
    if not os.getenv('SPS_HOME'):
        pytest.skip('SPS_HOME unset; pv1 reads emlines_info.dat at import')
    return importlib.import_module('pv1_prism_fsps_gal_params')


def constant_sfh_chain(pp1, zred=6.0, logmass=10.0):
    theta_index = pp1.theta_dict_from_run('fid')
    chain = np.zeros((1, len(theta_index)))
    chain[0, theta_index['zred']] = zred
    chain[0, theta_index['total_mass']] = logmass
    return chain, theta_index


def test_step_interp_includes_oldest_edge(stub_lens_maps):
    pp1 = _pp1()
    ab = np.array([[0., 1.], [1., 2.]])
    out = pp1.stepInterp(ab, np.array([5., 7.]), np.array([0.5, 1.5, 2.0]))
    assert out.tolist() == [5., 7., 7.]


def test_step_interp_nan_outside_bins(stub_lens_maps):
    pp1 = _pp1()
    ab = np.array([[1., 2.], [2., 3.]])
    out = pp1.stepInterp(ab, np.array([5., 7.]), np.array([0.5, 3.5]))
    assert np.isnan(out).all()


@pytest.mark.parametrize('zred', [1.0, 6.0])
def test_getsfh_sfr_constant_sfh(stub_lens_maps, zred):
    pp1 = _pp1()
    logmass = 10.0
    chain, idx = constant_sfh_chain(pp1, zred=zred, logmass=logmass)
    sfr = pp1.getSFH(chain, theta_index=idx, rtn_chains=True)[4][0]
    edges = pp1.z_to_agebins(zred=zred)
    c = 10**logmass / (10**edges[-1, 1] - 10**edges[0, 0])
    for jj, t_myr in enumerate([10, 30, 100]):
        t_yr = t_myr * 1e6
        assert sfr[jj] == pytest.approx(c * (t_yr - 1) / t_yr, rel=1e-10)


def test_pv1_output_name_includes_pmodel():
    pv1 = _pv1()
    assert pv1.output_name(27482, 'pbeta', 'phisfh') == 'id_27482_mcmc_pbeta_phisfh.h5'


def test_pv1_rejects_unknown_pmodel():
    pv1 = _pv1()
    with pytest.raises(SystemExit):
        pv1.parse_args(['--pmodel', 'pgamma'])


@pytest.mark.parametrize('pmodel', ['palpha', 'pbeta'])
def test_pv1_accepts_known_pmodel(pmodel):
    pv1 = _pv1()
    assert pv1.parse_args(['--pmodel', pmodel]).pmodel == pmodel


@pytest.fixture
def real_obs_dir(tmp_path, monkeypatch):
    for path in (CAT_PHOT, SPEC_FITS, PRISM_DISP):
        if not os.path.exists(path):
            pytest.skip('missing local data file {}'.format(path))
    # pv1 reads the prism dispersion from the relative path data/
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'jwst_nirspec_prism_disp.fits').symlink_to(PRISM_DISP)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.slow
def test_pv1_build_obs_real_files(real_obs_dir, capsys):
    pv1 = _pv1()
    obs = pv1.build_obs(objid=27482, zspec=2.660909, cat_phot=CAT_PHOT, spec_fits=SPEC_FITS)
    names = [f.name for f in obs['filters']]
    assert 'jwst_f480m' in names
    assert len(obs['maggies']) == len(names)
    import sedpy.observate
    if '1d3mm' not in sedpy.observate.list_available_filters():
        assert '1d3mm' not in names
        assert 'dropping alma' in capsys.readouterr().out


@pytest.mark.slow
def test_pv1_build_obs_missing_filter_raises(real_obs_dir, monkeypatch):
    pv1 = _pv1()
    real_dict = pv1.ut_phot.filter_dictionary
    def fake_dict(**kw):
        out = real_dict(**kw)
        out['f480m'] = 'jwst_f480m_not_in_sedpy'
        return out
    monkeypatch.setattr(pv1.ut_phot, 'filter_dictionary', fake_dict)
    with pytest.raises(ValueError, match='does not exist'):
        pv1.build_obs(objid=27482, zspec=2.660909, cat_phot=CAT_PHOT, spec_fits=SPEC_FITS)
