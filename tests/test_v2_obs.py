# =============================================================================
# test_v2_obs.py
# tests for v2_obs.py (v2-only; skipped under prospector v1).
#
# - phot_mask, build_phot_obs: masking and error floor.
# - test_drop_missing_alma_*: 1d3mm dropped only when sedpy lacks it.
# - prism_resolution, build_prism_obs: resolution table and wavelength mask.
# - build_spec_noise: sigma = (jitter * uncertainty)^2.
# - poly_spectrum_t.instrumental_smoothing: no extra smoothing where the
#   library is coarser than the instrument (negative fsps flag, |lib| > inst);
#   identical to upstream when libres = 0; finite for a mixed libres;
#   pixels next to the unsmoothed region match a brute-force per-pixel
#   gaussian (atol 0.02); kernels below 1 km/s are treated as unsmoothed.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_obs.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import IS_V2, requires_v2

pytestmark = requires_v2

if IS_V2:
    from prospect.observation import Spectrum
    from v2_obs import (phot_mask, build_phot_obs, prism_resolution,
                        build_prism_obs, build_spec_noise, drop_missing_alma)


def test_phot_mask_drops_confident_negative():
    m = phot_mask(np.array([1., -10., -1., np.nan, 1.]), np.array([1., 1., 1., 1., 0.]))
    assert m.tolist() == [True, False, True, False, False]


def test_drop_missing_alma_when_sedpy_lacks_it():
    flux, unc, names = drop_missing_alma(np.array([1., 2., 3.]), np.array([.1, .2, .3]),
                                         ['jwst_f444w', '1d3mm', 'jwst_f480m'],
                                         available=['jwst_f444w', 'jwst_f480m'])
    assert names == ['jwst_f444w', 'jwst_f480m']
    assert flux.tolist() == [1., 3.] and unc.tolist() == [.1, .3]


def test_drop_missing_alma_keeps_it_when_available():
    flux, unc, names = drop_missing_alma(np.array([1., 2.]), np.array([.1, .2]),
                                         ['jwst_f444w', '1d3mm'],
                                         available=['jwst_f444w', '1d3mm'])
    assert names == ['jwst_f444w', '1d3mm'] and flux.tolist() == [1., 2.]


def test_drop_missing_alma_leaves_other_filters():
    _, _, names = drop_missing_alma(np.array([1.]), np.array([.1]), ['jwst_f999w'],
                                    available=[])
    assert names == ['jwst_f999w']


def test_build_phot_obs_err_floor():
    obs = build_phot_obs(np.array([100., 100.]), np.array([1., 10.]), ["jwst_f200w", "jwst_f444w"])
    assert obs.uncertainty.tolist() == [5., 10.]


def test_prism_resolution_finite_outside_table():
    r = prism_resolution(np.array([0.4, 1.0, 7.0]), np.array([0.5, 6.0]), np.array([30., 300.]))
    assert np.all(np.isfinite(r)) and r[0] == pytest.approx(2.998e5 / (2.355 * 30.))


def test_build_prism_obs_masks_outside_table():
    wave = np.array([0.45, 1.0, 2.0, 6.5]); f = np.ones(4); e = np.full(4, .1)
    obs = build_prism_obs(wave, f, e, np.array([0.5, 6.0]), np.array([30., 300.]))
    assert obs.mask.tolist() == [False, True, True, False]
    assert obs.polynomial_order == 7
    np.testing.assert_allclose(obs.wavelength, wave * 1e4)
    np.testing.assert_allclose(obs.flux, f * 1e-6 / 3631)


def test_prism_unc_floor():
    obs = build_prism_obs(np.array([1., 2.]), np.ones(2), np.full(2, .01),
                          np.array([0.5, 6.0]), np.array([30., 300.]))
    np.testing.assert_allclose(obs.uncertainty, 0.05 * obs.flux)


def test_prism_resolution_interior():
    r = prism_resolution(np.array([3.0]), np.array([0.5, 6.0]), np.array([30., 300.]))
    assert r[0] == pytest.approx(2.998e5 / (2.355 * np.interp(3.0, [0.5, 6.0], [30., 300.])))


def test_spec_noise_sigma_is_jitter_times_unc():
    obs = build_prism_obs(np.array([0.3, 1., 1.25, 1.5, 2.]), np.ones(5), np.full(5, .1), np.array([0.5, 6.0]), np.array([100., 100.]))
    noise = build_spec_noise(); noise.update(spec_jitter=2.0, f_outlier_spec=0.0, nsigma_outlier_spec=50.)
    noise.compute(**noise.populate_vectors(obs))
    assert noise.Sigma.size == obs.mask.sum() < obs.ndata
    np.testing.assert_allclose(noise.Sigma, (2.0 * obs.uncertainty[obs.mask])**2)


def toy_smoothing_case():
    # prism-like obs at constant R=100 (sigma ~ 1273 km/s), sharp model line
    wave_um = np.linspace(1.0, 3.0, 200)
    obs = build_prism_obs(wave_um, np.ones(200), np.full(200, .1),
                          np.array([0.5, 6.0]), np.array([100., 100.]))
    model_wave = np.linspace(5000., 40000., 20000)
    model_flux = 1.0 + np.exp(-0.5 * ((model_wave - 20000.) / 5.)**2)
    return obs, model_wave, model_flux


def test_smoothing_none_where_library_coarser():
    obs, mw, mf = toy_smoothing_case()
    out = obs.instrumental_smoothing(mw, mf, libres=np.full_like(mw, -5000.))
    np.testing.assert_allclose(out, np.interp(obs.wavelength, mw, mf))


def test_smoothing_matches_upstream_for_zero_libres():
    obs, mw, mf = toy_smoothing_case()
    libres = np.zeros_like(mw)
    ours = obs.instrumental_smoothing(mw, mf, libres=libres)
    upstream = Spectrum.instrumental_smoothing(obs, mw, mf, libres=libres)
    assert np.isfinite(ours).all()
    np.testing.assert_allclose(ours, upstream)


def brute_force_smoothing(obs, model_wave, model_flux, libres):
    # per-pixel gaussian with sigma = kdelta; plain interpolation below 1 km/s
    klib = np.abs(np.interp(obs.wavelength, model_wave, libres))
    kdelta = np.sqrt(np.clip(obs.resolution**2 - klib**2, 0, None))
    out = np.interp(obs.wavelength, model_wave, model_flux)
    for ii in np.where(kdelta >= 1.0)[0]:
        sig_aa = kdelta[ii] / 2.998e5 * obs.wavelength[ii]
        g = np.exp(-0.5 * ((model_wave - obs.wavelength[ii]) / sig_aa)**2)
        out[ii] = np.sum(g * model_flux) / np.sum(g)
    return out, kdelta


def mixed_smoothing_case():
    obs, mw, _ = toy_smoothing_case()
    mf = 1.0 + 1e-4 * (mw - 20000.)
    for c in [19500., 20100., 20400., 20900., 21500.]:
        mf -= 0.3 * np.exp(-0.5 * ((mw - c) / 50.)**2)
    inst = obs.resolution[0]
    # |lib| crosses inst near 2 um: library coarser on the blue side
    libres = -inst * (1 + 0.5 * np.tanh((20000. - mw) / 2000.))
    return obs, mw, mf, libres


def test_smoothing_mixed_libres_finite():
    obs, mw, mf, libres = mixed_smoothing_case()
    out = obs.instrumental_smoothing(mw, mf, libres=libres)
    assert np.isfinite(out).all()
    _, kdelta = brute_force_smoothing(obs, mw, mf, libres)
    unsmoothed = kdelta < 1.0
    assert unsmoothed.any() and not unsmoothed.all()
    np.testing.assert_allclose(out[unsmoothed], np.interp(obs.wavelength[unsmoothed], mw, mf))


def test_smoothing_boundary_matches_brute_force():
    obs, mw, mf, libres = mixed_smoothing_case()
    out = obs.instrumental_smoothing(mw, mf, libres=libres)
    ref, kdelta = brute_force_smoothing(obs, mw, mf, libres)
    boundary = np.where(kdelta >= 1.0)[0][:8]
    np.testing.assert_allclose(out[boundary], ref[boundary], atol=0.02)


def test_smoothing_tiny_kernel_treated_as_unsmoothed():
    obs, mw, mf = toy_smoothing_case()
    inst = obs.resolution[0]
    # kdelta = 1e-3 km/s everywhere: no smoothing, no huge fft grid
    libres = np.full_like(mw, -np.sqrt(inst**2 - 1e-6))
    out = obs.instrumental_smoothing(mw, mf, libres=libres)
    np.testing.assert_allclose(out, np.interp(obs.wavelength, mw, mf))
