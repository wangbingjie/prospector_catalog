# =============================================================================
# test_sfh_bins.py
# unit tests for sfh_bins.py: model bins unchanged, prior bins on the model
# scheme, exact window-averaged sfr, prior installed by the param builders.
# runs in both p-dev-bw (v1) and pv2-main (v2).
#
# - old_zred_to_agebins(zred): verbatim copy of the published model bins.
# - test_model_bins_unchanged: regression against the emulator training scheme.
# - test_prior_bins_follow_model_scheme: prior edges in the galaxy frame equal
#   agelims_log with the prior's tuniv; first edge t0 + 1 yr, last lookback(15).
# - test_prior_third_edge_is_100myr_at_low_z: z <= 3 third edge at 100 myr.
# - test_sfr_avg_constant_sfh: constant sfh returns its own sfr.
# - test_param_builders_install_prior_bins: builders patch priors_beta and
#   change expe_logsfr_ratios.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n p-dev-bw python -m pytest tests/test_sfh_bins.py
# =============================================================================
import numpy as np
import pytest
from astropy.cosmology import WMAP9
from astropy.cosmology import WMAP9 as cosmo

import sfh_bins
import params_prosp_parrot
import params_prosp_fsps

ZS = [0.3, 1.0, 2.417316, 3.0, 3.01, 5.0, 8.0, 12.0]


# source: git show wang24-catalog:params_prosp_fsps.py, zred_to_agebins (verbatim)
def old_zred_to_agebins(zred=None,**extras):
    """parrot v3 and after

    Set the nonparameteric SFH age bins depending on the age of the universe
    at ``zred``. The first bin is not altered and the last bin is always 10% of
    the upper edge of the oldest bin, but the intervening bins are evenly
    spaced in log(age).

    Parameters
    ----------
    zred : float
        Cosmological redshift.  This sets the age of the universe.

    agebins :  ndarray of shape ``(nbin, 2)``
        The SFH bin edges in log10(years).

    Returns
    -------
    agebins : ndarray of shape ``(nbin, 2)``
        The new SFH bin edges.
    """
    amin = 7.1295
    nbins_sfh = 7
    tuniv = cosmo.age(zred)[0].value*1e9 # because input zred is atleast_1d
    tbinmax = (tuniv*0.9)
    if (zred <= 3.):
        agelims = [0.0,7.47712] + np.linspace(8.0,np.log10(tbinmax),nbins_sfh-2).tolist() + [np.log10(tuniv)]
    else:
        agelims = np.linspace(amin,np.log10(tbinmax),nbins_sfh).tolist() + [np.log10(tuniv)]
        agelims[0] = 0

    agebins = np.array([agelims[:-1], agelims[1:]])
    return agebins.T


@pytest.mark.parametrize("z", ZS)
def test_model_bins_unchanged(z):
    # regression: emulator was trained on these
    expected = old_zred_to_agebins(np.atleast_1d(z))
    np.testing.assert_allclose(sfh_bins.zred_to_agebins(z), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sfh_bins.zred_to_agebins(np.atleast_1d(z)), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("z", ZS)
def test_prior_bins_follow_model_scheme(z):
    t0 = WMAP9.lookback_time(z).to("yr").value
    tuniv = WMAP9.lookback_time(15).to("yr").value - t0
    galaxy_frame = np.log10(sfh_bins.prior_agebins(z) - t0)
    np.testing.assert_allclose(galaxy_frame[1:, 0], sfh_bins.agelims_log(tuniv, high_z=z > 3)[1:-1], atol=1e-9)
    np.testing.assert_allclose(sfh_bins.prior_agebins(z)[0, 0], t0 + 1.0, rtol=0, atol=1e-3)
    np.testing.assert_allclose(sfh_bins.prior_agebins(z)[-1, 1], WMAP9.lookback_time(15).to("yr").value, rtol=1e-12)


def test_prior_third_edge_is_100myr_at_low_z():
    t0 = WMAP9.lookback_time(1.0).to("yr").value
    assert sfh_bins.prior_agebins(1.0)[2, 0] - t0 == pytest.approx(1e8, rel=1e-6)


@pytest.mark.parametrize("z,t", [(2.417316, 1e7), (2.417316, 3e7), (2.417316, 1e8),
                                 (6.0, 1e7), (6.0, 3e7), (6.0, 1e8)])
def test_sfr_avg_constant_sfh(z, t):
    ab = sfh_bins.zred_to_agebins(z)
    dt = 10**ab[:, 1] - 10**ab[:, 0]
    # first bin starts at 1 yr (log edge 0), so the window [0, t] contains no star formation in [0, 1 yr]
    assert sfh_bins.sfr_avg(3.0 * dt, ab, t) == pytest.approx(3.0 * (t - 1.0) / t, rel=1e-12)


@pytest.mark.parametrize("builder", [params_prosp_parrot.params_parrot_phisfh,
                                     params_prosp_fsps.params_fsps_phisfh])
def test_param_builders_install_prior_bins(builder, monkeypatch):
    import prospect.models.priors_beta as PZ
    # restore the upstream function after the test
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)
    kw = dict(this_z=2.4, this_m=10.0, logsfr_ratio_mini=-5, logsfr_ratio_maxi=5)
    unpatched = PZ.expe_logsfr_ratios(**kw)
    builder(obs=None)
    assert PZ.z_to_agebins_rescale is sfh_bins.prior_agebins
    assert not np.allclose(PZ.expe_logsfr_ratios(**kw), unpatched)
