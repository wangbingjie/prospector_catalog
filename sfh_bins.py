# =============================================================================
# sfh_bins.py
# one nonparametric sfh bin scheme for the model, the p-beta sfh prior, and
# window-averaged sfrs.
#
# - agelims_log(tuniv_yr, high_z, nbins_sfh, amin): log10 yr bin edges for a
#   galaxy of age tuniv_yr; the model rule (parrot emulator training scheme).
#   high_z selects the z > 3 branch.
# - _edges_to_bins(edges): (n+1,) edges to (n, 2) [lower, upper] bins.
# - zred_to_agebins(zred, nbins_sfh, amin): model bins, (nbins_sfh, 2) log10 yr
#   lookback from the galaxy, tuniv = wmap9 age at zred. zred is a scalar or a
#   1-element array.
# - prior_agebins(zstart, nbins_sfh, amin): prior bins, (nbins_sfh, 2) linear yr
#   lookback from z = 0; agelims_log in the galaxy frame shifted by
#   lookback(zstart), oldest edge capped at z = 15 (upstream design).
#   drop-in for priors_beta.z_to_agebins_rescale.
# - use_matched_prior_bins(pz_module): replaces pz_module.z_to_agebins_rescale
#   with prior_agebins (side effect on the module).
# - sfr_avg(masses, agebins_log, t_yr): exact mean sfr over the last t_yr
#   (mass formed in [0, t_yr] / t_yr), assuming constant sfr within each bin.
#
# usage:
#   import sfh_bins
#   from prospect.models import priors_beta as PZ
#   sfh_bins.use_matched_prior_bins(PZ)
#   ab = sfh_bins.zred_to_agebins(2.4)
#   sfr100 = sfh_bins.sfr_avg(masses, ab, 1e8)
# =============================================================================
import numpy as np
from astropy.cosmology import WMAP9 as cosmo


def agelims_log(tuniv_yr, high_z, nbins_sfh=7, amin=7.1295):
    tbinmax = tuniv_yr * 0.9
    if high_z:
        agelims = np.linspace(amin, np.log10(tbinmax), nbins_sfh).tolist() + [np.log10(tuniv_yr)]
        agelims[0] = 0
    else:
        agelims = [0.0, 7.47712] + np.linspace(8.0, np.log10(tbinmax), nbins_sfh - 2).tolist() + [np.log10(tuniv_yr)]
    return np.array(agelims)


def _edges_to_bins(edges):
    return np.array([edges[:-1], edges[1:]]).T


def zred_to_agebins(zred, nbins_sfh=7, amin=7.1295):
    zz = np.asarray(zred, dtype=float).item()
    tuniv = cosmo.age(zz).value * 1e9
    return _edges_to_bins(agelims_log(tuniv, high_z=zz > 3, nbins_sfh=nbins_sfh, amin=amin))


def prior_agebins(zstart, nbins_sfh=7, amin=7.1295):
    t0 = cosmo.lookback_time(zstart).to('yr').value
    tuniv = cosmo.lookback_time(15).to('yr').value - t0
    edges = 10**agelims_log(tuniv, high_z=zstart > 3, nbins_sfh=nbins_sfh, amin=amin) + t0
    return _edges_to_bins(edges)


def use_matched_prior_bins(pz_module):
    pz_module.z_to_agebins_rescale = prior_agebins


def sfr_avg(masses, agebins_log, t_yr):
    lo = 10**agebins_log[:, 0]
    hi = 10**agebins_log[:, 1]
    overlap = np.clip(np.minimum(hi, t_yr) - lo, 0, None)
    return np.sum(masses * overlap / (hi - lo)) / t_yr
