# =============================================================================
# sfh_bins.py
# shared sfh bins for the model, the p-beta prior, and window-averaged sfrs.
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


# the parrot emulator training scheme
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
    # galaxy-frame bins shifted by lookback(zstart); oldest edge at z = 15 (upstream)
    t0 = cosmo.lookback_time(zstart).to('yr').value
    tuniv = cosmo.lookback_time(15).to('yr').value - t0
    edges = 10**agelims_log(tuniv, high_z=zstart > 3, nbins_sfh=nbins_sfh, amin=amin) + t0
    return _edges_to_bins(edges)


def use_matched_prior_bins(pz_module):
    pz_module.z_to_agebins_rescale = prior_agebins


def sfr_avg(masses, agebins_log, t_yr):
    # assumes constant sfr within each bin
    lo = 10**agebins_log[:, 0]
    hi = 10**agebins_log[:, 1]
    overlap = np.clip(np.minimum(hi, t_yr) - lo, 0, None)
    return np.sum(masses * overlap / (hi - lo)) / t_yr
