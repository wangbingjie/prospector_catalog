# =============================================================================
# v2_uncover.py
# shared pieces of the prospector v2 uncover (abell 2744) photometry fits.
#
# - DYNESTY_STD, DYNESTY_PRESETS: v1 uncover dynesty settings, v2 names.
# - NAUTILUS_STD, NAUTILUS_PRESETS: nautilus settings (the default sampler).
# - sampler_settings(sampler): returns (std, presets) for 'nautilus' or
#   'dynesty'; raises ValueError otherwise.
# - base_config(dyn, outdir, sampler): returns the run dict for preset dyn
#   (0 stringent, 1 lighter, 2 debug) of sampler (default nautilus); outdir
#   gets a trailing '/'. raises KeyError for an unknown dyn.
# - object_config(base, objid, ra, dec, px, py, **extra): returns a deep copy
#   of base plus objid, ra, dec, x_lensmap, y_lensmap and extra (e.g. zspec).
# - catalog_path(name, subdir): returns name if absolute, else
#   <utils.data_dir('gen1')>/<subdir>/<name> as in v1.
# - read_phot(cat, idx, mb): reads one catalog row; alma kept if the catalog
#   has f_alma (v1 logic), 1d3mm dropped if sedpy lacks it. returns
#   (flux, unc, filternames), maggies.
# - is_missing(value): True when a catalog value is masked or non-finite.
# - load_phot_obs(cat, idx, mb, err_floor): returns the Photometry, or None
#   when the row has no usable data (rectify assertion, v1 "no phot").
# - empty_spectrum(): returns a Spectrum with no data, so the model spectrum
#   is predicted but not fit. upstream Spectrum() stores flux = array(None),
#   which fails rectify; flux and uncertainty are reset to None.
# - fit_one(obs_list, model, sps, config, magnification, hfile): runs
#   fit_model with the lensed lnprobfn, writes the h5 with normalized log
#   weights.
#
# note: importing utils sets warnings.filterwarnings('ignore') globally.
#
# usage:
#   from v2_uncover import base_config, object_config, load_phot_obs, fit_one
#   base = base_config(dyn=0, outdir='chains_parrot/', sampler='nautilus')
#   phot = load_phot_obs(cat, idx, mb=True)
#   config = object_config(base, objid, ra, dec, px, py)
#   fit_one([phot], model, None, config, magnification, hfile)
# =============================================================================
import copy
import os
from functools import partial

import numpy as np

import sedpy
from prospect.fitting import fit_model
from prospect.io import write_results
from prospect.observation import Spectrum

import utils as ut
from v2_lensing import lnprobfn_lensed
from v2_obs import build_phot_obs, drop_missing_alma
from v2_results import normalize_log_weight

# v1 uncover settings; v2 names are DynamicNestedSampler.__init__ or run_nested kwargs
DYNESTY_STD = {
    'nested_sampler': 'dynesty',
    'bound': 'multi',
    'sample': 'rwalk',
    'nested_nlive': 1600,
    'nlive_init': 1600,
    'nlive_batch': 400,
    'wt_kwargs': {'pfrac': 1.0},
    'dlogz_init': 0.01,
    'nested_target_n_effective': 20000,
    'maxcall': None,
    'maxcall_init': None,
    'maxiter': None,
    'maxbatch': None,
}

DYNESTY_PRESETS = {
    0: {},
    1: {'nested_nlive': 800, 'nlive_init': 800, 'nested_target_n_effective': 10000,
        'maxcall': 500000, 'maxcall_init': 500000},
    2: {'maxcall': 1100, 'maxcall_init': 1100},
}


# nautilus names: Sampler.__init__ or Sampler.run kwargs (n_live, n_eff via prospect)
NAUTILUS_STD = {
    'nested_sampler': 'nautilus',
    'nested_nlive': 2000,
    'nested_target_n_effective': 20000,
    'discard_exploration': True,
}

NAUTILUS_PRESETS = {
    0: {},
    1: {'nested_nlive': 1000, 'nested_target_n_effective': 10000},
    2: {'nested_nlive': 500, 'nested_target_n_effective': 10000, 'n_like_max': 1100},
}

DEFAULT_SAMPLER = 'nautilus'


def sampler_settings(sampler):
    if sampler == 'nautilus':
        return NAUTILUS_STD, NAUTILUS_PRESETS
    if sampler == 'dynesty':
        return DYNESTY_STD, DYNESTY_PRESETS
    raise ValueError("sampler must be 'nautilus' or 'dynesty', got {!r}".format(sampler))


def base_config(dyn, outdir, sampler=DEFAULT_SAMPLER):
    std, presets = sampler_settings(sampler)
    config = copy.deepcopy(std)
    config.update(copy.deepcopy(presets[dyn]))
    config.update({'dyn': dyn,
                   'outdir': outdir if outdir.endswith('/') else outdir + '/',
                   'zcontinuous': 2,
                   'verbose': True})
    return config


def object_config(base, objid, ra, dec, px, py, **extra):
    config = copy.deepcopy(base)
    config.update({'objid': objid, 'ra': ra, 'dec': dec,
                   'x_lensmap': px, 'y_lensmap': py})
    config.update(extra)
    return config


def catalog_path(name, subdir):
    if os.path.isabs(name):
        return name
    return os.path.join(ut.data_dir('gen1'), subdir, name)


def read_phot(cat, idx, mb):
    filter_dict = ut.filter_dictionary(mb=mb, alma='f_alma' in cat.colnames)
    codes, names = list(filter_dict.keys()), list(filter_dict.values())
    flux = ut.get_fnu_maggies(idx, cat, codes)
    unc = ut.get_enu_maggies(idx, cat, codes)
    flux, unc, kept = drop_missing_alma(flux, unc, names,
                                        sedpy.observate.list_available_filters())
    if len(kept) < len(names):
        print('sedpy lacks 1d3mm: dropping alma from the photometry')
    return flux, unc, kept


def is_missing(value):
    return bool(np.ma.is_masked(value) or not np.isfinite(value))


def load_phot_obs(cat, idx, mb, err_floor=0.05):
    flux, unc, filternames = read_phot(cat, idx, mb)
    try:
        return build_phot_obs(flux, unc, filternames, err_floor=err_floor)
    except AssertionError:
        print('no phot')
        return None


def empty_spectrum():
    spec = Spectrum()
    spec.flux, spec.uncertainty = None, None
    return spec


def fit_one(obs_list, model, sps, config, magnification, hfile):
    lnprobfn = partial(lnprobfn_lensed, magnification=magnification)
    output = fit_model(obs_list, model, sps, lnprobfn=lnprobfn, **config)
    print('done in {0}s'.format(output["sampling"]["duration"]))
    write_results.write_hdf5(hfile, config, model, obs_list,
                             normalize_log_weight(output["sampling"]), output["optimization"],
                             sps=None, write_model_params=False)
    print('finished. saved to {}'.format(hfile))
