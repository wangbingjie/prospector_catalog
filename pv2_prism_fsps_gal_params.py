# =============================================================================
# pv2_prism_fsps_gal_params.py
# prospector v2 fit of photometry + nirspec prism spectrum (port of
# pv1_prism_fsps_gal_params.py).
#
# - parse_args(argv): cli arguments; argv=None reads sys.argv.
# - output_name(objid, pmodel, run): returns the h5 file name.
# - read_phot(objid, cat_phot): reads catalog fluxes (maggies) for one object;
#   returns (flux, unc, filternames).
# - build_obs(objid, zspec, cat_phot, spec_fits, disp_fits, npoly, rm_cont):
#   returns [poly_spectrum_t, Photometry]; polynomial order is npoly, or 0
#   when rm_cont is off.
# - spec_model_t: SpecModel whose emission-line widths use the library
#   resolution clipped at 0 (fsps negative = approximate), so lines outside
#   miles get hypot(eline_sigma, inst) as in v1; continuum path unchanged.
# - build_model(observations, pmodel, zspec, neb_marg): returns a spec_model_t
#   (palpha: zred free within zspec +/- 0.1; pbeta: zred fixed at zspec).
# - build_sps(zcontinuous): returns a FastStepBasis.
# - build_config(args): returns the run dict for args.nested_sampler
#   (nautilus default, or dynesty) and preset args.dyn; raises ValueError for
#   any other sampler.
# - main(argv): fits one object, writes the h5 to outdir (log weights
#   normalized via v2_results.normalize_log_weight).
#
# note: importing utils sets warnings.filterwarnings('ignore') globally.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python pv2_prism_fsps_gal_params.py \
#       --objid 27482 --zspec 2.660909 --cat_phot <cat> --spec_fits <spec> \
#       --disp_fits <disp> --outdir test/ --dyn 2 --pmodel pbeta
# =============================================================================
import os

import numpy as np
from astropy.io import fits
from astropy.table import Table
import sedpy

import prospect
from prospect.fitting import fit_model
from prospect.io import write_results
from prospect.models import SpecModel, priors
from prospect.models import priors_beta as PZ
from prospect.models.templates import TemplateLibrary
from prospect.sources import FastStepBasis

import params_prosp_fsps as pfile
from params_prosp_parrot_v2 import (fixz_nzsfh_to_logmass, fixz_nzsfh_to_logzsol,
                                    fixz_nzsfh_to_logsfr_ratios)
import utils as ut_phot
from v2_obs import build_phot_obs, build_prism_obs, build_spec_noise, drop_missing_alma
from v2_results import normalize_log_weight

ELINES_TO_FIT = ['Ba-beta 4861', 'Ba-alpha 6563', 'Ba-gamma 4341', 'Pa-5 9546',
                 'Pa-delta 1.00494um', 'He I 1.08303um', 'Pa-gamma 1.09381um',
                 'Pa-beta 1.28181um', '[O III] 4959', '[O III] 5007']

# v2 dynesty names: DynamicNestedSampler.__init__ or run_nested kwargs
DYNESTY_STD = {
    'nested_sampler': 'dynesty',
    'bound': 'multi',
    'sample': 'rwalk',
    'nested_nlive': 1600,
    'nlive_init': 1600,
    'nlive_batch': 400,
    'wt_kwargs': {'pfrac': 1.0},
    'dlogz_init': 0.01,
    'nested_target_n_effective': 10000,
    'first_update': {'min_ncall': 20000, 'min_eff': 7.5},
    'maxcall': None,
    'maxcall_init': None,
    'maxiter': None,
    'maxbatch': None,
}

DYNESTY_PRESETS = {
    0: {},
    1: {'nested_nlive': 600, 'nlive_init': 600, 'dlogz_init': 0.1,
        'nested_target_n_effective': 10000, 'maxcall': 500000, 'maxcall_init': 500000},
    2: {'maxcall': 2000, 'maxcall_init': 2000},
}

# nautilus names: Sampler.__init__ or Sampler.run kwargs (n_live, n_eff via prospect)
NAUTILUS_STD = {
    'nested_sampler': 'nautilus',
    'nested_nlive': 2000,
    'nested_target_n_effective': 10000,
    'discard_exploration': True,
}

NAUTILUS_PRESETS = {
    0: {},
    1: {'nested_nlive': 1000},
    2: {'nested_nlive': 500, 'n_like_max': 2000},
}

SAMPLER_SETTINGS = {'nautilus': (NAUTILUS_STD, NAUTILUS_PRESETS),
                    'dynesty': (DYNESTY_STD, DYNESTY_PRESETS)}


def parse_args(argv=None):
    parser = prospect.prospect_args.get_parser(["optimize", "nested"])
    parser.add_argument('--objid', type=int, default=40579, help="id of the object to fit")
    parser.add_argument('--cat_phot', type=str, default='mask/primer_uds_prism.fits',
                        help='photometry catalog')
    parser.add_argument('--zspec', type=float, default=3.11)
    parser.add_argument('--spec_fits', type=str,
                        default="data/rubies-uds1-v2_prism-clear_4233_40579.spec.fits")
    parser.add_argument('--disp_fits', type=str, default="data/jwst_nirspec_prism_disp.fits",
                        help="nirspec prism resolving power table (jdox)")
    parser.add_argument('--outdir', type=str, default='test/', help="output folder name")
    parser.add_argument('--pmodel', type=str, default='palpha', choices=['palpha', 'pbeta'],
                        help="prospector model: palpha, pbeta")
    parser.add_argument('--dyn', type=int, default=0, choices=sorted(DYNESTY_PRESETS),
                        help="0: stringent; 1: lighter; 2: debug, 2000 likelihood calls")
    parser.add_argument('--run', type=str, default='phisfh', help="appended to the output filename")
    parser.add_argument('--neb_marg', type=int, default=1, help="if 1, marginalize over emission lines")
    parser.add_argument('--rm_cont', type=int, default=1,
                        help="if 1, polynomial calibration removes the spectral continuum")
    parser.add_argument('--npoly', type=int, default=7, help="polynomial order")
    parser.set_defaults(nested_sampler='nautilus')
    return parser.parse_args(argv)


def output_name(objid, pmodel, run):
    return "id_{}_mcmc_{}_{}.h5".format(objid, pmodel, run)


def read_phot(objid, cat_phot):
    cat = Table.read(cat_phot)
    rows = np.where(cat['id'] == objid)[0]
    if len(rows) == 0:
        raise ValueError("objid {} not in {}".format(objid, cat_phot))
    filter_dict = ut_phot.filter_dictionary()
    codes, names = list(filter_dict.keys()), list(filter_dict.values())
    # get_cat_fnu writes alma into the last slot, so read with alma kept, then drop it
    flux = ut_phot.get_fnu_maggies(rows[0], cat, codes)
    unc = ut_phot.get_enu_maggies(rows[0], cat, codes)
    flux, unc, kept = drop_missing_alma(flux, unc, names,
                                        sedpy.observate.list_available_filters())
    if len(kept) < len(names):
        print('sedpy lacks 1d3mm: dropping alma from the photometry')
    return flux, unc, kept


def build_obs(objid, zspec, cat_phot, spec_fits, disp_fits, npoly=7, rm_cont=True,
              err_floor=0.05, **extras):
    flux, unc, filternames = read_phot(objid, cat_phot)
    phot = build_phot_obs(flux, unc, filternames, err_floor=err_floor)

    with fits.open(spec_fits) as hdul:
        spec = hdul[1].data
        wave_um, flux_ujy, err_ujy = (np.array(spec[c], dtype=float) for c in ('wave', 'flux', 'err'))
    with fits.open(disp_fits) as hdul:
        disp_wave_um = np.array(hdul[1].data['WAVELENGTH'], dtype=float)
        disp_r = np.array(hdul[1].data['R'], dtype=float)

    prism = build_prism_obs(wave_um, flux_ujy, err_ujy, disp_wave_um, disp_r,
                            err_floor=err_floor,
                            polynomial_order=npoly if rm_cont else 0,
                            noise=build_spec_noise())
    return [prism, phot]


def zred_params(pmodel, zspec):
    if pmodel == 'palpha':
        model_params, fit_order = pfile.params_fsps_alpha(free_gas_logu=True)
        model_params['zred'] = {'N': 1, 'isfree': True, 'init': zspec,
                                'prior': priors.Uniform(mini=zspec - 0.1, maxi=zspec + 0.1)}
        return model_params, fit_order
    if pmodel == 'pbeta':
        model_params, fit_order = pfile.params_fsps_phisfh(free_gas_logu=True)
        # v2 fixed-z beta prior drops zred from nzsfh: (logmass, logzsol, 6 ratios)
        model_params['nzsfh'] = {'N': 8, 'isfree': True,
                                 'init': np.array([8, 0.0, 0, 0, 0, 0, 0, 0]),
                                 'prior': PZ.PhiSFHfixZred(zred=zspec,
                                                           mass_mini=6.0, mass_maxi=12.5,
                                                           z_mini=-1.98, z_maxi=0.19,
                                                           logsfr_ratio_mini=-5.0, logsfr_ratio_maxi=5.0,
                                                           logsfr_ratio_tscale=0.3, nbins_sfh=7,
                                                           const_phi=True)}
        model_params['zred'] = {'N': 1, 'isfree': False, 'init': zspec}
        model_params['logmass']['depends_on'] = fixz_nzsfh_to_logmass
        model_params['logzsol']['depends_on'] = fixz_nzsfh_to_logzsol
        model_params['logsfr_ratios']['depends_on'] = fixz_nzsfh_to_logsfr_ratios
        return model_params, fit_order
    raise ValueError("unknown pmodel {}".format(pmodel))


class spec_model_t(SpecModel):

    def cache_eline_parameters(self, obs, nsigma=5, forcelines=False):
        # upstream uses |lib|, which exceeds the prism width outside miles and
        # sets line widths to |lib|; clip only for this step, then restore
        signed = self._library_resolution
        self._library_resolution = np.clip(signed, 0, None)
        try:
            super().cache_eline_parameters(obs, nsigma=nsigma, forcelines=forcelines)
        finally:
            self._library_resolution = signed


def build_model(observations, pmodel, zspec, neb_marg, **extras):
    model_params, fit_order = zred_params(pmodel, zspec)

    # no physical smoothing beyond instrumental; v2 smooths by obs.resolution
    model_params.update(TemplateLibrary['spectral_smoothing'])
    model_params['sigma_smooth']['isfree'] = False
    model_params['sigma_smooth']['init'] = 0

    # pixel outlier model for poorly modeled noise
    model_params['f_outlier_spec'] = {'N': 1, 'isfree': True, 'init': 0.01,
                                      'prior': priors.TopHat(mini=1e-5, maxi=0.2)}
    model_params['nsigma_outlier_spec'] = {'N': 1, 'isfree': False, 'init': 50.0}

    # multiplicative noise inflation on all spectral pixels
    model_params['spec_jitter'] = {'N': 1, 'isfree': True, 'init': 1.0,
                                   'prior': priors.TopHat(mini=0.5, maxi=5.0)}

    model_params['nebemlineinspec'] = {'N': 1, 'isfree': False, 'init': False}

    if neb_marg:
        print('neb marginalization')
        model_params.update(TemplateLibrary['nebular_marginalization'])
        model_params['use_eline_prior'] = {'N': 1, 'isfree': False, 'init': False}
        model_params['elines_to_fit']['init'] = ELINES_TO_FIT
    else:
        print('no neb marginalization')

    # physical line width; v2 adds the instrumental width in quadrature
    model_params['eline_sigma'] = {'N': 1, 'isfree': True, 'init': 100.0, 'units': r'km/s',
                                   'prior': priors.TopHat(mini=0, maxi=5000)}

    fit_order = fit_order + ['f_outlier_spec', 'spec_jitter', 'eline_sigma']
    # param_order must list every parameter: free ones first, fixed after
    param_order = fit_order + [k for k in model_params if k not in fit_order]
    return spec_model_t(model_params, param_order=param_order)


def build_sps(zcontinuous=2, **extras):
    return FastStepBasis(zcontinuous=zcontinuous, compute_vega_mags=False)


def build_config(args):
    if args.nested_sampler not in SAMPLER_SETTINGS:
        raise ValueError("sampler must be 'nautilus' or 'dynesty', got {!r}".format(args.nested_sampler))
    std, presets = SAMPLER_SETTINGS[args.nested_sampler]
    config = dict(vars(args))
    config.update(std)
    config.update(presets[args.dyn])
    config.update({'verbose': True,
                   'neb_marg': bool(args.neb_marg),
                   'rm_cont': bool(args.rm_cont),
                   'zcontinuous': 2,
                   'param_file': os.path.abspath(__file__)})
    return config


def main(argv=None):
    config = build_config(parse_args(argv))
    if not os.path.isdir(config['outdir']):
        raise FileNotFoundError("no output folder, {}".format(config['outdir']))
    print('config:', config)

    observations = build_obs(**config)
    sps = build_sps(**config)
    model = build_model(observations, **config)
    print(model)

    print("\nfitting {}\n------------------\n".format(config['objid']))
    output = fit_model(observations, model, sps, **config)

    hfile = os.path.abspath(os.path.join(config['outdir'],
                                         output_name(config['objid'], config['pmodel'], config['run'])))
    write_results.write_hdf5(hfile, config, model, observations,
                             normalize_log_weight(output["sampling"]), output["optimization"],
                             sps=sps)
    print('finished. saved to {}'.format(hfile))
    return hfile


if __name__ == "__main__":
    main()
