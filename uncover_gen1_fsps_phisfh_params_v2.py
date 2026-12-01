# =============================================================================
# uncover_gen1_fsps_phisfh_params_v2.py
# prospector v2 fsps fit of lensed uncover photometry, p-beta (phisfh) prior,
# free redshift (port of uncover_gen1_fsps_phisfh_params.py).
#
# - parse_args(argv): v1 cli; argv=None reads sys.argv. --catalog default
#   matches uncover_gen1_parrot_phisfh_params.py (v1 used the undefined
#   utils.fcat_phot_latest).
# - output_name(objid): returns "id_<objid>_mcmc_phisfh.h5" (v1 name).
# - build_obs(cat, idx): returns [no-data Spectrum, Photometry] (all medium
#   bands, filter_dictionary(mb=True) as in v1), or None without usable
#   photometry. the model spectrum is predicted but not fit.
# - build_model(free_gas_logu): returns a SpecModel with params_fsps_phisfh.
# - build_sps(zcontinuous): returns a FastStepBasis.
# - main(argv): fits catalog rows idx0..idx1-1; outdir is under
#   utils.data_dir('cwd') as in v1; each fit multiplies the model by the lens
#   magnification at the object position (1 outside the fov), then
#   post-processes the h5 with postprocess_parrot_v2.run_all_v2 (fit 'fid').
#
# note: importing mu_from_maps loads the cluster-only lens maps.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python uncover_gen1_fsps_phisfh_params_v2.py \
#       --catalog UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits --idx0 0 --idx1 10 --dyn 0
# =============================================================================
import os

import numpy as np
from astropy import units as u
from astropy.table import Table

import prospect
from prospect.models import SpecModel
from prospect.sources import FastStepBasis

import mu_from_maps as lens_mu
import params_prosp_fsps as pfile
import utils as ut
from postprocess_parrot_v2 import run_all_v2
from v2_lensing import magnification_fn
from v2_uncover import (DEFAULT_SAMPLER, base_config, catalog_path, empty_spectrum, fit_one,
                        load_phot_obs, object_config)


def parse_args(argv=None):
    parser = prospect.prospect_args.get_parser(["optimize", "nested"])
    # default matches uncover_gen1_parrot_phisfh_params.py
    parser.add_argument('--catalog', type=str, default="UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits")
    parser.add_argument('--idx0', type=int, default=0,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--idx1', type=int, default=1,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--outdir', type=str, default='chains_fsps/', nargs='?', const='chains_parrot/',
                        help="Output folder name.")
    parser.add_argument('--dyn', type=int, default=0,
                        help="0: stringent; 1: lighter; 2: debug, 1100 likelihood calls")
    parser.set_defaults(nested_sampler=DEFAULT_SAMPLER)
    return parser.parse_args(argv)


def output_name(objid):
    return "id_{}_mcmc_phisfh.h5".format(objid)


def build_obs(cat, idx):
    phot = load_phot_obs(cat, idx, mb=True)
    if phot is None:
        return None
    return [empty_spectrum(), phot]


def build_model(free_gas_logu=False):
    model_params, fit_order = pfile.params_fsps_phisfh(free_gas_logu=free_gas_logu)
    return SpecModel(model_params)


def build_sps(zcontinuous=2):
    return FastStepBasis(zcontinuous=zcontinuous, compute_vega_mags=False)


def main(argv=None):
    args = parse_args(argv)
    outdir = os.path.join(ut.data_dir('cwd'), args.outdir)
    base = {**vars(args), **base_config(args.dyn, outdir, args.nested_sampler),
            'free_gas_logu': False, 'param_file': os.path.abspath(__file__)}
    os.makedirs(base['outdir'], exist_ok=True)
    print(base)

    cat = Table.read(catalog_path(args.catalog, 'phot_catalog'))
    sps = build_sps(base['zcontinuous'])

    for ii in np.arange(args.idx0, args.idx1, 1):
        objid = cat['id'][ii]
        print("\nFitting {}\n------------------\n".format(objid))
        observations = build_obs(cat, ii)
        if observations is None:
            continue

        ra, dec = cat[ii]['ra'], cat[ii]['dec']
        px, py = lens_mu.xy_in_kappa_and_gamma(ra * u.deg, dec * u.deg)
        config = object_config(base, objid, ra, dec, px, py, idx=int(ii))

        model = build_model(free_gas_logu=False)
        print(model)
        hfile = os.path.join(config['outdir'], output_name(objid))
        fit_one(observations, model, sps, config, magnification_fn(px, py, lens_mu.scale_mu), hfile)
        # free_gas_logu=False: 18 free columns = v1 'fid' layout
        run_all_v2(output_name(objid), 'fid', model, sps, config['outdir'], config['outdir'],
                   lens_mu.scale_mu)


if __name__ == "__main__":
    main()
