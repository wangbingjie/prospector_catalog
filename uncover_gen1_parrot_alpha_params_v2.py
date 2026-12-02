# =============================================================================
# uncover_gen1_parrot_alpha_params_v2.py
# prospector v2 parrot-emulator fit of lensed uncover photometry, p-alpha
# prior, free redshift (port of uncover_gen1_parrot_alpha_params.py).
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python uncover_gen1_parrot_alpha_params_v2.py \
#       --catalog UNCOVER_v3.0.0_LW_SUPER_CATALOG.fits --idx0 0 --idx1 10
# =============================================================================
import os

import numpy as np
from astropy import units as u
from astropy.table import Table

import prospect

# loads the cluster-only lens maps
import mu_from_maps as lens_mu
import params_prosp_parrot as pfile
import utils as ut
from v2_emulator import emulator_beta_t, load_emulator
from v2_lensing import magnification_fn
from v2_uncover import (DEFAULT_SAMPLER, base_config, catalog_path, fit_one, load_phot_obs,
                        object_config)

# v1 alpha doubled pirate/data/nn/ in this path; fixed
# empty when the pirate folder is absent; load_emulator then fails on the path
EMULATOR_FILE = os.path.join(ut.data_dir(data='pirate') or '',
                             "parrot_v4_obsphot_512n_5l_24s_00z24.npy")


def parse_args(argv=None):
    parser = prospect.prospect_args.get_parser(["optimize", "nested"])
    parser.add_argument('--catalog', type=str, default="UNCOVER_v3.0.0_LW_SUPER_CATALOG.fits")
    parser.add_argument('--idx0', type=int, default=0,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--idx1', type=int, default=1,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--outdir', type=str, default='chains_parrot/', help="Output folder name.")
    parser.set_defaults(nested_sampler=DEFAULT_SAMPLER)
    return parser.parse_args(argv)


def output_name(objid):
    return "id_{0}_mcmc_alpha.h5".format(objid)


def alpha_config(outdir, sampler=DEFAULT_SAMPLER):
    # v1 had no --dyn; dynesty limits are the v1 parser defaults v1 alpha ran with
    config = base_config(0, outdir, sampler)
    if sampler == 'dynesty':
        config.update({'maxcall': 50000000, 'maxiter': 1000000})
    return config


def build_model(filternames, emulator_data):
    model_params, fit_order = pfile.params_parrot_alpha()
    return emulator_beta_t(model_params, emulator_data, filternames, param_order=fit_order)


def main(argv=None):
    args = parse_args(argv)
    outdir = os.path.join(ut.data_dir('cwd'), args.outdir)
    base = {**vars(args), **alpha_config(outdir, args.nested_sampler),
            'param_file': os.path.abspath(__file__)}
    os.makedirs(base['outdir'], exist_ok=True)
    print(base)

    cat = Table.read(catalog_path(args.catalog, 'phot_catalog'))
    mb = True
    emulator_data = load_emulator(EMULATOR_FILE)

    for ii in np.arange(args.idx0, args.idx1, 1):
        objid = cat['id'][ii]
        print("\nFitting {}\n------------------\n".format(objid))
        phot = load_phot_obs(cat, ii, mb)
        if phot is None:
            continue

        ra, dec = cat[ii]['ra'], cat[ii]['dec']
        px, py = lens_mu.xy_in_kappa_and_gamma(ra * u.deg, dec * u.deg)
        config = object_config(base, objid, ra, dec, px, py, idx=int(ii))

        model = build_model(phot.filternames, emulator_data)
        print(model)
        hfile = os.path.join(config['outdir'], output_name(objid))
        fit_one([phot], model, None, config, magnification_fn(px, py, lens_mu.scale_mu), hfile)


if __name__ == "__main__":
    main()
