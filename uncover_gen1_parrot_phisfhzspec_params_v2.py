# =============================================================================
# uncover_gen1_parrot_phisfhzspec_params_v2.py
# prospector v2 parrot-emulator fit of lensed uncover photometry, p-beta
# (phisfh) prior, redshift free within the msa z_spec interval (port of
# uncover_gen1_parrot_phisfhzspec_params.py).
#
# - EMULATOR_FILE: parrot emulator weights, v1 location.
# - parse_args(argv): v1 cli; argv=None reads sys.argv.
# - output_name(objid): returns "id_<id_msa>_mcmc_phisfhzspec.h5" (v1 name).
# - zspec_clip(zspec, zspec_16, zspec_84): returns the prior range
#   (min(zspec_16, zspec - 0.05), max(zspec_84, zspec + 0.05)) as in v1.
# - zspec_params(zspec, zspec_16_clip, zspec_84_clip): returns
#   (model_params, fit_order), params_parrot_phisfh with the v1 nzsfh PhiSFH
#   over the range; zred init = zspec (v1 had 0.5, outside the prior).
# - build_model(filternames, emulator_data, zspec, zspec_16_clip,
#   zspec_84_clip): returns an emulator_beta_t with the zspec_params model.
# - main(argv): fits rows idx0..idx1-1 of the z_spec catalog, matched to the
#   photometry by id_msa; skips rows whose z_spec, z_spec16 or z_spec84 is
#   masked or non-finite; each fit multiplies the model by the lens
#   magnification (1 outside the fov).
#
# note: importing mu_from_maps loads the cluster-only lens maps.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python uncover_gen1_parrot_phisfhzspec_params_v2.py \
#       --catalog UNCOVER_v5.2.0_LW_SUPER_CATALOG.fits \
#       --catalog_zspec uncover-msa-default_drz-DR4-zspec.fits --idx0 0 --idx1 10
# =============================================================================
import os

import numpy as np
from astropy import units as u
from astropy.table import Table

import prospect
from prospect.models import priors_beta as PZ

import mu_from_maps as lens_mu
import params_prosp_parrot as pfile
import utils as ut
from v2_emulator import emulator_beta_t, load_emulator
from v2_lensing import magnification_fn
from v2_uncover import (DEFAULT_SAMPLER, base_config, catalog_path, fit_one, is_missing,
                        load_phot_obs, object_config)

# empty when the pirate folder is absent; load_emulator then fails on the path
EMULATOR_FILE = os.path.join(ut.data_dir(data='pirate') or '',
                             "parrot_v4_obsphot_512n_5l_24s_00z24.npy")


def parse_args(argv=None):
    parser = prospect.prospect_args.get_parser(["optimize", "nested"])
    parser.add_argument('--catalog', type=str, default="UNCOVER_v5.2.0_LW_SUPER_CATALOG.fits")
    parser.add_argument('--catalog_zspec', type=str, default="uncover-msa-default_drz-DR4-zspec.fits")
    parser.add_argument('--idx0', type=int, default=0,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--idx1', type=int, default=1,
                        help="Range of galaxies to fit, from idx0 to idx1-1; zero-index row number of the catalog.")
    parser.add_argument('--outdir', type=str, default='chains_parrot_zspec/', help="Output folder name.")
    parser.add_argument('--dyn', type=int, default=0,
                        help="0: stringent; 1: lighter; 2: debug, 1100 likelihood calls")
    parser.set_defaults(nested_sampler=DEFAULT_SAMPLER)
    return parser.parse_args(argv)


def output_name(objid):
    return "id_{0}_mcmc_phisfhzspec.h5".format(objid)


def zspec_clip(zspec, zspec_16, zspec_84):
    return min(zspec_16, zspec - 0.05), max(zspec_84, zspec + 0.05)


def zspec_params(zspec, zspec_16_clip, zspec_84_clip):
    model_params, fit_order = pfile.params_parrot_phisfh()
    model_params['nzsfh'] = {'N': 9, 'isfree': True, 'init': np.array([zspec, 8, 0.0, 0, 0, 0, 0, 0, 0]),
                             'prior': PZ.PhiSFH(zred_mini=zspec_16_clip, zred_maxi=zspec_84_clip,
                                                mass_mini=6.0, mass_maxi=12.5,
                                                z_mini=-1.98, z_maxi=0.19,
                                                logsfr_ratio_mini=-5.0, logsfr_ratio_maxi=5.0,
                                                logsfr_ratio_tscale=0.3, nbins_sfh=7,
                                                const_phi=True)}
    return model_params, fit_order


def build_model(filternames, emulator_data, zspec, zspec_16_clip, zspec_84_clip):
    model_params, fit_order = zspec_params(zspec, zspec_16_clip, zspec_84_clip)
    return emulator_beta_t(model_params, emulator_data, filternames, param_order=fit_order)


def main(argv=None):
    args = parse_args(argv)
    base = {**vars(args), **base_config(args.dyn, args.outdir, args.nested_sampler),
            'param_file': os.path.abspath(__file__)}
    os.makedirs(base['outdir'], exist_ok=True)
    print(base)

    cat = Table.read(catalog_path(args.catalog, 'phot_catalog'))
    cat_zspec = Table.read(catalog_path(args.catalog_zspec, 'spec_catalog'))
    mb = 'f_f480m' in cat.colnames
    emulator_data = load_emulator(EMULATOR_FILE)

    for ii in np.arange(args.idx0, args.idx1, 1):
        id_msa = cat_zspec['id_msa'][ii]
        print("\nFitting {}\n------------------\n".format(id_msa))
        zspec, zspec_16, zspec_84 = (cat_zspec[ii][c] for c in ('z_spec', 'z_spec16', 'z_spec84'))
        if any(is_missing(z) for z in (zspec, zspec_16, zspec_84)):
            print('no z_spec, z_spec16 or z_spec84 for {}: skipped'.format(id_msa))
            continue
        idx = np.where(cat['id_msa'] == id_msa)[0][0]
        phot = load_phot_obs(cat, idx, mb)
        if phot is None:
            continue

        zspec = float(zspec)
        zspec_16_clip, zspec_84_clip = zspec_clip(zspec, float(zspec_16), float(zspec_84))
        ra, dec = cat_zspec[ii]['ra'], cat_zspec[ii]['dec']
        px, py = lens_mu.xy_in_kappa_and_gamma(ra * u.deg, dec * u.deg)
        config = object_config(base, cat['id'][idx], ra, dec, px, py,
                               idx=int(idx), id_msa=id_msa, zspec=zspec,
                               zspec_16_clip=zspec_16_clip, zspec_84_clip=zspec_84_clip)

        model = build_model(phot.filternames, emulator_data, zspec, zspec_16_clip, zspec_84_clip)
        print(model)
        hfile = os.path.join(config['outdir'], output_name(id_msa))
        fit_one([phot], model, None, config, magnification_fn(px, py, lens_mu.scale_mu), hfile)


if __name__ == "__main__":
    main()
