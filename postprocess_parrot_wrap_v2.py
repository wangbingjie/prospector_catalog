# =============================================================================
# postprocess_parrot_wrap_v2.py
# batch post-processing of finished prospector v2 fits (port of
# postprocess_parrot_wrap.py; same cli).
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python postprocess_parrot_wrap_v2.py \
#       --prior phisfh --fit fid --indir chains_parrot --outdir chains_parrot --narr 70 --iarr 0
# =============================================================================
import argparse
import os

import numpy as np
from prospect.models import SpecModel
from prospect.sources import FastStepBasis

# loads the cluster-only lens maps
import mu_from_maps as lens_mu
import params_prosp_fsps as pfile
import utils as ut_cwd
from postprocess_parrot_v2 import run_all_v2


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', type=str, default='phisfh', help='phisfh')
    parser.add_argument('--fit', type=str, default='fid')
    parser.add_argument('--catalog', type=str, default="UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits")
    parser.add_argument('--indir', type=str, default='chains', help='input folder storing chains')
    parser.add_argument('--outdir', type=str, default='chains', help='output folder storing unweighted chains and quantiles')
    parser.add_argument('--narr', type=int, default=70, help='divide the total number into xxx cores')
    parser.add_argument('--iarr', type=int, default=0, help='run on the ith sub-array')
    parser.add_argument('--ids_file', type=str, default='None', help='None: get ids from indir; else: read in from the file')
    parser.add_argument('--free_gas_logu', type=int, default=0, help='0: False; 1: True')
    return parser.parse_args(argv)


def h5_name(objid, prior):
    return 'id_{}_mcmc_{}.h5'.format(objid, prior)


def build_model(free_gas_logu=False):
    # nzsfh N=9; fixed-z (N=8) chains are predicted with zred = zspec
    model_params, fit_order = pfile.params_fsps_phisfh(free_gas_logu=free_gas_logu)
    return SpecModel(model_params)


def build_sps(zcontinuous=2):
    return FastStepBasis(zcontinuous=zcontinuous, compute_vega_mags=False)


def main(argv=None):
    args = parse_args(argv)
    print(args)
    # v1 passed indir relative to the working directory
    ddir = ut_cwd.data_dir('cwd')
    indir = os.path.join(ddir, args.indir)
    outdir = os.path.join(ddir, args.outdir)

    finished = ut_cwd.finished_id(indir=outdir, prior=args.prior, dtype='_spec')
    if args.ids_file == 'None':
        ids = ut_cwd.finished_id(indir=indir, prior=args.prior, dtype='_mcmc')
    else:
        ids = np.loadtxt(args.ids_file, dtype=int)
    groups = np.array_split(ids, args.narr)

    mod_fsps = build_model(free_gas_logu=bool(args.free_gas_logu))
    sps = build_sps()

    for mid in groups[args.iarr]:
        if mid not in finished:
            run_all_v2(h5_name(mid, args.prior), args.fit, mod_fsps, sps, indir, outdir,
                       lens_mu.scale_mu)


if __name__ == "__main__":
    main()
