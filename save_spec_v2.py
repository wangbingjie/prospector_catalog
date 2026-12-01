# =============================================================================
# save_spec_v2.py
# collects the *_spec_<prior>.npz files of run_all_v2 into one npz with the
# observed photometry and the ml chi2 (port of save_spec.py).
#
# - parse_args(argv): v1 cli; argv=None reads sys.argv.
# - band_columns(values, names, filternames): returns values reordered to
#   filternames (the h5 photometry filters); bands not in filternames dropped.
# - chi2(modmags, obsmags, obsunc): returns sum(((mod - obs) / unc)^2), unc
#   floored at 5% of obs (v1).
# - fit_filternames(chain_dir, prior): returns the Photometry filter names of
#   the first *mcmc*<prior>* h5 in chain_dir.
# - main(argv): reads every *_spec_<prior>.npz in indir, writes
#   <outdir>/spec_<prior>_<indir>.npz (objid, obsmag, obsmag_unc, modspec_map,
#   modmag_map, mu_map, chi2_fsps, nbands).
#
# note: importing utils sets warnings.filterwarnings('ignore') globally.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python save_spec_v2.py \
#       --prior phisfh --indir chains_parrot --outdir results
# =============================================================================
import argparse
import os

import numpy as np
from astropy.table import Table
from prospect.io.read_results import results_from

import utils as ut_cwd
from v2_obs import phot_mask
from v2_uncover import catalog_path, read_phot


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', type=str, default='phisfh', help='phisfh, phisfhzfixed')
    parser.add_argument('--catalog', type=str, default="UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits")
    parser.add_argument('--indir', type=str, default='chains_parrot', help='input folder storing inidividual results')
    parser.add_argument('--outdir', type=str, default='results', help='output folder storing unweighted chains and quantiles')
    return parser.parse_args(argv)


def band_columns(values, names, filternames):
    return np.array([values[names.index(name)] for name in filternames])


def chi2(modmags, obsmags, obsunc):
    _obsunc = np.clip(obsunc, a_min=obsmags * 0.05, a_max=None)
    return (((modmags - obsmags) / _obsunc)**2).sum()


def fit_filternames(chain_dir, prior):
    h5_name = ut_cwd.finished_id(indir=chain_dir, prior=prior, dtype='mcmc', rt_fname=True)[0]
    print('filters from', os.path.join(chain_dir, h5_name))
    _, obs_list, _ = results_from(os.path.join(chain_dir, h5_name), dangerous=False)
    return [obs for obs in obs_list if obs.kind == 'photometry'][0].filternames


def main(argv=None):
    args = parse_args(argv)
    print(args)
    indir = args.indir[:-1] if args.indir.endswith('/') else args.indir
    sname = os.path.join(args.outdir, 'spec_{}_{}'.format(args.prior, indir) + '.npz')
    print('will be saved to', sname)

    cat = Table.read(catalog_path(args.catalog, 'phot_catalog'))
    filternames = fit_filternames(args.indir, args.prior)

    out = {key: [] for key in ['objid', 'obsmag', 'obsmag_unc', 'modspec_map', 'modmag_map',
                               'mu_map', 'chi2_fsps', 'nbands']}
    for this_file in os.listdir(args.indir):
        if not this_file.endswith('_spec_{}.npz'.format(args.prior)):
            continue
        mid = int(this_file.split('_')[1])
        dat = np.load(os.path.join(args.indir, this_file), allow_pickle=True)

        idx = np.where(cat['id'] == mid)[0][0]
        flux, unc, names = read_phot(cat, idx, mb=True)
        obs_fnu = band_columns(flux, names, filternames)
        obs_enu = band_columns(unc, names, filternames)

        mask = phot_mask(obs_fnu, obs_enu)
        fsps_mags = dat['modmags_map'][mask] * dat['mu_map']

        out['objid'].append(mid)
        out['obsmag'].append(obs_fnu)
        out['obsmag_unc'].append(obs_enu)
        out['modspec_map'].append(dat['modspec_map'])
        out['modmag_map'].append(dat['modmags_map'])
        out['mu_map'].append(dat['mu_map'])
        out['chi2_fsps'].append(chi2(fsps_mags, obs_fnu[mask], obs_enu[mask]))
        out['nbands'].append(int(mask.sum()))
        if len(out['objid']) % 100 == 0:
            print(len(out['objid']))

    np.savez(sname, **out)
    print('length:', len(out['objid']))
    print('saved to', os.path.abspath(sname))


if __name__ == "__main__":
    main()
