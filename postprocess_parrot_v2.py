# =============================================================================
# postprocess_parrot_v2.py
# prospector v2 post-processing: h5 chain to catalog percentiles, sub-sampled
# chains, and model spectra (port of postprocess_parrot.run_all).
#
# usage:
#   import mu_from_maps as lens_mu
#   from postprocess_parrot_v2 import run_all_v2
#   run_all_v2('id_1_mcmc_phisfh.h5', 'fid', mod_fsps, sps,
#              'chains_parrot', 'chains_parrot', lens_mu.scale_mu)
# =============================================================================
import os

import numpy as np
from dynesty.utils import resample_equal
from prospect.io.read_results import results_from
from prospect.observation import Photometry, Spectrum
from sedpy import observate

# imports mu_from_maps, which loads the cluster lens maps
import postprocess_parrot as pp1
import utils_unit as ut_u

UVJ_NAMES = ['bessell_U', 'bessell_V', 'twomass_J', 'synthetic_u', 'synthetic_g', 'synthetic_i']
GZ_NAMES = ['sdss_g0', 'sdss_z0']
NUV_NAMES = ['galex_NUV', 'sdss_r0', 'twomass_J']

NZSFH_CORE = ['total_mass', 'logzsol'] + ['logsfr_ratios_{}'.format(kk) for kk in range(1, 7)]


def read_v2(fname, rstate=None):
    res, obs_list, _ = results_from(fname, dangerous=False)
    chain = res['unstructured_chain']
    chain_ml = chain[np.argmax(res['lnlike'])]
    unweighted = resample_equal(chain, res['weights'], rstate=rstate)
    return np.vstack([unweighted, chain_ml]), res, obs_list


def theta_index_from_dtype(dtype):
    theta_index, start = {}, 0
    for name in dtype.names:
        width = int(np.prod(dtype[name].shape))
        theta_index[name] = slice(start, start + width)
        start += width
    return theta_index


def column_names(name, width):
    if name == 'nzsfh':
        if width == 9:
            return ['zred'] + NZSFH_CORE
        if width == 8:
            return NZSFH_CORE
        raise ValueError("nzsfh of length {} has no v1 layout".format(width))
    if name == 'logmass':
        return ['total_mass']
    if width == 1:
        return [name]
    return ['{}_{}'.format(name, kk) for kk in range(1, width + 1)]


def named_columns(chain, theta_index):
    columns = {}
    for name, slc in theta_index.items():
        block = chain[:, slc]
        for jj, v1_name in enumerate(column_names(name, block.shape[1])):
            columns[v1_name] = block[:, jj]
    return columns


def to_v1_layout(chain, theta_index, run_params, fit):
    columns = named_columns(chain, theta_index)
    # fixed-z chains get a constant zspec column
    if 'zred' not in columns:
        columns['zred'] = np.full(chain.shape[0], float(run_params['zspec']))
    v1_index = pp1.theta_dict_from_run(fit)
    return np.column_stack([columns[name] for name in v1_index])


def model_theta(named_row, model):
    nzsfh = model.theta_index.get('nzsfh', slice(0, 0))
    # a fixed-z (nzsfh N=8) model cannot take a row with another zred
    if nzsfh.stop - nzsfh.start == 8 and not np.isclose(named_row['zred'], np.ravel(model.params['zred'])[0]):
        raise ValueError("row zred {} != fixed model zred {}".format(named_row['zred'], model.params['zred']))
    return np.array([named_row[v1_name] for name in model.free_params
                     for v1_name in column_names(name, model.theta_index[name].stop
                                                 - model.theta_index[name].start)])


def mu_fn(run_params, scale_mu):
    if 'x_lensmap' not in run_params or 'y_lensmap' not in run_params:
        print('lens coordinates missing in run_params: magnification falls back to 1')
    # mu = 1 outside the lens fov or without coordinates (fit unlensed)
    px, py = run_params.get('x_lensmap', -1), run_params.get('y_lensmap', -1)
    return lambda zred: pp1.mu_at(zred, px, py, scale_mu)


def phot_filternames(obs_list):
    return [obs for obs in obs_list if obs.kind == 'photometry'][0].filternames


def predict_one(model, theta, sps, filternames):
    preds, mfrac = model.predict(theta, observations=[Spectrum(), Photometry(filters=filternames)],
                                 sps=sps)
    return preds[0], preds[1], mfrac


def rest_photometry(wave, modspec, zred, filter_sets):
    obs_wave = wave * (1 + zred)
    flam = ut_u.lambda_fnu_to_flambda_aa_maggies(wavelength=obs_wave, fnu=modspec)
    _, flam = ut_u.deredshift_spectrum_prosp_units(wavelength=obs_wave, flux=flam,
                                                   redshift=zred, is_fnu=False)
    return [observate.getSED(wave, flam, filterlist=filters, linear_flux=False)
            for filters in filter_sets]


def rest_colors(uvj, gz, nuv):
    return ([uvj[0] - uvj[1], uvj[1] - uvj[2], uvj[4] - uvj[5], uvj[3] - uvj[4]],
            gz[0] - gz[1],
            [nuv[0] - nuv[1], nuv[1] - nuv[2]])


def out_name(h5_fname, kind):
    return os.path.basename(h5_fname).replace('mcmc', kind).replace('.h5', '.npz')


def run_all_v2(h5_fname, fit, mod_fsps, sps, input_folder, output_folder, scale_mu,
               percents=pp1.percents):
    fname = os.path.join(input_folder, h5_fname)
    print('post-processing:', fname)

    chain, res, obs_list = read_v2(fname)
    theta_index = theta_index_from_dtype(res['chain'].dtype)
    v1_index = pp1.theta_dict_from_run(fit)
    chain_v1 = to_v1_layout(chain, theta_index, res['run_params'], fit)
    chain_ml = chain_v1[-1]
    res_v1 = {'chain': chain_v1, 'theta_index': v1_index,
              'scalar': pp1.theta_dict_from_run(fit, rtn_dict=False)}
    percentiles, chains, sub_idx = pp1.get_all_outputs_and_chains(res_v1, percents=percents)

    mu = mu_fn(res['run_params'], scale_mu)
    filternames = phot_filternames(obs_list)
    filter_sets = [observate.load_filters(names) for names in (UVJ_NAMES, GZ_NAMES, NUV_NAMES)]
    wave = sps.wavelengths

    def predict(kk):
        named_row = dict(zip(v1_index, chain_v1[kk]))
        return predict_one(mod_fsps, model_theta(named_row, mod_fsps), sps, filternames)

    # ml prediction; called twice as in v1 so fsps settles on the right grid
    predict(-1)
    modspec_map, modmags_map, _ = predict(-1)
    maps = rest_photometry(wave, modspec_map, chain_ml[v1_index['zred']], filter_sets)
    color_maps = rest_colors(*maps)

    stellarmass, ssfr, mu_all, modmags_all, modspecs_all = [], [], [], [], []
    mags = [[], [], []]
    colors = [[], [], []]
    for ii, kk in enumerate(sub_idx):
        modspec, modmags, mfrac = predict(kk)
        zred = chain_v1[kk, v1_index['zred']]
        total_mass = chain_v1[kk, v1_index['total_mass']]

        mu_all.append(mu(zred))
        modmags_all.append(modmags * mu_all[-1])
        modspecs_all.append(modspec * mu_all[-1])

        # stellar mass and sfr are intrinsic; not magnified
        stellarmass.append(np.log10(10**total_mass * mfrac))
        ssfr.append(chains['sfr'][ii] / (10**total_mass * mfrac))

        sample_mags = rest_photometry(wave, modspec, zred, filter_sets)
        for jj, (mag, color) in enumerate(zip(sample_mags, rest_colors(*sample_mags))):
            mags[jj].append(mag)
            colors[jj].append(color)

    stellarmass = np.array(stellarmass)
    ssfr = np.array(ssfr)

    percentiles['stellar_mass'] = np.percentile(stellarmass, percents)
    percentiles['ssfr'] = np.percentile(ssfr, percents, axis=0).T
    for jj, key in enumerate(['rest_UVJugi', 'rest_gz', 'rest_NUVrJ']):
        percentiles[key] = np.percentile(np.array(mags[jj]), percents, axis=0).T
        percentiles[key + '_map'] = np.array(maps[jj])
        percentiles[key + '_colors'] = np.percentile(np.array(colors[jj]), percents, axis=0).T
        percentiles[key + '_colors_map'] = np.array(color_maps[jj])
    percentiles['mu'] = np.array([mu(zred) for zred in percentiles['zred']])

    sname = os.path.join(output_folder, out_name(h5_fname, 'perc'))
    np.savez(sname, percentiles=percentiles, chain_ml=chain_ml, theta_lbs=v1_index)
    print('saved percentiles to', sname)

    chains['stellar_mass'] = stellarmass
    chains['ssfr'] = ssfr
    sname = os.path.join(output_folder, out_name(h5_fname, 'unw'))
    np.savez(sname, chains=chains, chain_ml=chain_ml, sub_idx=sub_idx)
    print('saved chains to', sname)

    # modmags_perc and modspecs_perc are magnified; the ml maps are not
    sname = os.path.join(output_folder, out_name(h5_fname, 'spec'))
    np.savez(sname,
             modspec_map=modspec_map, modmags_map=modmags_map,
             mu_map=mu(chain_ml[v1_index['zred']]),
             modmags_perc=np.percentile(np.array(modmags_all), percents, axis=0).T,
             modspecs_perc=np.percentile(np.array(modspecs_all), percents, axis=0).T)
    print('saved model spec to', sname)
