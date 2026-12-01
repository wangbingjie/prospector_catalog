## Fitting photometry only with Prospector

[![arXiv](https://img.shields.io/badge/arXiv-2310.01276-b31b1b.svg)](https://arxiv.org/abs/2310.01276)
[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.8401181.svg)](http://dx.doi.org/10.5281/zenodo.8401181)

This repo contains the scripts used for creating the Prospector catalogs, as outlined in [Wang+24](https://ui.adsabs.harvard.edu/abs/2024ApJS..270...12W/abstract).

The catalogs are deposited to Zenodo at [doi:10.5281/zenodo.8401181](http://dx.doi.org/10.5281/zenodo.8401181). The latest catalogs are based on all the broad + medium-band observations (instead of broad bands alone)!

Note that lensing magnification is treated consistently during SED-fitting; see [Eq. 1-2](https://arxiv.org/pdf/2310.01276). For general usage that does not require the lensing magnification term in the likelihood, simply remove the `lnprobfn` function in `uncover_*_params.py`, and use the default `lnprobfn` function from Prospector.

If, however, lensing magnification is relevant, then the convergence and shear maps are required as inputs for the script `mu_from_maps.py`, which can be obstained from the UNCOVER DR webpage.

`submit.py` contains the scripts used for submitting cluster jobs using slurm; also it outlines the sequence for calling the related scripts in this repository for creating a Prospector catalog.

Please cite [Wang+24](https://ui.adsabs.harvard.edu/abs/2024ApJS..270...12W/abstract) and the relavant Prospector paper(s) if you find these useful in your research.

## Fitting photometry + spectrum with Prospector
[![arXiv](https://img.shields.io/badge/arXiv-2308.03745-b31b1b.svg)](https://arxiv.org/abs/2308.03745)

`pv1_prism_fsps_gal_params.py` is an example parameter file for fitting photometry and spectrum simultaneously, using either the [prospector-alpha](https://ui.adsabs.harvard.edu/abs/2017ApJ...837..170L/abstract) or [prospector-beta](https://ui.adsabs.harvard.edu/abs/2023ApJ...944L..58W/abstract) model.

Please cite [Wang+23](https://ui.adsabs.harvard.edu/abs/2023ApJ...957L..34W/abstract) and the modeling paper(s) if you find this code useful in your research.

## Prospector v2
The scripts used for Wang+24 are tagged `wang24-catalog`. Later bug fixes to the v1 scripts are applied in place. A port to [Prospector](https://github.com/bd-j/prospector) v2 lives in separate files, ending in `_v2.py` or starting with `v2_`.

Tested with:
- v1: prospector 1.x, numpy 1 and 2, dynesty 2.1.5.
- v2: prospector 2.0a2, numpy 2, nautilus 1.0.6, dynesty 3.0.0.

Shared by v1 and v2:
- `sfh_bins.py`: one nonparametric SFH bin scheme for the model, the p-beta SFH prior, and window-averaged SFRs.

v2 files:
- `v2_obs.py`: photometry, NIRSpec prism spectrum (polynomial calibration), and spectral noise.
- `v2_emulator.py`: numpy port of the parrot photometry emulator with a v2 `predict`.
- `v2_lensing.py`: lensed posterior (model fluxes times the magnification of Abell 2744).
- `v2_uncover.py`: shared pieces of the UNCOVER photometry fits (dynesty settings, config, catalog reading).
- `v2_results.py`: post-sampling helpers (normalizes the nested-sampling weights before writing the h5).
- `params_prosp_parrot_v2.py`: parrot fixed-redshift model dictionary.
- `pv2_prism_fsps_gal_params.py`: photometry + spectrum fit (port of `pv1_prism_fsps_gal_params.py`).
- `uncover_gen1_fsps_phisfh_params_v2.py`: FSPS fit, p-beta prior, free redshift.
- `uncover_gen1_parrot_alpha_params_v2.py`: parrot fit, p-alpha prior, free redshift.
- `uncover_gen1_parrot_phisfh_params_v2.py`: parrot fit, p-beta prior, free redshift.
- `uncover_gen1_parrot_phisfhfixzred_params_v2.py`: parrot fit, p-beta prior, redshift fixed at the catalog z_spec.
- `uncover_gen1_parrot_phisfhzspec_params_v2.py`: parrot fit, p-beta prior, redshift free within the MSA z_spec interval.
- `postprocess_parrot_v2.py`: h5 chain to catalog percentiles, sub-sampled chains, and model spectra.
- `postprocess_parrot_wrap_v2.py`: batch post-processing of finished v2 fits (same CLI as `postprocess_parrot_wrap.py`).
- `save_spec_v2.py`: collects the `*_spec_<prior>.npz` files into one npz.

Example run (photometry + spectrum):
```
python pv2_prism_fsps_gal_params.py \
    --objid 27482 --zspec 2.660909 --cat_phot <cat> --spec_fits <spec> \
    --disp_fits <disp> --outdir test/ --dyn 2 --pmodel pbeta
```

The v2 scripts sample with [nautilus](https://github.com/johannesulf/nautilus) by default. Add `--nested_sampler dynesty` to use dynesty instead. The v1 scripts use dynesty.

`--dyn` picks the sampler settings:
- `0`: stringent settings. Many live points and a tight stopping criterion; slowest.
- `1`: lighter settings with fewer live points (dynesty also caps the likelihood calls). Several times faster; fine for most fits, but good to check the effective sample size.
- `2`: debug run that stops after about 1000-2000 likelihood calls; only checks that the script runs end to end.

Tests (v2-only tests skip themselves under prospector v1):
```
python -m pytest tests/ -v
```
