# =============================================================================
# v2_obs.py
# prospector v2 observations: photometry, nirspec prism spectrum, spectral noise.
#
# - UJY_TO_MAGGIES: unit conversion constant, 1e-6 / 3631 (no utils import,
#   which would silence warnings globally).
# - poly_spectrum_t: Spectrum with polynomial calibration (PolyOptCal).
#   instrumental_smoothing overrides upstream: kernel = sqrt(clip(inst^2 -
#   |lib|^2, 0)), so no extra smoothing where the library (fsps negative,
#   approximate resolution) is coarser than the instrument; upstream gives nan.
# - phot_mask(flux, unc): bool mask, True where unc > 0, flux finite, and flux
#   not confidently negative (flux < 0 and flux + 5 unc < 0).
# - drop_missing_alma(flux, unc, filternames, available): returns
#   (flux, unc, filternames) without 1d3mm when sedpy lacks it.
# - build_phot_obs(flux, unc, filternames, err_floor, name): Photometry with
#   fractional error floor; flux and unc in maggies.
# - prism_resolution(wave_um, disp_wave_um, disp_r): velocity dispersion
#   (km/s) from the nirspec resolving power table, edge values held.
# - build_prism_obs(wave_um, flux_ujy, err_ujy, disp_wave_um, disp_r, ...):
#   poly_spectrum_t in AA and maggies, masked to the dispersion table range.
# - build_spec_noise(): NoiseModel1D with a jitter term scaling uncertainty.
#
# usage:
#   from v2_obs import build_phot_obs, build_prism_obs, build_spec_noise
#   phot = build_phot_obs(flux, unc, filternames)
#   spec = build_prism_obs(wave, flux, err, disp_wave, disp_r,
#                          noise=build_spec_noise())
# =============================================================================
import numpy as np
from prospect.observation import Photometry, Spectrum, PolyOptCal
from prospect.observation.observation import CKMS
from prospect.likelihood.noise_model import NoiseModel1D
from prospect.likelihood.kernels import Uncorrelated


# microjansky to maggies (1 maggie = 3631 Jy)
UJY_TO_MAGGIES = 1e-6 / 3631.

# alma band that older sedpy filter lists lack
ALMA_FILTER = '1d3mm'


class poly_spectrum_t(PolyOptCal, Spectrum):

    def instrumental_smoothing(self, model_wave_obsframe, model_flux, zred=0, libres=0):
        if self.wavelength is None:
            return model_flux
        if self.resolution is None:
            return np.interp(self.wavelength, model_wave_obsframe, model_flux)

        # fsps flags approximate library resolution with negative values; use |lib|
        Klib = np.abs(np.interp(self.padded_wavelength, model_wave_obsframe, libres))

        # quadrature difference; zero where the library is already coarser
        Kdelta = np.sqrt(np.clip(self.padded_resolution**2 - Klib**2, 0, None))
        # below 1 km/s the kernel is negligible, and a tiny positive width would make
        # _smooth_lsf_fft size its fft grid as ~1/width (huge memory and time)
        unsmoothed = Kdelta < 1.0
        if unsmoothed.all():
            return np.interp(self.wavelength, model_wave_obsframe, model_flux)

        # the fft smoother needs a positive kernel everywhere: use the instrumental
        # width as a placeholder at unsmoothed pixels, then overwrite them
        kernel = np.where(unsmoothed, self.padded_resolution, Kdelta)
        Kdelta_lambda = kernel / CKMS * self.padded_wavelength

        outspec_padded = self._smooth_lsf_fft(model_wave_obsframe,
                                              model_flux,
                                              self.padded_wavelength,
                                              Kdelta_lambda)
        outspec_padded[unsmoothed] = np.interp(self.padded_wavelength[unsmoothed],
                                               model_wave_obsframe, model_flux)

        return outspec_padded[self._unpadded_inds]


def phot_mask(flux, unc):
    flux = np.asarray(flux, dtype=float)
    unc = np.asarray(unc, dtype=float)
    with np.errstate(invalid="ignore"):
        confident_negative = (flux < 0) & (flux + 5 * unc < 0)
        return (unc > 0) & np.isfinite(flux) & ~confident_negative


def drop_missing_alma(flux, unc, filternames, available):
    if ALMA_FILTER not in filternames or ALMA_FILTER in available:
        return flux, unc, list(filternames)
    keep = np.array([name != ALMA_FILTER for name in filternames])
    return flux[keep], unc[keep], [name for name in filternames if name != ALMA_FILTER]


def build_phot_obs(flux, unc, filternames, err_floor=0.05, name="phot"):
    flux = np.asarray(flux, dtype=float)
    unc = np.asarray(unc, dtype=float)
    obs = Photometry(filters=list(filternames), flux=flux,
                     uncertainty=np.clip(unc, flux * err_floor, None),
                     mask=phot_mask(flux, unc), name=name)
    obs.rectify()
    return obs


def prism_resolution(wave_um, disp_wave_um, disp_r):
    resolving_power = np.interp(wave_um, disp_wave_um, disp_r)
    return 2.998e5 / (2.355 * resolving_power)


def build_prism_obs(wave_um, flux_ujy, err_ujy, disp_wave_um, disp_r,
                    err_floor=0.05, polynomial_order=7, noise=None, name="prism"):
    wave_um = np.asarray(wave_um, dtype=float)
    flux = np.asarray(flux_ujy, dtype=float) * UJY_TO_MAGGIES
    unc = np.asarray(err_ujy, dtype=float) * UJY_TO_MAGGIES
    unc = np.clip(unc, flux * err_floor, None)
    in_table = (wave_um >= np.min(disp_wave_um)) & (wave_um <= np.max(disp_wave_um))
    mask = np.isfinite(flux) & np.isfinite(unc) & (unc > 0) & in_table
    obs = poly_spectrum_t(wavelength=wave_um * 1e4, flux=flux, uncertainty=unc,
                          mask=mask,
                          resolution=prism_resolution(wave_um, disp_wave_um, disp_r),
                          polynomial_order=polynomial_order, noise=noise, name=name)
    obs.rectify()
    return obs


def build_spec_noise():
    return NoiseModel1D(frac_out_name="f_outlier_spec",
                        nsigma_out_name="nsigma_outlier_spec",
                        metric_name="wavelength",
                        kernels=[Uncorrelated(parnames=["spec_jitter"],
                                              weight_by="uncertainty")])
