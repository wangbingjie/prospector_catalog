# =============================================================================
# v2_lensing.py
# lensed posterior for prospector v2: model fluxes times the magnification
# mu(zred) of abell 2744.
#
# - magnification_fn(px, py, scale_mu): returns mu(zred); 1.0 when px < 0 or
#   py < 0 (outside the lens-model fov, v1 fit those unlensed), else
#   scale_mu(zred=z, px=px, py=py, verbose=False).
# - lnprobfn_lensed(theta, model, observations, sps, magnification, ...):
#   prospect.fitting.fitting.lnprobfn with every prediction multiplied by
#   magnification(model.params["zred"][0]); prior, nested, residuals, negative
#   and -inf handling identical to upstream. None predictions pass through.
#   a non-finite magnification (scale_mu nan near critical curves) returns
#   the same value as a point outside the prior (-inf, or -1e18 residuals).
#
# usage:
#   from functools import partial
#   import mu_from_maps
#   from v2_lensing import lnprobfn_lensed, magnification_fn
#   mu = magnification_fn(px, py, mu_from_maps.scale_mu)
#   fit_model(observations, model, sps, lnprobfn=partial(lnprobfn_lensed, magnification=mu))
# =============================================================================
import numpy as np

from prospect.likelihood.likelihood import compute_chi, compute_lnlike


def magnification_fn(px, py, scale_mu):
    if px < 0 or py < 0:
        return lambda z: 1.0
    return lambda z: scale_mu(zred=z, px=px, py=py, verbose=False)


def lnprobfn_lensed(theta, model=None, observations=None, sps=None, magnification=None,
                    residuals=False, nested=False, negative=False, verbose=False):
    if residuals:
        ndof = np.sum([obs["ndof"] for obs in observations])
        lnnull = np.zeros(ndof) - 1e18
    else:
        lnnull = -np.inf

    lnp_prior = model.prior_product(theta, nested=nested)
    if not np.isfinite(lnp_prior):
        return lnnull

    model.set_parameters(theta)
    [obs.noise.update(**model.params) for obs in observations
     if obs.noise is not None]

    try:
        predictions, x = model.predict(theta, observations, sps=sps)
    except ValueError:
        return lnnull
    except:  # bare except mirrors upstream
        print("There was an error during the likelihood call at parameters {}".format(theta))
        raise

    mu = magnification(model.params["zred"][0])
    if not np.isfinite(mu):
        return lnnull
    predictions = [None if pred is None else pred * mu for pred in predictions]

    if residuals:
        chi = [compute_chi(pred, obs) for pred, obs in zip(predictions, observations)]
        return np.concatenate(chi)

    lnp_eline = getattr(model, "_ln_eline_penalty", 0.0)
    lnp_data = [compute_lnlike(pred, obs, vectors={}) for pred, obs
                in zip(predictions, observations)]

    lnp = lnp_prior + np.sum(lnp_data) + lnp_eline
    if negative:
        lnp *= -1
    return lnp
