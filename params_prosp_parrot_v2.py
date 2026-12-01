# =============================================================================
# params_prosp_parrot_v2.py
# parrot fixed-redshift model dictionary for prospector v2.
#
# why: v2's fixed-z BetaPrior drops zred from the nzsfh vector (length 8, not
# 9), so the v1 builder's indices and N=9 no longer match.
#
# - fixz_nzsfh_to_logmass(nzsfh): returns nzsfh[0].
# - fixz_nzsfh_to_logzsol(nzsfh): returns nzsfh[1].
# - fixz_nzsfh_to_logsfr_ratios(nzsfh): returns nzsfh[2:].
# - params_parrot_phisfhfixzred(obs): calls the v1 builder, then resizes nzsfh
#   to 8, fixes zred at obs['zspec'], rewires the dependent transforms.
#
# usage:
#   from params_prosp_parrot_v2 import params_parrot_phisfhfixzred
#   params, order = params_parrot_phisfhfixzred(obs={'zspec': 2.4})
# =============================================================================
import numpy as np

import params_prosp_parrot


def fixz_nzsfh_to_logmass(nzsfh=None, **extras):
    return nzsfh[0]


def fixz_nzsfh_to_logzsol(nzsfh=None, **extras):
    return nzsfh[1]


def fixz_nzsfh_to_logsfr_ratios(nzsfh=None, **extras):
    return nzsfh[2:]


def params_parrot_phisfhfixzred(obs=None, **extra):
    model_params, fit_order = params_prosp_parrot.params_parrot_phisfhfixzred(obs=obs, **extra)

    model_params['nzsfh']['N'] = 8
    model_params['nzsfh']['init'] = np.array([8, 0.0, 0, 0, 0, 0, 0, 0])

    model_params['zred'].pop('depends_on', None)
    model_params['zred']['isfree'] = False
    model_params['zred']['init'] = obs['zspec']

    model_params['logmass']['depends_on'] = fixz_nzsfh_to_logmass
    model_params['logzsol']['depends_on'] = fixz_nzsfh_to_logzsol
    model_params['logsfr_ratios']['depends_on'] = fixz_nzsfh_to_logsfr_ratios

    return (model_params, fit_order)
