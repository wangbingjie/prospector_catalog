# =============================================================================
# v2_results.py
# post-sampling helpers for prospector v2 nested-sampling output.
#
# - normalize_log_weight(sampling): returns a copy of the sampling dict with
#   log_weight shifted so exp(log_weight) sums to 1. write_hdf5 stores
#   exp(log_weight); unnormalized dynesty logwt (~ lnL ~ 1e4) overflows to inf.
#
# usage:
#   from v2_results import normalize_log_weight
#   write_hdf5(hfile, config, model, obs, normalize_log_weight(output["sampling"]), None)
# =============================================================================
import numpy as np
from scipy.special import logsumexp


def normalize_log_weight(sampling):
    log_weight = np.asarray(sampling['log_weight'])
    return dict(sampling, log_weight=log_weight - logsumexp(log_weight))
