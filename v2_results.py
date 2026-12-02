# =============================================================================
# v2_results.py
# post-sampling helpers for prospector v2 nested-sampling output.
#
# usage:
#   from v2_results import normalize_log_weight
#   write_hdf5(hfile, config, model, obs, normalize_log_weight(output["sampling"]), None)
# =============================================================================
import numpy as np
from scipy.special import logsumexp


# write_hdf5 stores exp(log_weight); raw dynesty logwt (~1e4) overflows to inf
def normalize_log_weight(sampling):
    log_weight = np.asarray(sampling['log_weight'])
    return dict(sampling, log_weight=log_weight - logsumexp(log_weight))
