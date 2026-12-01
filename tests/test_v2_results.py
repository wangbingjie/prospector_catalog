# =============================================================================
# test_v2_results.py
# tests for v2_results.py (v2-only by the test_v2_* naming rule; skipped under v1).
#
# - test_normalize_log_weight_exp_sums_to_one: weights finite, sum to 1, for
#   log weights near 1e4 (exp overflows without normalization).
# - test_normalize_log_weight_does_not_mutate_input: input dict and array
#   unchanged; other keys carried over.
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_results.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import requires_v2
from v2_results import normalize_log_weight

pytestmark = requires_v2


def test_normalize_log_weight_exp_sums_to_one():
    out = normalize_log_weight({'log_weight': np.array([1e4, 1e4 + 1, 1e4 - 2.])})
    assert np.isfinite(np.exp(out['log_weight'])).all()
    assert np.exp(out['log_weight']).sum() == pytest.approx(1.0)


def test_normalize_log_weight_does_not_mutate_input():
    log_weight = np.array([1e4, 1e4 + 1])
    sampling = {'points': np.zeros((2, 3)), 'log_weight': log_weight}
    out = normalize_log_weight(sampling)
    assert sampling['log_weight'] is log_weight
    assert log_weight.tolist() == [1e4, 1e4 + 1]
    assert out['points'] is sampling['points'] and out is not sampling
