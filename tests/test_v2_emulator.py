# =============================================================================
# test_v2_emulator.py
# v2-only tests (skipped via requires_v2) for the numpy parrot emulator in v2_emulator.py.
#
# - fake_emulator: synthetic one-net, two-filter, linear emulator dict.
# - params_1d / params_fixz / params_derivedz: tiny model configs with zred
#   free, fixed, and derived from nzsfh[0].
# - test_predict_phot_matches_hand_forward_pass: maggies = 10**(-0.4 * (W x + b)).
# - test_predict_follows_obs_filter_order: output follows `filternames` order.
# - test_transition_coefs_sum_to_one_in_overlap: sub-net weights sum to 1.
# - test_transition_coef_outside_and_inside: 0 outside a sub-net, 1 inside.
# - test_predict_v2_signature: one entry per observation, None for spectra.
# - test_input_free_zred_matches_v1_modify_theta: free zred follows v1 insert.
# - test_input_derived_zred_matches_v1_modify_theta: derived zred (nzsfh[0]).
# - test_input_fixed_zred_inserts_zspec: fixed zred is inserted from params.
# - test_input_v2_fixzred_builder: v2 fixzred builder input carries zspec.
# - test_predict_phot_fixed_zred: forward pass with inserted zspec.
# - test_activation_by_name / test_unknown_activation_raises.
# - test_zred_not_theta0_raises: derived zred from nzsfh[1] is rejected.
# - test_predict_filter_mismatch_raises: obs filters must match filternames.
# - test_load_emulator_roundtrip: saved dict loads back as a dict (numpy 2).
#
# usage:
#   PYTHONNOUSERSITE=1 conda run -n pv2-main python -m pytest tests/test_v2_emulator.py -v
# =============================================================================
import numpy as np
import pytest

from conftest import IS_V2, requires_v2

pytestmark = requires_v2

if IS_V2:
    from prospect.models import priors
    from prospect.models import priors_beta as PZ
    from prospect.observation import Photometry, Spectrum
    from v2_emulator import emulator_beta_t, transition_coef, activation, load_emulator

FILTERS = ["jwst_f200w", "jwst_f444w"]


def make_emulator(wght, bias, zred_index=0, act="relu"):
    nout = bias[-1].shape[0]
    net = ([np.zeros(wght[0].shape[1]), np.ones(wght[0].shape[1])],
           [np.zeros(nout), np.ones(nout)],
           wght, bias, act)
    return {"zred_index": zred_index,
            "filter_redir": {"jwst_f200w": 0, "jwst_f444w": 1},
            "emulator_limits": [(-1., 0.1, 100., 0.1)],
            "nets": [net]}


@pytest.fixture
def fake_emulator():
    W = np.array([[0.5, 2.0], [-0.3, 2.5]])
    b = np.array([1.0, -2.0])
    dat = make_emulator([W], [b])
    dat["W"], dat["b"] = W, b
    return dat


def params_1d():
    return [{"name": "zred", "N": 1, "isfree": True, "init": 2.0,
             "prior": priors.TopHat(mini=0.0, maxi=20.0)},
            {"name": "logmass", "N": 1, "isfree": True, "init": 9.0,
             "prior": priors.TopHat(mini=6.0, maxi=13.0)}]


def params_fixz(zspec=2.4):
    return [{"name": "zred", "N": 1, "isfree": False, "init": zspec},
            {"name": "logmass", "N": 1, "isfree": True, "init": 9.0,
             "prior": priors.TopHat(mini=6.0, maxi=13.0)}]


def nzsfh_to_zred(nzsfh=None, **extras):
    return nzsfh[0]


def params_derivedz():
    return [{"name": "nzsfh", "N": 3, "isfree": True, "init": np.array([1.0, 9.0, 0.0]),
             "prior": priors.TopHat(mini=np.array([0., 6., -1.]), maxi=np.array([20., 13., 1.]))},
            {"name": "zred", "N": 1, "isfree": False, "init": 0.5,
             "depends_on": nzsfh_to_zred},
            {"name": "dust2", "N": 1, "isfree": True, "init": 0.3,
             "prior": priors.TopHat(mini=0.0, maxi=4.0)}]


def v1_modify_theta(theta, zred_index):
    return np.insert(theta[1:], zred_index, theta[0])


def test_predict_phot_matches_hand_forward_pass(fake_emulator):
    model = emulator_beta_t(params_1d(), fake_emulator, FILTERS)
    theta = np.array([2.0, 9.0])
    mag = fake_emulator["W"] @ theta + fake_emulator["b"]
    np.testing.assert_allclose(model.predict_phot(theta), 10**(-0.4 * mag), rtol=1e-12)


def test_predict_follows_obs_filter_order(fake_emulator):
    a = emulator_beta_t(params_1d(), fake_emulator, FILTERS).predict_phot(np.array([2., 9.]))
    b = emulator_beta_t(params_1d(), fake_emulator, FILTERS[::-1]).predict_phot(np.array([2., 9.]))
    np.testing.assert_allclose(a, b[::-1])


def test_transition_coefs_sum_to_one_in_overlap():
    limits = [(-1., 0.1, 3.0, 0.4), (3.0, 0.4, 30., 0.1)]
    for z in [2.85, 3.0, 3.15]:
        assert sum(transition_coef(z, *lim) for lim in limits) == pytest.approx(1.0)


def test_transition_coef_outside_and_inside():
    lim = (-1., 0.1, 3.0, 0.4)
    assert transition_coef(3.5, *lim) == 0.0
    assert transition_coef(-1.2, *lim) == 0.0
    assert transition_coef(1.0, *lim) == 1.0


def test_predict_v2_signature(fake_emulator):
    model = emulator_beta_t(params_1d(), fake_emulator, FILTERS)
    phot = Photometry(filters=FILTERS, flux=np.ones(2), uncertainty=np.ones(2))
    preds, mfrac = model.predict(np.array([2., 9.]), observations=[Spectrum(), phot])
    assert preds[0] is None and preds[1].shape == (2,) and mfrac == -1.0


def test_input_free_zred_matches_v1_modify_theta(fake_emulator):
    fake_emulator["zred_index"] = 1
    model = emulator_beta_t(params_1d(), fake_emulator, FILTERS)
    theta = np.array([2.0, 9.0])
    np.testing.assert_array_equal(model.emulator_input(theta), v1_modify_theta(theta, 1))


def test_input_derived_zred_matches_v1_modify_theta(fake_emulator):
    fake_emulator["zred_index"] = 2
    model = emulator_beta_t(params_derivedz(), fake_emulator, FILTERS)
    theta = np.array([1.7, 9.5, 0.2, 0.4])
    np.testing.assert_array_equal(model.emulator_input(theta), v1_modify_theta(theta, 2))


def test_input_fixed_zred_inserts_zspec(fake_emulator):
    fake_emulator["zred_index"] = 1
    model = emulator_beta_t(params_fixz(2.4), fake_emulator, FILTERS)
    np.testing.assert_array_equal(model.emulator_input(np.array([9.0])), [9.0, 2.4])


def test_input_v2_fixzred_builder(fake_emulator, monkeypatch):
    import params_prosp_parrot_v2
    # the builder swaps PZ.z_to_agebins_rescale (sfh_bins.use_matched_prior_bins);
    # record the original before it runs so teardown restores it
    monkeypatch.setattr(PZ, "z_to_agebins_rescale", PZ.z_to_agebins_rescale)
    params, order = params_prosp_parrot_v2.params_parrot_phisfhfixzred(obs={"zspec": 2.4})
    model = emulator_beta_t(params, fake_emulator, FILTERS, param_order=order)
    theta = model.prior_transform(np.full(model.ndim, 0.5))
    x = model.emulator_input(theta)
    assert x.shape == (model.ndim + 1,)
    assert x[0] == 2.4
    np.testing.assert_array_equal(x[1:], theta)


def test_predict_phot_fixed_zred(fake_emulator):
    model = emulator_beta_t(params_fixz(2.4), fake_emulator, FILTERS)
    mag = fake_emulator["W"] @ np.array([2.4, 9.0]) + fake_emulator["b"]
    np.testing.assert_allclose(model.predict_phot(np.array([9.0])), 10**(-0.4 * mag), rtol=1e-12)


def test_predict_phot_two_layer_relu():
    W0 = np.array([[1.0, -1.0], [0.5, 0.5], [-2.0, 0.1]])
    b0 = np.array([0.0, -10.0, 1.0])
    W1 = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    b1 = np.array([20.0, 22.0])
    dat = make_emulator([W0, W1], [b0, b1])
    model = emulator_beta_t(params_1d(), dat, FILTERS)
    x = np.array([2.0, 9.0])
    mag = W1 @ np.maximum(W0 @ x + b0, 0.0) + b1
    np.testing.assert_allclose(model.predict_phot(x), 10**(-0.4 * mag), rtol=1e-12)


@pytest.mark.parametrize("name,x,expected", [("relu", -1.0, 0.0),
                                             ("sigmoid", 0.0, 0.5),
                                             ("tanh", 0.0, 0.0),
                                             ("softplus", 0.0, np.log(2.0)),
                                             ("silu", 1.0, 1.0 / (1.0 + np.exp(-1.0)))])
def test_activation_by_name(name, x, expected):
    assert activation(name)(np.array(x)) == pytest.approx(expected)


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="not_an_act"):
        activation("not_an_act")


def test_load_emulator_roundtrip(fake_emulator, tmp_path):
    fp = tmp_path / "fake.npy"
    np.save(fp, fake_emulator, allow_pickle=True)
    dat = load_emulator(str(fp))
    assert isinstance(dat, dict)
    np.testing.assert_array_equal(dat["W"], fake_emulator["W"])


def nzsfh1_to_zred(nzsfh=None, **extras):
    return nzsfh[1]


def test_zred_not_theta0_raises(fake_emulator):
    params = params_derivedz()
    params[1]["depends_on"] = nzsfh1_to_zred
    with pytest.raises(ValueError, match="theta\\[0\\]"):
        emulator_beta_t(params, fake_emulator, FILTERS)


def test_predict_filter_mismatch_raises(fake_emulator):
    model = emulator_beta_t(params_1d(), fake_emulator, FILTERS)
    phot = Photometry(filters=FILTERS[::-1], flux=np.ones(2), uncertainty=np.ones(2))
    with pytest.raises(ValueError, match="differ"):
        model.predict(np.array([2., 9.]), observations=[phot])
