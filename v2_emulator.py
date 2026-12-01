# =============================================================================
# v2_emulator.py
# numpy port of the parrot photometry emulator (emulator.EmulatorBeta) with a
# prospector-v2 `predict`.
#
# - activation(name): returns the numpy activation matching jax.nn.<name>;
#   raises ValueError for an unknown name.
# - load_emulator(fp): reads the emulator .npy file, returns its dict.
# - transition_theta(z, z0, deltaz): returns the sin/cos angle in an overlap.
# - transition_coef(z, z0l, deltazl, z0r, deltazr): returns the weight of one
#   sub-network at redshift z (0 outside, 1 inside, sin^2/cos^2 in overlaps).
# - forward_pass(in_vec, net): returns the sub-network output in mag.
# - demagify(mag): returns maggies, 10**(-0.4 mag).
# - emulator_beta_t: ProspectorParams subclass.
#   - __init__: keeps the sub-networks, sliced to `filternames`; raises
#     ValueError if theta carries zred but zred != theta[0].
#   - emulator_input(theta): sets parameters, returns the emulator input
#     vector (theta without its zred slot, zred inserted at zred_index).
#   - predict_phot(theta): returns maggies in `filternames` order.
#   - predict(theta, observations): returns ([phot or None per obs], -1.0);
#     raises ValueError if a photometry obs has other filters than `filternames`.
#
# usage:
#   from v2_emulator import load_emulator, emulator_beta_t
#   dat = load_emulator(fp)
#   model = emulator_beta_t(model_params, dat, [f.name for f in phot.filters],
#                           param_order=fit_order)
#   preds, mfrac = model.predict(theta, observations=[spec, phot])
# =============================================================================
import numpy as np

from prospect.models import ProspectorParams


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(x, 0.0)


def _silu(x):
    return x * _sigmoid(x)


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def _selu(x):
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    return scale * np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0.0)))


def _gelu(x):
    # tanh approximation, the jax.nn.gelu default (approximate=True)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


# numpy versions of the elementwise jax.nn activations, default arguments
ACTIVATIONS = {
    "identity": lambda x: x,
    "relu": lambda x: np.maximum(x, 0.0),
    "relu6": lambda x: np.clip(x, 0.0, 6.0),
    "leaky_relu": lambda x: np.where(x >= 0, x, 0.01 * x),
    "sigmoid": _sigmoid,
    "log_sigmoid": lambda x: -_softplus(-x),
    "softplus": _softplus,
    "soft_sign": lambda x: x / (np.abs(x) + 1.0),
    "silu": _silu,
    "swish": _silu,
    "tanh": np.tanh,
    "elu": _elu,
    "celu": _elu,
    "selu": _selu,
    "gelu": _gelu,
    "mish": lambda x: x * np.tanh(_softplus(x)),
}


def activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation '{name}'; known: {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]


def load_emulator(fp):
    # .item(), not v1's .all(): under numpy 2 .all() returns np.True_, not the dict
    return np.load(fp, allow_pickle=True).item()


def transition_theta(z, z0, deltaz):
    return (np.pi / (2 * deltaz)) * (z - z0 + 0.5 * deltaz)


def transition_coef(z, z0l, deltazl, z0r, deltazr):
    if (z <= (z0l - 0.5 * deltazl)) or (z >= (z0r + 0.5 * deltazr)):
        return 0.0
    elif (z >= (z0l + 0.5 * deltazl)) and (z <= (z0r - 0.5 * deltazr)):
        return 1.0
    elif (z > (z0l - 0.5 * deltazl)) and (z < (z0l + 0.5 * deltazl)):
        return np.sin(transition_theta(z, z0l, deltazl))**2
    else:
        return np.cos(transition_theta(z, z0r, deltazr))**2


def forward_pass(in_vec, net):
    norm, denorm, wght, bias, act = net
    result = (in_vec - norm[0]) / norm[1]
    # all hidden layers share `act`; the last layer is linear
    for ii in range(len(wght) - 1):
        result = act(np.dot(wght[ii], result) + bias[ii])
    result = np.dot(wght[-1], result) + bias[-1]
    return (denorm[1] * result) + denorm[0]


def demagify(mag):
    # the emulator outputs asinh mag; treated as ab mag (good brighter than ~33)
    return 10**(-0.4 * mag)


def _slice_net(net, sorter):
    norm, denorm, wght, bias, act = net
    wght = [np.asarray(W) for W in wght]
    bias = [np.asarray(b) for b in bias]
    wght[-1] = wght[-1][sorter, :]
    bias[-1] = bias[-1][sorter]
    return ([np.asarray(n) for n in norm],
            [np.asarray(d)[sorter] for d in denorm],
            wght, bias, activation(act))


class emulator_beta_t(ProspectorParams):

    def __init__(self, model_params, emulator_data, filternames, param_order=None):
        super().__init__(model_params, param_order=param_order)
        self.sorter = np.array([emulator_data["filter_redir"][f] for f in filternames], dtype=int)
        self.zred_index = emulator_data["zred_index"]
        self.emulator_limits = emulator_data["emulator_limits"]
        self.nets = [_slice_net(net, self.sorter) for net in emulator_data["nets"]]
        # theta carries zred (at theta[0], as in v1) when zred is free or derived
        self.theta_has_zred = ("zred" in self.free_params
                               or "depends_on" in self.config_dict["zred"])
        self.filternames = list(filternames)
        if "zred" in self.free_params and self.theta_index["zred"] != slice(0, 1):
            raise ValueError("free zred must be the first entry of theta")
        if self.theta_has_zred:
            self.set_parameters(self.theta)
            if self.params["zred"][0] != self.theta[0]:
                raise ValueError("zred must equal theta[0] when theta carries zred")

    def emulator_input(self, theta):
        self.set_parameters(theta)
        zred = self.params["zred"][0]
        rest = theta[1:] if self.theta_has_zred else theta
        return np.insert(rest, self.zred_index, zred)

    def predict_phot(self, theta):
        x = self.emulator_input(theta)
        z = x[self.zred_index]
        result = np.zeros(len(self.sorter))
        for lim, net in zip(self.emulator_limits, self.nets):
            coef = transition_coef(z, *lim)
            if coef != 0.0:
                result += coef * forward_pass(x, net)
        return demagify(result)

    def predict(self, theta, observations, sps=None, **extras):
        for obs in observations:
            if obs.kind == "photometry" and list(obs.filternames) != self.filternames:
                raise ValueError(f"photometry filters {list(obs.filternames)} differ "
                                 f"from emulator filternames {self.filternames}")
        preds = [self.predict_phot(theta) if obs.kind == "photometry" else None
                 for obs in observations]
        return preds, -1.0
