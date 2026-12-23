import numpy as np
import torch
from scipy.optimize import minimize

from voldiff.baselines import PcaVar
from voldiff.data import from_state, to_state
from voldiff.diffusion import Diffusion, cosine_abar
from voldiff.finetune import add_lora
from voldiff.hedging import lasso
from voldiff.metrics import crps, w1
from voldiff.model import Denoiser
from voldiff.reweight import entropic_weights


def small_net(d=6, h=5):
    torch.manual_seed(0)
    return Denoiser(d, h, dim=32, depth=2, heads=4, dropout=0.0).eval()


def test_candidates_do_not_see_each_other():
    net, past = small_net(), torch.randn(3, 5, 6)
    x, t = torch.randn(3, 4, 6), torch.randint(0, 200, (3, 4))
    cache = net.encode(past)
    alone = torch.cat([net.denoise(x[:, i : i + 1], t[:, i : i + 1], cache) for i in range(4)], 1)
    torch.testing.assert_close(net.denoise(x, t, cache), alone, atol=1e-5, rtol=1e-5)


def test_encoder_is_causal():
    net, past = small_net(), torch.randn(1, 5, 6)
    other = past.clone()
    other[:, -1] += 1.0
    a, b = net.encode(past), net.encode(other)
    for (ka, _), (kb, _) in zip(a, b):
        torch.testing.assert_close(ka[:, :, :-1], kb[:, :, :-1])
        assert not torch.allclose(ka[:, :, -1], kb[:, :, -1])


class GaussianNet(torch.nn.Module):
    """Exact x0-prediction when x_0 ~ N(mu, sd^2)."""

    def __init__(self, mu, sd):
        super().__init__()
        self.mu, self.sd, self.abar = mu, sd, None

    def encode(self, past):
        return None

    def denoise(self, x, k, cache):
        a = self.abar[k][..., None]
        gain = a.sqrt() * self.sd**2 / (a * self.sd**2 + 1 - a)
        return self.mu + gain * (x - a.sqrt() * self.mu)


def test_samplers_recover_a_known_gaussian():
    net = GaussianNet(0.7, 0.5)
    diff = Diffusion(net, 200, 0.008, "x0")
    net.abar = diff.abar
    torch.manual_seed(0)
    for steps in (None, 50):
        x = diff.sample(torch.zeros(1, 1, 1), 40_000, steps=steps)
        assert abs(x.mean() - 0.7) < 0.02 and abs(x.std() - 0.5) < 0.02


def test_losses_agree_between_parametrisations():
    """The x0 loss (SNR weight) and the v loss (abar weight) are the same function of x0_hat."""
    d = Diffusion(torch.nn.Identity(), 200, 0.008, "v")
    k, x0, x0_hat, eps = torch.tensor([10, 90, 180]), *torch.randn(3, 3, 1)
    a, s = d.sqrt_abar[k][:, None], d.sigma[k][:, None]
    x_t = a * x0 + s * eps
    v = lambda z: a * (x_t - a * z) / s - s * z
    lhs = d.snr[k][:, None] * (x0 - x0_hat) ** 2
    torch.testing.assert_close(lhs, d.abar[k][:, None] * (v(x0) - v(x0_hat)) ** 2, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(d.x0_from_output(v(x0_hat), x_t, k), x0_hat, rtol=1e-3, atol=1e-4)


def test_schedule_offset():
    assert (1 - cosine_abar(200, 0.008)[0]) ** 0.5 < 0.02
    u = torch.arange(1, 201) / 200
    assert (cosine_abar(200, 10.0) - (1 - u) ** 2).abs().max() < 0.01


def test_lora_starts_at_the_base_model():
    net, past = small_net(), torch.randn(2, 5, 6)
    x, t = torch.randn(2, 3, 6), torch.randint(0, 200, (2, 3))
    before = net.denoise(x, t, net.encode(past))
    add_lora(net)
    torch.testing.assert_close(net.denoise(x, t, net.encode(past)), before)


def test_lasso_matches_reference_solver():
    rng = np.random.default_rng(0)
    x, prev = rng.normal(size=(1, 60, 4)), rng.normal(size=(1, 4))
    y = x @ np.array([1.0, -2.0, 0.0, 0.5]) + 0.3 + 0.1 * rng.normal(size=(1, 60))
    w, th = np.full((1, 60), 1 / 60), np.array([[0.2, 0.5, 5.0, 0.1]])
    phi, a = lasso(x, y, w, prev, th)

    def f(z):  # split phi - prev = p - q with p, q >= 0 to get a smooth bounded problem
        ph = prev[0] + z[1:5] - z[5:]
        return ((y[0] - z[0] - x[0] @ ph) ** 2).mean() + (th[0] * (z[1:5] + z[5:])).sum()

    ref = minimize(f, np.zeros(9), bounds=[(None, None)] + [(0, None)] * 8, options={"maxiter": 5000, "ftol": 1e-14})
    got = ((y[0] - a - x[0] @ phi[0]) ** 2).mean() + (th[0] * np.abs(phi[0] - prev[0])).sum()
    assert got <= ref.fun + 1e-6


def test_entropic_dual_solves_the_primal():
    rng, eta = np.random.default_rng(1), 0.1
    x = rng.normal(size=(1, 40, 2)) + 0.4
    z = x[0] / x[0].std(0)
    w, lam = entropic_weights(x, eta)
    primal = lambda q: (q * np.log(40 * q)).sum() + ((q @ z) ** 2).sum() / (2 * eta)
    dual = np.log(np.exp(z @ lam[0]).mean()) + 0.5 * eta * (lam[0] ** 2).sum()
    assert abs(primal(w[0]) + dual) < 1e-8
    np.testing.assert_allclose(w.sum(), 1)
    assert np.abs(entropic_weights(x, 1e-6)[0][0] @ z).max() < 1e-3


def test_state_round_trip_and_scores():
    r, x = np.random.default_rng(0).normal(size=5), np.random.default_rng(1).normal(size=(5, 99))
    r2, x2 = from_state(to_state(r, x))
    np.testing.assert_allclose(r2, r, atol=1e-6), np.testing.assert_allclose(x2, x, atol=1e-6)
    rng = np.random.default_rng(2)
    y, good, wide = rng.normal(size=4000), rng.normal(size=(4000, 50)), 2 * rng.normal(size=(4000, 50))
    assert crps(good, y).mean() < crps(wide, y).mean()
    assert w1(np.zeros((1, 9)), np.ones((1, 9)))[0] == 1


def test_pca_var_recovers_linear_dynamics():
    rng, t = np.random.default_rng(0), 4000
    f = np.zeros(t)
    for i in range(1, t):
        f[i] = 0.9 * f[i - 1] + 0.1 * rng.normal()
    ret = 0.01 * rng.normal(size=t)
    iv = f[:, None] * np.linspace(0.5, 1.5, 99) + 0.001 * rng.normal(size=(t, 99))
    r, x = PcaVar(ret, iv, 1).sample(ret[-2:-1], iv[-2:-1], 5000, rng)
    assert abs(x[0, :, 49].mean() - 0.9 * f[-2]) < 0.02
    assert abs(x[0, :, 49].std() - 0.1) < 0.01 and abs(r.std() - 0.01) < 0.001


def test_selection_rule_breaks_ties_by_list_order():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from select_setting import select

    names = ["a", "b", "c"]
    assert select({"a": 1.009, "b": 1.0, "c": 0.999}, names) == "a"
    assert select({"a": 1.02, "b": 1.005, "c": 1.0}, names) == "b"
    assert select({"a": 1.02, "b": 1.02, "c": 1.0}, names) == "c"


def test_variants_keep_their_own_name_in_figures():
    from figures import COLOR, LABEL, ORDER, family

    names = {"base_0": "base", "base_1+a0+rw": "base", "oracle": "oracle", "oracle_2": "oracle", "delta-vega": "delta-vega"}
    names |= {"base_0_ft-physical": "ft-physical", "moves_2": "moves", "moves_2_ft-physical": "moves-ft-physical"}
    assert {k: family(k) for k in names} == names
    generated = set(ORDER) - {"unhedged", "delta", "delta-vega", "oracle", "oracle-exact"}
    assert generated <= set(COLOR) and set(ORDER) <= set(LABEL)  # every model can be drawn
