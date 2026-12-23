"""Training, fine-tuning and target maps on tiny networks."""

import math

import numpy as np
import pytest
import torch

from voldiff.data import HISTORY, STATE_DIM, Target, to_state, windows
from voldiff.diffusion import Diffusion, train
from voldiff.finetune import LoRALinear, finetune, merge_lora
from voldiff.model import Denoiser
from voldiff.surface import N_GRID

CFG = {"lr": 1e-3, "steps": 12, "batch": 8, "eval_every": 4, "seed": 0, "ema": 0.9}


def tiny(steps=4):
    torch.manual_seed(0)
    return Diffusion(Denoiser(STATE_DIM, HISTORY, 16, 1, 2, 2, 0.1), steps)


@pytest.fixture(scope="module")
def data():
    g = torch.Generator().manual_seed(5)
    return torch.randn(500, HISTORY, STATE_DIM, generator=g), torch.randn(500, STATE_DIM, generator=g)


def gap(a, b):
    a, b = a.state_dict(), b.state_dict()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def test_batches_differ_between_evaluation_intervals_and_seeds(data, tmp_path, monkeypatch):
    seen, loss = [], Diffusion.loss

    def spy(self, past, x0, copies=4):
        if self.training:
            seen.append(tuple(past[:, 0, 0].tolist()))
        return loss(self, past, x0, copies)

    # A GPU generator ignores the CPU state functions. Neutralising them reproduces that case.
    monkeypatch.setattr(torch, "set_rng_state", lambda s: None)
    monkeypatch.setattr(Diffusion, "loss", spy)
    for seed in (0, 1):
        train(tiny(), *data, (data[0][:8], data[1][:8]), CFG | {"seed": seed}, tmp_path / f"{seed}.pt", lambda *a: None)
    assert len(set(seen)) == 2 * CFG["steps"]


def test_resumed_training_equals_uninterrupted_training(data, tmp_path):
    val, quiet = (data[0][:8], data[1][:8]), lambda *a: None
    whole = tiny()
    assert train(whole, *data, val, CFG, tmp_path / "a.pt", quiet)
    slots = 0
    while True:
        parts, slots = tiny(), slots + 1
        if train(parts, *data, val, CFG, tmp_path / "b.pt", quiet, max_seconds=0):
            break
    assert slots == 3 and gap(whole, parts) == 0
    with pytest.raises(ValueError, match="other settings"):
        train(tiny(), *data, val, CFG | {"lr": 1.0}, tmp_path / "a.pt", quiet)


def test_finetuning_only_moves_lora_and_is_reproducible(data, tmp_path):
    base, cfg = tiny(), {"steps": 3, "batch": 4, "copies": 2, "lr": 1e-2, "kl_weight": 0.1, "rank": 2, "seed": 0}
    torch.nn.init.normal_(base.net.head[-1].weight, std=0.05)
    last, mean, std = np.zeros((500, STATE_DIM)), np.full(STATE_DIM, -1.5), np.full(STATE_DIM, 0.2)
    out = []
    for j in range(2):
        torch.manual_seed(j)  # the ambient random state must not matter
        out.append(finetune(base, data[0], last, mean, std, cfg, tmp_path / f"{j}.pt", lambda *a: None)[0])
    assert gap(*out) == 0
    before = base.state_dict()
    for k, v in out[0].state_dict().items():
        if not k.endswith((".a", ".b")):
            assert torch.equal(v, before[k.replace(".base.", ".")]), k
    x, k = torch.randn(4, 3, STATE_DIM), torch.randint(0, 4, (4, 3))
    f = lambda m: m.predict_x0(x, k, m.net.encode(data[0][:4]))
    tuned = f(out[0])
    assert (tuned - f(base)).abs().max() > 1e-4
    merge_lora(out[0].net)
    assert not any(isinstance(m, LoRALinear) for m in out[0].modules())
    torch.testing.assert_close(f(out[0]), tuned, atol=1e-5, rtol=1e-5)


def test_targets_are_aligned_with_dates():
    t = np.arange(30.0)
    states = to_state(t, np.repeat(100 + t[:, None] ** 2, N_GRID, 1))
    past, nxt = windows(states)
    today = states[HISTORY - 1 : -1]
    np.testing.assert_array_equal(past[:, -1], today)
    np.testing.assert_array_equal(nxt[:, -1], t[HISTORY:])
    for moves in (False, True):
        tm = Target.fit(states, moves)
        z = tm.encode(nxt, today)
        np.testing.assert_allclose(tm.decode(z, today), nxt, rtol=1e-5)
    raw = tm.scaler.mean[0]
    assert math.isclose(raw, (100 + 29**2 - 100) / 29, rel_tol=1e-5)  # mean daily move of the surface
