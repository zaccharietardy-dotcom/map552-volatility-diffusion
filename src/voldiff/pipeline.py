"""Experiment stages. Usage: python -m voldiff.pipeline STAGE --config configs/fast.yaml

Order: data, then for each model train (and finetune), sample, then evaluate.
Everything random is seeded from the configuration. Heavy outputs go to runs/<name>/,
the small CSV files behind the report go to results/<name>/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .arbitrage import penalties
from .baselines import Historical, PcaVar
from .bates import BatesParams, simulate_step
from .data import (
    HISTORY,
    STATE_DIM,
    Market,
    Scaler,
    Target,
    from_state,
    make_market,
    to_state,
    true_scenarios,
    windows,
)
from .diffusion import Diffusion, atomic_save, check_same, device, train
from .finetune import finetune, merge_lora
from .hedging import N_DAYS, Backtest
from .metrics import ERROR_Q, LOSS_Q, crps, episode_bootstrap, error_stats, loss_stats, w1
from .model import Denoiser
from .surface import M_GRID, N_GRID, N_M, TAU_GRID, SurfaceMap

VIOLATION = 1e-4  # smaller penalties are rounding or grid effects, not usable violations


def _at(tau: float, m: float) -> int:
    return int(np.argmin(np.abs(TAU_GRID - tau))) * N_M + int(np.argmin(np.abs(M_GRID - m)))


# Scalar features of (return, log-IV surface) on which laws are compared.
FEATURES = {
    "return": lambda r, x: r,
    "atm_1m": lambda r, x: x[..., _at(1 / 12, 1.0)],
    "atm_1y": lambda r, x: x[..., _at(1.0, 1.0)],
    "skew_1m": lambda r, x: x[..., _at(1 / 12, 0.9)] - x[..., _at(1 / 12, 1.1)],
    "wing_1m": lambda r, x: x[..., _at(1 / 12, M_GRID[0])],
}


class Run:
    def __init__(self, config: str):
        self.cfg = yaml.safe_load(Path(config).read_text())
        self.name = self.cfg["name"]
        self.dir, self.out = Path("runs") / self.name, Path("results") / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.p = BatesParams(**self.cfg.get("bates", {}))
        self.smap = SurfaceMap(self.p)
        self.noise = self.cfg["data"]["noise"]

    # ---- data -------------------------------------------------------------------------
    def data(self):
        d = self.cfg["data"]
        sets = {"train": (d["n_train"], 1000), "val": (d["n_val"], 2000)}
        sets |= {f"test{i}": (d["n_test"], d["test_seed"] + i) for i in range(d["test_paths"])}
        for name, (n, seed) in sets.items():
            mk = make_market(n, seed, self.noise, self.p, self.smap)
            np.savez(self.dir / f"{name}.npz", **asdict(mk))
        pen = penalties(self.market("train").noisy)
        info = {"bates": asdict(self.p), "feller": self.p.feller, "noise": self.noise,
                "violation_frequency": {k: float((x > VIOLATION).mean()) for k, x in pen.items()}}
        (self.out / "data.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info))

    def market(self, name) -> Market:
        with np.load(self.dir / f"{name}.npz") as z:
            return Market(**{k: z[k] for k in z.files})

    def tests(self):
        return [self.market(f"test{i}") for i in range(self.cfg["data"]["test_paths"])]

    def scaled(self, variant: str = "base"):
        """Scalers and windows (history, target, today's raw state). Scalers only see the training path."""
        states = {k: to_state((m := self.market(k)).ret, m.noisy) for k in ("train", "val")}
        sc = Scaler.fit(states["train"])
        tm = Target.fit(states["train"], self.cfg["variants"][variant].get("moves", False))
        w = {}
        for k, x in states.items():
            today = x[HISTORY - 1 : -1]
            w[k] = (windows(sc.transform(x))[0], tm.encode(x[HISTORY:], today), today)
        return sc, tm, w

    def settings(self, variant: str, part: str) -> dict:
        """Everything that defines a saved model, compared before any file is reused."""
        v = {k: x for k, x in self.cfg["variants"][variant].items() if k not in ("model", "train")}
        return {"model": self.part("model", variant), "variant": v, "data": self.cfg["data"]} | self.part(part, variant)

    def part(self, name: str, variant: str) -> dict:
        """Section of the configuration, with the changes made by the variant if there are any."""
        return self.cfg[name] | self.cfg["variants"][variant].get(name, {})

    # ---- models -----------------------------------------------------------------------
    def build(self, variant: str) -> Diffusion:
        m = self.part("model", variant)
        net = Denoiser(STATE_DIM, HISTORY, m["dim"], m["depth"], m["heads"], m["ff_mult"], m["dropout"])
        return Diffusion(net, m["steps"], self.cfg["variants"][variant]["s"], m["param"])

    def path(self, tag):
        return self.dir / f"{tag}.pt"

    def load(self, tag: str) -> Diffusion:
        """Tags: base_0 (variant_seed) or base_0_ft-physical (fine-tuned version)."""
        ck = torch.load(self.path(tag), map_location="cpu", weights_only=False)
        diff = self.build(tag.split("_")[0])
        diff.load_state_dict(ck["best_model"])
        return diff.to(device()).eval()

    def train(self, tag: str, max_seconds: float):
        variant, seed = tag.split("_")
        torch.manual_seed(int(seed))
        _, _, w = self.scaled(variant)
        cfg = self.settings(variant, "train") | {"seed": int(seed)}
        diff = self.build(variant).to(device())
        done = train(diff, *w["train"][:2], w["val"][:2], cfg, self.path(tag), max_seconds=max_seconds)
        hist = torch.load(self.path(tag), map_location="cpu", weights_only=False)["state"]["history"]
        pd.DataFrame(hist, columns=["step", "train", "val"]).to_csv(self.out / f"loss_{tag}.csv", index=False)
        print("complete" if done else "partial")
        return done

    def finetune(self, tag: str, max_seconds: float):
        """tag = base_0_ft-physical, base_0_ft-standardised, ..."""
        base, space = tag.split("_ft-")
        variant, seed = base.split("_")
        _, tm, w = self.scaled(variant)
        cfg = self.settings(variant, "finetune") | {"train": self.part("train", variant), "seed": int(seed), "reward_space": space}
        if self.path(tag).exists():
            check_same(torch.load(self.path(tag), map_location="cpu", weights_only=False)["cfg"], cfg, self.path(tag))
            return True
        past, _, today = w["train"]
        model, hist, done = finetune(self.load(base), past, tm.anchor(today), tm.scaler.mean, tm.scaler.std, cfg,
                                     self.dir / f"{tag}.partial.pt", max_seconds=max_seconds)
        pd.DataFrame(hist, columns=["step", "penalty", "kl"]).to_csv(self.out / f"ft_{tag}.csv", index=False)
        if done:
            merge_lora(model.net)
            atomic_save({"best_model": model.state_dict(), "cfg": cfg}, self.path(tag))
        print("complete" if done else "partial")
        return done

    @torch.no_grad()
    def draw(self, diff, variant: str, ret, log_iv, days, n: int, steps: int | None = None):
        """n scenarios for the day after each of days, given observed returns and surfaces."""
        sc, tm, _ = self.scaled(variant)
        x, r, s = to_state(ret, log_iv), [], []
        z = sc.transform(x)
        for d in np.array_split(days, max(1, math.ceil(len(days) / self.cfg["sample"]["batch"]))):
            past = np.stack([z[t - HISTORY + 1 : t + 1] for t in d])
            out = diff.sample(torch.as_tensor(past).to(device()), n, steps).cpu().numpy()
            a, c = from_state(tm.decode(out, x[d][:, None]))
            r.append(a.astype(np.float32)), s.append(c.astype(np.float32))
        return np.concatenate(r), np.concatenate(s)

    def skill(self, diff, variant: str, every: int = 3, n: int = 100) -> dict:
        """Validation score used to choose settings: CRPS against the realised next day.

        The score is divided by that of the Gaussian scenarios (below 1 is better). It does
        not use the true law, so the same choice could be made on real data.
        """
        mk = self.market("val")
        d = np.arange(HISTORY - 1, len(mk.ret) - 1, every)
        torch.manual_seed(776)
        got = self.draw(diff, variant, mk.ret, mk.noisy, d, n)
        tr, rng = self.market("train"), np.random.default_rng(776)
        ref = PcaVar(tr.ret, tr.noisy).sample(mk.ret[d], mk.noisy[d], n, rng)
        return {f: float(crps(g(*got), y := g(mk.ret[d + 1], mk.noisy[d + 1])).mean() / crps(g(*ref), y).mean())
                for f, g in FEATURES.items() if f in ("return", "atm_1m", "skew_1m")}

    # ---- scenarios --------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, tag: str, max_seconds: float, steps: int | None = None):
        """Next-day scenarios for every test date with a full history. 2n draws per date.

        One file per test path. Existing files are kept, so the stage can be resumed.
        """
        s, diff = self.cfg["sample"], self.load(tag)
        steps, t0 = steps or s.get("steps"), time.time()
        name = tag if steps == s.get("steps") else f"{tag}@{steps}"
        for i, mk in enumerate(self.tests()):
            file = self.dir / f"scen_{name}_{i}.npz"
            if file.exists():
                continue
            if time.time() - t0 > max_seconds:
                print("partial")
                return False
            torch.manual_seed(777 + i)
            days = np.arange(HISTORY - 1, len(mk.ret) - 1)
            r, x = self.draw(diff, tag.split("_")[0], mk.ret, mk.noisy, days, 2 * s["n"], steps)
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, ret=r, log_iv=x)
            tmp.replace(file)
            print("sampled", name, i, f"{time.time() - t0:.0f}s", flush=True)
        return True

    @torch.no_grad()
    def rollout(self, tag: str, days: int = 20, paths: int = 64):
        """Recursive multi-day trajectories from the first test path, and true ones."""
        diff, (sc, tm, _) = self.load(tag), self.scaled(tag.split("_")[0])
        mk, dev = self.tests()[0], device()
        starts = np.linspace(HISTORY, len(mk.ret) - days - 1, 8).astype(int)
        raw = to_state(mk.ret, mk.noisy)
        h = np.repeat(np.stack([raw[t - HISTORY + 1 : t + 1] for t in starts]), paths, 0)
        torch.manual_seed(778)
        for _ in range(days):
            past = torch.as_tensor(sc.transform(h[:, -HISTORY:])).to(dev)
            new = tm.decode(diff.sample(past, 1).cpu().numpy(), h[:, -1:])
            h = np.concatenate([h, to_state(*from_state(new))], 1)
        r, x = from_state(h[:, HISTORY:])
        rng = np.random.default_rng(779)
        v, tr, tx = np.repeat(mk.v[starts], paths), [], []
        for _ in range(days):
            a, v = simulate_step(v, rng, self.p)
            x_new = self.smap(v)  # observed surfaces carry the same quote noise as the training data
            tr.append(a), tx.append(x_new + self.noise * rng.standard_normal(x_new.shape))
        np.savez(self.out / f"rollout_{tag}.npz", starts=starts, ret=r, log_iv=x.astype(np.float32),
                 true_ret=np.stack(tr, 1), true_log_iv=np.stack(tx, 1).astype(np.float32),
                 past_log_iv=mk.noisy[starts].astype(np.float32))

    def scenarios(self, tag: str, i: int, mk: Market):
        """Scenario source for test path i: function of day indices -> (ret, second).

        A reference may carry a number, as in oracle_1: same method, new scenario draws.
        """
        kind = tag.split("_")[0]
        n = 2 * self.cfg["sample"]["n"]
        rng = np.random.default_rng([4000, i, sum(map(ord, tag))])
        if kind == "oracle-exact":
            return lambda d: true_scenarios(mk.v[d], n, rng, 0.0, self.p, self.smap)[::2]
        if kind == "oracle":
            return lambda d: true_scenarios(mk.v[d], n, rng, self.noise, self.p, self.smap)[:2]
        if kind in ("pca-var", "historical"):
            tr = self.market("train")
            pv = (PcaVar if kind == "pca-var" else Historical)(tr.ret, tr.noisy)
            return lambda d: pv.sample(mk.ret[d], mk.noisy[d], n, rng)
        with np.load(self.dir / f"scen_{tag}_{i}.npz") as z:
            ret, x = z["ret"], z["log_iv"]
        # Entry t - (HISTORY - 1) holds the scenarios for the day after day t.
        return lambda d: (ret[d - HISTORY + 1].astype(float), x[d - HISTORY + 1].astype(float))

    # ---- evaluation -------------------------------------------------------------------
    def law(self, tags):
        """Distance between generated and true next-day laws, and static arbitrage."""
        rows, arb, every = [], [], self.cfg["eval"]["law_every"]
        for i, mk in enumerate(self.tests()):
            d = np.arange(HISTORY, len(mk.ret) - 1, every)
            rng = np.random.default_rng([5000, i])
            n = 2 * self.cfg["sample"]["n"]
            rt, xt, _ = true_scenarios(mk.v[d], n, rng, self.noise, self.p, self.smap)
            rc, xc, _ = true_scenarios(mk.v[d], n, rng, 0.0, self.p, self.smap)
            corr = lambda u, v: np.array([np.corrcoef(p, q)[0, 1] for p, q in zip(u, v)])
            for tag in ["true-redraw", *tags]:
                r, x = self.scenarios("oracle" if tag == "true-redraw" else tag, i, mk)(d)
                for f, g in FEATURES.items():
                    a, b, c, y = g(r, x), g(rt, xt), g(rc, xc), g(mk.ret[d + 1], mk.noisy[d + 1])
                    sd = b.std(1)
                    rows.append({"model": tag, "path": i, "feature": f, "w1": (w1(a, b) / sd).mean(),
                                 "w1_clean": (w1(a, c) / sd).mean(), "abs_bias": (np.abs(a.mean(1) - b.mean(1)) / sd).mean(),
                                 "sd_ratio": (a.std(1) / sd).mean(), "crps": crps(a, y).mean() / b.std(),
                                 "corr_ret": corr(a, r).mean(), "corr_ret_gap": np.abs(corr(a, r) - corr(b, rt)).mean()})
                pen = penalties(x[:, :10].reshape(-1, N_GRID))
                arb.append(pd.DataFrame(pen).assign(model=tag, path=i))
        tr = penalties(self.market("train").noisy)
        arb.append(pd.DataFrame(tr).assign(model="training", path=0))
        pd.DataFrame(rows).to_csv(self.out / "law.csv", index=False)
        arb = pd.concat(arb)
        arb.to_csv(self.out / "arbitrage_samples.csv.gz", index=False, float_format="%.4g")
        cols = ["l1", "l2", "l3", "l3_zero"]
        g = arb.groupby("model", sort=False)[cols]
        s = pd.concat({"frequency": g.agg(lambda x: (x > VIOLATION).mean()), "mean": g.mean()}, axis=1)
        s.columns = ["_".join(c) for c in s.columns]
        s.to_csv(self.out / "arbitrage.csv")
        print(s.round(5).to_string())

    def hedge(self, tag: str):
        """Backtest one method on every test path. Options: +rw reweights, +a0 forces A = 0."""
        base, *flags = tag.split("+")
        eta = self.cfg["eval"]["eta"] if "rw" in flags else None
        res = []
        for i, mk in enumerate(self.tests()):
            starts = np.arange(HISTORY, len(mk.ret) - N_DAYS, N_DAYS)
            bt = Backtest(mk.ret, mk.v, mk.noisy, starts, self.p, self.noise)
            if base == "unhedged":
                r = bt.run_unhedged()
            elif base in ("delta", "delta-vega"):
                r = bt.run_greeks(base == "delta-vega")
            else:
                r = bt.run_generator(self.scenarios(base, i, mk), base == "oracle-exact", self.cfg["sample"]["n"],
                                     eta, "a0" not in flags)
            res.append({k: v.reshape(len(starts), len(bt.m0s), -1) for k, v in r.items()})
        out = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
        np.savez(self.dir / f"hedge_{tag}.npz", **out)
        s = error_stats(out["cumulative"]) | {f"worst_{k}": v for k, v in loss_stats(out["worst"]).items()}
        print(tag, {k: round(float(x), 2) for k, x in s.items()})

    def table(self):
        """Every statistic with episode-bootstrap intervals, pooled and per moneyness."""
        files = sorted(self.dir.glob("hedge_*.npz"))
        data = {f.stem.removeprefix("hedge_"): dict(np.load(f)) for f in files}
        rows, m0s = [], ["all", 0.75, 0.8, 0.9, 1.1, 1.2, 1.25]
        for kind, stat, levels in (("worst", loss_stats, LOSS_Q), ("cumulative", error_stats, ERROR_Q), ("daily", error_stats, ERROR_Q)):
            for j, m0 in enumerate(m0s):
                err = {k: (v[kind] if j == 0 else v[kind][:, j - 1 : j]) for k, v in data.items()}
                one = lambda a, j=j: float((a if j == 0 else a[:, j - 1]).mean())
                boot = episode_bootstrap(err, self.cfg["eval"]["n_boot"], np.random.default_rng(6000), levels)
                for k, x in err.items():
                    row = {"kind": kind, "m0": m0, "method": k} | stat(x)
                    for s, d in boot[k].items():
                        row[f"{s}_lo"], row[f"{s}_hi"] = np.percentile(d, [2.5, 97.5])
                    row["n_inst"], row["fees"] = one(data[k]["n_inst"]), one(data[k]["fees"])
                    if "defect" in data[k]:
                        row["drift"], row["ess"] = one(data[k]["defect"]), one(data[k]["ess"])
                    rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(self.out / "hedging.csv", index=False, float_format="%.5g")
        a = t[t.m0 == "all"].set_index("method")
        show = a[a.kind == "worst"][["mean", "q95", "q95_lo", "q95_hi", "q99", "fees", "drift", "ess"]]
        print(show.join(a[a.kind == "cumulative"][["std", "var5", "var1", "upper1"]]).round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["data", "train", "finetune", "sample", "rollout", "law", "hedge", "table"])
    ap.add_argument("--config", default="configs/fast.yaml")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--steps", type=int)
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run, t0 = Run(a.config), time.time()
    if a.stage in ("data", "table"):
        getattr(run, a.stage)()
    elif a.stage == "law":
        run.law(a.tags)
    else:
        for tag in a.tags:
            if a.stage in ("train", "finetune", "sample"):
                extra = (a.steps,) if a.stage == "sample" else ()
                left = a.max_seconds - (time.time() - t0)  # one budget for all tags
                if left <= 0 or not getattr(run, a.stage)(tag, left, *extra):
                    raise SystemExit(75)  # partial: run the same command again to resume
            else:
                getattr(run, a.stage)(tag)


if __name__ == "__main__":
    main()
