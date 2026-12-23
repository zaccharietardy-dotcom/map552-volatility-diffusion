"""Experiment stages. Usage: python -m voldiff.pipeline STAGE --config configs/fast.yaml

Order: data, then for each model train (and finetune), sample, then evaluate.
Everything random is seeded from the configuration. Heavy outputs go to runs/<name>/,
the small CSV files behind the report go to results/<name>/.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .arbitrage import penalties
from .baselines import PcaVar
from .bates import BatesParams, simulate_step
from .data import (
    HISTORY,
    STATE_DIM,
    Market,
    Scaler,
    from_state,
    make_market,
    to_state,
    true_scenarios,
    windows,
)
from .diffusion import Diffusion, atomic_save, device, train
from .finetune import finetune, merge_lora
from .hedging import N_DAYS, Backtest
from .metrics import crps, episode_bootstrap, error_stats, w1
from .model import Denoiser
from .surface import M_GRID, N_GRID, N_M, TAU_GRID, SurfaceMap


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
                "violation_frequency": {k: float((x > 0).mean()) for k, x in pen.items()}}
        (self.out / "data.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info))

    def market(self, name) -> Market:
        with np.load(self.dir / f"{name}.npz") as z:
            return Market(**{k: z[k] for k in z.files})

    def tests(self):
        return [self.market(f"test{i}") for i in range(self.cfg["data"]["test_paths"])]

    def scaled(self):
        """Windows in standardised units. The scaler only sees the training path."""
        states = {k: to_state((m := self.market(k)).ret, m.noisy) for k in ("train", "val")}
        sc = Scaler.fit(states["train"])
        return sc, {k: windows(sc.transform(x)) for k, x in states.items()}

    # ---- models -----------------------------------------------------------------------
    def build(self, variant: str) -> Diffusion:
        m = self.cfg["model"]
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
        _, w = self.scaled()
        cfg = self.cfg["train"] | {"seed": int(seed)}
        diff = self.build(variant).to(device())
        done = train(diff, *w["train"], w["val"], cfg, self.path(tag), max_seconds=max_seconds)
        hist = torch.load(self.path(tag), map_location="cpu", weights_only=False)["state"]["history"]
        pd.DataFrame(hist, columns=["step", "train", "val"]).to_csv(self.out / f"loss_{tag}.csv", index=False)
        print("complete" if done else "partial")
        return done

    def finetune(self, tag: str, max_seconds: float):
        """tag = base_0_ft-physical, base_0_ft-standardised, ..."""
        base, space = tag.split("_ft-")
        sc, w = self.scaled()
        cfg = self.cfg["finetune"] | {"seed": int(base.split("_")[1]), "reward_space": space}
        if self.path(tag).exists():
            return True
        model, hist, done = finetune(self.load(base), w["train"][0], sc.mean, sc.std, cfg,
                                     self.dir / f"{tag}.partial.pt", max_seconds=max_seconds)
        pd.DataFrame(hist, columns=["step", "penalty", "kl"]).to_csv(self.out / f"ft_{tag}.csv", index=False)
        if done:
            merge_lora(model.net)
            atomic_save({"best_model": model.state_dict()}, self.path(tag))
        print("complete" if done else "partial")
        return done

    # ---- scenarios --------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, tag: str, max_seconds: float, steps: int | None = None):
        """Next-day scenarios for every test date with a full history. 2n draws per date.

        One file per test path. Existing files are kept, so the stage can be resumed.
        """
        s, diff, (sc, _) = self.cfg["sample"], self.load(tag), self.scaled()
        dev, steps, t0 = device(), steps or s.get("steps"), time.time()
        name = tag if steps == s.get("steps") else f"{tag}@{steps}"
        for i, mk in enumerate(self.tests()):
            file = self.dir / f"scen_{name}_{i}.npz"
            if file.exists():
                continue
            if time.time() - t0 > max_seconds:
                print("partial")
                return False
            torch.manual_seed(777 + i)
            past, _ = windows(sc.transform(to_state(mk.ret, mk.noisy)))
            r, x = [], []
            for b in range(0, len(past), s["batch"]):
                z = diff.sample(torch.as_tensor(past[b : b + s["batch"]]).to(dev), 2 * s["n"], steps)
                a, c = from_state(sc.inverse(z.cpu().numpy()))
                r.append(a.astype(np.float32)), x.append(c.astype(np.float32))
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, ret=np.concatenate(r), log_iv=np.concatenate(x))
            tmp.replace(file)
            print("sampled", name, i, f"{time.time() - t0:.0f}s", flush=True)
        return True

    @torch.no_grad()
    def rollout(self, tag: str, days: int = 20, paths: int = 64):
        """Recursive multi-day trajectories from the first test path, and true ones."""
        diff, (sc, _) = self.load(tag), self.scaled()
        mk, dev = self.tests()[0], device()
        starts = np.linspace(HISTORY, len(mk.ret) - days - 1, 8).astype(int)
        z = sc.transform(to_state(mk.ret, mk.noisy))
        h = np.repeat(np.stack([z[t - HISTORY + 1 : t + 1] for t in starts]), paths, 0)
        h = torch.as_tensor(h).to(dev)
        torch.manual_seed(778)
        for _ in range(days):
            h = torch.cat([h, diff.sample(h[:, -HISTORY:], 1)], 1)
        r, x = from_state(sc.inverse(h[:, HISTORY:].cpu().numpy()))
        rng = np.random.default_rng(779)
        v, tr, tx = np.repeat(mk.v[starts], paths), [], []
        for _ in range(days):
            a, v = simulate_step(v, rng, self.p)
            tr.append(a), tx.append(self.smap(v))
        np.savez(self.out / f"rollout_{tag}.npz", starts=starts, ret=r, log_iv=x.astype(np.float32),
                 true_ret=np.stack(tr, 1), true_log_iv=np.stack(tx, 1).astype(np.float32),
                 past_log_iv=mk.noisy[starts].astype(np.float32))

    def scenarios(self, tag: str, i: int, mk: Market):
        """Scenario source for test path i: function of day indices -> (ret, second)."""
        n = 2 * self.cfg["sample"]["n"]
        rng = np.random.default_rng([4000, i, sum(map(ord, tag))])
        if tag == "oracle-exact":
            return lambda d: true_scenarios(mk.v[d], n, rng, 0.0, self.p, self.smap)[::2]
        if tag == "oracle":
            return lambda d: true_scenarios(mk.v[d], n, rng, self.noise, self.p, self.smap)[:2]
        if tag == "pca-var":
            tr = self.market("train")
            pv = PcaVar(tr.ret, tr.noisy)
            return lambda d: pv.sample(mk.ret[d], mk.noisy[d], n, rng)
        with np.load(self.dir / f"scen_{tag}_{i}.npz") as z:
            ret, x = z["ret"], z["log_iv"]
        # Entry t - (HISTORY - 1) holds the scenarios for the day after day t.
        return lambda d: (ret[d - HISTORY + 1].astype(float), x[d - HISTORY + 1].astype(float))

    # ---- evaluation -------------------------------------------------------------------
    def law(self, tags):
        """Distance between generated and true next-day laws, and static arbitrage."""
        atm, m90, m110 = (int(np.argmin(np.abs(M_GRID - m))) for m in (1.0, 0.9, 1.1))
        t1m, t1y = int(np.argmin(np.abs(TAU_GRID - 1 / 12))), len(TAU_GRID) - 1
        feats = {
            "return": lambda r, x: r,
            "atm_1m": lambda r, x: x[..., t1m * N_M + atm],
            "atm_1y": lambda r, x: x[..., t1y * N_M + atm],
            "skew_1m": lambda r, x: x[..., t1m * N_M + m90] - x[..., t1m * N_M + m110],
            "wing_1m": lambda r, x: x[..., t1m * N_M],
        }
        rows, arb, every = [], [], self.cfg["eval"]["law_every"]
        for i, mk in enumerate(self.tests()):
            d = np.arange(HISTORY, len(mk.ret) - 1, every)
            rng = np.random.default_rng([5000, i])
            n = 2 * self.cfg["sample"]["n"]
            rt, xt, _ = true_scenarios(mk.v[d], n, rng, self.noise, self.p, self.smap)
            for tag in ["true-redraw", *tags]:
                r, x = self.scenarios("oracle" if tag == "true-redraw" else tag, i, mk)(d)
                for f, g in feats.items():
                    a, b, y = g(r, x), g(rt, xt), g(mk.ret[d + 1], mk.noisy[d + 1])
                    sd = b.std(1)
                    rows.append({"model": tag, "path": i, "feature": f, "w1": (w1(a, b) / sd).mean(),
                                     "bias": ((a.mean(1) - b.mean(1)) / sd).mean(), "sd_ratio": (a.std(1) / sd).mean(),
                                     "crps": crps(a, y).mean() / b.std(), "corr_ret": np.mean(
                                         [np.corrcoef(a[k], r[k])[0, 1] for k in range(len(a))])})
                pen = penalties(x[:, :10].reshape(-1, N_GRID))
                arb.append(pd.DataFrame(pen).assign(model=tag, path=i))
        tr = penalties(self.market("train").noisy)
        arb.append(pd.DataFrame(tr).assign(model="training", path=0))
        pd.DataFrame(rows).to_csv(self.out / "law.csv", index=False)
        arb = pd.concat(arb)
        arb.to_csv(self.out / "arbitrage_samples.csv.gz", index=False, float_format="%.4g")
        cols = ["l1", "l2", "l3", "l3_zero"]
        g = arb.groupby("model", sort=False)[cols]
        s = pd.concat({"frequency": g.agg(lambda x: (x > 0).mean()), "mean": g.mean()}, axis=1)
        s.columns = ["_".join(c) for c in s.columns]
        s.to_csv(self.out / "arbitrage.csv")
        print(s.round(5).to_string())

    def hedge(self, tag: str):
        """Backtest one method on every test path. tag may end with +rw (reweighted)."""
        base, eta = tag.removesuffix("+rw"), self.cfg["eval"]["eta"] if tag.endswith("+rw") else None
        res = []
        for i, mk in enumerate(self.tests()):
            starts = np.arange(HISTORY, len(mk.ret) - N_DAYS, N_DAYS)
            bt = Backtest(mk.ret, mk.v, mk.noisy, starts, self.p, self.noise)
            if base == "unhedged":
                r = bt.run_unhedged()
            elif base in ("delta", "delta-vega"):
                r = bt.run_greeks(base == "delta-vega")
            else:
                r = bt.run_generator(self.scenarios(base, i, mk), base == "oracle-exact", self.cfg["sample"]["n"], eta)
            res.append({k: v.reshape(len(starts), len(bt.m0s), -1) for k, v in r.items()})
        np.savez(self.dir / f"hedge_{tag}.npz", **{k: np.concatenate([r[k] for r in res]) for k in res[0]})
        s = error_stats(np.concatenate([r["cumulative"] for r in res]))
        print(tag, {k: round(float(x), 2) for k, x in s.items()})

    def table(self):
        """Tracking-error table with episode-bootstrap intervals, pooled and per moneyness."""
        files = sorted(self.dir.glob("hedge_*.npz"))
        data = {f.stem.removeprefix("hedge_"): dict(np.load(f)) for f in files}
        rows, diffs, m0s = [], [], ["all", 0.75, 0.8, 0.9, 1.1, 1.2, 1.25]
        for kind in ("daily", "cumulative"):
            for j, m0 in enumerate(m0s):
                err = {k: (v[kind] if j == 0 else v[kind][:, j - 1 : j]) for k, v in data.items()}
                boot = episode_bootstrap(err, self.cfg["eval"]["n_boot"], np.random.default_rng(6000))
                if j == 0:  # paired differences: the same episodes are redrawn for all methods
                    for a, b in combinations(err, 2):
                        for s in ("var5", "var1"):
                            lo, hi = np.percentile(boot[a][s] - boot[b][s], [2.5, 97.5])
                            gap = error_stats(err[a])[s] - error_stats(err[b])[s]
                            diffs.append({"kind": kind, "a": a, "b": b, "stat": s, "a_minus_b": gap, "lo": lo, "hi": hi})
                for k, x in err.items():
                    st, row = error_stats(x), {"kind": kind, "m0": m0, "method": k}
                    for s, val in st.items():
                        lo, hi = np.percentile(boot[k][s], [2.5, 97.5])
                        row |= {s: val, f"{s}_lo": lo, f"{s}_hi": hi}
                    row["n_inst"], row["fees"] = data[k]["n_inst"].mean(), data[k]["fees"].mean()
                    if "defect" in data[k]:
                        row["defect"], row["ess"] = data[k]["defect"].mean(), data[k]["ess"].mean()
                    rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(self.out / "hedging.csv", index=False)
        pd.DataFrame(diffs).to_csv(self.out / "hedging_differences.csv", index=False)
        show = ["kind", "method", "mean", "median", "std", "var5", "var2.5", "var1", "upper1", "n_inst", "fees"]
        print(t[t.m0 == "all"][show].round(2).to_string(index=False))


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
