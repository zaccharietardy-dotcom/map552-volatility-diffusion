"""Figures and LaTeX tables of the report, rebuilt from the CSV files in results/.

Usage: python scripts/figures.py NAME [--config configs/full.yaml], or NAME = all.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from voldiff.pipeline import Run
from voldiff.surface import M_GRID, N_M, N_TAU, TAU_GRID

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LABEL = {
    "unhedged": "Unhedged", "delta": "Delta", "delta-vega": "Delta-vega", "pca-var": "PCA-VAR",
    "oracle": "True law (grid)", "oracle-exact": "True law (exact)", "base": "AD-Seq-Vol",
    "s10": "AD-Seq-Vol, $s=10$", "ft-physical": "AD-Seq-Vol-FT", "ft-standardised": "FT, z-score reward",
    "training": "Training data", "true-redraw": "True law",
}
ORDER = ["unhedged", "delta", "delta-vega", "pca-var", "base", "ft-physical", "ft-standardised", "s10", "oracle", "oracle-exact"]
COLOR = {"training": MUTED, "true-redraw": MUTED, "pca-var": YELLOW, "base": BLUE, "s10": VIOLET,
         "ft-physical": ORANGE, "ft-standardised": AQUA}
FIG, TAB = Path("report/figures"), Path("report/tables")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def family(tag: str) -> str:
    """base_0 -> base, base_0_ft-physical -> ft-physical, base_1+rw -> base."""
    t = tag.removesuffix("+rw")
    return t.split("_")[-1] if "_ft-" in t else t.split("_")[0]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)
    print("saved", name)


def toy(_):
    """E1: conditional density and score error on the known mixture."""
    res = Path("results/toy")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    x = np.linspace(-3.2, 3.2, 400)
    d = np.load(res / "density_v_0.008.npy")
    for g, c, col in zip(d, (-1.5, 1.5), (BLUE, ORANGE)):
        ax[0].hist(g, 90, range=(-3.2, 3.2), density=True, color=col, alpha=0.35)
        pdf = sum(np.exp(-0.5 * ((x - c / 2 - s) / 0.3) ** 2) for s in (-1, 1)) / (2 * 0.3 * np.sqrt(2 * np.pi))
        ax[0].plot(x, pdf, color=col, label=f"last value {c:+.1f}")
    ax[0].set(title="Generated (bars) and true (lines) law", xlabel="next value", ylabel="density", ylim=(0, 1.0))
    ax[0].legend(loc="upper center", ncol=2)
    names = {"v_0.008": ("$v$, $s=0.008$", BLUE, "-"), "x0_0.008": ("$x_0$, $s=0.008$", BLUE, "--"),
             "v_10": ("$v$, $s=10$", ORANGE, "-"), "x0_10": ("$x_0$, $s=10$", ORANGE, "--")}
    for f, (lab, col, ls) in names.items():
        t = pd.read_csv(res / f"score_{f}.csv")
        ax[1].plot(t.sigma, t.relative_score_error, ls, color=col, label=lab, marker="o", ms=3)
    ax[1].set(xscale="log", yscale="log", title="Relative score error", xlabel=r"noise level $\sqrt{1-\bar\alpha_k}$")
    ax[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), handlelength=3)
    save(fig, "toy")


def for_slides(run):
    """Larger single-panel versions of toy and market, readable once projected."""
    with plt.rc_context({"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14, "lines.linewidth": 2.6}):
        fig, ax = plt.subplots(figsize=(5.6, 3.7))
        for f, lab, col, ls, dy in (("x0_0.008", "output $Z_0$", ORANGE, "--", 3.2), ("v_0.008", "output $v$", BLUE, "-", 0.36)):
            t = pd.read_csv(f"results/toy/score_{f}.csv")
            ax.plot(t.sigma, t.relative_score_error, ls, color=col, marker="o", ms=6)
            i = 3
            ax.annotate(lab, (t.sigma[i], t.relative_score_error[i] * dy), color=INK, fontsize=16, ha="center", va="center")
        ax.set(xscale="log", yscale="log", title="Relative error on the score", xlabel="noise level")
        save(fig, "toy_slide")
        mk = run.market("test0")
        fig = plt.figure(figsize=(8.6, 3.6))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        z = np.exp(mk.noisy[np.argsort(mk.v)[int(0.95 * len(mk.v))]]).reshape(N_TAU, N_M)
        m, t = np.meshgrid(M_GRID, TAU_GRID)
        ax.plot_surface(m[2:], t[2:], 100 * z[2:], color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title("One day: 99 volatilities (%)"), ax.view_init(24, -60)
        ax.set_xlabel("strike / index", labelpad=8), ax.set_ylabel("maturity (years)", labelpad=8)
        ax.tick_params(labelsize=10, pad=0), ax.set_xticks([0.6, 1.0, 1.4]), ax.set_yticks([0, 0.5, 1])
        ax = fig.add_subplot(1, 2, 2)
        ax.plot(100 * np.exp(mk.clean[:, 3 * N_M + 5]), color=ORANGE, lw=1.6)
        ax.set(title="One-month volatility (%)", xlabel="trading day")
        fig.tight_layout()
        save(fig, "market_slide")


def market(run):
    """Synthetic market: three surfaces, and simulated spot and volatility."""
    mk = run.market("test0")
    fig = plt.figure(figsize=(6.6, 2.5))
    m, t = np.meshgrid(M_GRID, TAU_GRID)
    order = np.argsort(mk.v)
    for i, (q, name) in enumerate(((0.1, "calm day"), (0.95, "stressed day"))):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        z = np.exp(mk.noisy[order[int(q * len(order))]]).reshape(N_TAU, N_M)
        ax.plot_surface(m[2:], t[2:], z[2:], color=BLUE, edgecolor="white", linewidth=0.3)
        ax.set(xlabel="$K/S$", ylabel=r"$\tau$", title=name)
        ax.view_init(24, -60), ax.tick_params(labelsize=6, pad=-2)
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(100 * np.exp(mk.clean[:, 3 * N_M + 5]), color=ORANGE, lw=1)
    ax.set(title="ATM one-month volatility (%)", xlabel="trading day")
    fig.tight_layout()
    save(fig, "market")


def trajectory(run):
    """Counterpart of Figure 2 of the paper: a generated three-day trajectory."""
    with np.load(run.out / "rollout_base_0.npz") as z:
        x, r, past = z["log_iv"], z["ret"], z["past_log_iv"]
    i = 2 * (len(x) // 8)
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.1), sharey=True)
    ks = [("today (observed)", past[2], None)] + [(f"day {d + 1}", x[i, d], r[i, d]) for d in range(3)]
    for ax, (name, s, ret) in zip(axes, ks):
        iv = 100 * np.exp(s).reshape(N_TAU, N_M)
        for j, c, lab in ((2, "#9cc5f5", "2 weeks"), (4, "#257de0", "2 months"), (8, "#0b3f7d", "1 year")):
            ax.plot(M_GRID, iv[j], color=c, label=lab)
        ax.set(title=name if ret is None else f"{name}, return {100 * ret:+.2f}%", xlabel="$K/S$")
    axes[0].set_ylabel("implied vol (%)")
    axes[0].legend()
    fig.tight_layout()
    save(fig, "trajectory")


def rollout(run):
    """Twenty-day recursive simulation against the true law."""
    with np.load(run.out / "rollout_base_0.npz") as z:
        gen, true = z["log_iv"], z["true_log_iv"]
        rg, rt = z["ret"], z["true_ret"]
    k, days = 3 * N_M + 5, np.arange(1, gen.shape[1] + 1)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    n = len(gen) // 8
    v = lambda a: 100 * np.exp(a.reshape(8, n, *a.shape[1:])[..., k])
    for a, c, lab in ((true, MUTED, "true law"), (gen, BLUE, "AD-Seq-Vol")):
        q = np.quantile(v(a)[4], [0.05, 0.5, 0.95], axis=0)
        ax[0].fill_between(days, q[0], q[2], color=c, alpha=0.18, lw=0)
        ax[0].plot(days, q[1], color=c, label=lab)
    ax[0].set(title="ATM one-month vol (%): median and 90% band", xlabel="days ahead")
    ax[0].legend()
    for a, c, lab in ((rt, MUTED, "true law"), (rg, BLUE, "AD-Seq-Vol")):
        ax[1].plot(days, 100 * a.cumsum(1).std(0), color=c, label=lab)
    ax[1].set(title="Std of cumulative return (%)", xlabel="days ahead")
    fig.tight_layout()
    save(fig, "rollout")


def arbitrage(run):
    """Counterpart of Figure 3 of the paper: frequency of violations above a threshold."""
    a = pd.read_csv(run.out / "arbitrage_samples.csv.gz")
    a["fam"] = a.model.map(family)
    fams = [f for f in ("training", "true-redraw", "pca-var", "base", "ft-physical", "s10") if f in set(a.fam)]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5), sharey=True)
    x = np.r_[0, np.logspace(-7, 0, 120)]
    for ax, col, name in zip(axes, ("l1", "l2", "l3"), ("calendar", "call spread", "butterfly")):
        for f in fams:
            s = np.sort(a.loc[a.fam == f, col].to_numpy())
            y = 1 - np.searchsorted(s, x, side="right") / len(s)
            ax.plot(x, np.where(y > 0, y, np.nan), "--" if f == "true-redraw" else "-", color=COLOR[f], label=LABEL[f])
        ax.set_xscale("symlog", linthresh=1e-7)
        ax.set(yscale="log", title=rf"$\ell_{col[1]}$ ({name})", xlabel="threshold $x$", ylim=(1e-4, 1.3))
        ax.set_xticks([0, 1e-6, 1e-4, 1e-2, 1])
    axes[0].set_ylabel("P(violation > $x$)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1), columnspacing=1)
    fig.tight_layout()
    save(fig, "arbitrage")


def hedging_rows(run, kind="cumulative", m0="all"):
    """Table rows with the seeds of one method averaged. Seed spread is kept apart."""
    t = pd.read_csv(run.out / "hedging.csv")
    t = t[(t.kind == kind) & (t.m0.astype(str) == str(m0))].copy()
    t["fam"], t["rw"] = t.method.map(family), t.method.str.endswith("+rw")
    num = t.select_dtypes("number").columns
    g = t.groupby(["fam", "rw"])
    out = g[num].mean()
    out["seeds"] = g.size()
    for s in ("std", "var1"):
        out[f"{s}_min"], out[f"{s}_max"] = g[s].min(), g[s].max()
    return out


def hedging(run):
    """Counterpart of Table 1 and Figure 4 of the paper: tail losses with intervals."""
    r = hedging_rows(run)
    fams = [f for f in ORDER if (f, False) in r.index and f != "unhedged"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.28 * len(fams) + 1.1), sharey=True)
    y = np.arange(len(fams))[::-1]
    for ax, (s, name) in zip(axes, (("var5", "5% VaR"), ("var1", "1% VaR"))):
        for yi, f in zip(y, fams):
            q = r.loc[(f, False)]
            c = COLOR.get(f, MUTED)
            ax.plot([q[f"{s}_lo"], q[f"{s}_hi"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(q[s], yi, "o", color=c, ms=7, mec="white", mew=1.2)
        ax.set(title=f"{name} of cumulative error (points)", ylim=(-0.6, len(fams) - 0.4))
        ax.set_xlim(left=0), ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL[f] for f in fams])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    fig.tight_layout()
    save(fig, "hedging")


def reweighting(run):
    """Extension: spurious drift and tail loss, before and after reweighting."""
    r = hedging_rows(run)
    fams = [f for f in ("pca-var", "base", "ft-physical", "s10", "oracle") if (f, True) in r.index]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 0.32 * len(fams) + 1.1), sharey=True)
    y = np.arange(len(fams))[::-1]
    for ax, (s, name) in zip(axes, (("defect", "Mean absolute drift of hedges (daily std)"), ("var1", "1% VaR (points)"))):
        for yi, f in zip(y, fams):
            a, b = r.loc[(f, False), s], r.loc[(f, True), s]
            ax.plot([a, b], [yi, yi], color=GRID, lw=3, zorder=1)
            ax.plot(a, yi, "o", color=BLUE, ms=7, label="before" if yi == 0 else None)
            ax.plot(b, yi, "o", color=ORANGE, ms=7, label="after" if yi == 0 else None)
        ax.set(title=name, ylim=(-0.6, len(fams) - 0.4)), ax.set_xlim(left=0), ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL[f] for f in fams])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    save(fig, "reweighting")


def loss(run):
    """Training and validation loss of every pretrained model."""
    files = sorted(run.out.glob("loss_*.csv"))
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    seen = set()
    for f in files:
        t, fam = pd.read_csv(f), family(f.stem.removeprefix("loss_"))
        for col, ls in (("train", ":"), ("val", "-")):
            key = f"{LABEL[fam]}, {'training' if col == 'train' else 'validation'}"
            ax.plot(t.step, t[col], ls, color=COLOR[fam], lw=1.4, label=None if key in seen else key)
            seen.add(key)
    ax.set(xlabel="step", ylabel="noise-prediction error", yscale="log")
    ax.legend()
    save(fig, "loss")


def tables(run):
    """LaTeX tables: hedging (Table 1), distance to the true law, static arbitrage."""
    TAB.mkdir(parents=True, exist_ok=True)
    for kind in ("cumulative", "daily"):
        r, rows = hedging_rows(run, kind), []
        for f in ORDER:
            for rw in (False, True):
                if (f, rw) not in r.index:
                    continue
                q = r.loc[(f, rw)]
                ci = lambda s: f"{q[s]:.2f} {{\\scriptsize[{q[s + '_lo']:.1f}, {q[s + '_hi']:.1f}]}}"  # noqa: B023
                rows.append(" & ".join([LABEL[f] + (" + reweighting" if rw else ""), f"{q['mean']:.2f}", f"{q['median']:.2f}",
                                        ci("std"), ci("var5"), f"{q['var2.5']:.2f}", ci("var1"), f"{q['n_inst']:.1f}"]) + r" \\")
        head = r"Method & Mean & Median & Std & 5\% VaR & 2.5\% VaR & 1\% VaR & Instr. \\"
        body = "\n".join([r"\begin{tabular}{lrrrrrrr}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])
        (TAB / f"hedging_{kind}.tex").write_text(body + "\n")
    t = pd.read_csv(run.out / "law.csv")
    t["fam"] = t.model.map(family)
    g = t.groupby(["fam", "feature"])[["w1", "bias", "sd_ratio"]].mean().unstack()
    feats = {"return": "Return", "atm_1m": "ATM 1m", "atm_1y": "ATM 1y", "skew_1m": "Skew 1m"}
    fams = [f for f in ("true-redraw", "pca-var", "base", "ft-physical", "ft-standardised", "s10") if f in g.index]
    rows = [" & ".join([LABEL[f]] + [f"{g.loc[f, (s, k)]:.2f}" for k in feats for s in ("w1", "sd_ratio")]) + r" \\" for f in fams]
    top = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{v}}}" for v in feats.values()) + r" \\"
    body = [r"\begin{tabular}{l" + "rr" * len(feats) + "}", r"\toprule", top, " & " + " & ".join([r"$W_1$ & sd"] * len(feats)) + r" \\",
            r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (TAB / "law.tex").write_text("\n".join(body) + "\n")
    a = pd.read_csv(run.out / "arbitrage.csv")
    a["fam"] = a.model.map(family)
    g = a.groupby("fam").mean(numeric_only=True)
    fams = [f for f in ("training", *fams) if f in g.index]
    rows = [" & ".join([LABEL[f]] + [f"{100 * g.loc[f, f'frequency_{c}']:.1f}" for c in ("l1", "l2", "l3")]
                       + [f"{1000 * g.loc[f, ['mean_l1', 'mean_l2', 'mean_l3']].sum():.2f}"]) + r" \\" for f in fams]
    body = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Surfaces & $\ell_1$ (\%) & $\ell_2$ (\%) & $\ell_3$ (\%) & mean $L\times10^3$ \\",
            r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (TAB / "arbitrage.tex").write_text("\n".join(body) + "\n")
    print("saved tables")


ALL = {f.__name__: f for f in (toy, for_slides, market, trajectory, rollout, arbitrage, hedging, reweighting, loss, tables)}


def main():
    global FIG, TAB
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=["all", *ALL])
    ap.add_argument("--config", default="configs/full.yaml")
    a = ap.parse_args()
    run = Run(a.config)
    if run.name != "full":  # a trial run must never overwrite the figures of the report
        FIG, TAB = Path(f"runs/{run.name}/figures"), Path(f"runs/{run.name}/tables")
    for name in ALL if a.name == "all" else [a.name]:
        ALL[name](run)


if __name__ == "__main__":
    main()
