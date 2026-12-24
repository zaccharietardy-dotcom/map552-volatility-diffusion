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
    "unhedged": "Unhedged", "delta": "Delta", "delta-vega": "Delta-vega", "pca-var": "Gaussian scenarios",
    "historical": "Historical moves", "moves": "Diffusion, moves",
    "moves-ft-physical": "Moves, fine-tuned", "moves-ft-standardised": "Moves, fine-tuned (std. reward)",
    "oracle": "True law (grid)", "oracle-exact": "True law (exact)", "base": "Diffusion, levels",
    "s10": "Levels, $s=10$", "authors": "Levels, authors' settings", "ft-physical": "Levels, fine-tuned", "ft-standardised": "Levels, fine-tuned (std. reward)",
    "training": "Training data", "true-redraw": "True law (second sample)",
}
ORDER = ["unhedged", "delta", "delta-vega", "historical", "pca-var", "base", "moves", "ft-physical", "ft-standardised", "moves-ft-physical", "moves-ft-standardised", "s10", "authors", "oracle", "oracle-exact"]
COLOR = {"training": MUTED, "true-redraw": MUTED, "pca-var": YELLOW, "historical": GREEN, "base": BLUE, "moves": MAGENTA, "s10": VIOLET,
         "ft-physical": ORANGE, "ft-standardised": AQUA, "moves-ft-physical": RED, "authors": "#8a5a2b", "moves-ft-standardised": INK}
FIG, TAB = Path("report/figures"), Path("report/tables")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def family(tag: str) -> str:
    """base_0 -> base, base_0_ft-physical -> ft-physical, base_1+a0+rw -> base, oracle_2 -> oracle.

    moves_0_ft-physical -> moves-ft-physical.
    """
    t = tag.split("+")[0]
    variant, *_, last = t.split("_") if "_" in t else (t, t)
    if "_ft-" not in t:
        return variant
    return last if variant == "base" else f"{variant}-{last}"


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
    names = {"v_0.008": ("$v$, $s=0.008$", BLUE, "-"), "x0_0.008": ("$Z_0$, $s=0.008$", BLUE, "--"),
             "v_10": ("$v$, $s=10$", ORANGE, "-"), "x0_10": ("$Z_0$, $s=10$", ORANGE, "--")}
    for f, (lab, col, ls) in names.items():
        t = pd.read_csv(res / f"score_{f}.csv")
        ax[1].plot(t.sigma, t.relative_score_error, ls, color=col, label=lab, marker="o", ms=3)
    ax[1].set(xscale="log", yscale="log", title="Relative score error", xlabel=r"noise level $\beta$")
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
    with np.load(run.out / f"rollout_{run.cfg['main']}_0.npz") as z:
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
    main = run.cfg["main"]
    with np.load(run.out / f"rollout_{main}_0.npz") as z:
        gen, true = z["log_iv"], z["true_log_iv"]
        rg, rt = z["ret"], z["true_ret"]
    k, days = 3 * N_M + 5, np.arange(1, gen.shape[1] + 1)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    n = len(gen) // 8
    v = lambda a: 100 * np.exp(a.reshape(8, n, *a.shape[1:])[..., k])
    for a, c, lab in ((true, MUTED, "true law"), (gen, COLOR[main], LABEL[main])):
        q = np.quantile(v(a)[4], [0.05, 0.5, 0.95], axis=0)
        ax[0].fill_between(days, q[0], q[2], color=c, alpha=0.18, lw=0)
        ax[0].plot(days, q[1], color=c, label=lab)
    ax[0].set(title="ATM one-month vol (%): median and 90% band", xlabel="days ahead")
    ax[0].legend()
    for a, c, lab in ((rt, MUTED, "true law"), (rg, COLOR[main], LABEL[main])):
        ax[1].plot(days, 100 * a.cumsum(1).std(0), color=c, label=lab)
    ax[1].set(title="Std of cumulative return (%)", xlabel="days ahead")
    fig.tight_layout()
    save(fig, "rollout")


def arbitrage(run):
    """Counterpart of Figure 3 of the paper: frequency of violations above a threshold."""
    a = pd.read_csv(run.out / "arbitrage_samples.csv.gz")
    a["fam"] = a.model.map(family)
    fams = [f for f in ("training", "true-redraw", "pca-var", "base", "moves", "ft-physical", "moves-ft-physical", "s10") if f in set(a.fam)]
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
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), columnspacing=1.5)
    fig.tight_layout()
    save(fig, "arbitrage")


def hedging_rows(run, kind="worst", m0="all"):
    """Rows of hedging.csv for one error definition. One row per method and seed."""
    t = pd.read_csv(run.out / "hedging.csv")
    t = t[(t.kind == kind) & (t.m0.astype(str) == str(m0))].copy()
    t["fam"] = t.method.map(family)
    t["option"] = t.method.map(lambda m: "+".join(m.split("+")[1:]))
    return t


def dots(ax, y, rows, col, color):
    """One dot and one 95% interval per seed, side by side."""
    n = len(rows)
    for k, (_, q) in enumerate(rows.iterrows()):
        yk = y + 0.2 * (n - 1) / 2 - 0.2 * k
        ax.plot([q[f"{col}_lo"], q[f"{col}_hi"]], [yk, yk], color=color, lw=1.6, alpha=0.55, solid_capstyle="round")
        ax.plot(q[col], yk, "o", color=color, ms=5, mec="white", mew=0.8)


def hedging(run):
    """Counterpart of Table 1 of the paper: our main loss, and the paper's own statistic."""
    w, c = hedging_rows(run), hedging_rows(run, "cumulative")
    fams = [f for f in ORDER if f != "unhedged" and f in set(w[w.option == ""].fam)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.33 * len(fams) + 1.0), sharey=True)
    for ax, t, col, name in ((axes[0], w, "q95", "Worst-side loss, exceeded in 5% of cases"),
                             (axes[1], c, "var1", "1% VaR of the authors' code")):
        for y, f in enumerate(reversed(fams)):
            dots(ax, y, t[(t.fam == f) & (t.option == "")], col, COLOR.get(f, MUTED))
        ax.set(title=name, ylim=(-0.6, len(fams) - 0.4)), ax.set_xlim(left=0), ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(fams)), [LABEL[f] for f in reversed(fams)])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    fig.supxlabel("points, index at 3000", fontsize=9)
    fig.tight_layout()
    save(fig, "hedging")


def reweighting(run):
    """Extension: hedges with and without the constant A, before and after reweighting."""
    t = hedging_rows(run)
    kinds = [("", "free $A$", BLUE), ("rw", "free $A$, reweighted", AQUA), ("a0", "$A=0$", ORANGE), ("a0+rw", "$A=0$, reweighted", VIOLET)]
    fams = [f for f in ORDER if f in set(t[t.option == "a0"].fam)]
    fig, ax = plt.subplots(figsize=(5.4, 0.75 * len(fams) + 0.9))
    for y, f in enumerate(reversed(fams)):
        for k, (o, lab, col) in enumerate(kinds):
            rows = t[(t.fam == f) & (t.option == o)]
            yk = y + 0.3 - 0.2 * k
            for i, (_, q) in enumerate(rows.iterrows()):  # one line per run
                yi = yk + 0.055 * ((len(rows) - 1) / 2 - i)
                ax.plot([q.q95_lo, q.q95_hi], [yi, yi], color=col, lw=1.2, alpha=0.4, solid_capstyle="round")
                ax.plot(q.q95, yi, "o", color=col, ms=3.5, mec="white", mew=0.5, label=lab if y == i == 0 else None)
    ax.set_yticks(range(len(fams)), [LABEL[f] for f in reversed(fams)])
    ax.tick_params(axis="y", labelcolor=INK, length=0), ax.grid(axis="y", visible=False)
    ax.set(title="Worst-side loss, 95% quantile (points)", ylim=(-0.6, len(fams) - 0.4)), ax.set_xlim(left=0)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "reweighting")


def law(run):
    """Distance to the true law of tomorrow, in units of the sampling floor. One dot per seed."""
    t = pd.read_csv(run.out / "law.csv")
    g = t.groupby(["model", "feature"]).w1.mean().unstack()
    g = (g / g.loc["true-redraw"]).drop("true-redraw")
    g["fam"] = g.index.map(family)
    fams, top = [f for f in ORDER if f in set(g.fam)], g[["return", "atm_1m", "skew_1m"]].to_numpy().max()
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 0.27 * len(fams) + 1.0), sharey=True, sharex=True)
    for ax, (f, name) in zip(axes, (("return", "Return"), ("atm_1m", "One-month volatility"), ("skew_1m", "One-month skew"))):
        ax.axvspan(0.5, 1.5, color=GRID, alpha=0.6, lw=0), ax.axvline(1, color=MUTED, lw=1)
        for y, m in enumerate(reversed(fams)):
            x = g.loc[g.fam == m, f]
            ax.plot(x, [y] * len(x), "o", color=COLOR.get(m, MUTED), ms=6, mec="white", mew=0.8)
        ax.set(title=name, ylim=(-0.6, len(fams) - 0.4), xscale="log", xlim=(0.7, max(5, 1.3 * top))), ax.grid(axis="y", visible=False)
        ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100) if t < 1.3 * max(5, top)]), ax.xaxis.set_major_formatter("{x:g}"), ax.minorticks_off()
    axes[0].set_yticks(range(len(fams)), [LABEL[f] for f in reversed(fams)])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    axes[1].set_xlabel("distance to the true law / distance between two samples of the true law (log scale)")
    fig.tight_layout()
    save(fig, "law")

    # Shorter version for the slides, with the frequency of butterfly violations.
    fams = [f for f in ("historical", "pca-var", "base", "moves") if f in fams]
    a = pd.read_csv(run.out / "arbitrage.csv").set_index("model").frequency_l3 * 100
    fig, axes = plt.subplots(1, 4, figsize=(8.2, 2.3), sharey=True)
    for ax, (f, name) in zip(axes, (("return", "Return"), ("atm_1m", "One-month volatility"), ("skew_1m", "One-month skew"))):
        ax.axvspan(0, 1.5, color=GRID, alpha=0.8, lw=0)
        for y, m in enumerate(reversed(fams)):
            x = g.loc[g.fam == m, f]
            ax.plot(x, [y] * len(x), "o", color=COLOR[m], ms=8, mec="white", mew=0.8)
        ax.set(title=name, ylim=(-0.6, len(fams) - 0.4), xlim=(0, 9), xticks=(1, 3, 5, 7, 9)), ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("distance to the true law (1 = two true samples)")
    for y, m in enumerate(reversed(fams)):
        x = a[a.index.map(family) == m].mean()
        axes[3].barh(y, x, height=0.5, color=COLOR[m]), axes[3].text(x + 2, y, f"{x:.0f}", va="center")
    axes[3].axvline(a["true-redraw"], color=MUTED, lw=1.2, ls="--")
    axes[3].set(title="Convexity violated", xlim=(0, 100), xlabel="% of surfaces (dashed: true law)"), axes[3].grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(fams)), [LABEL[f] for f in reversed(fams)])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    fig.tight_layout()
    save(fig, "law_slide")


def drift(run):
    """Controls with the true law: a known drift of the index, and the cost of A = 0 with and without quote noise."""
    t = pd.read_csv(run.out / "drift.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.7), width_ratios=(1.8, 1))
    styles = (("free A", "free $A$", BLUE), ("+rw", "free $A$, reweighted", AQUA), ("+a0", "$A=0$", ORANGE), ("+a0+rw", "$A=0$, reweighted", VIOLET))
    for i, (option, lab, col) in enumerate(styles):
        g = t[(t.quotes == "noisy") & (t.option == option)]
        x = g.drift + 0.022 * (i - 1.5)
        ax.vlines(x, g.q95_lo, g.q95_hi, color=col, lw=1.4, alpha=0.4)
        ax.plot(x, g.q95, "o-", color=col, lw=1.6, ms=4.5, mec="white", mew=0.6, label=lab)
    ax.set(xlabel="drift added to the index (daily standard deviations)", xticks=sorted(set(t.drift)), title="Worst-side loss, exceeded in 5% of cases (points)")
    ax.set_ylim(top=5.6), ax.legend(ncol=2, loc="upper left")
    for x, quotes in enumerate(("noisy", "clean")):
        q = t[(t.quotes == quotes) & (t.drift == 0) & (t.option == "+a0")].iloc[0]
        bx.vlines(x, q.vs_free_A_lo, q.vs_free_A_hi, color=ORANGE, lw=1.6, alpha=0.5)
        bx.plot(x, q.vs_free_A, "o", color=ORANGE, ms=6, mec="white", mew=0.6)
    bx.axhline(0, color=MUTED, lw=1)
    bx.set(xlim=(-0.6, 1.6), xticks=(0, 1), xticklabels=("noisy quotes", "clean quotes"), title="Cost of $A=0$, no drift (points)")
    bx.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "drift")


def sweep(run):
    """Overfitting and choice of the setting, on the validation path."""
    c, t = pd.read_csv(run.out / "sweep_curves.csv"), pd.read_csv(run.out / "sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 0.8]})
    for name, col in (("levels, dropout 0.1, 18000 steps", ORANGE), ("levels, dropout 0.3", BLUE)):
        q = c[c.trial == name]
        ax[0].plot(q.step, q.train, ":", color=col), ax[0].plot(q.step, q.val, "-", color=col, label=name)
    lo = c[c.step >= 1000][["train", "val"]].to_numpy()
    ax[0].set(title="Loss: validation (line), training (dots)", xlabel="step", ylim=(0.97 * lo.min(), 1.05 * lo.max()))
    ax[0].legend(loc="upper right")
    t = t.sort_values("crps_ratio", ascending=False)
    ax[1].plot(t.crps_ratio, range(len(t)), "o", color=BLUE, ms=6), ax[1].axvline(1, color=MUTED, lw=1)
    ax[1].set_yticks(range(len(t)), t.trial), ax[1].tick_params(axis="y", labelcolor=INK, length=0)
    ax[1].set(title="CRPS / CRPS of Gaussian scenarios"), ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "sweep")


def loss(run):
    """Training and validation loss of every pretrained model."""
    files = sorted(run.out.glob("loss_*.csv"))
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    seen = set()
    for f in files:
        t, fam = pd.read_csv(f), family(f.stem.removeprefix("loss_"))
        for col, ls in (("train", ":"), ("val", "-")):
            key = f"{LABEL[fam]}, {'training' if col == 'train' else 'validation'}"
            ax.plot(t.step, t[col], ls, color=COLOR[fam], lw=1.4, label=None if key in seen else key)
            seen.add(key)
    ax.set(xlabel="step", ylabel="noise-prediction error", yscale="log")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "loss")


def tables(run):
    """LaTeX tables: hedging (Table 1), distance to the true law, static arbitrage."""
    TAB.mkdir(parents=True, exist_ok=True)
    w, c, rows = hedging_rows(run), hedging_rows(run, "cumulative"), []

    def cell(t, col):
        """Mean over the runs, then the 95% interval. With several runs: from the lowest to the highest bound."""
        return f"{t[col].mean():.2f} & {{\\scriptsize {t[f'{col}_lo'].min():.1f} to {t[f'{col}_hi'].max():.1f}}}"

    for f in ORDER:
        a, b = (t[(t.fam == f) & (t.option == "")] for t in (w, c))
        if len(a):
            rows.append(" & ".join([LABEL[f], str(len(a)), cell(a, "q95"), cell(a, "q99"), cell(b, "var5"), cell(b, "var1"),
                                    f"{b['std'].mean():.1f}", f"{a.fees.mean():.2f}"]) + r" \\")
    head = (r" & & \multicolumn{4}{c}{Worst-side loss} & \multicolumn{4}{c}{VaR, authors' code} & & \\" + "\n"
            r"Method & Runs & \multicolumn{2}{c}{95\%} & \multicolumn{2}{c}{99\%} & \multicolumn{2}{c}{5\%} & \multicolumn{2}{c}{1\%} & Std & Costs \\")
    body = [r"\begin{tabular}{lrrlrlrlrlrr}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (TAB / "hedging.tex").write_text("\n".join(body) + "\n")
    t = pd.read_csv(run.out / "law.csv")
    t["fam"] = t.model.map(family)
    g = t.groupby(["fam", "feature"])[["w1", "abs_bias", "sd_ratio"]].mean().unstack()
    feats = {"return": "Return", "atm_1m": "ATM 1m", "atm_1y": "ATM 1y", "skew_1m": "Skew 1m"}
    fams = [f for f in ("true-redraw", "historical", "pca-var", "base", "moves", "ft-physical", "ft-standardised", "moves-ft-physical", "moves-ft-standardised", "s10", "authors") if f in g.index]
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


ALL = {f.__name__: f for f in (toy, for_slides, market, trajectory, rollout, law, arbitrage, hedging, reweighting, drift, sweep, loss, tables)}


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
        try:
            ALL[name](run)
        except FileNotFoundError as e:
            raise SystemExit(f"Figure '{name}' needs {e.filename}, which does not exist. Run the experiments first (make full, or make data).") from None


if __name__ == "__main__":
    main()
