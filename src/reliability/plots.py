"""All figures. Each function takes data/results and writes one PNG to results/figures/."""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

BLUE, RED, GREY, DARK = "#1f5a96", "#c8423b", "#9aa5b1", "#1d2733"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "font.family": "DejaVu Sans",
})


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)
    return name


def failure_modes(modes: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    m = modes.sort_values("count")
    ax.barh(m["mode"], m["count"], color=BLUE)
    for y, (c, s) in enumerate(zip(m["count"], m["share_of_failures_pct"])):
        ax.text(c + 1.5, y, f"{c}  ({s:.0f}%)", va="center", fontsize=8.5)
    ax.set_xlabel("Number of failures (one failure can have more than one mode)")
    ax.set_title("Failure modes")
    ax.set_xlim(0, m["count"].max() * 1.25)
    return _save(fig, "01_failure_modes.png")


def failure_rate_by_type(ci: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    d = ci.loc[C.TYPE_ORDER]
    x = np.arange(len(d))
    err = np.vstack([d["p_hat"] - d["wilson_low"], d["wilson_high"] - d["p_hat"]]) * 100
    ax.bar(x, d["p_hat"] * 100, color=[RED, BLUE, BLUE], alpha=0.85, width=0.55)
    ax.errorbar(x, d["p_hat"] * 100, yerr=err, fmt="none", ecolor=DARK, capsize=5, lw=1.2)
    ax.axhline(ci.loc["All", "p_hat"] * 100, color=GREY, ls="--", lw=1, label="Overall rate")
    ax.set_xticks(x, ["L (low)", "M (medium)", "H (high)"])
    ax.set_ylabel("Failure rate (%)")
    ax.set_title("Failure rate by product quality, 95% Wilson CI")
    ax.legend(frameon=False)
    return _save(fig, "02_failure_rate_by_type.png")


def distributions_by_failure(df: pd.DataFrame):
    vars_ = C.SENSORS + C.DERIVED
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    for ax, v in zip(axes.flat, vars_):
        ok, fail = df.loc[df["failure"] == 0, v], df.loc[df["failure"] == 1, v]
        bins = np.histogram_bin_edges(df[v], bins=40)
        ax.hist(ok, bins=bins, density=True, color=GREY, alpha=0.7, label="No failure")
        ax.hist(fail, bins=bins, density=True, color=RED, alpha=0.6, label="Failure")
        ax.set_title(C.LABELS[v], fontsize=9.5)
        ax.set_yticks([])
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Operating conditions: failed vs. non-failed operations (density)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "03_distributions_by_failure.png")


def operating_envelope(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ok, fail = df[df["failure"] == 0], df[df["failure"] == 1]
    ax.scatter(ok["rpm"], ok["torque_nm"], s=3, color=GREY, alpha=0.35, label="No failure")
    ax.scatter(fail["rpm"], fail["torque_nm"], s=10, color=RED, alpha=0.8, label="Failure")
    rpm = np.linspace(df["rpm"].min(), df["rpm"].max(), 300)
    for p, lab in [(3500, "3,500 W"), (9000, "9,000 W")]:
        ax.plot(rpm, p * 60 / (2 * np.pi * rpm), color=DARK, ls="--", lw=1)
        ax.text(rpm[-1], p * 60 / (2 * np.pi * rpm[-1]), f" {lab}", fontsize=8, va="center")
    ax.set_ylim(0, df["torque_nm"].max() * 1.05)
    ax.set_xlabel(C.LABELS["rpm"]); ax.set_ylabel(C.LABELS["torque_nm"])
    ax.set_title("Operating envelope with constant-power curves")
    ax.legend(frameon=False, markerscale=2)
    return _save(fig, "04_operating_envelope.png")


def risk_heatmap(grid: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(grid.to_numpy() * 100, cmap="Reds", origin="lower", aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j] * 100
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 15 else DARK)
    ax.set_xticks(range(grid.shape[1]), [f"{max(iv.left, 0):.0f}–{iv.right:.0f}" for iv in grid.columns], rotation=30)
    ax.set_yticks(range(grid.shape[0]), [f"{max(iv.left, 0):.1f}–{iv.right:.1f}" for iv in grid.index])
    ax.set_xlabel("Tool wear quintile (min)"); ax.set_ylabel("Torque quintile (N·m)")
    ax.set_title("Conditional failure probability P(F | torque, wear), %")
    fig.colorbar(im, ax=ax, shrink=0.85, label="%")
    return _save(fig, "05_conditional_risk_heatmap.png")


def batch_counts(table: pd.DataFrame, summary: dict):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    t = table[table["k_failures"] <= max(18, summary["max_block_failures"])]
    ax.bar(t["k_failures"], t["observed_blocks"], color=BLUE, alpha=0.75, label="Observed blocks")
    ax.plot(t["k_failures"], t["binomial_expected"], "o-", color=RED, ms=4, lw=1.3,
            label=f"Binomial(n={summary['block_size']}, p={summary['p_hat']:.4f})")
    ax.plot(t["k_failures"], t["poisson_expected"], "s--", color=DARK, ms=3, lw=1,
            label=f"Poisson(λ={summary['binomial_mean']:.2f})")
    ax.set_xlabel(f"Failures per block of {summary['block_size']} consecutive UDI-ordered operations")
    ax.set_ylabel("Number of blocks")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(f"Observed var = {summary['variance_ratio_binomial']:.2f}× binomial var; "
                 f"GOF p = {summary['gof_p']:.1e}")
    ax.legend(frameon=False)
    return _save(fig, "06_binomial_poisson_blocks.png")


def qq_plots(df: pd.DataFrame, cols=("air_temp_k", "process_temp_k", "rpm", "torque_nm")):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    rng = np.random.default_rng(C.RANDOM_STATE)
    for ax, c in zip(axes, cols):
        x = rng.choice(df[c].to_numpy(float), 1000, replace=False)
        (osm, osr), (slope, inter, _) = stats.probplot(x, dist="norm")
        ax.scatter(osm, osr, s=4, color=BLUE, alpha=0.6)
        ax.plot(osm, slope * osm + inter, color=RED, lw=1.2)
        ax.set_title(C.LABELS[c], fontsize=9.5)
        ax.set_xlabel("Theoretical normal quantile")
    axes[0].set_ylabel("Sample quantile")
    fig.suptitle("Normal Q-Q plots (random subsample of 1,000)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "07_normal_qq.png")


def clt(df: pd.DataFrame, means: np.ndarray, info: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    axes[0].hist(df[info["variable"]], bins=50, color=GREY, density=True)
    axes[0].set_title(f"Population: rpm (skewness = {info['population_skew']:.2f})")
    axes[0].set_xlabel(C.LABELS["rpm"]); axes[0].set_yticks([])
    axes[1].hist(means, bins=50, color=BLUE, density=True, alpha=0.8)
    xs = np.linspace(means.min(), means.max(), 300)
    axes[1].plot(xs, stats.norm.pdf(xs, info["population_mean"], info["theoretical_se"]),
                 color=RED, lw=1.5, label="N(μ, σ/√n) from the CLT")
    axes[1].set_title(f"Sampling distribution of x̄, n = {info['n']} ({info['reps']:,} samples)")
    axes[1].set_xlabel("Sample mean rpm"); axes[1].set_yticks([])
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return _save(fig, "08_clt_demo.png")


def effect_sizes(comp: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    d = comp.sort_values("cohens_d")
    colors = [RED if s else GREY for s in d["significant"]]
    ax.barh([C.LABELS[v] for v in d.index], d["cohens_d"], color=colors)
    ax.axvline(0, color=DARK, lw=0.8)
    for x in (-0.5, 0.5):
        ax.axvline(x, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel("Cohen's d (failed − non-failed) / pooled SD")
    ax.set_title("Effect size by variable (red = Welch test significant after Bonferroni)", fontsize=10)
    return _save(fig, "09_effect_sizes.png")


def regression(df: pd.DataFrame, reg: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].scatter(df["rpm"], df["torque_nm"], s=2, color=GREY, alpha=0.4)
    xs = np.linspace(df["rpm"].min(), df["rpm"].max(), 100)
    axes[0].plot(xs, reg["intercept"] + reg["slope"] * xs, color=RED, lw=1.6,
                 label=f"ŷ = {reg['intercept']:.1f} {reg['slope']:+.4f}x  (R² = {reg['r2']:.3f})")
    axes[0].set_xlabel(C.LABELS["rpm"]); axes[0].set_ylabel(C.LABELS["torque_nm"])
    axes[0].set_title("Simple linear regression: torque on speed")
    axes[0].legend(frameon=False)
    axes[1].scatter(reg["_fitted"], reg["_resid"], s=2, color=BLUE, alpha=0.35)
    axes[1].axhline(0, color=RED, lw=1)
    axes[1].set_xlabel("Fitted torque (N·m)"); axes[1].set_ylabel("Residual (N·m)")
    axes[1].set_title("Residuals vs. fitted (curvature means the relation is nonlinear)")
    fig.tight_layout()
    return _save(fig, "10_regression_torque_rpm.png")


def odds_ratios(table: pd.DataFrame, model: str = "B_physics"):
    t = table[table["model"] == model].iloc[::-1]
    names = {"temp_diff_k": "ΔT (process − air)", "rpm": "Rotational speed", "power_w": "Power",
             "power_sq": "Power² (deviation from mean)", "strain_min_nm": "Wear × torque",
             "type_M": "Type M vs L", "type_H": "Type H vs L"}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    y = np.arange(len(t))
    ax.errorbar(t["odds_ratio"], y, xerr=[t["odds_ratio"] - t["or_ci_low"], t["or_ci_high"] - t["odds_ratio"]],
                fmt="o", color=BLUE, ecolor=DARK, capsize=3)
    ax.axvline(1, color=RED, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, [names.get(i, i) for i in t.index])
    ax.set_xlabel("Odds ratio per 1 SD (log scale), 95% CI")
    ax.set_title("Logistic regression (physics features)")
    return _save(fig, "11_odds_ratios.png")


def model_curves(curves: dict, metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    colors = [GREY, BLUE, RED]
    for (name, c), col in zip(curves.items(), colors):
        m = metrics[name]
        axes[0].plot(c["fpr"], c["tpr"], color=col, lw=1.6, label=f"{name} (AUC {m['roc_auc']:.3f})")
        axes[1].plot(c["recall"], c["precision"], color=col, lw=1.6, label=f"{name} (AP {m['avg_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color=DARK, lw=0.8)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (test set)")
    axes[1].axhline(metrics["_meta"]["baseline_ap"], ls=":", color=DARK, lw=0.8, label="No-skill baseline")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve (test set)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, "12_model_curves.png")


def correlation_heatmap(corr: pd.DataFrame):
    labels = [C.LABELS.get(c, "Machine failure") for c in corr.columns]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iat[i, j]) > 0.6 else DARK)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title("Pearson correlation matrix")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, "13_correlation_matrix.png")
