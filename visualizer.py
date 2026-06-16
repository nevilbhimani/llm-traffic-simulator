"""
visualizer.py
-------------
All plots for the LLM serving simulator.

Plots produced
--------------
    1. Token count distributions (input & output) with fitted log-normal overlay
    2. Inter-arrival time distribution with exponential fit overlay
    3. Throughput–P99 latency curves (one line per batch size)
       with knee-points marked and SLO line
    4. K-means cluster scatter (throughput vs P99, coloured by regime)
    5. K-means elbow curve
    6. Little's Law validation scatter (predicted L vs measured L)
    7. Utilisation heatmap over (arrival_rate × batch_size) grid

All figures are saved to a given output directory and also returned
so the caller can call plt.show() if running interactively.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

from analysis import KmeansResult, KneePoint

matplotlib.rcParams.update({
    "font.family": "monospace",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "figure.dpi":        120,
})

# Colour palette — intentionally minimal
_C = {
    "underloaded":     "#4C8BE2",
    "near-saturation": "#F5A623",
    "collapsed":       "#D0021B",
    "neutral":         "#7B8794",
    "slo":             "#D0021B",
    "fit":             "#2ECC71",
    "diagonal":        "#AAAAAA",
}
_BATCH_COLOURS = ["#4C8BE2", "#F5A623", "#2ECC71", "#9B59B6", "#E74C3C"]


# ---------------------------------------------------------------------------
# 1. Token distribution plots
# ---------------------------------------------------------------------------

def plot_token_distributions(input_tokens: np.ndarray,
                             output_tokens: np.ndarray,
                             output_dir: str = ".") -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, data, label, color in zip(
        axes,
        [input_tokens, output_tokens],
        ["Input tokens (ContextTokens)", "Output tokens (GeneratedTokens)"],
        ["#4C8BE2", "#F5A623"],
    ):
        # Histogram — log-scale x axis to show the heavy tail clearly
        ax.hist(data, bins=80, color=color, alpha=0.65, density=True,
                label="empirical")

        # Fitted log-normal overlay
        sigma, loc, scale = stats.lognorm.fit(data, floc=0)
        x = np.linspace(data.min(), np.percentile(data, 99), 300)
        ax.plot(x, stats.lognorm.pdf(x, sigma, loc, scale),
                color=_C["fit"], lw=2, label=f"log-normal fit  σ={sigma:.2f}")

        ax.set_xlabel(label)
        ax.set_ylabel("density")
        ax.set_title(label.split("(")[0].strip())
        ax.legend(fontsize=8)
        ax.set_xlim(left=0)

    fig.suptitle("Token count distributions with log-normal fits", fontsize=11)
    fig.tight_layout()
    _save(fig, output_dir, "01_token_distributions.png")
    return fig


# ---------------------------------------------------------------------------
# 2. Inter-arrival distribution
# ---------------------------------------------------------------------------

def plot_interarrival_distribution(timestamps_s: np.ndarray,
                                   output_dir: str = ".") -> plt.Figure:
    inter = np.diff(np.sort(timestamps_s))
    inter = inter[inter > 0]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(inter, bins=60, density=True, color="#4C8BE2", alpha=0.65,
            label="empirical")

    # Exponential fit
    loc, scale = stats.expon.fit(inter, floc=0)
    x = np.linspace(0, np.percentile(inter, 99), 300)
    ax.plot(x, stats.expon.pdf(x, loc, scale), color=_C["fit"], lw=2,
            label=f"exponential fit  λ={1/scale:.2f} req/s")

    empirical_cv = inter.std() / inter.mean()
    ax.set_title(f"Inter-arrival times  (CV={empirical_cv:.2f}, "
                 f"Poisson CV=1.00)")
    ax.set_xlabel("inter-arrival time (s)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    fig.tight_layout()
    _save(fig, output_dir, "02_interarrival_distribution.png")
    return fig


# ---------------------------------------------------------------------------
# 3. Throughput–P99 curves with knee-points
# ---------------------------------------------------------------------------

def plot_throughput_latency(df: pd.DataFrame,
                            knee_points: dict[int, KneePoint],
                            slo_ms: float = 200.0,
                            output_dir: str = ".") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5))

    batch_sizes = sorted(df["batch_size"].unique())

    for i, bs in enumerate(batch_sizes):
        grp = df[df["batch_size"] == bs].sort_values("throughput_rps")
        color = _BATCH_COLOURS[i % len(_BATCH_COLOURS)]

        ax.plot(grp["throughput_rps"], grp["p99_ttft"] * 1000,
                color=color, lw=2, label=f"batch_size={bs}")
        ax.plot(grp["throughput_rps"], grp["p50_ttft"] * 1000,
                color=color, lw=1, linestyle="--", alpha=0.5)

        # Mark knee-point
        if bs in knee_points:
            kp = knee_points[bs]
            ax.scatter(kp.throughput_rps, kp.p99_ttft_ms,
                       color=color, s=80, zorder=5, marker="x", linewidths=2)

    # SLO line
    ax.axhline(slo_ms, color=_C["slo"], linestyle=":", lw=1.5,
               label=f"P99 SLO = {slo_ms:.0f} ms")

    ax.set_xlabel("throughput (req/s)")
    ax.set_ylabel("latency (ms)")
    ax.set_title("Throughput–Latency curves\n"
                 "solid=P99  dashed=P50  ✕=knee-point")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    _save(fig, output_dir, "03_throughput_latency.png")
    return fig


# ---------------------------------------------------------------------------
# 4. K-means cluster scatter
# ---------------------------------------------------------------------------

def plot_kmeans_clusters(df: pd.DataFrame,
                         km: KmeansResult,
                         output_dir: str = ".") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))

    regime_colour = {
        "underloaded":     _C["underloaded"],
        "near-saturation": _C["near-saturation"],
        "collapsed":       _C["collapsed"],
    }

    for cluster_id in range(km.k):
        mask = km.labels == cluster_id
        name = km.regime_names.get(cluster_id, f"cluster {cluster_id}")
        color = regime_colour.get(name, _C["neutral"])

        ax.scatter(
            df.loc[mask, "throughput_rps"],
            df.loc[mask, "p99_ttft"] * 1000,
            color=color, alpha=0.8, s=50, label=name,
        )

    ax.set_xlabel("throughput (req/s)")
    ax.set_ylabel("P99 TTFT (ms)")
    ax.set_title(f"K-means clustering of latency profiles  (k={km.k})")
    ax.legend(fontsize=9)

    fig.tight_layout()
    _save(fig, output_dir, "04_kmeans_clusters.png")
    return fig


# ---------------------------------------------------------------------------
# 5. Elbow curve
# ---------------------------------------------------------------------------

def plot_elbow_curve(inertia_curve: dict[int, float],
                     output_dir: str = ".") -> plt.Figure:
    ks = sorted(inertia_curve.keys())
    inertias = [inertia_curve[k] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, inertias, marker="o", color="#4C8BE2", lw=2)
    ax.set_xlabel("number of clusters k")
    ax.set_ylabel("inertia (within-cluster SS)")
    ax.set_title("K-means elbow curve")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.tight_layout()
    _save(fig, output_dir, "05_elbow_curve.png")
    return fig


# ---------------------------------------------------------------------------
# 6. Little's Law validation
# ---------------------------------------------------------------------------

def plot_littles_law(df: pd.DataFrame, output_dir: str = ".") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 6))

    ok  = df[df["littles_ok"]]
    bad = df[~df["littles_ok"]]

    ax.scatter(ok["littles_measured_L"],  ok["littles_predicted_L"],
               color=_C["underloaded"], alpha=0.7, s=40, label="within 10%")
    if len(bad):
        ax.scatter(bad["littles_measured_L"], bad["littles_predicted_L"],
                   color=_C["collapsed"], alpha=0.9, s=60, marker="x",
                   linewidths=2, label="> 10% error")

    # Perfect-fit diagonal
    lim = max(df["littles_measured_L"].max(), df["littles_predicted_L"].max())
    ax.plot([0, lim], [0, lim], color=_C["diagonal"], lw=1, linestyle="--",
            label="L = λW  (ideal)")

    ax.set_xlabel("L measured  (direct overlap count)")
    ax.set_ylabel("L predicted  (λ × W)")
    ax.set_title("Little's Law validation\n"
                 "Points on the diagonal confirm L = λW")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()
    _save(fig, output_dir, "06_littles_law.png")
    return fig


# ---------------------------------------------------------------------------
# 7. Utilisation heatmap
# ---------------------------------------------------------------------------

def plot_utilization_heatmap(df: pd.DataFrame,
                             output_dir: str = ".") -> plt.Figure:
    pivot = df.pivot_table(
        index="batch_size", columns="arrival_rate",
        values="utilization", aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                   vmin=0, vmax=1)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.0f}" for v in pivot.columns], fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("arrival rate (req/s)")
    ax.set_ylabel("batch size")
    ax.set_title("GPU utilisation  (red = overloaded, green = headroom)")

    plt.colorbar(im, ax=ax, label="utilisation", shrink=0.8)

    # Annotate each cell with the utilisation value
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color="black")

    fig.tight_layout()
    _save(fig, output_dir, "07_utilization_heatmap.png")
    return fig


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, output_dir: str, filename: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight")
    print(f"[plot] saved → {path}")
