"""The 6 figures the characterization study reports. Each function takes already-computed data
and a path to save to — no data assembly happens in here."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_layer_ratio_heatmap(
    heatmap: dict[int, dict[float, float]], layers: list[int], ratios: tuple[float, ...], out_path: str
) -> None:
    """Figure 1: layer x retention-ratio quality-loss (KL) heatmap."""
    data = np.array([[heatmap[layer][ratio] for ratio in ratios] for layer in layers])
    fig, ax = plt.subplots(figsize=(1.2 * len(ratios) + 2, 0.6 * len(layers) + 2))
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels([f"{r:.3f}" for r in ratios])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"layer {layer}" for layer in layers])
    ax.set_xlabel("KV retention ratio")
    ax.set_title("Layer sensitivity: quality loss (KL) vs. retention ratio")
    for i in range(len(layers)):
        for j in range(len(ratios)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label="KL(base || compressed)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_novelty_vs_future_attention(novelty: np.ndarray, attention: np.ndarray, out_path: str) -> None:
    """Figure 2: ShortConv novelty vs. future attention mass received, per token."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(novelty, attention, s=8, alpha=0.4)
    ax.set_xlabel("ShortConv input innovation (novelty)")
    ax.set_ylabel("Future attention mass received")
    ax.set_title("Novelty vs. future attention demand")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_shortconv_score_vs_regret(shortconv_score: np.ndarray, regret: np.ndarray, out_path: str) -> None:
    """Figure 3: ShortConv score vs. causal eviction regret, per (token, layer)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(shortconv_score, regret, s=8, alpha=0.4, color="darkorange")
    ax.set_xlabel("ShortConv past-contribution ratio")
    ax.set_ylabel("Causal regret (KL)")
    ax.set_title("ShortConv signal vs. causal eviction regret")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_quadrant_regret_comparison(df: pd.DataFrame, quadrant_col: str, regret_col: str, out_path: str) -> None:
    """Figure 4: causal regret distribution across the 4 attention x novelty quadrants."""
    order = ["low_attn_low_novelty", "low_attn_high_novelty", "high_attn_low_novelty", "high_attn_high_novelty"]
    data = [df.loc[df[quadrant_col] == q, regret_col].values for q in order if q in df[quadrant_col].values]
    labels = [q for q in order if q in df[quadrant_col].values]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Causal regret (KL)")
    ax.set_title("Regret by attention x novelty quadrant")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_predictor_comparison(results, out_path: str) -> None:
    """Figure 5: held-out AUC per predictor variant (attention-only / ShortConv-only / combined)."""
    names = [r.name for r in results]
    aucs = [r.auc for r in results]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(names, aucs, color=["steelblue", "seagreen", "indianred"])
    ax.axhline(0.5, color="gray", linestyle="--", label="chance")
    ax.set_ylabel("Held-out AUC (predicting high-regret tokens)")
    ax.set_ylim(0, 1)
    ax.set_title("Predictor comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_quality_memory_pareto(curves: dict[str, list[tuple[float, float]]], out_path: str) -> None:
    """Figure 6: quality loss vs. retained-KV fraction, one curve per retention policy."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, points in curves.items():
        points_sorted = sorted(points)
        xs = [p[0] for p in points_sorted]
        ys = [p[1] for p in points_sorted]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Retained KV fraction")
    ax.set_ylabel("Quality loss (KL)")
    ax.set_title("Quality vs. KV-memory Pareto")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
