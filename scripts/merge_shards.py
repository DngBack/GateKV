"""Combines the outputs of several `run_characterization.py --num-shards N --shard-index i` runs
(e.g. run in parallel on different GPUs) into one merged feature table, heatmap, predictor
comparison, and figures 1-5. Figure 6 (Pareto) is inherently single-example/single-layer, so it's
just copied from the first shard rather than "merged" — see its caption in the project plan.

Usage:
    uv run python scripts/run_characterization.py --num-shards 2 --shard-index 0 --device cuda:0 --out-dir results/shard0 &
    uv run python scripts/run_characterization.py --num-shards 2 --shard-index 1 --device cuda:1 --out-dir results/shard1 &
    wait
    uv run python scripts/merge_shards.py --shard-dirs results/shard0 results/shard1 --out-dir results/merged
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import pandas as pd

from gatekv.plots import (
    plot_layer_ratio_heatmap,
    plot_novelty_vs_future_attention,
    plot_predictor_comparison,
    plot_quadrant_regret_comparison,
    plot_shortconv_score_vs_regret,
)
from gatekv.predict import compare_predictors, make_high_regret_label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    dfs = [pd.read_csv(f"{d}/feature_table.csv") for d in args.shard_dirs]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(f"{args.out_dir}/feature_table.csv", index=False)
    print(f"merged feature table: {len(df)} rows across {df['example_id'].nunique()} examples from {len(args.shard_dirs)} shards")

    all_heatmaps = []
    for d in args.shard_dirs:
        with open(f"{d}/heatmaps.json") as f:
            all_heatmaps.extend(json.load(f))
    layers = sorted({int(layer) for h in all_heatmaps for layer in h.keys()})
    ratios = sorted({float(ratio) for h in all_heatmaps for ratio in h[next(iter(h))].keys()}, reverse=True)
    avg_heatmap = {
        layer: {
            ratio: sum(h[str(layer)][str(ratio)] for h in all_heatmaps) / len(all_heatmaps)
            for ratio in ratios
        }
        for layer in layers
    }
    plot_layer_ratio_heatmap(avg_heatmap, layers, tuple(ratios), f"{args.out_dir}/fig1_layer_heatmap.png")
    print("figure 1 (merged layer heatmap) saved")

    plot_novelty_vs_future_attention(df["novelty"].values, df["attn_sum"].values, f"{args.out_dir}/fig2_novelty_vs_attention.png")
    plot_shortconv_score_vs_regret(df["past_ratio"].values, df["kl"].values, f"{args.out_dir}/fig3_shortconv_vs_regret.png")
    plot_quadrant_regret_comparison(df, "quadrant", "kl", f"{args.out_dir}/fig4_quadrant_regret.png")
    print("figures 2-4 (merged) saved")

    df["high_regret"] = make_high_regret_label(df, regret_col="kl", quantile=0.75)
    predictor_results = compare_predictors(df, label_col="high_regret", group_col="example_id", seed=args.seed)
    for r in predictor_results:
        print(f"  predictor={r.name:16s} auc={r.auc:.3f} n_train={r.n_train} n_test={r.n_test}")
    plot_predictor_comparison(predictor_results, f"{args.out_dir}/fig5_predictor_comparison.png")
    print("figure 5 (merged predictor comparison) saved")

    shutil.copy(f"{args.shard_dirs[0]}/fig6_pareto.png", f"{args.out_dir}/fig6_pareto.png")
    print(f"figure 6 copied from {args.shard_dirs[0]} (single-example illustrative, not merged across shards)")

    print(f"\nall merged outputs written to {args.out_dir}/")


if __name__ == "__main__":
    main()
