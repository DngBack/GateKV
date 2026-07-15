"""End-to-end characterization pipeline: instrumentation -> features -> sampling -> ablation ->
layer sweep -> predictor comparison -> figures.

Mixes RULER (real long-context tasks, many task types) with the 3 synthetic conditions (which
RULER's taxonomy doesn't cover — see gatekv.data.synthetic). Held out both by example id and by
task type: held-out-by-task-type is the stricter test — some task types appear only in test,
never in train, so it can't just be memorizing per-task idiosyncrasies.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv import features as feat
from gatekv.ablation import measure_causal_regret_batch
from gatekv.data import ruler as ruler_data
from gatekv.data.synthetic import build_eval_text, generate_batch, locate_token_span
from gatekv.hooks import Instrumentation
from gatekv.layer_sweep import sweep_layer_sensitivity
from gatekv.plots import (
    plot_layer_ratio_heatmap,
    plot_novelty_vs_future_attention,
    plot_predictor_comparison,
    plot_quadrant_regret_comparison,
    plot_quality_memory_pareto,
    plot_shortconv_score_vs_regret,
)
from gatekv.predict import (
    ATTENTION_FEATURES,
    SHORTCONV_FEATURES,
    compare_predictors,
    fit_combined_scorer,
    make_high_regret_label,
)
from gatekv.sampling import sample_tokens_across_quadrants

os.environ.setdefault("HF_HOME", "./results/hf_cache")

RATIOS = (1.0, 0.75, 0.5, 0.25, 0.125)
SEED = 0


@dataclass
class UnifiedExample:
    """Normalizes synthetic and RULER examples to one shape so the rest of the pipeline doesn't
    care which dataset an example came from."""

    example_id: str
    task_type: str
    eval_text: str
    answer_char_start: int
    answer_char_end: int


def synthetic_examples_to_unified(tokenizer, n_per_condition, min_tokens, max_tokens, seed) -> list[UnifiedExample]:
    examples = generate_batch(tokenizer, n_per_condition=n_per_condition, min_tokens=min_tokens, max_tokens=max_tokens, seed=seed)
    unified = []
    for ex in examples:
        eval_text, a_start, a_end = build_eval_text(ex)
        unified.append(
            UnifiedExample(
                example_id=ex.example_id, task_type=ex.condition, eval_text=eval_text,
                answer_char_start=a_start, answer_char_end=a_end,
            )
        )
    return unified


def ruler_examples_to_unified(tokenizer, n, min_tokens, max_tokens, seed, config="4096") -> list[UnifiedExample]:
    examples = ruler_data.load_ruler(
        tokenizer, config=config, min_tokens=min_tokens, max_tokens=max_tokens, limit=n, shuffle_seed=seed
    )
    unified = []
    for ex in examples:
        eval_text, a_start, a_end = ruler_data.build_eval_text(ex)
        unified.append(
            UnifiedExample(
                example_id=ex.example_id, task_type=ex.task, eval_text=eval_text,
                answer_char_start=a_start, answer_char_end=a_end,
            )
        )
    return unified


def nearest_preceding_conv(attn_idx: int, layer_types: list[str]) -> int:
    """The conv layer whose ShortConv features are associated with a given attention layer:
    the nearest preceding conv layer (documented design choice — conv and attention layers are
    interleaved, not co-located, so there's no exact correspondence)."""
    for i in range(attn_idx - 1, -1, -1):
        if layer_types[i] != "full_attention":
            return i
    raise ValueError(f"no conv layer precedes attention layer {attn_idx}")


def compute_layer_features(model, instr: Instrumentation, attn_idx: int, conv_idx: int, seq_len: int) -> dict:
    conv_cap = instr.conv_captures[conv_idx]
    novelty = feat.input_innovation(conv_cap.x)[0]
    deviation = feat.multi_token_local_deviation(conv_cap.x, window=model.config.conv_L_cache - 1)[0]
    rms_b, rms_c, mean_abs_bc = feat.gate_energy(conv_cap.B, conv_cap.C)
    past_ratio = feat.past_self_contribution_ratio(
        conv_cap.Bx, conv_cap.conv_out, conv_cap.conv_weight, conv_cap.conv_bias
    )[0]

    attn_stats = instr.attn_captures[attn_idx].stats[seq_len]
    return {
        "novelty": novelty,
        "deviation": deviation,
        "rms_b": rms_b[0],
        "rms_c": rms_c[0],
        "mean_abs_bc": mean_abs_bc[0],
        "past_ratio": past_ratio,
        "attn_sum": attn_stats["sum"].mean(dim=0),
        "attn_max": attn_stats["max"].mean(dim=0),
        "attn_topk_count": attn_stats["topk_count"].mean(dim=0),
    }


def build_rows_for_example(
    model, tokenizer, example: UnifiedExample, attn_layer_indices, layer_types, seed, ablation_budget_per_layer, max_batch_size
):
    encoding = tokenizer(example.eval_text, return_tensors="pt")
    input_ids = encoding.input_ids.to(model.device)
    seq_len = input_ids.shape[1]

    # Regret is measured only over the answer span, not the whole rest of the sequence: masking a
    # token and averaging its effect over the entire remaining continuation dilutes the signal
    # with unrelated tokens (found and fixed during M3 verification — see docs/STATUS_AND_ROADMAP.md).
    if example.answer_char_start == example.answer_char_end:
        # No ground-truth answer (e.g. novel_irrelevant, whose whole point is that nothing
        # downstream depends on it) — fall back to a fixed-size tail window instead of crashing
        # trying to locate a nonexistent span.
        query_end = seq_len - 2
        query_start = max(0, query_end - 20)
    else:
        answer_tok_start, answer_tok_end = locate_token_span(
            tokenizer, example.eval_text, example.answer_char_start, example.answer_char_end
        )
        query_start = answer_tok_start - 1
        query_end = answer_tok_end
    max_kv_position = max(1, query_start - 1)  # sampled positions must leave the query window after them

    instr = Instrumentation(model, horizons=(seq_len,), top_k=32)
    with instr:
        with torch.inference_mode():
            baseline_logits = model(input_ids=input_ids).logits

    layer_features = {
        attn_idx: compute_layer_features(model, instr, attn_idx, nearest_preceding_conv(attn_idx, layer_types), seq_len)
        for attn_idx in attn_layer_indices
    }

    rows = []
    for attn_idx in attn_layer_indices:
        lf = layer_features[attn_idx]
        samples = sample_tokens_across_quadrants(
            lf["attn_sum"], lf["novelty"], budget=ablation_budget_per_layer, seed=seed, max_kv_position=max_kv_position
        )
        # all sampled tokens at this layer share the same input_ids/layer_idx and only differ in
        # which KV position is masked, so ablate them in (chunked) batches rather than one
        # forward pass per token.
        kv_positions = [s.kv_position for s in samples]
        regrets = measure_causal_regret_batch(
            model, input_ids, attn_idx, kv_positions, baseline_logits,
            query_end=query_end, max_batch_size=max_batch_size,
        )
        for s, r in zip(samples, regrets):
            rows.append(
                {
                    "example_id": example.example_id,
                    "task_type": example.task_type,
                    "layer_idx": attn_idx,
                    "position": s.kv_position,
                    "position_frac": s.kv_position / seq_len,
                    "quadrant": s.quadrant,
                    "novelty": lf["novelty"][s.kv_position].item(),
                    "deviation": lf["deviation"][s.kv_position].item(),
                    "rms_b": lf["rms_b"][s.kv_position].item(),
                    "rms_c": lf["rms_c"][s.kv_position].item(),
                    "mean_abs_bc": lf["mean_abs_bc"][s.kv_position].item(),
                    "past_ratio": lf["past_ratio"][s.kv_position].item(),
                    "attn_sum": lf["attn_sum"][s.kv_position].item(),
                    "attn_max": lf["attn_max"][s.kv_position].item(),
                    "attn_topk_count": lf["attn_topk_count"][s.kv_position].item(),
                    "kl": r.kl,
                    "nll_delta": r.nll_delta,
                }
            )
    return rows, input_ids, baseline_logits, layer_features, seq_len


def build_full_position_table(lf: dict, seq_len: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "position_frac": [i / seq_len for i in range(seq_len)],
            "attn_sum": lf["attn_sum"].tolist(),
            "attn_max": lf["attn_max"].tolist(),
            "attn_topk_count": lf["attn_topk_count"].tolist(),
            "novelty": lf["novelty"].tolist(),
            "deviation": lf["deviation"].tolist(),
            "rms_b": lf["rms_b"].tolist(),
            "rms_c": lf["rms_c"].tolist(),
            "mean_abs_bc": lf["mean_abs_bc"].tolist(),
            "past_ratio": lf["past_ratio"].tolist(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="LiquidAI/LFM2-350M")
    parser.add_argument("--out-dir", default="results/m5")
    parser.add_argument("--n-per-condition", type=int, default=2, help="synthetic examples per condition (3 conditions)")
    parser.add_argument("--ruler-n", type=int, default=0, help="RULER examples to include (0 = skip RULER)")
    parser.add_argument("--ruler-config", default="4096", help="simonjegou/ruler config bucket")
    parser.add_argument("--min-tokens", type=int, default=600)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--ablation-budget-per-layer", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=16, help="ablations/ratios per forward pass")
    parser.add_argument("--device", default=None, help="e.g. cuda:0, cuda:1; default picks cuda if available")
    parser.add_argument("--num-shards", type=int, default=1, help="split examples across N independent runs")
    parser.add_argument("--shard-index", type=int, default=0, help="which shard this process handles (0-based)")
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.num_shards

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, attn_implementation="eager", dtype=torch.bfloat16).to(device)
    model.eval()

    layer_types = model.config.layer_types
    attn_layer_indices = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    print(f"checkpoint={args.checkpoint} device={device}: {len(attn_layer_indices)} attention layers at {attn_layer_indices}")

    all_examples = synthetic_examples_to_unified(
        tokenizer, n_per_condition=args.n_per_condition, min_tokens=args.min_tokens, max_tokens=args.max_tokens, seed=SEED
    )
    n_synthetic = len(all_examples)
    if args.ruler_n > 0:
        all_examples += ruler_examples_to_unified(
            tokenizer, n=args.ruler_n, min_tokens=args.min_tokens, max_tokens=args.max_tokens,
            seed=SEED, config=args.ruler_config,
        )
    # shuffle the combined list (deterministic) before sharding, so shards — and the train/test
    # split later — aren't biased by synthetic examples all coming before RULER ones.
    random.Random(SEED).shuffle(all_examples)
    n_task_types = len({ex.task_type for ex in all_examples})
    print(
        f"loaded {n_synthetic} synthetic + {len(all_examples) - n_synthetic} RULER examples "
        f"= {len(all_examples)} total, {n_task_types} distinct task types"
    )

    # sharding splits the combined list deterministically (same seed every shard), so shards
    # partition the same overall example set rather than each generating their own — run this
    # script `--num-shards N --shard-index 0..N-1` on separate devices/processes in parallel,
    # then combine with scripts/merge_shards.py.
    examples = all_examples[args.shard_index :: args.num_shards]
    print(f"this shard handles {len(examples)} examples")

    all_rows = []
    heatmaps = []
    pareto_curves = None
    for i, ex in enumerate(examples):
        print(f"[{i + 1}/{len(examples)}] {ex.example_id} ({ex.task_type})")
        rows, input_ids, baseline_logits, layer_features, seq_len = build_rows_for_example(
            model, tokenizer, ex, attn_layer_indices, layer_types, seed=SEED + i,
            ablation_budget_per_layer=args.ablation_budget_per_layer, max_batch_size=args.max_batch_size,
        )
        all_rows.extend(rows)

        # reuse each layer's already-computed attn_sum as the sweep's retention score, instead
        # of sweep_layer_sensitivity recomputing it via its own extra instrumented forward pass.
        heatmap = {
            layer_idx: {
                r.ratio: r.kl
                for r in sweep_layer_sensitivity(
                    model, input_ids, baseline_logits, layer_idx, RATIOS,
                    retention_scores=layer_features[layer_idx]["attn_sum"], max_batch_size=args.max_batch_size,
                )
            }
            for layer_idx in attn_layer_indices
        }
        heatmaps.append(heatmap)

        if pareto_curves is None:
            # figure 6 needs a fitted combined predictor first, so it's built after the full
            # loop (see below) — stash what's needed to redo the sweep for the first example.
            pareto_ctx = (input_ids, baseline_logits, layer_features, seq_len, attn_layer_indices[len(attn_layer_indices) // 2])
            pareto_curves = "pending"

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{out_dir}/feature_table.csv", index=False)
    with open(f"{out_dir}/heatmaps.json", "w") as f:
        json.dump([{str(layer): ratios for layer, ratios in h.items()} for h in heatmaps], f)
    print(f"\nfeature table: {len(df)} rows across {df['example_id'].nunique()} examples")

    avg_heatmap = {
        layer_idx: {ratio: sum(h[layer_idx][ratio] for h in heatmaps) / len(heatmaps) for ratio in RATIOS}
        for layer_idx in attn_layer_indices
    }
    plot_layer_ratio_heatmap(avg_heatmap, attn_layer_indices, RATIOS, f"{out_dir}/fig1_layer_heatmap.png")
    print("figure 1 (layer heatmap) saved")

    plot_novelty_vs_future_attention(df["novelty"].values, df["attn_sum"].values, f"{out_dir}/fig2_novelty_vs_attention.png")
    print("figure 2 (novelty vs. future attention) saved")

    plot_shortconv_score_vs_regret(df["past_ratio"].values, df["kl"].values, f"{out_dir}/fig3_shortconv_vs_regret.png")
    print("figure 3 (ShortConv score vs. regret) saved")

    plot_quadrant_regret_comparison(df, "quadrant", "kl", f"{out_dir}/fig4_quadrant_regret.png")
    print("figure 4 (quadrant regret) saved")

    df["high_regret"] = make_high_regret_label(df, regret_col="kl", quantile=0.75)

    print("\nheld out by example_id (weaker test: same task types seen in train and test):")
    predictor_results = compare_predictors(df, label_col="high_regret", group_col="example_id", seed=SEED)
    for r in predictor_results:
        print(f"  predictor={r.name:16s} auc={r.auc:.3f} n_train={r.n_train} n_test={r.n_test}")
    plot_predictor_comparison(predictor_results, f"{out_dir}/fig5_predictor_comparison.png")
    print("figure 5 (predictor comparison, held out by example_id) saved")

    print(f"\nheld out by task_type ({n_task_types} distinct types — stricter: some task types never seen in train):")
    task_predictor_results = compare_predictors(df, label_col="high_regret", group_col="task_type", seed=SEED)
    for r in task_predictor_results:
        print(f"  predictor={r.name:16s} auc={r.auc:.3f} n_train={r.n_train} n_test={r.n_test}")
    plot_predictor_comparison(task_predictor_results, f"{out_dir}/fig5b_predictor_comparison_by_task.png")
    print("figure 5b (predictor comparison, held out by task_type) saved")

    # figure 6: attention-only vs. combined-predictor retention ranking, on the first example's
    # middle attention layer, using the just-fitted combined model to score every position.
    input_ids, baseline_logits, layer_features, seq_len, pareto_layer = pareto_ctx
    combined_model, scaler = fit_combined_scorer(df, label_col="high_regret")
    full_table = build_full_position_table(layer_features[pareto_layer], seq_len)
    x_full = scaler.transform(full_table[ATTENTION_FEATURES + SHORTCONV_FEATURES].values)
    combined_scores = torch.tensor(combined_model.predict_proba(x_full)[:, 1])

    attn_only_results = sweep_layer_sensitivity(
        model, input_ids, baseline_logits, pareto_layer, RATIOS,
        retention_scores=layer_features[pareto_layer]["attn_sum"], max_batch_size=args.max_batch_size,
    )
    combined_results = sweep_layer_sensitivity(
        model, input_ids, baseline_logits, pareto_layer, RATIOS,
        retention_scores=combined_scores, max_batch_size=args.max_batch_size,
    )
    curves = {
        "attention-only": [(r.num_kept / seq_len, r.kl) for r in attn_only_results],
        "combined (attention+ShortConv)": [(r.num_kept / seq_len, r.kl) for r in combined_results],
    }
    plot_quality_memory_pareto(curves, f"{out_dir}/fig6_pareto.png")
    print("figure 6 (quality-memory Pareto) saved")

    print(f"\nall outputs written to {out_dir}/")
    if args.num_shards > 1:
        print(
            f"\nNOTE: this is shard {args.shard_index}/{args.num_shards} only — its figures/AUCs "
            "reflect just this shard's examples. Run the other shards (same --out-dir per shard, "
            "e.g. results/shard0, results/shard1, ...) then combine with scripts/merge_shards.py."
        )
    print("\nNOTE: this is a small pipeline-validation run (few examples, short context) — see")
    print("the project plan for the full-scale run parameters before treating results as findings.")


if __name__ == "__main__":
    main()
