"""Ad-hoc timing breakdown for one example's pipeline stages, to see where wall-clock actually
goes before assuming batching alone explains the speedup (or lack of it)."""

from __future__ import annotations

import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.ablation import measure_causal_regret_batch
from gatekv.data.synthetic import build_eval_text, generate_repeated_needle
from gatekv.hooks import Instrumentation
from gatekv.layer_sweep import sweep_layer_sensitivity
from gatekv import features as feat
from gatekv.sampling import sample_tokens_across_quadrants

os.environ.setdefault("HF_HOME", "./results/hf_cache")
CHECKPOINT = "LiquidAI/LFM2-350M"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16).to(device)
    model.eval()

    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "prof", min_chars=1400, num_repeats=2)
    eval_text, _, _ = build_eval_text(ex)
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"seq_len={seq_len}")

    attn_layer_indices = [i for i, t in enumerate(model.config.layer_types) if t == "full_attention"]

    sync(); t0 = time.perf_counter()
    instr = Instrumentation(model, horizons=(seq_len,), top_k=32)
    with instr:
        with torch.inference_mode():
            baseline_logits = model(input_ids=input_ids).logits
    sync(); t1 = time.perf_counter()
    print(f"instrumented baseline forward: {t1 - t0:.3f}s")

    layer_types = model.config.layer_types

    def nearest_preceding_conv(attn_idx):
        for i in range(attn_idx - 1, -1, -1):
            if layer_types[i] != "full_attention":
                return i

    sync(); t0 = time.perf_counter()
    layer_features = {}
    for attn_idx in attn_layer_indices:
        conv_idx = nearest_preceding_conv(attn_idx)
        conv_cap = instr.conv_captures[conv_idx]
        novelty = feat.input_innovation(conv_cap.x)[0]
        deviation = feat.multi_token_local_deviation(conv_cap.x, window=model.config.conv_L_cache - 1)[0]
        rms_b, rms_c, mean_abs_bc = feat.gate_energy(conv_cap.B, conv_cap.C)
        past_ratio = feat.past_self_contribution_ratio(conv_cap.Bx, conv_cap.conv_out, conv_cap.conv_weight, conv_cap.conv_bias)[0]
        attn_stats = instr.attn_captures[attn_idx].stats[seq_len]
        layer_features[attn_idx] = {
            "novelty": novelty, "deviation": deviation, "rms_b": rms_b[0], "rms_c": rms_c[0],
            "mean_abs_bc": mean_abs_bc[0], "past_ratio": past_ratio,
            "attn_sum": attn_stats["sum"].mean(dim=0), "attn_max": attn_stats["max"].mean(dim=0),
            "attn_topk_count": attn_stats["topk_count"].mean(dim=0),
        }
    sync(); t1 = time.perf_counter()
    print(f"feature extraction (6 layers): {t1 - t0:.3f}s")

    max_kv_position = max(1, seq_len - 8)
    sync(); t0 = time.perf_counter()
    all_samples = {}
    for attn_idx in attn_layer_indices:
        lf = layer_features[attn_idx]
        all_samples[attn_idx] = sample_tokens_across_quadrants(
            lf["attn_sum"], lf["novelty"], budget=16, seed=0, max_kv_position=max_kv_position
        )
    sync(); t1 = time.perf_counter()
    print(f"quadrant sampling (6 layers): {t1 - t0:.3f}s")

    for batch_size in (1, 4, 16):
        sync(); t0 = time.perf_counter()
        for attn_idx in attn_layer_indices:
            kv_positions = [s.kv_position for s in all_samples[attn_idx]]
            measure_causal_regret_batch(model, input_ids, attn_idx, kv_positions, baseline_logits, max_batch_size=batch_size)
        sync(); t1 = time.perf_counter()
        print(f"ablation, 16 tokens x 6 layers, max_batch_size={batch_size}: {t1 - t0:.3f}s")

    for batch_size in (1, 5):
        sync(); t0 = time.perf_counter()
        for attn_idx in attn_layer_indices:
            sweep_layer_sensitivity(
                model, input_ids, baseline_logits, attn_idx, (1.0, 0.75, 0.5, 0.25, 0.125),
                retention_scores=layer_features[attn_idx]["attn_sum"], max_batch_size=batch_size,
            )
        sync(); t1 = time.perf_counter()
        print(f"layer sweep, 5 ratios x 6 layers, max_batch_size={batch_size}: {t1 - t0:.3f}s")


if __name__ == "__main__":
    main()
