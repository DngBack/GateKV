"""Stage 1 (runs in the MAIN gatekv venv, HF eager mode): scores a prompt's tokens by attention
received, aggregates to block-level importance (block_size matching vLLM's paged KV cache block
size, so the eviction decision can actually skip compute later), and picks the top blocks to keep
— per attention layer, at a layer-specific target retention ratio informed directly by this
project's own layer-sensitivity finding (layer 2 is far more compression-sensitive than later
layers — see docs/STATUS_AND_ROADMAP.md and results/full_run/fig1_layer_heatmap.png). Saves the
prompt + per-layer keep_masks + expected answer to a JSON file that stage 2
(experiments/vllm_check/run_eviction_demo.py, in the vLLM venv) reads.

Run with the main venv:
    uv run python experiments/vllm_check/build_eviction_demo.py
"""

from __future__ import annotations

import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.data.synthetic import generate_repeated_needle
from gatekv.layer_sweep import compute_retention_scores

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"
BLOCK_SIZE = 16  # matches vLLM's default paged-KV-cache block size
OUT_PATH = "experiments/vllm_check/demo_data.json"

# Per-layer target retention ratio, set from this project's own layer-sensitivity heatmap
# (fig1_layer_heatmap.png): layer 2 is ~5x more sensitive to compression than layer 14, so it
# keeps far more of its KV cache; later layers can be compressed much more aggressively.
LAYER_RETENTION_RATIOS = {
    2: 0.9,
    5: 0.5,
    8: 0.15,
    10: 0.15,
    12: 0.15,
    14: 0.15,
}


def block_keep_mask(scores: torch.Tensor, seq_len: int, retention_ratio: float) -> torch.Tensor:
    num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_scores = torch.zeros(num_blocks)
    for b in range(num_blocks):
        lo, hi = b * BLOCK_SIZE, min((b + 1) * BLOCK_SIZE, seq_len)
        block_scores[b] = scores[lo:hi].max()

    # never evict the last few blocks (question/answer-prefix) or the first block (sink).
    protected_blocks = max(1, 200 // BLOCK_SIZE)
    keep_block = torch.zeros(num_blocks, dtype=torch.bool)
    keep_block[0] = True
    keep_block[-protected_blocks:] = True

    target_keep = max(1, int(round(retention_ratio * num_blocks)))
    order = torch.argsort(block_scores, descending=True)
    for b in order.tolist():
        if keep_block.sum().item() >= target_keep:
            break
        keep_block[b] = True

    keep_mask = torch.zeros(seq_len, dtype=torch.bool)
    for b in range(num_blocks):
        if keep_block[b]:
            lo, hi = b * BLOCK_SIZE, min((b + 1) * BLOCK_SIZE, seq_len)
            keep_mask[lo:hi] = True
    return keep_mask


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16).to(device)
    model.eval()

    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "vllm-demo", min_chars=20000, num_repeats=1)
    # LFM2-350M is a chat/instruct checkpoint (has an <|im_start|>user...<|im_end|> template) —
    # a raw text completion prompt elicits generic prose continuation instead of retrieval
    # behavior, regardless of KV eviction. Use the proper chat template so free-running
    # generation actually attempts to answer the question.
    user_content = f"{ex.prompt}\n\nQuestion: {ex.question}"
    eval_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}], tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"prompt: seq_len={seq_len} tokens, expected answer={ex.answer!r}")

    layer_keep_masks = {}
    ratios_actual = {}
    for layer_idx, ratio in LAYER_RETENTION_RATIOS.items():
        scores = compute_retention_scores(model, input_ids, layer_idx)
        keep_mask = block_keep_mask(scores, seq_len, ratio)
        layer_keep_masks[layer_idx] = keep_mask.tolist()
        ratios_actual[layer_idx] = keep_mask.float().mean().item()
        print(f"layer {layer_idx}: target retention={ratio:.2f}, actual={ratios_actual[layer_idx]:.3f}")

    overall_ratio = sum(ratios_actual.values()) / len(ratios_actual)
    print(f"overall average retention across layers: {overall_ratio:.3f}")

    with open(OUT_PATH, "w") as f:
        json.dump(
            {
                "checkpoint": CHECKPOINT,
                "prompt": eval_text,
                "expected_answer": ex.answer,
                "seq_len": seq_len,
                "block_size": BLOCK_SIZE,
                "layer_retention_ratios_target": LAYER_RETENTION_RATIOS,
                "layer_retention_ratios_actual": ratios_actual,
                "overall_retention_ratio_actual": overall_ratio,
                "layer_keep_masks": layer_keep_masks,
            },
            f,
        )
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
