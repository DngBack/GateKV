"""Stage 1 variant: same as build_eviction_demo.py, but scores a real long-context conversation
from experiments/data/trace-round1.jsonl (a serving-benchmark replay trace: 120 synthetic-content
conversations, ~79K-167K chars each, originally captured against a different model) instead of
our own synthetic needle example. This trace has no ground-truth "correct answer" (it's a
throughput/latency replay trace, not a retrieval task), so this run is used to test whether a
MUCH longer, more realistic context (~20K+ tokens vs. our earlier ~2.6-3.8K token tests) is where
the quadratic-attention compute savings from KV eviction finally show up as a measurable
wall-clock win — not to check retrieval accuracy (see run_eviction_demo_trace.py for how output
similarity is compared qualitatively instead).

Run with the main venv:
    uv run python experiments/vllm_check/build_eviction_demo_trace.py
"""

from __future__ import annotations

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.layer_sweep import compute_retention_scores

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"
TRACE_PATH = "experiments/data/trace-round1.jsonl"
RECORD_INDEX = 2  # one of the shortest conversations in the trace (~78.7K chars, single-turn)
OUT_PATH = "experiments/vllm_check/demo_data_trace.json"
BLOCK_SIZE = 16  # matches vLLM's default paged-KV-cache block size

# Per-layer target retention ratio, set from this project's own layer-sensitivity heatmap
# (results/full_run/fig1_layer_heatmap.png): layer 2 is ~5x more sensitive to compression than
# layer 14, so it keeps far more of its KV cache; later layers can be compressed more aggressively.
LAYER_RETENTION_RATIOS = {
    2: 0.9,
    5: 0.5,
    8: 0.15,
    10: 0.15,
    12: 0.15,
    14: 0.15,
}


def block_keep_mask(scores: torch.Tensor, seq_len: int, retention_ratio: float) -> torch.Tensor:
    """Duplicated from build_eviction_demo.py (kept import-independent since `experiments` isn't
    an installed package) — picks the top KV blocks to keep at `retention_ratio`, aggregating
    per-token scores to per-block via max, protecting the sink block and the final blocks
    (prompt tail / generation context)."""
    num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_scores = torch.zeros(num_blocks)
    for b in range(num_blocks):
        lo, hi = b * BLOCK_SIZE, min((b + 1) * BLOCK_SIZE, seq_len)
        block_scores[b] = scores[lo:hi].max()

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


def load_trace_record(index: int) -> dict:
    with open(TRACE_PATH) as f:
        for i, line in enumerate(f):
            if i == index:
                return json.loads(line)
    raise IndexError(index)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16).to(device)
    model.eval()

    record = load_trace_record(RECORD_INDEX)
    # the trace targeted a different model ("Qwen3.5-2B"); we reuse only its conversational
    # content/length as a realistic long-context workload, applying LFM2's own chat template.
    messages = [{"role": m["role"], "content": m["content"]} for m in record["body"]["messages"]]
    eval_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"trace record {RECORD_INDEX}: {len(messages)} messages, seq_len={seq_len} tokens")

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
                "expected_answer": None,  # no ground truth for this trace — see module docstring
                "seq_len": seq_len,
                "block_size": 16,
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
