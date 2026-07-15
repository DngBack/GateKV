"""Stage 2 (runs in the vLLM venv): loads the prompt + per-layer block-level keep_masks built by
build_eviction_demo.py (or build_eviction_demo_trace.py, via --demo-data), serves it through vLLM
with FLEX_ATTENTION, and — in "evicted" mode — attaches a real per-layer KV eviction mask via
`layer.logical_mask_mod`, with a DIFFERENT retention ratio per layer (protect layer 2, evict
aggressively in later layers, per this project's own layer-sensitivity finding). Different
mask_mod objects per layer require disabling full CUDA-graph capture (`enforce_eager=True`) — see
the module docstring in build_eviction_demo.py and docs/STATUS_AND_ROADMAP.md for why. Measures
wall-clock generation time and, when the demo data has a ground-truth answer, checks whether it
still appears (traces without one, e.g. build_eviction_demo_trace.py's, are compared qualitatively
by inspecting/diffing the generated text instead).

Run each mode as its OWN process (vLLM's engine subprocess doesn't release GPU memory fast
enough between successive LLM() instantiations in one process — see experiments/vllm_check/README.md):

    experiments/vllm_check/.venv/bin/python experiments/vllm_check/run_eviction_demo.py baseline
    experiments/vllm_check/.venv/bin/python experiments/vllm_check/run_eviction_demo.py evicted
    experiments/vllm_check/.venv/bin/python experiments/vllm_check/run_eviction_demo.py evicted --demo-data demo_data_trace.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("HF_HOME", "./results/hf_cache")

MAX_NEW_TOKENS = 24
NUM_TIMED_CALLS = 3
MAX_MODEL_LEN_BUFFER = 256  # headroom beyond seq_len + MAX_NEW_TOKENS


def compute_max_model_len(data: dict) -> int:
    return data["seq_len"] + MAX_NEW_TOKENS + MAX_MODEL_LEN_BUFFER


def make_layer_hooks(keep_mask_list, max_model_len, device, torch):
    """Builds a (eviction_mask_mod, block_sparsity_hint) pair scoped to one layer's own
    keep_mask — each layer gets its OWN closures/tensors, not shared, since different layers use
    different retention ratios here."""
    from vllm.v1.attention.backends.flex_attention import BlockSparsityHint

    padded = keep_mask_list + [True] * (max_model_len - len(keep_mask_list))
    keep_mask = torch.tensor(padded, dtype=torch.bool, device=device)

    def eviction_mask_mod(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        kept = keep_mask[kv_idx]
        return causal & kept

    keep_block_cache: dict[int, "torch.Tensor"] = {}

    def keep_block_for(block_size: int):
        cached = keep_block_cache.get(block_size)
        if cached is not None:
            return cached
        num_blocks = (keep_mask.shape[0] + block_size - 1) // block_size
        padded_len = num_blocks * block_size
        if padded_len > keep_mask.shape[0]:
            pad = torch.ones(padded_len - keep_mask.shape[0], dtype=torch.bool, device=device)
            extended = torch.cat([keep_mask, pad])
        else:
            extended = keep_mask[:padded_len]
        keep_block = extended.view(num_blocks, block_size).any(dim=1)
        keep_block_cache[block_size] = keep_block
        return keep_block

    def hint_fn(q_block_idx, kv_block_idx, block_size):
        keep_block = keep_block_for(block_size)
        return keep_block[kv_block_idx]

    return eviction_mask_mod, BlockSparsityHint(hint_fn=hint_fn)


def attach_eviction_mask(model):
    """Runs inside the vLLM worker process via llm.apply_model — reads the demo-data JSON path
    from GATEKV_DEMO_DATA_PATH (set in the *parent* process before LLM() is constructed, so the
    worker subprocess inherits it at spawn time — apply_model's callable only receives `model`,
    and a lambda closing over a path wouldn't reliably pickle) and sets, on each attention layer's
    Attention submodule, ITS OWN logical_mask_mod + block_sparsity_hint pair (different retention
    ratio per layer). Navigates the model structure directly (LFM2's vLLM implementation:
    Lfm2Model.layers is a ModuleList of either Lfm2AttentionDecoderLayer, with a .self_attn.attn
    Attention instance, or Lfm2ShortConvDecoderLayer for conv layers) rather than via
    get_current_vllm_config(), which isn't set in the context apply_model's function runs in."""
    import torch

    with open(os.environ["GATEKV_DEMO_DATA_PATH"]) as f:
        data = json.load(f)

    device = next(model.parameters()).device
    max_model_len = compute_max_model_len(data)
    layer_keep_masks = {int(k): v for k, v in data["layer_keep_masks"].items()}

    inner = getattr(model, "model", model)
    layers = inner.layers
    attached = []
    for i, layer in enumerate(layers):
        if i not in layer_keep_masks:
            continue
        self_attn = getattr(layer, "self_attn", None)
        attn_module = getattr(self_attn, "attn", None) if self_attn is not None else None
        if attn_module is not None:
            mask_mod, block_hint = make_layer_hooks(layer_keep_masks[i], max_model_len, device, torch)
            attn_module.logical_mask_mod = mask_mod
            attn_module.block_sparsity_hint = block_hint
            attached.append(i)
    return attached


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "evicted"], default="baseline", nargs="?")
    parser.add_argument("--demo-data", default="demo_data.json")
    args = parser.parse_args()

    demo_data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), args.demo_data))
    with open(demo_data_path) as f:
        data = json.load(f)
    prompt = data["prompt"]
    expected_answer = data.get("expected_answer")
    max_model_len = compute_max_model_len(data)
    print(f"mode={args.mode}, demo_data={args.demo_data}, prompt seq_len={data['seq_len']}, max_model_len={max_model_len}")
    print(f"overall_retention={data['overall_retention_ratio_actual']:.3f}")
    print(f"per-layer retention (actual): {data['layer_retention_ratios_actual']}")
    print(f"expected answer: {expected_answer!r}")

    # set before LLM() so the worker subprocess inherits it at spawn time (see attach_eviction_mask).
    os.environ["GATEKV_DEMO_DATA_PATH"] = demo_data_path

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=data["checkpoint"],
        gpu_memory_utilization=0.5,
        max_model_len=max_model_len,
        attention_backend="FLEX_ATTENTION",
        # per-layer DIFFERING logical_mask_mod requires disabling full-CUDA-graph capture (it
        # requires every layer to share one mask_mod — see docs/STATUS_AND_ROADMAP.md).
        enforce_eager=True,
    )

    if args.mode == "evicted":
        attached_layers = llm.apply_model(attach_eviction_mask)
        print(f"attached per-layer eviction masks to layer indices: {attached_layers[0]}")

    sampling = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0)

    # one untimed warmup call (JIT/graph-capture effects should already be paid by LLM() init,
    # but an extra warmup call removes any first-call ambiguity from the timed average).
    warmup_out = llm.generate([prompt], sampling)
    warmup_completion = warmup_out[0].outputs[0]
    print(
        f"warmup output: {warmup_completion.text!r} "
        f"finish_reason={warmup_completion.finish_reason} "
        f"num_token_ids={len(warmup_completion.token_ids)}"
    )

    times = []
    text = None
    for i in range(NUM_TIMED_CALLS):
        t0 = time.perf_counter()
        out = llm.generate([prompt], sampling)
        times.append(time.perf_counter() - t0)
        text = out[0].outputs[0].text

    avg_time = sum(times) / len(times)
    print(f"generated text: {text!r}")
    print(f"timed calls: {[f'{t:.3f}s' for t in times]}, avg={avg_time:.3f}s")
    if expected_answer is not None:
        # plain substring check — NOT `any(a in text for a in expected_answer)`, which would
        # iterate over individual *characters* of the answer and false-positive on any stray
        # matching digit elsewhere in the text (a real bug found and fixed in this script).
        print(f"contains expected answer: {expected_answer in text}")
    else:
        print("no ground-truth answer for this demo data (trace replay) — compare text across modes manually")

    out_name = f"result_{args.mode}_{os.path.splitext(args.demo_data)[0]}.json"
    result_path = os.path.join(os.path.dirname(__file__), out_name)
    with open(result_path, "w") as f:
        json.dump({"mode": args.mode, "demo_data": args.demo_data, "times": times, "avg_time": avg_time, "text": text}, f)
    print(f"saved to {result_path}")


if __name__ == "__main__":
    main()
