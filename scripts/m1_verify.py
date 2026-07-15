"""M1 verification: instrumentation + feature extraction on a toy example (LFM2-350M).

Loads LFM2-350M, attaches Instrumentation, runs one ~500-token synthetic prompt, and asserts:
  - force_shortconv_slow_path patches exactly the number of conv layers in this config
  - captured conv features have the expected per-layer/per-token shapes
  - attention accumulators have the expected shape, are non-negative, and the sum accumulator
    is bounded by the number of query positions in each horizon (softmax rows sum to 1)
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv import features
from gatekv.hooks import Instrumentation

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"
HORIZONS = (128, 512, 2048, 8192)


def make_toy_prompt(tokenizer, target_tokens: int = 500) -> str:
    filler = (
        "The quarterly report was filed on time and reviewed by the compliance team. "
    )
    text = filler
    while len(tokenizer(text).input_ids) < target_tokens:
        text += filler
    text += "The secret project code is XQ-7319. Remember this code for later. "
    return text


def main() -> None:
    from transformers.models.lfm2 import modeling_lfm2

    assert modeling_lfm2.is_fast_path_available is False, (
        "causal-conv1d is installed: the fast path would bypass our conv-submodule hooks "
        "unless force_shortconv_slow_path is applied (which it is, but this asserts the "
        "documented fallback assumption still holds in this environment)"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16
    ).to(device)
    model.eval()

    num_conv_layers = sum(1 for t in model.config.layer_types if t != "full_attention")
    num_attn_layers = sum(1 for t in model.config.layer_types if t == "full_attention")
    num_kv_heads = model.config.num_key_value_heads

    prompt = make_toy_prompt(tokenizer, target_tokens=500)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    seq_len = inputs["input_ids"].shape[1]
    print(f"seq_len={seq_len}, expecting {num_conv_layers} conv layers, {num_attn_layers} attn layers")

    instr = Instrumentation(model, horizons=HORIZONS, top_k=32)
    with instr:
        assert instr.num_conv_layers_patched == num_conv_layers, (
            f"expected {num_conv_layers} patched conv layers, got {instr.num_conv_layers_patched}"
        )
        with torch.inference_mode():
            model(**inputs)

    assert len(instr.conv_captures) == num_conv_layers
    assert len(instr.attn_captures) == num_attn_layers

    for layer_idx, cap in instr.conv_captures.items():
        for name, tensor in [("B", cap.B), ("C", cap.C), ("x", cap.x), ("conv_out", cap.conv_out)]:
            assert tensor is not None, f"layer {layer_idx} missing {name}"
            assert tensor.shape[:2] == (1, seq_len), f"layer {layer_idx} {name} shape {tensor.shape}"

        novelty = features.input_innovation(cap.x)
        deviation = features.multi_token_local_deviation(cap.x, window=model.config.conv_L_cache - 1)
        rms_b, rms_c, mean_abs_bc = features.gate_energy(cap.B, cap.C)
        past_ratio = features.past_self_contribution_ratio(cap.Bx, cap.conv_out, cap.conv_weight, cap.conv_bias)

        for name, t in [
            ("novelty", novelty),
            ("deviation", deviation),
            ("rms_b", rms_b),
            ("rms_c", rms_c),
            ("mean_abs_bc", mean_abs_bc),
            ("past_ratio", past_ratio),
        ]:
            assert t.shape == (1, seq_len), f"layer {layer_idx} feature {name} shape {t.shape}"
            assert torch.isfinite(t).all(), f"layer {layer_idx} feature {name} has non-finite values"
        assert (past_ratio >= 0).all() and (past_ratio <= 1.0 + 1e-4).all()

    print(f"conv features OK across {len(instr.conv_captures)} layers")

    for layer_idx, cap in instr.attn_captures.items():
        assert cap.stats, f"layer {layer_idx} missing attention stats"
        for h in HORIZONS:
            s = cap.stats[h]
            for key in ("sum", "max", "topk_count"):
                t = s[key]
                assert t.shape == (num_kv_heads, seq_len), f"layer {layer_idx} h={h} {key} shape {t.shape}"
                assert (t >= -1e-4).all(), f"layer {layer_idx} h={h} {key} has negative values"
            # softmax rows sum to 1, and we exclude self-attention, so sum received in a
            # horizon of h future queries is bounded by min(h, remaining queries after j).
            idx = torch.arange(seq_len, device=s["sum"].device)
            max_possible = (idx + h).clamp(max=seq_len - 1) - idx
            assert (s["sum"] <= max_possible.unsqueeze(0).to(s["sum"].dtype) + 1e-2).all(), (
                f"layer {layer_idx} h={h} sum accumulator exceeds theoretical bound"
            )
            assert (s["topk_count"] <= max_possible.unsqueeze(0).to(s["topk_count"].dtype) + 1e-2).all()

    print(f"attention stats OK across {len(instr.attn_captures)} layers, horizons={HORIZONS}")
    print("M1 verification PASSED")


if __name__ == "__main__":
    main()
