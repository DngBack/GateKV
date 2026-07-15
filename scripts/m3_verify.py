"""M3 verification: causal ablation regret measurement, directionality sanity check.

On a small synthetic example with a known needle position, masking the needle token's KV
contribution at a given attention layer should cause noticeably higher regret (KL / NLL delta)
than masking an arbitrary filler token far from anything the question depends on.
"""

from __future__ import annotations

import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.ablation import measure_causal_regret
from gatekv.data.synthetic import build_eval_text, generate_repeated_needle, locate_token_span

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16
    ).to(device)
    model.eval()

    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "m3-toy", min_chars=1500, num_repeats=1)
    eval_text, answer_char_start, answer_char_end = build_eval_text(ex)

    encoding = tokenizer(eval_text, return_offsets_mapping=True, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    seq_len = input_ids.shape[1]
    print(f"seq_len={seq_len}")

    needle_tok_start, needle_tok_end = locate_token_span(
        tokenizer, eval_text, ex.marker_char_start, ex.marker_char_end
    )
    needle_position = (needle_tok_start + needle_tok_end) // 2
    answer_tok_start, answer_tok_end = locate_token_span(tokenizer, eval_text, answer_char_start, answer_char_end)
    # a filler token far before the needle, near the start of the head filler text
    filler_position = min(10, needle_tok_start - 5)
    assert 0 <= filler_position < needle_tok_start
    print(
        f"needle_position={needle_position} (span {needle_tok_start}-{needle_tok_end}), "
        f"filler_position={filler_position}, answer_span=({answer_tok_start},{answer_tok_end})"
    )

    with torch.inference_mode():
        baseline_logits = model(input_ids=input_ids).logits

    # sanity: does the baseline model actually predict the answer digits with any confidence?
    # (a precondition for the ablation test to mean anything — if the model can't use the
    # needle at all, we can't expect masking it to matter.)
    pred_ids = baseline_logits[0, answer_tok_start - 1 : answer_tok_end].argmax(dim=-1)
    predicted = tokenizer.decode(pred_ids)
    print(f"baseline greedy continuation at answer span: {predicted!r} (true answer: {ex.answer!r})")

    attn_layer_indices = [i for i, t in enumerate(model.config.layer_types) if t == "full_attention"]

    needle_regrets = []
    filler_regrets = []
    for layer_idx in attn_layer_indices:
        r_needle = measure_causal_regret(
            model, input_ids, layer_idx, needle_position, baseline_logits,
            query_start=answer_tok_start - 1, query_end=answer_tok_end,
        )
        r_filler = measure_causal_regret(
            model, input_ids, layer_idx, filler_position, baseline_logits,
            query_start=answer_tok_start - 1, query_end=answer_tok_end,
        )
        needle_regrets.append(r_needle)
        filler_regrets.append(r_filler)
        print(
            f"layer {layer_idx}: needle kl={r_needle.kl:.6f} nll_delta={r_needle.nll_delta:.6f} | "
            f"filler kl={r_filler.kl:.6f} nll_delta={r_filler.nll_delta:.6f}"
        )

    total_needle_kl = sum(r.kl for r in needle_regrets)
    total_filler_kl = sum(r.kl for r in filler_regrets)
    print(f"\nsum(kl) needle={total_needle_kl:.6f} filler={total_filler_kl:.6f}")
    assert total_needle_kl > total_filler_kl, "expected needle token to have higher aggregate regret than a filler token"

    max_needle_kl = max(r.kl for r in needle_regrets)
    max_filler_kl = max(r.kl for r in filler_regrets)
    print(f"max(kl) needle={max_needle_kl:.6f} filler={max_filler_kl:.6f}")
    assert max_needle_kl > max_filler_kl

    print("\nM3 verification PASSED")


if __name__ == "__main__":
    main()
