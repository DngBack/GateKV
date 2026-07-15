"""M2 verification: synthetic + RULER dataset generators.

Generates N=20 examples per synthetic condition, tokenizes, checks the length distribution
lands in the target band, and spot-checks that markers are locatable and correctly typed.
Also loads a small slice of RULER and reports its (retokenized) length histogram.
"""

from __future__ import annotations

import os
import statistics

from transformers import AutoTokenizer

from gatekv.data import ruler, synthetic

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"
MIN_TOKENS, MAX_TOKENS = 3500, 4500


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)

    print("--- synthetic conditions ---")
    examples = synthetic.generate_batch(tokenizer, n_per_condition=20, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS)
    assert len(examples) == 60

    by_condition: dict[str, list[synthetic.SyntheticExample]] = {}
    for ex in examples:
        by_condition.setdefault(ex.condition, []).append(ex)

    for condition, exs in by_condition.items():
        lengths = [len(tokenizer(ex.prompt).input_ids) for ex in exs]
        in_band = sum(MIN_TOKENS <= n <= MAX_TOKENS for n in lengths)
        print(
            f"{condition}: n={len(exs)} in_band={in_band}/{len(exs)} "
            f"mean_tokens={statistics.mean(lengths):.0f} min={min(lengths)} max={max(lengths)}"
        )
        assert in_band == len(exs), f"{condition} has examples outside the target token band"

        for ex in exs:
            assert 0 <= ex.marker_char_start < ex.marker_char_end <= len(ex.prompt)
            tok_start, tok_end = synthetic.locate_token_span(
                tokenizer, ex.prompt, ex.marker_char_start, ex.marker_char_end
            )
            assert 0 <= tok_start <= tok_end < len(tokenizer(ex.prompt).input_ids)

    print("\nspot-check (1 example per condition):")
    for condition, exs in by_condition.items():
        ex = exs[0]
        marker_text = ex.prompt[ex.marker_char_start : ex.marker_char_end]
        print(f"[{condition}] marker={marker_text!r}")
        print(f"  question={ex.question!r} answer={ex.answer!r}")

    print("\n--- RULER (retokenized under LFM2 tokenizer) ---")
    lengths = ruler.token_length_histogram(tokenizer, config="4096", sample=300)
    print(
        f"n={len(lengths)} mean={statistics.mean(lengths):.0f} "
        f"min={min(lengths)} max={max(lengths)} "
        f"median={statistics.median(lengths):.0f}"
    )
    ruler_examples = ruler.load_ruler(tokenizer, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS, limit=20)
    print(f"ruler examples in [{MIN_TOKENS},{MAX_TOKENS}] band (first 300 scanned): {len(ruler_examples)}")
    if ruler_examples:
        print("example task types:", sorted({e.task for e in ruler_examples}))

    print("\nM2 verification PASSED")


if __name__ == "__main__":
    main()
