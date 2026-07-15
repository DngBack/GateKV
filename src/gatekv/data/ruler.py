"""Load and retokenize the RULER NIAH-style benchmark for LFM2.

`simonjegou/ruler` is a pre-generated, ready-to-load mirror of NVIDIA's RULER — no need to run
RULER's own generator scripts. Its "4096" bucket was sized for a different (Llama-family)
tokenizer, so token counts under LFM2's tokenizer differ; examples are re-measured and filtered
to the target band here rather than trusted at face value.
"""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

DATASET_NAME = "simonjegou/ruler"


@dataclass
class RulerExample:
    example_id: str
    task: str
    context: str
    question: str
    answer_prefix: str
    answer: list[str]
    prompt: str
    num_tokens: int


def build_prompt(context: str, question: str, answer_prefix: str) -> str:
    return f"{context}\n\n{question}\n\n{answer_prefix}"


def build_eval_text(example: RulerExample) -> tuple[str, int, int]:
    """Appends the actual answer to `example.prompt` (context + question + answer_prefix). The
    bare prompt alone has no downstream token whose prediction depends on the needle — the same
    issue found and fixed for the synthetic generators (see synthetic.build_eval_text). Returns
    (full_text, answer_char_start, answer_char_end) for the *first* listed answer string."""
    answer = example.answer[0]
    answer_char_start = len(example.prompt) + 1
    full_text = f"{example.prompt} {answer}"
    return full_text, answer_char_start, answer_char_start + len(answer)


def token_length_histogram(
    tokenizer: PreTrainedTokenizerBase,
    config: str = "4096",
    split: str = "test",
    sample: int | None = 500,
) -> list[int]:
    """Token counts for prompts in the dataset (optionally subsampled), to inspect the actual
    length distribution under LFM2's tokenizer before deciding a filter band."""
    ds = load_dataset(DATASET_NAME, config, split=split)
    if sample is not None:
        ds = ds.select(range(min(sample, len(ds))))
    return [len(tokenizer(build_prompt(r["context"], r["question"], r["answer_prefix"])).input_ids) for r in ds]


def load_ruler(
    tokenizer: PreTrainedTokenizerBase,
    config: str = "4096",
    split: str = "test",
    min_tokens: int = 3500,
    max_tokens: int = 4500,
    limit: int | None = None,
    shuffle_seed: int | None = 0,
) -> list[RulerExample]:
    """Loads simonjegou/ruler and keeps only examples whose LFM2 token length falls in
    [min_tokens, max_tokens], stopping early once `limit` matching examples are found. Rows are
    grouped sequentially by task in the source dataset, so shuffled by default (shuffle_seed) —
    otherwise an early `limit` cutoff would silently return only the first task type."""
    ds = load_dataset(DATASET_NAME, config, split=split)
    if shuffle_seed is not None:
        ds = ds.shuffle(seed=shuffle_seed)
    examples = []
    for i, row in enumerate(ds):
        prompt = build_prompt(row["context"], row["question"], row["answer_prefix"])
        num_tokens = len(tokenizer(prompt).input_ids)
        if min_tokens <= num_tokens <= max_tokens:
            examples.append(
                RulerExample(
                    example_id=f"ruler-{config}-{i}",
                    task=row["task"],
                    context=row["context"],
                    question=row["question"],
                    answer_prefix=row["answer_prefix"],
                    answer=row["answer"],
                    prompt=prompt,
                    num_tokens=num_tokens,
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples
