"""Synthetic long-context conditions that RULER's NIAH taxonomy doesn't cover.

These separate local ShortConv-novelty from global task-relevance — the crux of this study's
null-hypothesis test (does ShortConv-derived novelty track causal eviction regret, or just
surface entropy?):
  - repeated_needle: the same fact appears multiple times — can an early occurrence be evicted
    once a later one covers the same information?
  - novel_irrelevant: a locally anomalous span nothing ever queries — high novelty expected,
    ~zero causal regret expected.
  - smooth_important: the query target embedded in fluent, locally-predictable prose — low
    novelty despite being the one thing that matters; tests whether novelty-only scoring would
    wrongly evict it.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

_FILLER_SENTENCES = [
    "The quarterly report was filed on time and reviewed by the compliance team.",
    "Grass grows well in temperate climates with regular rainfall.",
    "The committee meets every second Tuesday to discuss ongoing projects.",
    "Most modern kitchens are equipped with energy-efficient appliances.",
    "The train departs from platform four at a quarter past the hour.",
    "Local libraries often host reading groups for children on weekends.",
    "The bridge was repainted last spring after years of weathering.",
    "Coffee consumption tends to rise during the colder months.",
    "The museum's new exhibit features artifacts from the Bronze Age.",
    "Traffic on the highway is usually lighter before seven in the morning.",
    "The bakery on Elm Street is known for its sourdough bread.",
    "Researchers published their findings in a peer-reviewed journal.",
    "The garden was replanted with native species this autumn.",
    "Volunteers collected litter along the riverbank over the weekend.",
    "The orchestra rehearses twice a week ahead of the spring concert.",
]


@dataclass
class SyntheticExample:
    example_id: str
    condition: str
    prompt: str
    question: str
    answer: str
    marker_char_start: int
    marker_char_end: int


def _filler_text(rng: random.Random, min_chars: int) -> str:
    parts: list[str] = []
    total = 0
    while total < min_chars:
        s = rng.choice(_FILLER_SENTENCES)
        parts.append(s)
        total += len(s) + 1
    return " ".join(parts)


def locate_token_span(
    tokenizer: PreTrainedTokenizerBase, text: str, char_start: int, char_end: int
) -> tuple[int, int]:
    """Maps a character span in `text` to an inclusive [start, end] token-index span via the
    tokenizer's offset mapping."""
    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    token_start = next(i for i, (s, e) in enumerate(offsets) if e > char_start)
    token_end = token_start
    for i, (s, e) in enumerate(offsets):
        if s < char_end:
            token_end = i
    return token_start, token_end


def generate_repeated_needle(
    rng: random.Random, example_id: str, min_chars: int, num_repeats: int = 3
) -> SyntheticExample:
    code = "".join(rng.choices(string.digits, k=5))
    keyword = rng.choice(["PROJECT", "SHIPMENT", "DEVICE", "ACCOUNT"]) + "-" + str(rng.randint(100, 999))
    needle = f"The access code for {keyword} is {code}."
    segments = [_filler_text(rng, min_chars // (num_repeats + 1)) for _ in range(num_repeats + 1)]

    prompt = segments[0]
    first_start: int | None = None
    for seg in segments[1:]:
        marker_start = len(prompt) + 1
        prompt = f"{prompt} {needle} {seg}"
        if first_start is None:
            first_start = marker_start
    assert first_start is not None
    return SyntheticExample(
        example_id=example_id,
        condition="repeated_needle",
        prompt=prompt,
        question=f"What is the access code for {keyword}?",
        answer=code,
        marker_char_start=first_start,
        marker_char_end=first_start + len(needle),
    )


def generate_novel_irrelevant(rng: random.Random, example_id: str, min_chars: int) -> SyntheticExample:
    anomaly = "".join(rng.choices(string.ascii_letters + string.digits + "@#$%^&*", k=24))
    head = _filler_text(rng, min_chars // 2)
    tail = _filler_text(rng, min_chars // 2)
    marker_start = len(head) + 1
    prompt = f"{head} {anomaly} {tail}"
    return SyntheticExample(
        example_id=example_id,
        condition="novel_irrelevant",
        prompt=prompt,
        question="Summarize the main topic of the text in one sentence.",
        answer="",  # no ground-truth answer: this condition is scored by regret, not accuracy
        marker_char_start=marker_start,
        marker_char_end=marker_start + len(anomaly),
    )


def generate_smooth_important(rng: random.Random, example_id: str, min_chars: int) -> SyntheticExample:
    month = rng.choice(["January", "March", "May", "July", "August", "October"])
    day = rng.randint(1, 28)
    carrier = (
        "After coordinating with all stakeholders and reviewing the rollout timeline, the "
        f"team agreed that the activation date would be set for {month} {day}th, pending "
        "final sign-off from the operations lead."
    )
    head = _filler_text(rng, min_chars // 2)
    tail = _filler_text(rng, min_chars // 2)
    marker_start = len(head) + 1
    prompt = f"{head} {carrier} {tail}"
    return SyntheticExample(
        example_id=example_id,
        condition="smooth_important",
        prompt=prompt,
        question="What activation date did the team agree on?",
        answer=f"{month} {day}",
        marker_char_start=marker_start,
        marker_char_end=marker_start + len(carrier),
    )


def build_eval_text(example: SyntheticExample) -> tuple[str, int, int]:
    """Appends the question (and, if there's a ground-truth answer, the answer itself) to the
    example's context prompt, so a forward pass actually has a reason to attend back to the
    needle — the bare context alone (as built by the generators above) has no downstream token
    whose prediction depends on it. Returns (full_text, answer_char_start, answer_char_end);
    the two are equal (empty span) when the example has no answer (novel_irrelevant)."""
    question_block = f"\n\nQuestion: {example.question}\nAnswer:"
    prefix = f"{example.prompt}{question_block}"
    if not example.answer:
        return prefix, len(prefix), len(prefix)
    answer_char_start = len(prefix) + 1
    full_text = f"{prefix} {example.answer}"
    return full_text, answer_char_start, answer_char_start + len(example.answer)


_GENERATORS = (generate_repeated_needle, generate_novel_irrelevant, generate_smooth_important)


def generate_batch(
    tokenizer: PreTrainedTokenizerBase,
    n_per_condition: int,
    min_tokens: int = 3500,
    max_tokens: int = 4500,
    seed: int = 0,
) -> list[SyntheticExample]:
    """Generates n_per_condition examples per condition, sized to land in [min_tokens, max_tokens]
    via a character-length estimate refined by a short measure-and-retry loop."""
    rng = random.Random(seed)
    target_mid = min_tokens + (max_tokens - min_tokens) / 2
    chars_per_token = 3.5  # starting estimate for English text; refined below per example
    examples = []
    for gen in _GENERATORS:
        for i in range(n_per_condition):
            target_chars = int(min_tokens * chars_per_token)
            ex = gen(rng, f"{gen.__name__}-{i}", target_chars)
            for _attempt in range(5):
                num_tokens = len(tokenizer(ex.prompt).input_ids)
                if min_tokens <= num_tokens <= max_tokens:
                    break
                if num_tokens > 0:
                    target_chars = int(target_chars * target_mid / num_tokens)
                ex = gen(rng, f"{gen.__name__}-{i}", target_chars)
            examples.append(ex)
    return examples
