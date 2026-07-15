import random

from gatekv.data.synthetic import (
    generate_novel_irrelevant,
    generate_repeated_needle,
    generate_smooth_important,
)


def test_repeated_needle_marker_locates_the_needle_text():
    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "ex-0", min_chars=500)
    marker_text = ex.prompt[ex.marker_char_start : ex.marker_char_end]
    assert marker_text.startswith("The access code for")
    assert ex.answer in marker_text
    # the needle appears at least `num_repeats` times (default 3)
    assert ex.prompt.count("The access code for") >= 3


def test_novel_irrelevant_marker_is_the_anomalous_span():
    rng = random.Random(1)
    ex = generate_novel_irrelevant(rng, "ex-1", min_chars=300)
    marker_text = ex.prompt[ex.marker_char_start : ex.marker_char_end]
    assert len(marker_text) == 24
    assert ex.answer == ""


def test_smooth_important_marker_contains_the_answer():
    rng = random.Random(2)
    ex = generate_smooth_important(rng, "ex-2", min_chars=300)
    marker_text = ex.prompt[ex.marker_char_start : ex.marker_char_end]
    assert ex.answer.split()[0] in marker_text  # month name
    assert "activation date" in marker_text
