import torch

from gatekv.sampling import assign_quadrants, sample_tokens_across_quadrants


def test_assign_quadrants_basic_split():
    attn = torch.tensor([1.0, 1.0, 5.0, 5.0])
    novelty = torch.tensor([1.0, 5.0, 1.0, 5.0])
    labels = assign_quadrants(attn, novelty)
    assert labels == [
        "low_attn_low_novelty",
        "low_attn_high_novelty",
        "high_attn_low_novelty",
        "high_attn_high_novelty",
    ]


def test_sample_tokens_across_quadrants_covers_all_quadrants():
    n = 200
    attn = torch.rand(n)
    novelty = torch.rand(n)
    samples = sample_tokens_across_quadrants(attn, novelty, budget=64, seed=0)
    quadrants = {s.quadrant for s in samples}
    assert quadrants == {
        "low_attn_low_novelty",
        "low_attn_high_novelty",
        "high_attn_low_novelty",
        "high_attn_high_novelty",
    }
    # roughly balanced: no quadrant should dominate the sample
    counts = {q: sum(1 for s in samples if s.quadrant == q) for q in quadrants}
    assert max(counts.values()) - min(counts.values()) <= 2


def test_sample_tokens_across_quadrants_respects_position_bounds():
    n = 100
    attn = torch.rand(n)
    novelty = torch.rand(n)
    samples = sample_tokens_across_quadrants(
        attn, novelty, budget=20, seed=1, min_kv_position=10, max_kv_position=30
    )
    assert all(10 <= s.kv_position < 30 for s in samples)
