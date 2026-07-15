import torch

from gatekv.attention_stats import reduce_heads_to_kv_groups, windowed_attention_stats


def test_reduce_heads_to_kv_groups_averages_contiguous_blocks():
    T = 3
    attn = torch.zeros(1, 4, T, T)  # 4 heads, 2 kv groups of size 2
    attn[0, 0] = 1.0
    attn[0, 1] = 3.0  # group 0 = heads {0,1} -> mean 2.0
    attn[0, 2] = 5.0
    attn[0, 3] = 7.0  # group 1 = heads {2,3} -> mean 6.0
    grouped = reduce_heads_to_kv_groups(attn, num_key_value_groups=2)
    assert grouped.shape == (2, T, T)
    assert torch.allclose(grouped[0], torch.full((T, T), 2.0))
    assert torch.allclose(grouped[1], torch.full((T, T), 6.0))


def test_reduce_heads_to_kv_groups_rejects_batch_gt_1():
    attn = torch.zeros(2, 4, 3, 3)
    try:
        reduce_heads_to_kv_groups(attn, num_key_value_groups=2)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_windowed_attention_stats_excludes_self_attention():
    T = 4
    attn = torch.zeros(1, T, T)
    attn[0, 1, 1] = 0.9  # self-attention at position 1, should be excluded
    stats = windowed_attention_stats(attn, horizons=(8,), top_k=2)
    assert stats[8]["sum"][0, 1].item() == 0.0
    assert stats[8]["max"][0, 1].item() == 0.0
    assert stats[8]["topk_count"][0, 1].item() == 0.0


def test_windowed_attention_stats_sum_and_max_and_horizon_cutoff():
    T = 5
    attn = torch.zeros(1, T, T)
    # KV position 0 receives attention from future queries at rows 1 (0.2) and 3 (0.5)
    attn[0, 1, 0] = 0.2
    attn[0, 3, 0] = 0.5
    stats_h1 = windowed_attention_stats(attn.clone(), horizons=(1,), top_k=1)
    # horizon=1 only sees query row 1 (position 0+1), not row 3
    assert torch.isclose(stats_h1[1]["sum"][0, 0], torch.tensor(0.2), atol=1e-6)
    assert torch.isclose(stats_h1[1]["max"][0, 0], torch.tensor(0.2), atol=1e-6)

    stats_h4 = windowed_attention_stats(attn.clone(), horizons=(4,), top_k=1)
    assert torch.isclose(stats_h4[4]["sum"][0, 0], torch.tensor(0.7), atol=1e-6)
    assert torch.isclose(stats_h4[4]["max"][0, 0], torch.tensor(0.5), atol=1e-6)


def test_windowed_attention_stats_topk_count_ignores_zero_valued_slots():
    # Row has only 1 nonzero entry but top_k=3 requested; the 2 zero-valued picks must not
    # count as "hits" for the columns they land on.
    T = 3
    attn = torch.zeros(1, T, T)
    attn[0, 2, 0] = 1.0  # query row 2 attends fully to key 0
    stats = windowed_attention_stats(attn, horizons=(2,), top_k=3)
    assert stats[2]["topk_count"][0, 0].item() == 1.0
    assert stats[2]["topk_count"][0, 1].item() == 0.0
    assert stats[2]["topk_count"][0, 2].item() == 0.0
