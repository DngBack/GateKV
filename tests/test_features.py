import torch

from gatekv import features


def test_input_innovation_zero_for_constant_sequence():
    U = torch.ones(1, 10, 4)
    score = features.input_innovation(U)
    assert score.shape == (1, 10)
    assert score[0, 0].item() == 0.0
    assert torch.allclose(score[:, 1:], torch.zeros_like(score[:, 1:]), atol=1e-6)


def test_input_innovation_detects_a_jump():
    U = torch.zeros(1, 5, 4)
    U[0, 3] = 10.0  # a sharp jump at position 3
    score = features.input_innovation(U)
    assert score[0, 3] > score[0, 1]
    assert score[0, 4] > score[0, 1]  # position 4 differs from the spike too


def test_multi_token_local_deviation_zero_for_constant_sequence():
    U = torch.full((1, 8, 4), 3.0)
    dev = features.multi_token_local_deviation(U, window=2)
    assert dev.shape == (1, 8)
    assert torch.allclose(dev[:, 1:], torch.zeros_like(dev[:, 1:]), atol=1e-5)


def test_multi_token_local_deviation_uses_only_available_history():
    U = torch.arange(5, dtype=torch.float32).view(1, 5, 1)
    dev = features.multi_token_local_deviation(U, window=2)
    # t=1: mean of [U_0] = 0, diff = 1 - 0 = 1, denom = |U_1|=1 -> score = 1
    assert torch.isclose(dev[0, 1], torch.tensor(1.0), atol=1e-4)
    # t=2: mean of [U_0, U_1] = 0.5, diff = 2 - 0.5 = 1.5, denom = |U_2|=2 -> score = 0.75
    assert torch.isclose(dev[0, 2], torch.tensor(0.75), atol=1e-4)


def test_gate_energy_shapes_and_values():
    B = torch.full((1, 6, 4), 2.0)
    C = torch.full((1, 6, 4), 3.0)
    rms_b, rms_c, mean_abs_bc = features.gate_energy(B, C)
    assert rms_b.shape == rms_c.shape == mean_abs_bc.shape == (1, 6)
    assert torch.allclose(rms_b, torch.full((1, 6), 2.0))
    assert torch.allclose(rms_c, torch.full((1, 6), 3.0))
    assert torch.allclose(mean_abs_bc, torch.full((1, 6), 6.0))


def test_past_self_contribution_ratio_pure_self():
    # If conv_out equals exactly the self-tap contribution, past ratio should be ~0.
    hidden, K = 4, 3
    conv_weight = torch.zeros(hidden, 1, K)
    conv_weight[:, 0, -1] = 1.0  # only the self tap is active
    Bx = torch.randn(1, 5, hidden)
    conv_out = Bx.clone()  # conv_out == self-tap * Bx == Bx
    ratio = features.past_self_contribution_ratio(Bx, conv_out, conv_weight)
    assert ratio.shape == (1, 5)
    assert torch.allclose(ratio, torch.zeros_like(ratio), atol=1e-5)


def test_past_self_contribution_ratio_pure_past():
    # If the self tap is zero, conv_out is entirely "past" contribution.
    hidden, K = 4, 3
    conv_weight = torch.zeros(hidden, 1, K)
    Bx = torch.randn(1, 5, hidden)
    conv_out = torch.randn(1, 5, hidden)
    ratio = features.past_self_contribution_ratio(Bx, conv_out, conv_weight)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4)
