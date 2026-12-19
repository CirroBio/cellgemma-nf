"""Decoder training: the torch path must agree with the NumPy path it produces weights for."""

from __future__ import annotations

import numpy as np
import pytest

from cellgemma_cirro import training
from cellgemma_kit.decoder import decoder_forward


def test_torch_bounding_matches_the_numpy_decoder():
    # The decoder trains in torch and runs in NumPy. If eq. M.9 differs between the two,
    # training optimizes something the pipeline never computes.
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(0)
    raw = rng.normal(0, 1.5, 500).astype(np.float32)
    baseline = rng.uniform(0.01, 3.0, 500).astype(np.float32)

    from_torch = training.bounded_delta(
        torch.from_numpy(raw), torch.from_numpy(baseline)
    ).numpy()

    # The same arithmetic as decoder_forward's output stage, isolated.
    eps = 1e-6
    safe = baseline - np.where(raw >= 0, eps, -eps)
    negative = safe * (np.exp(np.minimum(raw / safe, 88.0)) - 1.0)
    from_numpy = np.where(raw > 0, raw, negative) + eps

    np.testing.assert_allclose(from_torch, from_numpy, rtol=1e-5, atol=1e-7)


def test_bounding_never_takes_expression_below_zero():
    torch = pytest.importorskip("torch")

    baseline = np.full(200, 0.5, dtype=np.float32)
    raw = np.linspace(-50, 5, 200).astype(np.float32)
    delta = training.bounded_delta(torch.from_numpy(raw), torch.from_numpy(baseline)).numpy()
    assert np.all(baseline + delta >= 0)


def test_asymmetric_loss_penalises_overprediction_fifty_times_harder():
    torch = pytest.importorskip("torch")

    observed = torch.tensor([1.0])
    over = training.asymmetric_mse(torch.tensor([2.0]), observed, alpha=training.ALPHA)
    under = training.asymmetric_mse(torch.tensor([0.0]), observed, alpha=training.ALPHA)
    assert float(over) == pytest.approx(float(under) * training.ALPHA)
    assert training.ALPHA == 50.0


def test_training_produces_weights_the_numpy_decoder_can_load():
    pytest.importorskip("torch")

    rng = np.random.default_rng(1)
    n = 4000
    features = np.zeros((n, 12), dtype=np.float32)
    features[:, 0] = rng.integers(0, 2, n)
    features[:, 1] = rng.integers(0, 500, n)
    features[:, 2] = 300
    features[:, 3] = 300
    features[:, 11] = 1.0
    baselines = rng.uniform(0.1, 2.0, n).astype(np.float32)
    # A learnable relationship: effect decays with rank, sign follows is_up.
    targets = (np.where(features[:, 0] > 0, 1.0, -1.0)
               * np.exp(-features[:, 1] / 200.0) * 0.4).astype(np.float32)

    weights, losses = training.train(features, baselines, targets, seed=0)
    assert losses
    # The published checkpoints carry the input BatchNorm under both names.
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        assert f"bn0.{suffix}" in weights
        assert f"mlp.0.{suffix}" in weights
    assert "mlp.0.num_batches_tracked" not in weights

    predicted = decoder_forward(weights, features, baselines)
    assert predicted.shape == (n,)
    assert np.all(np.isfinite(predicted))
    assert np.all(baselines + predicted >= 0)


def test_balanced_kmeans_makes_equal_groups_and_drops_the_remainder():
    pytest.importorskip("sklearn")
    from cellgemma_kit.preprocess import balanced_kmeans_groups

    rng = np.random.default_rng(2)
    counts = np.vstack([
        rng.poisson(5, (31, 40)),   # one population
        rng.poisson(20, (29, 40)),  # another
    ]).astype(np.float32)

    groups = balanced_kmeans_groups(counts, k=10, seed=0)
    assert len(groups) == 6  # 60 cells // 10, remainder dropped
    assert all(len(g) == 10 for g in groups)
    assigned = np.concatenate(groups)
    assert len(set(assigned.tolist())) == len(assigned)  # no cell used twice


def test_global_mean_delta_averages_over_conditions_not_pseudobulks():
    genes = ["A", "B"]
    data = training.Pseudobulks(
        by_condition={
            "ctrl": np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            "x": np.array([[3.0, 1.0]] * 10, dtype=np.float32),  # many pseudobulks
            "y": np.array([[1.0, 5.0]], dtype=np.float32),       # one pseudobulk
        },
        genes=genes, library_depth=1000.0, pseudobulk_k=3, dropped={},
    )
    delta = training.global_mean_delta(data, "ctrl")
    # x contributes +2 on A, y contributes +4 on B; each counts once despite the
    # difference in pseudobulk counts.
    np.testing.assert_allclose(delta, [1.0, 2.0], atol=1e-6)


def test_decoder_config_matches_what_the_loader_requires():
    from cellgemma_cirro.decoders import EXPECTED_HIDDEN_DIMS, EXPECTED_INPUT_DIM

    config = training.decoder_config()
    assert config["input_dim"] == EXPECTED_INPUT_DIM
    assert config["hidden_dims"] == EXPECTED_HIDDEN_DIMS
