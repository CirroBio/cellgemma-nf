"""Train a replacement ExpressionDecoder on a user's own perturbation screen.

What this does and does not buy you is the single most important thing to be clear about:
**a decoder fixes the units, not the biology.** It learns to turn CellGemma's ranked list of
signed genes into expression values on your platform's sequencing depth and gene set. It
cannot teach the backbone a biology the backbone never saw. For a context far from the ten
datasets CellGemma was fine-tuned on you get correctly scaled numbers over a possibly wrong
ranking, which is worse than an obviously wrong answer because it looks right.

Why this is feasible at all: the decoder trains on *observed* data only. The 8B backbone is
never run, so there is no GPU in this path and the whole thing takes minutes on CPU. The
recipe is from the technical report, section M.1.3:

* 13-dim input (12 features plus the baseline value), BatchNorm1d, three 32-unit ReLU
  layers, a linear projection, and the eq. M.9 non-negative exponential bounding.
* Asymmetric MSE: overprediction of effect magnitude weighted ``alpha`` = 50 times harder
  than underprediction. This is why CellGemma's predictions are conservative.
* Adam, lr 1e-3, batches of 4,096 gene-level instances, **one epoch**.

Training also computes ``mean_delta_global`` (eq. M.6) from the same data. Without it no
prompt can be built for this context at all, which is the part people miss when they ask
for "just the decoder".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cellgemma_kit.constants import DECODER_TASK_ONE_HOT
from cellgemma_kit.decoder import BN_EPS, EPS, MAX_EXP_ARG

ALPHA = 50.0  # asymmetric MSE weight on overprediction
LEARNING_RATE = 1e-3
BATCH_SIZE = 4096
EPOCHS = 1
HIDDEN_DIMS = [32, 32, 32]
FEATURE_DIM = 12

# The report discards conditions that yield fewer than three pseudobulks.
MIN_PSEUDOBULKS = 3
MIN_CONDITIONS = 20
DEG_THRESHOLD = 3.7


@dataclass
class Pseudobulks:
    """log1p-normalized pseudobulk profiles, grouped by condition."""

    by_condition: dict[str, np.ndarray]
    genes: list[str]
    library_depth: float
    pseudobulk_k: int
    dropped: dict[str, int]


def build_pseudobulks(
    counts: Any,
    symbols: Sequence[str],
    labels: Sequence[str],
    genes: Sequence[str],
    *,
    pseudobulk_k: int,
    library_depth: float | None = None,
    seed: int = 0,
) -> Pseudobulks:
    """Micro-pseudobulk every condition, then normalize to a shared library depth.

    The depth is the median pseudobulk library size of this dataset unless one is given.
    It has to be a property of the whole dataset rather than of each condition: the depth is
    what a control profile will later be normalized to, and a per-condition depth would make
    the perturbation's own library size part of the prediction.
    """
    from cellgemma_kit.preprocess import _collapse_columns, balanced_kmeans_groups

    mapped, _ = _collapse_columns(counts, symbols, genes)
    labels = np.asarray([str(v) for v in labels])

    raw: dict[str, np.ndarray] = {}
    dropped: dict[str, int] = {}
    for condition in sorted(set(labels)):
        rows = np.flatnonzero(labels == condition)
        if len(rows) < pseudobulk_k * MIN_PSEUDOBULKS:
            dropped[condition] = len(rows)
            continue
        groups = balanced_kmeans_groups(mapped[rows], pseudobulk_k, seed=seed)
        if len(groups) < MIN_PSEUDOBULKS:
            dropped[condition] = len(rows)
            continue
        summed = np.vstack([
            np.asarray(mapped[rows[g]].sum(axis=0)).ravel() for g in groups
        ]).astype(np.float64)
        raw[condition] = summed

    if not raw:
        raise ValueError(
            f"No condition had enough cells for {MIN_PSEUDOBULKS} pseudobulks of "
            f"{pseudobulk_k} cells. Lower pseudobulk_k, or use a screen with more cells per "
            "condition."
        )

    sizes = np.concatenate([block.sum(axis=1) for block in raw.values()])
    depth = float(library_depth) if library_depth else float(np.median(sizes))

    by_condition = {
        condition: np.log1p(
            block / np.where(block.sum(axis=1, keepdims=True) > 0,
                             block.sum(axis=1, keepdims=True), 1) * depth
        ).astype(np.float32)
        for condition, block in raw.items()
    }
    return Pseudobulks(by_condition, list(genes), depth, pseudobulk_k, dropped)


def global_mean_delta(data: Pseudobulks, control_value: str) -> np.ndarray:
    """Eq. M.6: the dataset-wide average of (perturbed mean - control mean).

    Averaged over conditions rather than over pseudobulks, so a condition with many cells
    does not set the shift for the whole dataset.
    """
    if control_value not in data.by_condition:
        raise ValueError(
            f"The control value {control_value!r} is not among the conditions that survived "
            f"pseudobulking: {', '.join(sorted(data.by_condition))}"
        )
    control_mean = data.by_condition[control_value].mean(axis=0)
    deltas = [
        block.mean(axis=0) - control_mean
        for condition, block in data.by_condition.items()
        if condition != control_value
    ]
    if not deltas:
        raise ValueError("The screen has no perturbed conditions, only controls.")
    return np.mean(deltas, axis=0).astype(np.float32)


def pair_with_controls(
    perturbed: np.ndarray, controls: np.ndarray, *, seed: int = 0
) -> np.ndarray:
    """Match each perturbed pseudobulk to a control pseudobulk.

    Google used entropy-regularized optimal transport in PCA space (Sinkhorn with
    ``eps = 0.05 * mean(C)``) followed by a linear sum assignment, so that a perturbed
    pseudobulk is compared against the control cells it most resembles rather than against
    an arbitrary one. Without POT installed this falls back to a plain assignment on the
    cost matrix, which is the same objective without the entropic smoothing.

    Returns one control index per perturbed pseudobulk.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    cost = cdist(perturbed, controls, metric="euclidean")
    try:
        import ot

        epsilon = 0.05 * float(cost.mean())
        plan = ot.sinkhorn(
            np.ones(len(perturbed)) / len(perturbed),
            np.ones(len(controls)) / len(controls),
            cost,
            epsilon,
            numItermax=1000,
        )
        matrix = -plan  # assignment minimizes, and a large plan value is a good match
    except ImportError:
        warnings.warn(
            "POT is not installed, so controls are paired by direct assignment rather than "
            "entropy-regularized optimal transport. This adds nuisance variance to the "
            "training targets but still trains.",
            stacklevel=2,
        )
        matrix = cost

    # Assignment needs at least as many columns as rows; tile the controls if there are few.
    repeats = int(np.ceil(len(perturbed) / len(controls)))
    tiled = np.tile(matrix, (1, repeats))
    _, columns = linear_sum_assignment(tiled)
    return (columns % len(controls)).astype(int)


def wilcoxon_scores(perturbed: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Per-gene rank-sum z-score of perturbed against control pseudobulks."""
    from scipy.stats import ranksums

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        statistic, _ = ranksums(perturbed, control, axis=0)
    return np.nan_to_num(np.asarray(statistic, dtype=np.float32))


def build_instances(
    data: Pseudobulks,
    control_value: str,
    mean_delta: np.ndarray,
    *,
    deg_threshold: float = DEG_THRESHOLD,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Turn paired pseudobulks into (features, baselines, targets) at gene level.

    One training instance is one called gene of one perturbed pseudobulk. The features are
    exactly what the decoder sees at inference: whether the gene went up, its rank within
    its direction, how many genes went each way, and the conditioning regime.

    The row count is known before any row is built -- every selected gene of every
    pseudobulk produces exactly one -- so the arrays are allocated once and filled in
    place. Accumulating them as Python lists instead cost about 1.6 KB a row, which a
    screen of a few hundred perturbations turns into tens of gigabytes: a decoder run on
    3.3 GB of Norman 2019 exhausted a 32 GB task and was still thrashing when its eight
    hour budget ran out on 2026-12-13. At 56 bytes a row the same screen fits in about
    2 GB.
    """
    controls = data.by_condition[control_value]
    per_condition = []

    # Pass one: choose the called genes. wilcoxon_scores is the expensive part here, so it
    # runs once per condition and its result is carried to the fill below.
    prepared = []
    total = 0
    for condition, block in data.by_condition.items():
        if condition == control_value:
            continue
        paired = pair_with_controls(block, controls, seed=seed)
        scores = wilcoxon_scores(block, controls)
        selected = np.flatnonzero(np.abs(scores) >= deg_threshold)
        if selected.size == 0:
            per_condition.append({"condition": condition, "n_degs": 0, "n_instances": 0})
            continue
        prepared.append((block, paired, selected))
        total += len(block) * int(selected.size)
        per_condition.append({
            "condition": condition,
            "n_pseudobulks": int(len(block)),
            "n_degs": int(selected.size),
            "n_instances": int(len(block) * selected.size),
        })

    if total == 0:
        raise ValueError(
            f"No gene passed the Wilcoxon threshold of {deg_threshold} in any condition. "
            "Lower deg_threshold, or check that the perturbations had an effect."
        )

    one_hot = np.asarray(DECODER_TASK_ONE_HOT, dtype=np.float32)
    features = np.empty((total, 4 + one_hot.size), dtype=np.float32)
    baselines = np.empty(total, dtype=np.float32)
    targets = np.empty(total, dtype=np.float32)
    features[:, 4:] = one_hot

    at = 0
    for block, paired, selected in prepared:
        width = int(selected.size)
        for row, control_row in zip(block, paired):
            baseline = np.maximum(0.0, controls[control_row] + mean_delta)
            delta = row - baseline
            deltas = delta[selected]
            genes = selected[np.argsort(-np.abs(deltas))]
            # Ranks run within a direction, so the ups come first in effect-size order and
            # the downs after them, each counting from zero.
            rising = delta[genes] > 0
            genes = np.concatenate([genes[rising], genes[~rising]])
            n_up = int(rising.sum())
            n_down = width - n_up

            stop = at + width
            features[at:stop, 0] = np.concatenate([np.ones(n_up), np.zeros(n_down)])
            features[at:stop, 1] = np.concatenate([np.arange(n_up), np.arange(n_down)])
            features[at:stop, 2] = n_up
            features[at:stop, 3] = n_down
            baselines[at:stop] = baseline[genes]
            targets[at:stop] = delta[genes]
            at = stop

    return features, baselines, targets, {"per_condition": per_condition, "n_instances": total}

def _build_module():
    """The ExpressionDecoder as a torch module, keyed to match the published checkpoints."""
    import torch.nn as nn

    layers: list[nn.Module] = [nn.BatchNorm1d(FEATURE_DIM + 1)]
    width = FEATURE_DIM + 1
    for hidden in HIDDEN_DIMS:
        layers.extend([nn.Linear(width, hidden), nn.ReLU()])
        width = hidden
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def bounded_delta(raw, baseline):
    """Eq. M.9, in torch. The same arithmetic as ``cellgemma_kit.decoder.decoder_forward``.

    Positive shifts pass through. Negative ones are bent through an exponential so the
    predicted expression cannot go below zero: the most a gene can fall is its own baseline.
    """
    import torch

    safe = baseline - torch.where(raw >= 0, EPS, -EPS)
    negative = safe * (torch.exp(torch.clamp(raw / safe, max=MAX_EXP_ARG)) - 1.0)
    return torch.where(raw > 0, raw, negative) + EPS


def asymmetric_mse(predicted, observed, alpha: float = ALPHA):
    """Overprediction of magnitude costs ``alpha`` times more than underprediction."""
    import torch

    weight = torch.where(predicted.abs() > observed.abs(), alpha, 1.0)
    return (weight * (predicted - observed) ** 2).mean()


def train(
    features: np.ndarray,
    baselines: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float = ALPHA,
    learning_rate: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Train the decoder. Returns weights in the published checkpoint's key layout."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise RuntimeError(
            "Training the decoder needs PyTorch (CPU is enough). It is not in the CellGemma "
            "tools image; use the training image."
        ) from exc

    torch.manual_seed(seed)
    model = _build_module()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    x = torch.from_numpy(np.concatenate([features, baselines[:, None]], axis=1))
    base = torch.from_numpy(baselines)
    y = torch.from_numpy(targets)

    generator = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            if len(rows) < 2:
                continue  # BatchNorm needs more than one row in training mode
            optimizer.zero_grad()
            raw = model(x[rows]).squeeze(-1)
            loss = asymmetric_mse(bounded_delta(raw, base[rows]), y[rows], alpha)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

    model.eval()
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    weights = {f"mlp.{k}": v for k, v in state.items()}
    # The published checkpoints carry the input BatchNorm twice, as bn0.* and mlp.0.*, and
    # the NumPy decoder reads the bn0.* copy. Write both so either reader works.
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        weights[f"bn0.{suffix}"] = state[f"0.{suffix}"]
    weights.pop("mlp.0.num_batches_tracked", None)
    return weights, losses


def fidelity(
    weights: dict[str, np.ndarray],
    features: np.ndarray,
    baselines: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """How well the trained decoder reconstructs held-out observed expression."""
    from cellgemma_kit.decoder import decoder_forward

    predicted = decoder_forward(weights, features, baselines)
    observed_expression = baselines + targets
    predicted_expression = baselines + predicted
    residual_ss = float(((observed_expression - predicted_expression) ** 2).sum())
    total_ss = float(((observed_expression - observed_expression.mean()) ** 2).sum())
    return {
        "n_instances": int(len(targets)),
        "pearson_expression": round(float(np.corrcoef(observed_expression, predicted_expression)[0, 1]), 4),
        "pearson_delta": round(float(np.corrcoef(targets, predicted)[0, 1]), 4),
        "r2_expression": round(1.0 - residual_ss / total_ss, 4) if total_ss else None,
        "mean_abs_error": round(float(np.abs(targets - predicted).mean()), 6),
    }


def decoder_config() -> dict[str, Any]:
    """The ``config.json`` a trained decoder ships, matching the published decoders."""
    return {
        "input_dim": FEATURE_DIM,
        "hidden_dims": list(HIDDEN_DIMS),
        "output_dim": 1,
        "batch_norm": True,
        "activation": "relu",
        "output_bounding": "non_negative_exponential",
        "task_one_hot_index": 7,
    }


def bn_eps() -> float:
    """Exposed so a test can assert the torch and NumPy paths share the same epsilon."""
    return BN_EPS
