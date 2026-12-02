import pytest

torch = pytest.importorskip("torch")

from decision_attribution.mra import (
    METRIC_LABELS,
    centered_readout_energy_objective,
    gradient_times_input_importance,
)


def test_centered_energy_objective_is_shift_invariant() -> None:
    logits = torch.tensor([1.0, 3.0, -2.0])
    shifted = logits + 100.0
    torch.testing.assert_close(
        centered_readout_energy_objective(logits),
        centered_readout_energy_objective(shifted),
    )


def test_gradient_times_input_returns_one_score_per_token() -> None:
    embeddings = torch.randn(1, 4, 3, requires_grad=True)
    linear = torch.nn.Linear(3, 5, bias=False)
    logits = linear(embeddings[0, -1])
    objective = centered_readout_energy_objective(logits)
    importance = gradient_times_input_importance(embeddings, objective)
    assert importance.shape == (4,)
    assert torch.isfinite(importance).all()


def test_single_metric_is_exposed() -> None:
    assert list(METRIC_LABELS) == ["centered_active_readout_energy"]
