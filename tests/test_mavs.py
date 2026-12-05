from decision_attribution.mavs import (
    MavsBaselineTable,
    TokenBaseline,
    apply_mavs_baseline,
    load_mavs_baseline,
)


def test_baseline_correction_suppresses_above_average_tokens_only() -> None:
    table = MavsBaselineTable(
        tokens={
            1: TokenBaseline(count=20, relative_mean=1.5),
            2: TokenBaseline(count=20, relative_mean=0.5),
        },
        correction_alpha=2.0,
        prior_count=0.0,
    )

    result = apply_mavs_baseline([1, 2, 3], [1.0, 1.0, 1.0], table, prior=1.0)

    assert result.importances[0] < 1.0
    assert result.importances[1] == 1.0
    assert result.importances[2] == 1.0
    assert result.matched_tokens == 2


def test_packaged_baseline_loads() -> None:
    table = load_mavs_baseline()

    assert table.tokens
    assert table.correction_alpha == 5.0
    assert table.prior_count == 5.0
