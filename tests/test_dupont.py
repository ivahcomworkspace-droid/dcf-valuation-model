"""
Unit tests for fin_engine.dupont.
Validates 3-Stage DuPont decomposition and exact path delta attribution.
"""

import pytest
from fin_engine.dupont import calculate_dupont_3stage, decompose_dupont_delta


def test_dupont_3stage_decomposition():
    """
    Given:
      Net Income = $120M
      Revenue = $1,000M
      Total Assets = $800M
      Equity = $400M
    Then:
      Margin = 120 / 1000 = 12.0%
      Turnover = 1000 / 800 = 1.25x
      Leverage = 800 / 400 = 2.0x
      ROE = 12% * 1.25 * 2.0 = 30.0% (also 120 / 400 = 30.0%)
    """
    res = calculate_dupont_3stage(
        net_income=120.0,
        revenue=1000.0,
        total_assets=800.0,
        shareholders_equity=400.0
    )

    assert pytest.approx(res.net_profit_margin, abs=1e-5) == 0.12
    assert pytest.approx(res.asset_turnover, abs=1e-5) == 1.25
    assert pytest.approx(res.equity_multiplier, abs=1e-5) == 2.00
    assert pytest.approx(res.roe, abs=1e-5) == 0.30


def test_dupont_delta_attribution():
    """
    Period 0:
      Net Income = $100M, Revenue = $1000M, Assets = $1000M, Equity = $500M
      ROE_0 = 10% * 1.0 * 2.0 = 20.0%
    Period 1:
      Net Income = $180M, Revenue = $1200M, Assets = $1200M, Equity = $600M
      Margin: 180 / 1200 = 15.0%
      Turnover: 1200 / 1200 = 1.0x
      Leverage: 1200 / 600 = 2.0x
      ROE_1 = 15% * 1.0 * 2.0 = 30.0%
      Delta ROE = +10.0% (all driven by margin expansion)
    """
    t0 = calculate_dupont_3stage(100.0, 1000.0, 1000.0, 500.0)
    t1 = calculate_dupont_3stage(180.0, 1200.0, 1200.0, 600.0)

    attr = decompose_dupont_delta(t0, t1)

    assert pytest.approx(attr.delta_roe, abs=1e-5) == 0.10
    # Sum of effects must equal delta_roe exactly
    sum_effects = attr.margin_effect + attr.turnover_effect + attr.leverage_effect
    assert pytest.approx(sum_effects, abs=1e-5) == attr.delta_roe
    assert pytest.approx(attr.margin_effect, abs=1e-5) == 0.10
    assert pytest.approx(attr.turnover_effect, abs=1e-5) == 0.0
    assert pytest.approx(attr.leverage_effect, abs=1e-5) == 0.0


def test_dupont_negative_equity_raises_or_flags():
    """Verifies that negative shareholders_equity raises ValueError or sets negative_equity flag."""
    # By default, negative equity raises ValueError
    with pytest.raises(ValueError, match="negative"):
        calculate_dupont_3stage(
            net_income=50.0,
            revenue=500.0,
            total_assets=1000.0,
            shareholders_equity=-150.0
        )

    # When allow_negative_equity=True, sets negative_equity=True flag
    res = calculate_dupont_3stage(
        net_income=50.0,
        revenue=500.0,
        total_assets=1000.0,
        shareholders_equity=-150.0,
        allow_negative_equity=True
    )
    assert hasattr(res, "negative_equity")
    assert res.negative_equity is True


def test_dupont_near_zero_delta_roe_guard():
    """Verifies that when abs(delta_roe) < 1e-5, percent contributions are guarded to 0.0."""
    t0 = calculate_dupont_3stage(100.0, 1000.0, 1000.0, 500.0)  # ROE = 20.0%
    # Minimal perturbation with |delta_roe| < 1e-5
    t1 = calculate_dupont_3stage(100.001, 1000.0, 1000.0, 500.0)
    delta_roe = t1.roe - t0.roe
    assert abs(delta_roe) < 1e-5

    attr = decompose_dupont_delta(t0, t1)
    assert attr.pct_margin_contribution == 0.0
    assert attr.pct_turnover_contribution == 0.0
    assert attr.pct_leverage_contribution == 0.0
    assert attr.shapley_pct_margin == 0.0
    assert attr.shapley_pct_turnover == 0.0
    assert attr.shapley_pct_leverage == 0.0


def test_dupont_shapley_attribution():
    """
    Verifies that order-averaged Shapley attribution:
    1. Sums exactly to delta_roe with zero residual: shapley_M + shapley_T + shapley_L == delta_roe.
    2. Exactly matches the average across all 6 ordering permutations.
    """
    # Period 0: Margin=10%, Turnover=1.0x, Leverage=2.0x -> ROE=20%
    t0 = calculate_dupont_3stage(100.0, 1000.0, 1000.0, 500.0)
    # Period 1: Margin=12%, Turnover=1.1x, Leverage=2.2x -> ROE=29.04%
    t1 = calculate_dupont_3stage(132.0, 1100.0, 1000.0, 454.5454545)

    attr = decompose_dupont_delta(t0, t1)

    # Has Shapley fields
    assert hasattr(attr, "shapley_margin_effect")
    assert hasattr(attr, "shapley_turnover_effect")
    assert hasattr(attr, "shapley_leverage_effect")

    # Sum of Shapley effects equals delta_roe exactly within 1e-9
    shapley_sum = attr.shapley_margin_effect + attr.shapley_turnover_effect + attr.shapley_leverage_effect
    assert pytest.approx(shapley_sum, abs=1e-9) == attr.delta_roe

    # Verify against manual 6-permutation average for factor M
    M0, T0, L0 = t0.net_profit_margin, t0.asset_turnover, t0.equity_multiplier
    M1, T1, L1 = t1.net_profit_margin, t1.asset_turnover, t1.equity_multiplier
    dM = M1 - M0
    # Permutations:
    # M-T-L: dM * T0 * L0
    # M-L-T: dM * T0 * L0
    # T-M-L: dM * T1 * L0
    # L-M-T: dM * T0 * L1
    # T-L-M: dM * T1 * L1
    # L-T-M: dM * T1 * L1
    expected_shapley_M = (2*dM*T0*L0 + dM*T1*L0 + dM*T0*L1 + 2*dM*T1*L1) / 6.0
    assert pytest.approx(attr.shapley_margin_effect, abs=1e-9) == expected_shapley_M

