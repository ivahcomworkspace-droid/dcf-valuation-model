"""
Unit tests for fin_engine.dcf.
Validates all calculations deterministically against the user's dashboard image benchmarks.
"""

import pytest
from fin_engine.dcf import (
    DCFParameters,
    calculate_dcf,
    generate_sensitivity_matrix,
)


@pytest.fixture
def benchmark_params() -> DCFParameters:
    """Standard baseline parameters matching the user's dashboard image."""
    return DCFParameters(
        base_fcff=100.0,
        growth_rate_5yr=0.08,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0
    )


def test_dcf_projections_and_present_values(benchmark_params):
    """Verifies 5-Year FCFF compounding and discounting."""
    res = calculate_dcf(benchmark_params)

    assert len(res.projections) == 5

    expected_fcff = [108.00, 116.64, 125.97, 136.05, 146.93]
    expected_pv = [99.08, 98.17, 97.27, 96.38, 95.50]

    for i, p in enumerate(res.projections):
        assert pytest.approx(p.fcff, abs=0.01) == expected_fcff[i]
        assert pytest.approx(p.present_value, abs=0.01) == expected_pv[i]

    assert pytest.approx(res.sum_pv_fcff, abs=0.05) == 486.41


def test_dcf_terminal_value_and_kpi_cards(benchmark_params):
    """Verifies Terminal Value, Enterprise Value, Equity Value, and Share Price."""
    res = calculate_dcf(benchmark_params)

    # Terminal Year Cash Flow (Year 6)
    assert pytest.approx(res.terminal_fcff, abs=0.01) == 150.61

    # Undiscounted Terminal Value: 150.606 / (0.09 - 0.025) = 2,317.02
    assert pytest.approx(res.terminal_value, abs=0.1) == 2317.02

    # PV of Terminal Value: 2,317.02 / 1.09^5 = 1,505.90
    assert pytest.approx(res.pv_terminal_value, abs=0.1) == 1505.90

    # Enterprise Value: 486.41 + 1,505.90 = 1,992.31M (Image displays $1,992M)
    assert round(res.enterprise_value) == 1992
    assert pytest.approx(res.enterprise_value, abs=0.1) == 1992.31

    # Terminal Value %: 1,505.90 / 1,992.31 = 75.59% (Image displays 76%)
    assert round(res.terminal_value_pct) == 76

    # Equity Value: 1,992.31 + 50 - 200 = 1,842.31M (Image displays $1,842M)
    assert round(res.equity_value) == 1842
    assert pytest.approx(res.equity_value, abs=0.1) == 1842.31

    # Intrinsic Value Per Share: 1,842.31 / 20 = $92.12 (Image displays $92.12)
    assert round(res.intrinsic_value_per_share, 2) == 92.12


def test_dcf_sensitivity_matrix_benchmark_cells(benchmark_params):
    """Verifies that key cells in the sensitivity matrix exactly match the image table."""
    matrix_data = generate_sensitivity_matrix(
        benchmark_params,
        wacc_range=[0.07, 0.08, 0.09, 0.10, 0.11],
        ltg_range=[0.015, 0.020, 0.025, 0.030, 0.035]
    )

    wacc_list = matrix_data["wacc_range"]
    ltg_list = matrix_data["ltg_range"]
    table = matrix_data["matrix"]

    # WACC 7.0%, LTG 1.5% -> $114.9
    w_idx = wacc_list.index(0.07)
    g_idx = ltg_list.index(0.015)
    assert round(table[w_idx][g_idx], 1) == 114.9

    # WACC 8.0%, LTG 2.0% -> $102.5
    w_idx = wacc_list.index(0.08)
    g_idx = ltg_list.index(0.020)
    assert round(table[w_idx][g_idx], 1) == 102.5

    # Baseline cell: WACC 9.0%, LTG 2.5% -> $92.1
    w_idx = wacc_list.index(0.09)
    g_idx = ltg_list.index(0.025)
    assert round(table[w_idx][g_idx], 1) == 92.1

    # WACC 10.0%, LTG 3.0% -> $83.3
    w_idx = wacc_list.index(0.10)
    g_idx = ltg_list.index(0.030)
    assert round(table[w_idx][g_idx], 1) == 83.3

    # WACC 11.0%, LTG 3.5% -> $75.7
    w_idx = wacc_list.index(0.11)
    g_idx = ltg_list.index(0.035)
    assert round(table[w_idx][g_idx], 1) == 75.7


def test_dcf_validation_constraints():
    """Verifies domain constraints and error handling."""
    # WACC <= Perpetual Growth
    with pytest.raises(ValueError, match="WACC .* must be strictly greater than Perpetual Growth"):
        calculate_dcf(DCFParameters(
            base_fcff=100.0,
            growth_rate_5yr=0.08,
            wacc=0.025,
            perpetual_growth=0.025,
            shares=20.0
        ))

    # Shares <= 0
    with pytest.raises(ValueError, match="Shares outstanding must be positive"):
        calculate_dcf(DCFParameters(
            base_fcff=100.0,
            growth_rate_5yr=0.08,
            wacc=0.09,
            perpetual_growth=0.025,
            shares=0.0
        ))


def _old_loop_sensitivity_matrix(params: DCFParameters, wacc_range, ltg_range):
    """Reference loop implementation kept only in tests to verify NumPy broadcast parity."""
    matrix = []
    for w in wacc_range:
        row = []
        for g in ltg_range:
            if w <= g:
                row.append(float("nan"))
                continue
            kwargs = dict(
                base_fcff=params.base_fcff,
                growth_rate_5yr=params.growth_rate_5yr,
                wacc=w,
                perpetual_growth=g,
                shares=params.shares,
                cash=params.cash,
                debt=params.debt,
            )
            if hasattr(params, "mid_year"):
                kwargs["mid_year"] = getattr(params, "mid_year")
            scenario_params = DCFParameters(**kwargs)
            res = calculate_dcf(scenario_params)
            row.append(res.intrinsic_value_per_share)
        matrix.append(row)
    return matrix


def test_sensitivity_matrix_centered_axes_and_nan(benchmark_params):
    """Verifies that sensitivity grid centers axes on active wacc and perpetual growth, returning NaN for w <= g."""
    import math
    import inspect
    import typing
    from fin_engine import dcf

    sig = inspect.signature(dcf.generate_sensitivity_matrix)
    # Check typing.Any instead of lowercase any
    assert sig.return_annotation == typing.Dict[str, typing.Any]

    # Test with custom params: wacc = 0.08, perpetual_growth = 0.02
    custom_params = DCFParameters(
        base_fcff=100.0,
        growth_rate_5yr=0.08,
        wacc=0.08,
        perpetual_growth=0.02,
        shares=20.0,
        cash=50.0,
        debt=200.0
    )
    res_base = calculate_dcf(custom_params)
    out = generate_sensitivity_matrix(custom_params)

    expected_wacc = [round(custom_params.wacc + offset, 6) for offset in [-0.015, -0.0075, 0.0, 0.0075, 0.015]]
    expected_ltg = [round(custom_params.perpetual_growth + offset, 6) for offset in [-0.010, -0.005, 0.0, 0.005, 0.010]]

    assert [round(x, 6) for x in out["wacc_range"]] == expected_wacc
    assert [round(x, 6) for x in out["ltg_range"]] == expected_ltg

    # Center cell [2][2] must equal base case
    center_val = out["matrix"][2][2]
    assert pytest.approx(center_val, abs=1e-9) == res_base.intrinsic_value_per_share

    # Broadcast version vs reference loop version parity within 1e-9
    ref_matrix = _old_loop_sensitivity_matrix(custom_params, out["wacc_range"], out["ltg_range"])
    for r in range(5):
        for c in range(5):
            val = out["matrix"][r][c]
            ref_val = ref_matrix[r][c]
            if math.isnan(ref_val):
                assert math.isnan(val), f"Expected NaN at [{r}][{c}], got {val}"
            else:
                assert pytest.approx(val, abs=1e-9) == ref_val


def test_true_discount_factor_and_mid_year():
    """Verifies true discount factor convention 1/(1+wacc)**t and optional mid_year flag (t - 0.5)."""
    params = DCFParameters(
        base_fcff=100.0,
        growth_rate_5yr=0.08,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0,
        mid_year=False
    )
    res = calculate_dcf(params)

    # True discount factor must be < 1.0 for positive WACC: 1 / (1 + wacc)^t
    for p in res.projections:
        expected_df = 1.0 / ((1.0 + params.wacc) ** p.year)
        assert pytest.approx(p.discount_factor, abs=1e-6) == expected_df
        assert pytest.approx(p.present_value, abs=1e-6) == p.fcff * expected_df

    # Mid-year convention: 1 / (1 + wacc)^(t - 0.5)
    params_mid = DCFParameters(
        base_fcff=100.0,
        growth_rate_5yr=0.08,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0,
        mid_year=True
    )
    res_mid = calculate_dcf(params_mid)

    for p in res_mid.projections:
        expected_df = 1.0 / ((1.0 + params_mid.wacc) ** (p.year - 0.5))
        assert pytest.approx(p.discount_factor, abs=1e-6) == expected_df
        assert pytest.approx(p.present_value, abs=1e-6) == p.fcff * expected_df

    # Mid-year PVs arrive 6 months earlier so sum of PVs must be strictly higher
    assert res_mid.sum_pv_fcff > res.sum_pv_fcff
    assert res_mid.enterprise_value > res.enterprise_value


def test_dcf_validate_hardening_and_ev_nonpositive():
    """Verifies math.isfinite checks, rejection of growth <= -1, cash/debt < 0, base_fcff <= 0, and None terminal_value_pct when EV <= 0."""
    import math

    # Non-finite values
    with pytest.raises(ValueError, match="must be a finite real number"):
        DCFParameters(base_fcff=float("nan"), growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0).validate()

    with pytest.raises(ValueError, match="must be a finite real number"):
        DCFParameters(base_fcff=100.0, growth_rate_5yr=float("inf"), wacc=0.09, perpetual_growth=0.025, shares=20.0).validate()

    # growth_rate_5yr <= -1
    with pytest.raises(ValueError, match="growth rate must be strictly greater than -1"):
        DCFParameters(base_fcff=100.0, growth_rate_5yr=-1.0, wacc=0.09, perpetual_growth=0.025, shares=20.0).validate()

    # negative cash or debt
    with pytest.raises(ValueError, match="Cash cannot be negative"):
        DCFParameters(base_fcff=100.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0, cash=-5.0).validate()

    with pytest.raises(ValueError, match="Debt cannot be negative"):
        DCFParameters(base_fcff=100.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0, debt=-10.0).validate()

    # base_fcff <= 0 rejected with clear message
    with pytest.raises(ValueError, match="Base FCFF must be strictly positive"):
        DCFParameters(base_fcff=0.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0).validate()

    with pytest.raises(ValueError, match="Base FCFF must be strictly positive"):
        DCFParameters(base_fcff=-50.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0).validate()

    # terminal_value_pct returns None when EV <= 0
    # Simulate a calculation where EV <= 0 by monkeypatching or testing the logic
    dummy_params = DCFParameters(base_fcff=100.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0)
    import fin_engine.dcf as dcf_mod
    original_validate = dummy_params.validate
    try:
        # If EV <= 0 (e.g. if sum_pv + pv_tv <= 0), terminal_value_pct must be None
        # We can verify by temporarily setting base_fcff to a negative value with validation bypassed
        dcf_mod.DCFParameters.validate = lambda self: None
        neg_params = DCFParameters(base_fcff=-100.0, growth_rate_5yr=0.08, wacc=0.09, perpetual_growth=0.025, shares=20.0)
        res_neg = calculate_dcf(neg_params)
        assert res_neg.enterprise_value < 0
        assert res_neg.terminal_value_pct is None
    finally:
        dcf_mod.DCFParameters.validate = original_validate




