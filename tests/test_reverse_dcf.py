"""
Unit tests for fin_engine.reverse_dcf.
Validates the numerical solver, round-trip convergence, and boundary conditions.
"""

import pytest
from fin_engine.dcf import DCFParameters, calculate_dcf
from fin_engine.reverse_dcf import solve_implied_growth


def test_reverse_dcf_roundtrip_convergence():
    """
    Roundtrip test:
    Given g = 8.0%, Forward DCF computes price P = $92.1155.
    Reverse DCF must invert P back to g = 8.000% within tolerance.
    """
    baseline_params = DCFParameters(
        base_fcff=100.0,
        growth_rate_5yr=0.08,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0
    )
    forward_result = calculate_dcf(baseline_params)
    target_price = forward_result.intrinsic_value_per_share

    # Invert target price
    reverse_res = solve_implied_growth(
        target_price=target_price,
        base_fcff=100.0,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0
    )

    # Implied growth must equal 8.000%
    assert pytest.approx(reverse_res.implied_growth_rate, abs=1e-5) == 0.08
    assert reverse_res.pricing_error < 1e-4
    assert pytest.approx(reverse_res.validation_price, abs=1e-4) == target_price


def test_brentq_vs_binary_search_parity():
    """Verifies that SciPy BrentQ and the binary search fallback produce identical results."""
    target_price = 110.50

    res_brentq = solve_implied_growth(
        target_price=target_price,
        base_fcff=100.0,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0,
        force_fallback=False
    )

    res_binary = solve_implied_growth(
        target_price=target_price,
        base_fcff=100.0,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0,
        force_fallback=True
    )

    assert pytest.approx(res_brentq.implied_growth_rate, abs=1e-4) == res_binary.implied_growth_rate
    assert pytest.approx(res_brentq.validation_price, abs=1e-3) == target_price
    assert pytest.approx(res_binary.validation_price, abs=1e-3) == target_price


def test_reverse_dcf_monotonicity():
    """Verifies that higher market prices strictly imply higher growth expectations."""
    prices = [60.0, 75.0, 92.12, 110.0, 140.0]
    implied_growths = []

    for p in prices:
        r = solve_implied_growth(
            target_price=p,
            base_fcff=100.0,
            wacc=0.09,
            perpetual_growth=0.025,
            shares=20.0,
            cash=50.0,
            debt=200.0
        )
        implied_growths.append(r.implied_growth_rate)

    # Ensure strictly increasing
    for i in range(len(implied_growths) - 1):
        assert implied_growths[i] < implied_growths[i + 1]


def test_reverse_dcf_error_handling():
    """Verifies validation on non-positive share prices or impossible valuations."""
    with pytest.raises(ValueError, match="strictly positive"):
        solve_implied_growth(
            target_price=-10.0,
            base_fcff=100.0,
            wacc=0.09,
            perpetual_growth=0.025,
            shares=20.0
        )


def test_reverse_dcf_solver_method_is_brentq():
    """Verifies that SciPy BrentQ is the active solver method and outputs bracket_used and residual."""
    res = solve_implied_growth(
        target_price=92.12,
        base_fcff=100.0,
        wacc=0.09,
        perpetual_growth=0.025,
        shares=20.0,
        cash=50.0,
        debt=200.0
    )
    assert res.solver_method == "scipy.optimize.brentq"
    assert hasattr(res, "bracket_used")
    assert isinstance(res.bracket_used, tuple)
    assert len(res.bracket_used) == 2
    assert res.bracket_used[0] < res.bracket_used[1]
    assert hasattr(res, "residual")
    assert pytest.approx(res.residual, abs=1e-9) == abs(res.validation_price - 92.12)


def test_reverse_dcf_roundtrip_range():
    """
    Roundtrip test: forward DCF at growth g -> price -> reverse solve -> g,
    asserting equal within 1e-6 across a range of g and wacc values.
    """
    g_values = [-0.10, -0.05, 0.0, 0.05, 0.08, 0.15, 0.30]
    wacc_values = [0.07, 0.09, 0.12]

    for wacc in wacc_values:
        for g in g_values:
            forward_p = DCFParameters(
                base_fcff=100.0,
                growth_rate_5yr=g,
                wacc=wacc,
                perpetual_growth=0.025,
                shares=20.0,
                cash=50.0,
                debt=200.0
            )
            fwd_res = calculate_dcf(forward_p)
            price = fwd_res.intrinsic_value_per_share

            # Reverse solve
            rev_res = solve_implied_growth(
                target_price=price,
                base_fcff=100.0,
                wacc=wacc,
                perpetual_growth=0.025,
                shares=20.0,
                cash=50.0,
                debt=200.0,
                tol=1e-8
            )

            assert pytest.approx(rev_res.implied_growth_rate, abs=1e-6) == g, (
                f"Failed roundtrip for g={g}, wacc={wacc}: got {rev_res.implied_growth_rate}"
            )
            assert rev_res.residual < 1e-5

