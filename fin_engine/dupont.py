"""
3-Stage DuPont Analysis Engine
Decomposes Return on Equity (ROE) into Net Profit Margin, Asset Turnover, and Financial Leverage,
including delta attribution between periods or against a benchmark.
Completely isolated from network calls.
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class DuPont3StageResult:
    """Results of a single-period 3-Stage DuPont decomposition."""
    net_income: float            # $M
    revenue: float               # $M
    total_assets: float          # $M
    shareholders_equity: float   # $M
    
    # 3 Core Components
    net_profit_margin: float     # Net Income / Revenue
    asset_turnover: float        # Revenue / Total Assets
    equity_multiplier: float     # Total Assets / Shareholders' Equity (Financial Leverage)
    
    # Return on Equity
    roe: float                   # Net Income / Equity = Margin * Turnover * Leverage
    negative_equity: bool = False  # Flag indicating negative shareholders' equity / balance sheet insolvency


@dataclass(frozen=True)
class DuPontAttributionResult:
    """Attribution of delta in ROE between base period (t0) and current period (t1)."""
    base_roe: float
    current_roe: float
    delta_roe: float
    # Sequential path attribution
    margin_effect: float         # Contribution from change in Net Profit Margin
    turnover_effect: float       # Contribution from change in Asset Turnover
    leverage_effect: float       # Contribution from change in Financial Leverage
    
    # Percentage shares of the total change
    pct_margin_contribution: float
    pct_turnover_contribution: float
    pct_leverage_contribution: float

    # Order-averaged (Shapley) attribution
    shapley_margin_effect: float = 0.0
    shapley_turnover_effect: float = 0.0
    shapley_leverage_effect: float = 0.0
    shapley_pct_margin: float = 0.0
    shapley_pct_turnover: float = 0.0
    shapley_pct_leverage: float = 0.0


def calculate_dupont_3stage(
    net_income: float,
    revenue: float,
    total_assets: float,
    shareholders_equity: float,
    allow_negative_equity: bool = False
) -> DuPont3StageResult:
    """
    Computes 3-Stage DuPont decomposition:
        ROE = Net Profit Margin * Asset Turnover * Equity Multiplier
    """
    if revenue <= 0:
        raise ValueError(f"Revenue must be strictly positive, got {revenue}")
    if total_assets <= 0:
        raise ValueError(f"Total Assets must be strictly positive, got {total_assets}")
    if shareholders_equity == 0:
        raise ValueError("Shareholders' Equity cannot be zero.")
    if shareholders_equity < 0 and not allow_negative_equity:
        raise ValueError(
            f"Shareholders' Equity cannot be negative ({shareholders_equity:.2f}M). "
            "Negative net worth indicates balance sheet insolvency; ROE is mathematically distorted."
        )

    margin = net_income / revenue
    turnover = revenue / total_assets
    leverage = total_assets / shareholders_equity
    roe = margin * turnover * leverage

    return DuPont3StageResult(
        net_income=net_income,
        revenue=revenue,
        total_assets=total_assets,
        shareholders_equity=shareholders_equity,
        net_profit_margin=margin,
        asset_turnover=turnover,
        equity_multiplier=leverage,
        roe=roe,
        negative_equity=(shareholders_equity < 0)
    )


def decompose_dupont_delta(
    base: DuPont3StageResult,
    current: DuPont3StageResult
) -> DuPontAttributionResult:
    """
    Decomposes the delta in ROE between two periods into margin, turnover, and leverage effects.
    Provides both:
    1. Sequential exact path attribution:
       delta_roe = margin_effect + turnover_effect + leverage_effect (no residual).
    2. Order-averaged (Shapley) attribution:
       Averages across all 6 factor orderings, eliminating path-dependency bias.
    """
    delta_roe = current.roe - base.roe

    # 1. Sequential Step-by-step substitution:
    # Change margin holding turnover and leverage at base:
    margin_effect = (current.net_profit_margin - base.net_profit_margin) * base.asset_turnover * base.equity_multiplier
    # Change turnover with new margin, holding leverage at base:
    turnover_effect = current.net_profit_margin * (current.asset_turnover - base.asset_turnover) * base.equity_multiplier
    # Change leverage with new margin and new turnover:
    leverage_effect = current.net_profit_margin * current.asset_turnover * (current.equity_multiplier - base.equity_multiplier)

    # Guard % of delta ROE division when delta ROE is near zero (abs(delta_roe) < 1e-5)
    if abs(delta_roe) >= 1e-5:
        pct_margin = (margin_effect / delta_roe) * 100.0
        pct_turnover = (turnover_effect / delta_roe) * 100.0
        pct_leverage = (leverage_effect / delta_roe) * 100.0
    else:
        pct_margin = 0.0
        pct_turnover = 0.0
        pct_leverage = 0.0

    # 2. Order-averaged (Shapley) attribution across all 6 permutations:
    M0, T0, L0 = base.net_profit_margin, base.asset_turnover, base.equity_multiplier
    M1, T1, L1 = current.net_profit_margin, current.asset_turnover, current.equity_multiplier
    dM = M1 - M0
    dT = T1 - T0
    dL = L1 - L0

    shapley_margin = dM * (T0 * L0 + 0.5 * (dT * L0 + T0 * dL) + (1.0 / 3.0) * dT * dL)
    shapley_turnover = dT * (M0 * L0 + 0.5 * (dM * L0 + M0 * dL) + (1.0 / 3.0) * dM * dL)
    shapley_leverage = dL * (M0 * T0 + 0.5 * (dM * T0 + M0 * dT) + (1.0 / 3.0) * dM * dT)

    if abs(delta_roe) >= 1e-5:
        shapley_pct_margin = (shapley_margin / delta_roe) * 100.0
        shapley_pct_turnover = (shapley_turnover / delta_roe) * 100.0
        shapley_pct_leverage = (shapley_leverage / delta_roe) * 100.0
    else:
        shapley_pct_margin = 0.0
        shapley_pct_turnover = 0.0
        shapley_pct_leverage = 0.0

    return DuPontAttributionResult(
        base_roe=base.roe,
        current_roe=current.roe,
        delta_roe=delta_roe,
        margin_effect=margin_effect,
        turnover_effect=turnover_effect,
        leverage_effect=leverage_effect,
        pct_margin_contribution=pct_margin,
        pct_turnover_contribution=pct_turnover,
        pct_leverage_contribution=pct_leverage,
        shapley_margin_effect=shapley_margin,
        shapley_turnover_effect=shapley_turnover,
        shapley_leverage_effect=shapley_leverage,
        shapley_pct_margin=shapley_pct_margin,
        shapley_pct_turnover=shapley_pct_turnover,
        shapley_pct_leverage=shapley_pct_leverage
    )
