"""
Discounted Cash Flow (DCF) Domain Model
Pure, network-isolated implementation of DCF and Gordon Growth Terminal Value.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Any
import math
import numpy as np


@dataclass(frozen=True)
class CashFlowProjection:
    """Represents a single projected year's cash flow and present value."""
    year: int
    fcff: float
    discount_factor: float
    present_value: float


@dataclass(frozen=True)
class DCFParameters:
    """Inputs required for 5-Year DCF valuation with Gordon Growth Terminal Value."""
    base_fcff: float          # Starting Free Cash Flow to Firm ($M)
    growth_rate_5yr: float    # 5-year annual growth rate (decimal, e.g. 0.08 for 8.0%)
    wacc: float               # Weighted Average Cost of Capital (decimal, e.g. 0.09 for 9.0%)
    perpetual_growth: float   # Terminal growth rate (decimal, e.g. 0.025 for 2.5%)
    shares: float             # Diluted shares outstanding (Millions, e.g. 20.0)
    cash: float = 0.0         # Cash and cash equivalents ($M)
    debt: float = 0.0         # Total debt ($M)
    mid_year: bool = False    # True for mid-year discounting (t - 0.5), False for year-end

    def validate(self) -> None:
        """Validate financial parameters against theoretical domain constraints."""
        fields = {
            "base_fcff": self.base_fcff,
            "growth_rate_5yr": self.growth_rate_5yr,
            "wacc": self.wacc,
            "perpetual_growth": self.perpetual_growth,
            "shares": self.shares,
            "cash": self.cash,
            "debt": self.debt,
        }
        for name, val in fields.items():
            if not math.isfinite(val):
                raise ValueError(f"Field '{name}' must be a finite real number, got {val}")

        if self.base_fcff <= 0:
            raise ValueError(
                f"Base FCFF must be strictly positive, got {self.base_fcff}. "
                "Constant compound growth projection requires base FCFF > 0."
            )
        if self.growth_rate_5yr <= -1.0:
            raise ValueError(
                f"5-Year growth rate must be strictly greater than -1.0 (-100%), got {self.growth_rate_5yr:.2%}"
            )
        if self.shares <= 0:
            raise ValueError(f"Shares outstanding must be positive, got {self.shares}")
        if self.cash < 0:
            raise ValueError(f"Cash cannot be negative, got {self.cash}")
        if self.debt < 0:
            raise ValueError(f"Debt cannot be negative, got {self.debt}")
        if self.wacc <= self.perpetual_growth:
            raise ValueError(
                f"WACC ({self.wacc:.2%}) must be strictly greater than Perpetual Growth "
                f"({self.perpetual_growth:.2%}) for the Gordon Growth Model to converge."
            )
        if self.wacc <= 0:
            raise ValueError(f"WACC must be strictly positive, got {self.wacc:.2%}")



@dataclass(frozen=True)
class DCFResult:
    """Output metrics of a completed DCF valuation run."""
    parameters: DCFParameters
    projections: List[CashFlowProjection]
    sum_pv_fcff: float
    terminal_fcff: float
    terminal_value: float
    pv_terminal_value: float
    terminal_value_pct: Optional[float]
    enterprise_value: float
    net_debt: float
    equity_value: float
    intrinsic_value_per_share: float
    terminal_discount_factor: float = 0.0


def calculate_dcf(params: DCFParameters) -> DCFResult:
    """
    Executes a 5-Year Discounted Cash Flow valuation.
    
    Formulas:
        FCFF_t = FCFF_0 * (1 + g_1)^t
        DF_t = 1 / (1 + WACC)^(t - 0.5 if mid_year else t)
        PV(FCFF_t) = FCFF_t * DF_t
        FCFF_6 = FCFF_5 * (1 + g_2)
        TV_5 = FCFF_6 / (WACC - g_2)
        DF_TV = 1 / (1 + WACC)^5
        PV(TV) = TV_5 * DF_TV
        Enterprise Value = Sum(PV_FCFF) + PV(TV)
        Equity Value = Enterprise Value + Cash - Debt
        Intrinsic Value Per Share = Equity Value / Shares
    """
    params.validate()

    projections: List[CashFlowProjection] = []
    sum_pv_fcff = 0.0

    for year in range(1, 6):
        fcff = params.base_fcff * ((1.0 + params.growth_rate_5yr) ** year)
        t_exp = (year - 0.5) if params.mid_year else float(year)
        discount_factor = 1.0 / ((1.0 + params.wacc) ** t_exp)
        pv = fcff * discount_factor
        sum_pv_fcff += pv
        projections.append(CashFlowProjection(
            year=year,
            fcff=fcff,
            discount_factor=discount_factor,
            present_value=pv
        ))

    # Terminal Value via Gordon Growth Model
    terminal_fcff = projections[-1].fcff * (1.0 + params.perpetual_growth)
    terminal_value = terminal_fcff / (params.wacc - params.perpetual_growth)
    terminal_discount_factor = 1.0 / ((1.0 + params.wacc) ** 5)
    pv_terminal_value = terminal_value * terminal_discount_factor

    enterprise_value = sum_pv_fcff + pv_terminal_value
    terminal_value_pct = (pv_terminal_value / enterprise_value * 100.0) if enterprise_value > 0 else None

    net_debt = params.debt - params.cash
    equity_value = enterprise_value - net_debt
    intrinsic_value_per_share = equity_value / params.shares

    return DCFResult(
        parameters=params,
        projections=projections,
        sum_pv_fcff=sum_pv_fcff,
        terminal_fcff=terminal_fcff,
        terminal_value=terminal_value,
        pv_terminal_value=pv_terminal_value,
        terminal_value_pct=terminal_value_pct,
        enterprise_value=enterprise_value,
        net_debt=net_debt,
        equity_value=equity_value,
        intrinsic_value_per_share=intrinsic_value_per_share,
        terminal_discount_factor=terminal_discount_factor,
    )


def generate_sensitivity_matrix(
    params: DCFParameters,
    wacc_range: Optional[List[float]] = None,
    ltg_range: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Generates a 2D sensitivity matrix of share prices across WACC and Long-Term Growth rates.
    Centers axes on active WACC (+/- 1.5%, +/- 0.75%) and active perpetual growth (+/- 1.0%, +/- 0.5%)
    by default so that the center cell matrix[2][2] equals the base case.
    Uses vectorized NumPy broadcasting for high-throughput calculation.
    Invalid cells (wacc <= g) return NaN.
    """
    if wacc_range is None:
        wacc_range = [round(params.wacc + offset, 6) for offset in [-0.015, -0.0075, 0.0, 0.0075, 0.015]]
    if ltg_range is None:
        ltg_range = [round(params.perpetual_growth + offset, 6) for offset in [-0.010, -0.005, 0.0, 0.005, 0.010]]

    w_arr = np.array(wacc_range, dtype=float)[:, np.newaxis]   # (M, 1)
    g_arr = np.array(ltg_range, dtype=float)[np.newaxis, :]    # (1, N)

    t = np.arange(1, 6, dtype=float)[:, np.newaxis, np.newaxis]  # (5, 1, 1)
    fcff_t = params.base_fcff * ((1.0 + params.growth_rate_5yr) ** t)

    mid_year = getattr(params, "mid_year", False)
    t_exp = (t - 0.5) if mid_year else t
    pv_fcff_t = fcff_t / ((1.0 + w_arr) ** t_exp)   # (5, M, 1)
    sum_pv = pv_fcff_t.sum(axis=0)                  # (M, 1)

    fcff_5 = params.base_fcff * ((1.0 + params.growth_rate_5yr) ** 5)
    fcff_6 = fcff_5 * (1.0 + g_arr)                 # (1, N)

    spread = w_arr - g_arr                          # (M, N)
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = np.where(spread > 0, fcff_6 / spread, np.nan)
        pv_tv = tv / ((1.0 + w_arr) ** 5)
        ev = sum_pv + pv_tv
        net_debt = params.debt - params.cash
        equity_val = ev - net_debt
        price = np.where(spread > 0, equity_val / params.shares, np.nan)

    matrix: List[List[float]] = price.tolist()

    return {
        "wacc_range": wacc_range,
        "ltg_range": ltg_range,
        "matrix": matrix,
    }
