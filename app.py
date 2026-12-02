"""Venture Fund Economics Lab: model, Streamlit application, and self-tests."""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, fields, replace
from datetime import datetime
from html import escape
from numbers import Real
from typing import Callable, Literal
from zoneinfo import ZoneInfo

import numpy as np
import numpy_financial as npf
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


MODEL_VERSION = "3.1.1"
PLANNING_LIMIT = 99
USD_TOLERANCE = 0.00001
TARGET = "Target fund size"
LP_DRIVEN = "LP-driven"
SIMPLE = "Simple"
DETAILED = "Detailed"
DEFAULT_CHECK = 500_000.0

BLUE = "#2468B1"
AMBER = "#E5A323"
PLUM = "#8754A1"
TEAL = "#008575"
CRIMSON = "#B63D50"
INK = "#252A34"
IVORY = "#F7F3EB"
PAPER = "#FFFCF7"
BORDER = "#DDD7CC"

DISCLAIMER = "Illustrative financial scenario model; not investment, legal, tax, or accounting advice."


@dataclass(frozen=True)
class OperatingBudget:
    compensation: float = 225_000.0
    benefits: float = 40_000.0
    technology: float = 20_000.0
    diligence: float = 15_000.0
    travel: float = 15_000.0
    portfolio_support: float = 15_000.0
    fundraising: float = 20_000.0

    @property
    def total(self) -> float:
        return math.fsum(getattr(self, item.name) for item in fields(self))


@dataclass(frozen=True)
class Scenario:
    mode: Literal["Target fund size", "LP-driven"] = TARGET
    target_size: float = 20_000_000.0
    lp_count: int = 40
    average_commitment: float = 500_000.0
    benchmark_commitment: float = 500_000.0
    gp_commitment: float = 0.0
    initial_fee: float = 0.02
    later_fee: float = 0.01
    carry: float = 0.20
    budget_mode: Literal["Simple", "Detailed"] = SIMPLE
    gp_cost: float = 350_000.0
    detailed: OperatingBudget = OperatingBudget()
    gp_inflation: float = 0.03
    starting_cash: float = 0.0
    fund_cost: float = 100_000.0
    organization: float = 0.0
    fund_inflation: float = 0.0
    life: int = 10
    investment_period: int = 5
    gross_moic: float = 2.5
    reserves: float = 0.40
    companies: int = 20
    initial_check: float | None = None
    hurdle: float = 0.0

    @property
    def operating_budget(self) -> float:
        return self.detailed.total if self.budget_mode == DETAILED else self.gp_cost


DEFAULT = Scenario()
WALKTHROUGH = replace(
    DEFAULT,
    target_size=50_000_000.0,
    lp_count=50,
    benchmark_commitment=1_000_000.0,
    gp_cost=750_000.0,
    gp_inflation=0.0,
)


@dataclass(frozen=True)
class Input:
    label: str
    minimum: float
    maximum: float | None
    slider_step: float
    unit: Literal["USD", "fraction", "multiple", "LPs", "years", "companies"]
    experiment_step: float


INPUTS = {
    "target_size": Input("Target fund size", 1e6, 500e6, 1e6, "USD", 5e6),
    "lp_count": Input("Number of LPs", 1, PLANNING_LIMIT, 1, "LPs", 5),
    "average_commitment": Input("Average LP commitment", 25e3, 10e6, 25e3, "USD", 100e3),
    "benchmark_commitment": Input("Benchmark LP commitment", 25e3, 10e6, 25e3, "USD", 100e3),
    "gp_commitment": Input("GP commitment", 0, 0.10, 0.005, "fraction", 0.01),
    "initial_fee": Input("Initial management fee", 0, 0.04, 0.0005, "fraction", 0.005),
    "later_fee": Input("Later management fee", 0, 0.03, 0.0005, "fraction", 0.0025),
    "carry": Input("Carried interest", 0, 0.35, 0.005, "fraction", 0.05),
    "gp_cost": Input("GP operating costs", 50e3, 10e6, 25e3, "USD", 100e3),
    "gp_inflation": Input("GP cost inflation", 0, 0.10, 0.005, "fraction", 0.01),
    "starting_cash": Input("Starting GP operating cash", 0, None, 25e3, "USD", 100e3),
    "fund_cost": Input("Annual fund expenses", 0, 5e6, 10e3, "USD", 50e3),
    "organization": Input("Organizational costs", 0, 1e6, 5e3, "USD", 25e3),
    "fund_inflation": Input("Fund cost inflation", 0, 0.10, 0.005, "fraction", 0.01),
    "life": Input("Fund life", 5, 15, 1, "years", 1),
    "investment_period": Input("Investment period", 2, 7, 1, "years", 1),
    "gross_moic": Input("Gross portfolio MOIC", 0, 10, 0.1, "multiple", 0.5),
    "reserves": Input("Follow-on reserves", 0, 0.70, 0.01, "fraction", 0.10),
    "companies": Input("Target company count", 5, 100, 1, "companies", 5),
    "initial_check": Input("Initial check benchmark", 0.01, None, 25e3, "USD", 100e3),
    "hurdle": Input("Preferred return hurdle", 0, 0.12, 0.005, "fraction", 0.02),
}

CATEGORY_LABELS = {
    "compensation": "Partner and employee compensation",
    "benefits": "Benefits and payroll costs",
    "technology": "Office and technology",
    "diligence": "Research and diligence",
    "travel": "Travel and sourcing",
    "portfolio_support": "Portfolio support",
    "fundraising": "Fundraising and marketing",
}
INPUTS.update(
    {
        f"detailed.{key}": Input(label, 0, 10e6, 5e3, "USD", 50e3)
        for key, label in CATEGORY_LABELS.items()
    }
)


def assumption(scenario: Scenario, key: str) -> str | int | float | None:
    if key.startswith("detailed."):
        return getattr(scenario.detailed, key.removeprefix("detailed."))
    return getattr(scenario, key)


def with_assumption(scenario: Scenario, key: str, value: str | int | float | None) -> Scenario:
    if key.startswith("detailed."):
        budget = replace(scenario.detailed, **{key.removeprefix("detailed."): value})
        return replace(scenario, detailed=budget)
    return replace(scenario, **{key: value})


def validate(scenario: Scenario) -> tuple[str, ...]:
    errors = []
    if scenario.mode not in (TARGET, LP_DRIVEN):
        errors.append("Choose a supported fundraising mode.")
    if scenario.budget_mode not in (SIMPLE, DETAILED):
        errors.append("Choose a supported operating budget mode.")

    for key, spec in INPUTS.items():
        value = assumption(scenario, key)
        if key == "initial_check" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            errors.append(f"{spec.label} requires a finite number.")
            continue
        if spec.unit in ("LPs", "years", "companies") and not isinstance(value, int):
            errors.append(f"{spec.label} requires a whole number.")
        if value < spec.minimum or (spec.maximum is not None and value > spec.maximum):
            errors.append(f"{spec.label} is outside its input range.")

    if not errors:
        if scenario.investment_period > scenario.life:
            errors.append("The investment period must fit within the fund life.")
        if scenario.budget_mode == DETAILED and not (
            50_000 - USD_TOLERANCE <= scenario.detailed.total <= 10_000_000 + USD_TOLERANCE
        ):
            errors.append("The detailed annual budget must total $50,000 to $10,000,000.")
    return tuple(errors)


@dataclass(frozen=True)
class Fundraising:
    total: float
    lp: float
    gp: float
    average: float
    required_count: int
    benchmark_capacity: float
    gap: float


@dataclass(frozen=True)
class CapitalBudget:
    fees: float
    expenses: float
    investable: float
    status: Literal["investable", "zero", "shortfall"]

    @property
    def shortfall(self) -> float:
        return max(0.0, -self.investable)


@dataclass(frozen=True)
class Year:
    year: int
    fee_rate: float
    fees: float
    operating_cost: float
    recurring_fund_cost: float
    organization: float
    cumulative_profit: float
    operating_cash: float
    deployed: float | None = None
    lp_call: float | None = None
    gp_call: float | None = None
    lp_distribution: float | None = None
    gp_distribution: float | None = None
    carry_distribution: float | None = None

    @property
    def fund_cost(self) -> float:
        return self.recurring_fund_cost + self.organization

    @property
    def operating_profit(self) -> float:
        return self.fees - self.operating_cost

    @property
    def margin(self) -> float | None:
        return self.operating_profit / self.fees if self.fees > 0 else None

    @property
    def coverage(self) -> float | None:
        return self.fees / self.operating_cost if self.operating_cost > 0 else None

    @property
    def net_lp_cash(self) -> float | None:
        if self.lp_call is None or self.lp_distribution is None:
            return None
        return self.lp_distribution - self.lp_call


@dataclass(frozen=True)
class GPEconomics:
    total_cost: float
    lifetime_profit: float
    first_loss: int | None
    minimum_cumulative: float
    minimum_cash: float
    additional_cash: float
    year_one_lp_break_even: float | None
    year_one_fund_break_even: float | None
    year_one_fee_break_even: float
    lifetime_fund_break_even: float | None
    max_lifetime_budget: float
    max_no_loss_budget: float
    year_one_supported: float
    fee_change_year: int | None


@dataclass(frozen=True)
class Portfolio:
    initial: float
    follow_on: float
    average_first: float
    average_total: float
    check_capacity: int | None
    gross_exits: float
    realized_moic: float | None
    lp_recovery_moic: float | None


@dataclass(frozen=True)
class Waterfall:
    lp_gross: float
    gp_distribution: float
    preference_accrued: float
    capital_returned: float
    preference_paid: float
    eligible_profit: float
    carry: float
    lp_residual: float
    lp_net: float


@dataclass(frozen=True)
class InvestorReturns:
    lp_share: float
    gp_share: float
    waterfall: Waterfall
    lp_moic: float
    lp_irr: float | None
    average_distribution: float
    average_profit: float
    gp_investment_profit: float
    gp_economic_profit: float


@dataclass(frozen=True)
class ModelResult:
    errors: tuple[str, ...] = ()
    fundraising: Fundraising | None = None
    capital: CapitalBudget | None = None
    gp: GPEconomics | None = None
    years: tuple[Year, ...] = ()
    portfolio: Portfolio | None = None
    investors: InvestorReturns | None = None


def required_lps(capital: float, benchmark: float) -> int:
    ratio = capital / benchmark
    nearest = round(ratio)
    return nearest if math.isclose(ratio, nearest, rel_tol=0, abs_tol=1e-10) else math.ceil(ratio)


def calculate_fundraising(scenario: Scenario) -> Fundraising:
    if scenario.mode == TARGET:
        total = scenario.target_size
        gp = total * scenario.gp_commitment
        lp = total - gp
    else:
        lp = scenario.lp_count * scenario.average_commitment
        total = lp / (1 - scenario.gp_commitment)
        gp = total - lp
    capacity = PLANNING_LIMIT * scenario.benchmark_commitment
    gap = lp - capacity
    return Fundraising(
        total, lp, gp, lp / scenario.lp_count,
        required_lps(lp, scenario.benchmark_commitment),
        capacity, gap if gap > USD_TOLERANCE else 0.0,
    )


def operating_years(scenario: Scenario, lp_commitments: float) -> tuple[Year, ...]:
    years = []
    cumulative = 0.0
    for year in range(1, scenario.life + 1):
        rate = scenario.initial_fee if year <= scenario.investment_period else scenario.later_fee
        fees = lp_commitments * rate
        operating_cost = scenario.operating_budget * (1 + scenario.gp_inflation) ** (year - 1)
        fund_cost = scenario.fund_cost * (1 + scenario.fund_inflation) ** (year - 1)
        cumulative += fees - operating_cost
        years.append(Year(
            year, rate, fees, operating_cost, fund_cost,
            scenario.organization if year == 1 else 0.0,
            cumulative, scenario.starting_cash + cumulative,
        ))
    return tuple(years)


def calculate_gp(scenario: Scenario, capital: Fundraising, years: tuple[Year, ...]) -> GPEconomics:
    initial_cost = scenario.operating_budget
    inflation_factors = [(1 + scenario.gp_inflation) ** index for index in range(scenario.life)]
    initial_rate = scenario.initial_fee
    later_rate = scenario.later_fee
    initial_years = scenario.investment_period
    lifetime_rate = initial_years * initial_rate + (scenario.life - initial_years) * later_rate
    total_cost = math.fsum(year.operating_cost for year in years)
    minimum_cumulative = min(0.0, *(year.cumulative_profit for year in years))
    minimum_cash = scenario.starting_cash + minimum_cumulative
    return GPEconomics(
        total_cost=total_cost,
        lifetime_profit=years[-1].cumulative_profit,
        first_loss=next((year.year for year in years if year.operating_profit < -USD_TOLERANCE), None),
        minimum_cumulative=minimum_cumulative,
        minimum_cash=minimum_cash,
        additional_cash=-minimum_cash if minimum_cash < -USD_TOLERANCE else 0.0,
        year_one_lp_break_even=initial_cost / initial_rate if initial_rate else None,
        year_one_fund_break_even=initial_cost / ((1 - scenario.gp_commitment) * initial_rate)
        if initial_rate else None,
        year_one_fee_break_even=initial_cost / capital.lp,
        lifetime_fund_break_even=total_cost / ((1 - scenario.gp_commitment) * lifetime_rate)
        if lifetime_rate else None,
        max_lifetime_budget=capital.lp * lifetime_rate / math.fsum(inflation_factors),
        max_no_loss_budget=min(
            year.fees / factor for year, factor in zip(years, inflation_factors, strict=True)
        ),
        year_one_supported=years[0].fees,
        fee_change_year=initial_years + 1
        if initial_years < scenario.life and initial_rate != later_rate else None,
    )


def calculate_waterfall(
    lp_capital: float, lp_calls: tuple[float, ...], lp_gross: float,
    gp_gross: float, hurdle: float, carry_rate: float,
) -> Waterfall:
    preference = math.fsum(
        call * math.expm1((len(lp_calls) - index - 1) * math.log1p(hurdle))
        for index, call in enumerate(lp_calls)
    )
    residual = max(0.0, lp_gross - lp_capital - preference)
    if residual < USD_TOLERANCE:
        residual = 0.0
    carry = carry_rate * residual
    return Waterfall(
        lp_gross=lp_gross,
        gp_distribution=gp_gross,
        preference_accrued=preference,
        capital_returned=min(lp_gross, lp_capital),
        preference_paid=min(max(0.0, lp_gross - lp_capital), preference),
        eligible_profit=residual,
        carry=carry,
        lp_residual=residual - carry,
        lp_net=lp_gross - carry,
    )


def calculate_scenario(scenario: Scenario) -> ModelResult:
    """Evaluate a complete scenario without mutating inputs or using UI state."""
    errors = validate(scenario)
    if errors:
        return ModelResult(errors=errors)

    fundraising = calculate_fundraising(scenario)
    years = operating_years(scenario, fundraising.lp)
    gp = calculate_gp(scenario, fundraising, years)
    fees = math.fsum(year.fees for year in years)
    expenses = math.fsum(year.fund_cost for year in years)
    deployable = math.fsum((fundraising.total, -fees, -expenses))
    if deployable < -USD_TOLERANCE:
        return ModelResult(
            fundraising=fundraising, capital=CapitalBudget(fees, expenses, deployable, "shortfall"),
            gp=gp, years=years,
        )
    if deployable <= USD_TOLERANCE:
        deployable = 0.0
    budget = CapitalBudget(fees, expenses, deployable, "investable" if deployable else "zero")

    non_fee_capital = fundraising.total - fees
    lp_non_fee = fundraising.lp - fees
    if non_fee_capital <= 0 or lp_non_fee < 0:
        return ModelResult(
            errors=("The fee schedule leaves an invalid non-fee capital allocation.",),
            fundraising=fundraising, capital=budget, gp=gp, years=years,
        )
    lp_share = lp_non_fee / non_fee_capital
    gp_share = fundraising.gp / non_fee_capital
    if not (0 <= lp_share <= 1 and 0 <= gp_share <= 1):
        return ModelResult(
            errors=("The allocation requires LP and GP shares between zero and one.",),
            fundraising=fundraising, capital=budget, gp=gp, years=years,
        )

    deployment = tuple(
        deployable / scenario.investment_period if year.year <= scenario.investment_period else 0.0
        for year in years
    )
    non_fee_calls = tuple(
        invested + year.fund_cost for invested, year in zip(deployment, years, strict=True)
    )
    lp_calls = tuple(
        year.fees + lp_share * call for year, call in zip(years, non_fee_calls, strict=True)
    )
    gp_calls = tuple(gp_share * call for call in non_fee_calls)
    gross_exits = deployable * scenario.gross_moic
    waterfall = calculate_waterfall(
        fundraising.lp, lp_calls, lp_share * gross_exits, gp_share * gross_exits,
        scenario.hurdle, scenario.carry,
    )
    years = tuple(
        replace(
            year, deployed=invested, lp_call=lp_call, gp_call=gp_call,
            lp_distribution=waterfall.lp_net if year.year == scenario.life else 0.0,
            gp_distribution=waterfall.gp_distribution if year.year == scenario.life else 0.0,
            carry_distribution=waterfall.carry if year.year == scenario.life else 0.0,
        )
        for year, invested, lp_call, gp_call in zip(years, deployment, lp_calls, gp_calls, strict=True)
    )
    cash_flows = [0.0, *(year.net_lp_cash for year in years)]
    irr = float(npf.irr(cash_flows)) if cash_flows[-1] > 0 and min(cash_flows) < 0 else None
    if irr is not None and not math.isfinite(irr):
        irr = None

    first_checks = deployable * (1 - scenario.reserves)
    check_capacity = None
    if scenario.initial_check is not None:
        ratio = first_checks / scenario.initial_check
        # Allow for floating-point rounding at an exact whole-check boundary.
        check_capacity = math.floor(ratio + 4 * math.ulp(ratio))
    portfolio = Portfolio(
        initial=first_checks,
        follow_on=deployable * scenario.reserves,
        average_first=first_checks / scenario.companies,
        average_total=deployable / scenario.companies,
        check_capacity=check_capacity,
        gross_exits=gross_exits,
        realized_moic=scenario.gross_moic if deployable else None,
        lp_recovery_moic=fundraising.lp / (lp_share * deployable) if lp_share * deployable > 0 else None,
    )
    gp_investment_profit = waterfall.gp_distribution - fundraising.gp
    investors = InvestorReturns(
        lp_share=lp_share,
        gp_share=gp_share,
        waterfall=waterfall,
        lp_moic=waterfall.lp_net / fundraising.lp,
        lp_irr=irr,
        average_distribution=waterfall.lp_net / scenario.lp_count,
        average_profit=(waterfall.lp_net - fundraising.lp) / scenario.lp_count,
        gp_investment_profit=gp_investment_profit,
        gp_economic_profit=gp.lifetime_profit + waterfall.carry + gp_investment_profit,
    )
    return ModelResult(fundraising=fundraising, capital=budget, gp=gp, years=years,
                       portfolio=portfolio, investors=investors)


SOURCES = {
    "ILPA Principles 3.0": "https://ilpa.org/wp-content/uploads/2019/06/ILPA-Principles-3.0_2019.pdf",
    "SEC private funds overview": "https://www.sec.gov/resources-small-businesses/capital-raising-building-blocks/private-funds",
    "Streamlit Community Cloud deployment": "https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app",
    "Streamlit widget callbacks": "https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state",
    "Streamlit configuration options": "https://docs.streamlit.io/develop/api-reference/configuration/st.set_option",
    "Streamlit HTML": "https://docs.streamlit.io/develop/api-reference/text/st.html",
    "Streamlit theming": "https://docs.streamlit.io/develop/concepts/configuration/theming",
    "WCAG use of color": "https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html",
    "WCAG text contrast": "https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html",
    "WCAG non-text contrast": "https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html",
}

CONVENTIONS = (
    "Annual management fees use original limited partner (LP) commitments in both fee periods.",
    "The general partner (GP) pays its own operating costs. Fund-borne expenses and fees use fund commitments.",
    "LPs pay the fees. Investments, fund expenses, and gross proceeds follow the shares of commitments available after fees.",
    "Calls occur at year-end. Investments deploy evenly during the investment period. Full liquidation follows the final-year calls.",
    "The whole-fund waterfall returns LP contributions and pays any funded preference before a no-catch-up carry split.",
    "The 99-LP cap is a scenario planning constraint. Actual fundraising depends on investor demand and applicable rules.",
    "Coverage retains annual operating surpluses. Cash timing within each year is outside the model.",
    "A negative investment balance suppresses deployment, investor cash flows, and waterfall results.",
    "Balances within $0.00001 of zero are treated as zero. Intermediate values retain calculation precision.",
)


@dataclass(frozen=True)
class Guide:
    label: str
    definition: str
    gp: str
    lp: str
    limitation: str
    formula: str
    metrics: tuple[str, ...]
    question: str
    classification: Literal["editable", "derived", "fixed constraint"] = "editable"
    drivers: tuple[str, ...] = ()


PARAMETER_GUIDE = {
    "mode": Guide(
        "Fundraising mode",
        "Choose whether to work backward from a fund target or build the fund from investor commitments.",
        "Target mode sets the total fund. LP-driven mode sets the number and average size of limited partner commitments.",
        "Target mode calculates the average LP commitment. In LP-driven mode the selected average drives total commitments.",
        "Each mode uses the last entered value for its active input. Both modes assume commitments are available when called.",
        "Target: LP commitments = target × (1 − GP share). LP-driven: total = LP count × average ÷ (1 − GP share).",
        ("total", "average", "year_one_profit"),
        "Which number is already anchored in your fundraising conversations?",
    ),
    "target_size": Guide(
        "Target fund size",
        "The fund target is the total amount of capital the general partner and limited partners commit to the fund.",
        "A higher target can support more fee revenue at fixed rates. Fixed administrative costs can take a smaller share.",
        "A higher target requires larger average commitments if the LP count and GP share stay fixed.",
        "Fundraising demand, the team's investing capacity, and the availability of opportunities require separate assessment.",
        "LP commitments = target × (1 − GP share). Required average commitment = LP commitments ÷ LP count.",
        ("average", "year_one_profit", "investable"),
        "How much of the higher target could the team deploy within its strategy?",
        drivers=("mode", "average_commitment", "lp_count"),
    ),
    "lp_count": Guide(
        "Number of LPs",
        "This is the modeled number of limited partners sharing the LP portion of the fund.",
        "Adding LPs at a fixed target reduces the required average. At a fixed average commitment, it increases fund size.",
        "The displayed average divides LP commitments equally for illustration. Actual commitments can vary by investor.",
        "More relationships can increase administrative work. The model keeps the selected operating budget independent of LP count.",
        "Target: average = LP commitments ÷ count. LP-driven: LP commitments = count × average.",
        ("average", "total", "lp_multiple"),
        "How would the team support a larger group of investors?",
    ),
    "average_commitment": Guide(
        "Average LP commitment",
        "This is the modeled commitment per limited partner, before the fund calls capital over time.",
        "In LP-driven mode, larger average commitments raise more capital at the same LP count and GP share.",
        "In target mode the average is calculated from the LP capital requirement. A higher average can narrow the investor pool.",
        "The model uses one average and leaves variation in check sizes and concentration to the user.",
        "In target mode, average = LP commitments ÷ LP count. In LP-driven mode, multiply the entered average by LP count.",
        ("total", "required_count", "year_one_profit"),
        "What range of commitment sizes do your prospective LPs typically consider?",
        drivers=("mode", "target_size", "lp_count"),
    ),
    "benchmark_commitment": Guide(
        "Benchmark LP commitment",
        "This is a planning check size for estimating the number of limited partners a fund would need.",
        "A larger benchmark lowers the required count for a given LP capital target and can narrow a planning gap.",
        "The benchmark is independent of the actual modeled investor count and average commitment.",
        "Use a benchmark grounded in investor discussions. Only the planning outputs respond to this assumption.",
        "Required count = round up(LP commitments ÷ benchmark). Capacity = 99 × benchmark.",
        ("required_count", "benchmark_capacity", "fundraising_gap"),
        "What commitment size would be realistic for the next group of investors?",
    ),
    "planning_limit": Guide(
        "99-LP planning constraint",
        "This lab uses 99 limited partners as the largest modeled investor count.",
        "Compare the unconstrained required count with 99 to see whether the benchmark supports the LP capital target.",
        "Required check sizes can still be high within the planning limit. Actual access depends on the offering.",
        "Eligibility, counting rules, and exemptions vary with the fund and jurisdiction. Seek qualified advice for a real offering.",
        "Maximum LP capital = 99 × benchmark. Gap = max(0, required LP commitments − maximum LP capital).",
        ("required_count", "benchmark_capacity", "fundraising_gap"),
        "Would a different target or investor check size close the planning gap?",
        "fixed constraint", ("benchmark_commitment", "target_size", "average_commitment"),
    ),
    "gp_commitment": Guide(
        "GP commitment",
        "This is the general partner's own investment as a share of total fund commitments.",
        "At a fixed fund target, a higher GP share lowers the LP fee base. With fixed LP commitments, it increases fund size.",
        "A GP commitment shares fund investment risk. It changes the LP portion of non-fee expenses and investment proceeds.",
        "GP capital is at risk. The sponsor's investment profit and carried interest are separate economic results.",
        "Target mode: GP commitment = total × GP share. LP-driven: total = LP commitments ÷ (1 − GP share).",
        ("lp_capital", "year_one_profit", "gp_investment_profit"),
        "How much fund exposure can the GP finance from its own resources?",
    ),
    "initial_fee": Guide(
        "Initial management fee",
        "The annual fee pays the management company to run the fund during its investment period.",
        "A higher fee adds recurring revenue and can fund a larger operating budget.",
        "The fee uses commitments that could otherwise finance portfolio investments.",
        "Actual agreements may use different fee bases. The model holds the gross portfolio multiple fixed when fees change.",
        "Annual fee = original LP commitments × initial rate through the investment period. Investable capital deducts all fees.",
        ("year_one_profit", "investable", "lp_multiple"),
        "What operating capacity would justify the added fee?",
    ),
    "later_fee": Guide(
        "Later management fee",
        "This annual rate applies after the investment period while the fund continues to operate.",
        "A lower later rate can create an operating deficit in the first year after the investment period.",
        "A lower later rate leaves more capital in the investment budget, holding the other assumptions fixed.",
        "Actual post-investment fees can use invested cost or another base. Both periods here use original LP commitments.",
        "Later fees = original LP commitments × later rate in Years J + 1 through T.",
        ("lifetime_profit", "cash_required", "investable"),
        "What ongoing support does the portfolio require after the investment period?",
    ),
    "carry": Guide(
        "Carried interest",
        "Carry is the sponsor's share of the LP portion of eligible profit at liquidation.",
        "Carry can materially affect lifetime sponsor economics. Recurring operating expenses need separate funding until liquidation.",
        "Higher carry reduces net LP distributions when proceeds exceed contributed LP capital and the accrued preference.",
        "Fund agreements can use catch-ups, clawbacks, and other distribution structures. This model applies a whole-fund split with zero catch-up.",
        "Carry = carry rate × max(0, LP gross proceeds − LP contributions − accrued preference).",
        ("carry", "lp_distributions", "gp_economic_profit"),
        "How do the carry rate and preferred return work together in this scenario?",
    ),
    "budget_mode": Guide(
        "GP budget mode",
        "Choose a single annual cost or build the management company's annual budget from spending categories.",
        "Detailed mode makes people, overhead, and portfolio support costs visible and uses their total as the Year 1 budget.",
        "The management company uses fee revenue to pay its operating bills. Fund-level costs are entered separately.",
        "An operating budget is a resource assumption. Portfolio performance follows the selected gross return multiple.",
        "Year 1 GP cost = simple input in Simple mode or the sum of detailed categories in Detailed mode.",
        ("year_one_profit", "cash_required", "investable"),
        "Would itemizing costs change your view of what the team needs to operate?",
    ),
    "gp_cost": Guide(
        "GP operating costs",
        "These are Year 1 management company expenses for people, diligence, operations, and related work.",
        "Higher operating costs reduce operating profit and raise the fee revenue needed to break even.",
        "The fund already accounts for management fees. GP operating costs enter the management company's budget.",
        "More spending can change the services a team provides. The modeled portfolio multiple stays an independent assumption.",
        "Annual GP cost = Year 1 GP cost × (1 + GP inflation) raised to year minus one.",
        ("year_one_profit", "year_one_break_even", "investable"),
        "Which costs would continue after the fund stops making initial investments?",
        drivers=("budget_mode", "detailed_budget_total"),
    ),
    "detailed_budget_total": Guide(
        "Detailed operating budget total",
        "The total combines the management company's seven Year 1 budget categories.",
        "In Detailed mode this total drives operating costs and changes the break-even revenue the team needs.",
        "The spending mix may shape service capacity in practice. The model keeps fund-borne fees and expenses separate.",
        "Adjust individual categories to size the budget. The range for the combined initial budget is $50,000 to $10 million.",
        "Detailed total = compensation + benefits + office and technology + diligence + travel + portfolio support + fundraising.",
        ("year_one_profit", "year_one_break_even", "cash_required"),
        "Which category accounts for most of the planned operating spend?",
        "derived", ("budget_mode", *(f"detailed.{key}" for key in CATEGORY_LABELS)),
    ),
    "gp_inflation": Guide(
        "GP cost inflation",
        "This is the annual growth rate applied to the management company's initial operating budget.",
        "Rising costs can bring forward the first operating deficit or exhaust retained surpluses after the fee change.",
        "Costs affect the GP operating result. Fund expense inflation is the separate assumption that affects LP investment capital.",
        "Actual staffing and vendor costs can change irregularly. The model applies one compound rate starting in Year 2.",
        "Year t GP operating cost = Year 1 cost × (1 + GP cost inflation)^(t − 1).",
        ("lifetime_profit", "cash_required", "lifetime_break_even"),
        "How much annual cost growth can the fee schedule absorb?",
    ),
    "starting_cash": Guide(
        "Starting GP operating cash",
        "This is the management company's opening cash available to cover operating deficits.",
        "Opening cash and retained annual surpluses can fund a deficit. Profit measures fee revenue less operating costs.",
        "The sponsor's opening balance is separate from fund commitments and investor cash flows.",
        "Annual cash balances can mask gaps within a year. Model monthly payment and billing schedules when liquidity matters.",
        "Required funding = max(0, −minimum of opening cash plus cumulative operating profit, including Year 0).",
        ("cash_required", "minimum_cash", "lifetime_profit"),
        "What cash cushion is appropriate around the years with the lowest balances?",
    ),
    "fund_cost": Guide(
        "Annual fund expenses",
        "These are recurring costs borne by the fund, such as audit, legal, or administration expenses.",
        "Recurring fund bills consume fund capital. The management company's operating budget covers its own business costs.",
        "Higher fund expenses reduce how much of committed capital can be invested at a fixed fee schedule.",
        "Cost allocation depends on the partnership agreement. Verify which parties bear actual expenses before using a budget.",
        "Annual recurring expense = Year 1 fund expenses × (1 + fund cost inflation)^(t − 1).",
        ("fund_expenses", "investable", "lp_multiple"),
        "Which recurring fund bills scale with fund size and which are fixed?",
    ),
    "organization": Guide(
        "Organizational costs",
        "These are one-time costs of forming the fund, charged to fund capital in Year 1 in this model.",
        "Formation costs can use a larger fraction of a smaller fund's commitments.",
        "They reduce the investment budget and appear in Year 1 capital calls with other fund expenses.",
        "Actual organizational expense caps and reimbursements follow fund documents. One-time costs are entered separately from recurring expenses.",
        "Year 1 fund expense = recurring fund expense + organizational cost. Later years include the recurring expense only.",
        ("fund_expenses", "investable", "lp_irr"),
        "How much of the target would be used to form the fund?",
    ),
    "fund_inflation": Guide(
        "Fund cost inflation",
        "This annual growth rate applies to recurring fund expenses from Year 2 onward.",
        "Growing fund expenses shrink the investment budget while the GP's separate operating budget follows its own inflation assumption.",
        "Larger lifetime expenses reduce deployable capital and change modeled contribution timing and returns.",
        "Actual invoices can grow at different rates. The one-time formation expense is charged at the entered amount.",
        "Lifetime fund expenses = sum of inflated recurring expenses + the one-time organizational cost.",
        ("fund_expenses", "investable", "lp_multiple"),
        "Which fund expenses are most likely to grow during the later years?",
    ),
    "life": Guide(
        "Fund life",
        "This is the number of years from fund start to the model's single liquidation.",
        "An extra year can extend fee revenue and add another year of the management company's operating expenses.",
        "Timing and added costs can change the annualized return, even with a fixed gross portfolio multiple.",
        "Actual funds often distribute proceeds at several points and may exercise extensions. This model liquidates once at the end.",
        "Fund life T sets the fee and expense horizon and places the final proceeds after the Year T call.",
        ("lifetime_profit", "investable", "lp_irr"),
        "How much of the projected return depends on the liquidation year?",
    ),
    "investment_period": Guide(
        "Investment period",
        "This is the number of years the model uses to deploy the portfolio and apply the initial fee.",
        "Changing the period can shift annual revenue and the timing of any fee change.",
        "Spreading calls across more years can affect annualized returns. Fees and resulting investor distributions are recalculated.",
        "Actual follow-ons can occur after the initial investment period. Here all investment capital deploys in equal annual amounts.",
        "Years 1 to J deploy investable capital ÷ J and use the initial fee. Later years use the later fee.",
        ("lifetime_fees", "investable", "lp_irr"),
        "How do changes in deployment timing affect the later operating years?",
    ),
    "gross_moic": Guide(
        "Gross portfolio MOIC",
        "Multiple on invested capital (MOIC) is the assumed portfolio proceeds for each dollar invested in companies.",
        "Higher proceeds can create eligible carry after LP capital and the preferred return have been covered.",
        "Gross portfolio proceeds are divided between LPs and the GP, then carry can reduce the net LP distribution.",
        "This is an illustrative input. The lab leaves investment selection, likelihood of outcomes, and market performance to separate analysis.",
        "Gross exits = investable capital × gross MOIC. Net LP MOIC = net LP distributions ÷ LP contributions.",
        ("gross_exits", "carry", "lp_multiple"),
        "Which gross outcome would be needed to return LP contributions?",
    ),
    "reserves": Guide(
        "Follow-on reserves",
        "Reserves are the share of available investment capital earmarked for later investments in portfolio companies.",
        "Higher reserves leave a smaller share for first checks and can change how many initial investments fit the budget.",
        "The lab holds aggregate portfolio returns fixed while showing the trade-off between initial and follow-on allocations.",
        "Reserving capital can change ownership and risk in real portfolios. Company-level rounds and dilution are outside the model.",
        "Initial allocation = investable capital × (1 − reserve share). Follow-on allocation = investable capital × reserve share.",
        ("first_checks", "follow_on", "mean_first_check"),
        "Do the average first check and the follow-on budget fit the same strategy?",
    ),
    "companies": Guide(
        "Target company count",
        "The portfolio company count spreads the initial investment budget and total deployable capital across companies.",
        "More companies mean smaller average checks at fixed allocations. A benchmark check can show when a plan is stretched.",
        "The modeled gross and net fund multiples stay tied to the selected portfolio multiple and fund cash flows.",
        "The model uses simple averages. Diversification, ownership, dilution, and correlated outcomes need separate analysis.",
        "Average initial check = initial allocation ÷ company count. Average total capital = investable capital ÷ company count.",
        ("mean_first_check", "mean_total_check", "lp_multiple"),
        "Which average first check would give the team the ownership it wants?",
    ),
    "initial_check": Guide(
        "Initial check benchmark",
        "This optional benchmark is the dollar amount the team wants to allow for a first investment.",
        "The benchmark tests how many first checks fit inside the initial allocation. A higher check reduces capacity.",
        "The benchmark is a planning comparison. The portfolio's actual modeled deployment and returns use the other assumptions.",
        "Real deal sizes can vary widely. Capacity uses whole checks and includes only the initial investment allocation.",
        "Company capacity = round down(initial allocation ÷ benchmark initial check).",
        ("company_capacity", "mean_first_check", "lp_multiple"),
        "What check size is consistent with the fund's sourcing and ownership goals?",
    ),
    "hurdle": Guide(
        "Preferred return hurdle",
        "This is an annual LP preference that can accrue on contributed capital before the sponsor earns carry.",
        "A higher hurdle can reduce eligible carry when the LP portion of gross proceeds exceeds contributions.",
        "The preference is limited by available proceeds. It increases the portion that goes to LPs before residual profit is split.",
        "The model uses a simple whole-fund waterfall with zero catch-up. Term sheets can define the accrual base differently.",
        "Preference = sum of each LP call × [(1 + hurdle)^(years from call to liquidation) − 1].",
        ("preference_paid", "carry", "lp_distributions"),
        "How sensitive is the carry split to the assumed hurdle and exit timing?",
    ),
    "total": Guide(
        "Total commitments",
        "This combines LP commitments and the GP's own contribution.",
        "Fee revenue uses the LP share of commitments under this convention.",
        "Commitments finance fees, fund expenses, and portfolio deployment.",
        "The LP-driven calculation can exceed the maximum target-fund input. Review raising and deployment feasibility independently.",
        "Total commitments = LP commitments + GP commitment.",
        ("total", "lp_capital", "investable"),
        "How much of the total is available to invest after fund costs?",
        "derived", ("mode", "target_size", "average_commitment", "gp_commitment"),
    ),
    "required_count": Guide(
        "Required LP count at benchmark",
        "This is the number of benchmark-size LP commitments needed to meet the LP portion of fund commitments.",
        "A required count above 99 shows an unmet planning requirement.",
        "The actual modeled count and average commitment can differ from the independent planning benchmark.",
        "The result uses one benchmark and rounds up to a whole investor.",
        "Required count = ceil(LP commitments ÷ benchmark commitment).",
        ("required_count", "benchmark_capacity", "fundraising_gap"),
        "Would a smaller fund target change the set of investors you need?",
        "derived", ("benchmark_commitment", "target_size", "average_commitment"),
    ),
    "investable": Guide(
        "Investable capital",
        "This is the lifetime allocation available for investments after management fees and fund-borne expenses.",
        "The allocation constrains first checks and follow-on reserves. A negative result signals a funding shortfall.",
        "At a fixed gross multiple, a smaller investment base usually produces lower liquidation proceeds.",
        "A zero investment budget produces zero proceeds. An unfundable budget suppresses investor returns.",
        "Investable capital = total commitments − lifetime fees − lifetime fund expenses.",
        ("investable", "gross_exits", "lp_multiple"),
        "Which costs consume the largest portion of commitments?",
        "derived", ("initial_fee", "later_fee", "fund_cost", "organization"),
    ),
    "year_one_profit": Guide(
        "GP operating result",
        "The operating result compares annual management fees with the cost of running the management company.",
        "A positive year can build cash to cover later deficits. Carry and GP investments are modeled separately.",
        "The GP's fee revenue is a fund expense, while the GP's operating result stays with the management company.",
        "Annual coverage can hide short-term liquidity needs between fee receipts and bills.",
        "Operating profit in each year = annual management fee − GP operating cost.",
        ("year_one_profit", "lifetime_profit", "cash_required"),
        "How long do retained profits cover a later drop in fees?",
        "derived", ("initial_fee", "later_fee", "gp_cost", "gp_inflation"),
    ),
    "break_even": Guide(
        "GP operating break-even",
        "Break-even shows how much fee-paying capital or annual budget would make operating profit zero.",
        "Year 1, lifetime, and every-year coverage are distinct tests for financing the team.",
        "The required fund size can exceed the modeled target range or the fundraising benchmark.",
        "Year 1 break-even is unavailable at a zero initial fee. Lifetime break-even needs at least one year of fees.",
        "Year 1 break-even fund = initial GP cost ÷ [initial fee × (1 − GP share)].",
        ("year_one_break_even", "lifetime_break_even", "cash_required"),
        "Which break-even definition best fits the team's operating constraint?",
        "derived", ("initial_fee", "later_fee", "gp_cost", "gp_inflation"),
    ),
    "lp_multiple": Guide(
        "Net LP multiple",
        "This is the limited partner distribution for each dollar of LP contributions at final liquidation.",
        "The LP multiple reflects the gross exit assumption, fee drag, GP commitment allocation, and carried interest.",
        "A multiple below 1x means LP distributions are below contributed capital.",
        "The multiple summarizes dollar outcomes. Use IRR for the annualized effect of cash-flow timing.",
        "Net LP MOIC = net LP distributions ÷ LP contributions. At liquidation DPI and TVPI equal this multiple.",
        ("lp_multiple", "lp_distributions", "lp_irr"),
        "What gross portfolio multiple produces a 1x net LP outcome?",
        "derived", ("gross_moic", "initial_fee", "carry", "hurdle"),
    ),
    "lp_irr": Guide(
        "Net LP IRR",
        "Internal rate of return (IRR) is a cash-flow-timing-sensitive annualized return.",
        "An earlier or later call schedule can change IRR even when the same number of dollars is distributed.",
        "Year-end calls and a final liquidation create a series of signed cash flows. IRR can be undefined.",
        "This lab assumes a single exit and uses annual cash timing. Actual quarterly IRRs can differ.",
        "IRR is the discount rate that sets the net present value of annual LP cash flows to zero.",
        ("lp_irr", "lp_multiple", "lp_distributions"),
        "How does a different liquidation year change the IRR at this multiple?",
        "derived", ("life", "investment_period", "gross_moic"),
    ),
    "lp_recovery": Guide(
        "LP capital-recovery multiple",
        "This is the gross portfolio multiple needed for limited partners to receive their contributions back.",
        "It identifies the portfolio outcome at which LPs recover paid-in capital under the current cost structure.",
        "GP commitment can change how much of each exit dollar is allocated to the LP share before carry.",
        "At the threshold carry is zero. A zero investment budget leaves the threshold undefined.",
        "Break-even gross MOIC = LP contributions ÷ (LP non-fee share × investable capital).",
        ("lp_recovery", "investable", "lp_multiple"),
        "How far above the capital-recovery multiple is the assumed gross outcome?",
        "derived", ("gross_moic", "initial_fee", "fund_cost", "gp_commitment"),
    ),
}

CATEGORY_CONTEXT = {
    "compensation": "Salary, partner compensation, and role-related pay",
    "benefits": "Benefits, payroll taxes, and employer contributions",
    "technology": "Workspace, software, and operating systems",
    "diligence": "Research subscriptions, expert input, and investment diligence",
    "travel": "Travel, conferences, and sourcing costs",
    "portfolio_support": "Portfolio services and external operating support",
    "fundraising": "Fundraising materials, marketing, and investor development",
}
for name, label in CATEGORY_LABELS.items():
    PARAMETER_GUIDE[f"detailed.{name}"] = Guide(
        label,
        f"{CATEGORY_CONTEXT[name]} are part of the management company's Year 1 detailed operating budget.",
        "Each additional dollar of spending in this category raises the total operating budget and the revenue needed to break even.",
        "The expense is paid by the management company. Investor contributions separately finance management fees and fund expenses.",
        "The modeled gross portfolio multiple is an independent scenario assumption. Assess the value of the spending decision separately.",
        "Detailed Year 1 operating cost = sum of the seven budget categories. Later costs follow GP cost inflation.",
        ("year_one_profit", "lifetime_profit", "investable"),
        "How does the expected work in this category change over the life of the fund?",
        drivers=("budget_mode", "detailed_budget_total"),
    )


def guide_classification(scenario: Scenario, key: str) -> str:
    if key == "average_commitment" and scenario.mode == TARGET:
        return "derived"
    if key == "target_size" and scenario.mode == LP_DRIVEN:
        return "derived"
    if key == "gp_cost" and scenario.budget_mode == DETAILED:
        return "derived"
    if key.startswith("detailed.") and scenario.budget_mode == SIMPLE:
        return "inactive in Simple mode"
    return PARAMETER_GUIDE[key].classification


def propose(scenario: Scenario, key: str) -> Scenario | None:
    if guide_classification(scenario, key) != "editable":
        return None
    if key == "mode":
        return replace(scenario, mode=LP_DRIVEN if scenario.mode == TARGET else TARGET)
    if key == "budget_mode":
        return replace(scenario, budget_mode=DETAILED if scenario.budget_mode == SIMPLE else SIMPLE)
    if key == "initial_check" and scenario.initial_check is None:
        return replace(scenario, initial_check=DEFAULT_CHECK)

    spec = INPUTS[key]
    current = assumption(scenario, key)
    lower, upper = spec.minimum, spec.maximum if spec.maximum is not None else math.inf
    if key == "life":
        lower = max(lower, scenario.investment_period)
    if key == "investment_period":
        upper = min(upper, scenario.life)
    if key.startswith("detailed.") and 50_000 <= scenario.detailed.total <= 10_000_000:
        other_costs = scenario.detailed.total - current
        lower = max(lower, 50_000 - other_costs)
        upper = min(upper, 10_000_000 - other_costs)

    step = spec.experiment_step
    candidates = (current + step, current - step, upper, lower)
    for candidate in candidates:
        if math.isfinite(candidate) and lower <= candidate <= upper and candidate != current:
            if spec.unit in ("LPs", "years", "companies"):
                candidate = int(candidate)
            if spec.unit == "fraction":
                candidate = round(candidate, 12)
            return with_assumption(scenario, key, candidate)
    return None


METRICS = {
    "total": ("Total commitments", "USD"),
    "lp_count": ("Modeled LP count", "LPs"),
    "lp_capital": ("LP commitments", "USD"),
    "gp_capital": ("GP commitment", "USD"),
    "average": ("Average LP commitment", "USD"),
    "required_count": ("Required LP count at benchmark", "LPs"),
    "benchmark_capacity": ("LP capital capacity at benchmark", "USD"),
    "fundraising_gap": ("LP fundraising gap", "USD"),
    "lifetime_fees": ("Lifetime management fees", "USD"),
    "fund_expenses": ("Lifetime fund expenses", "USD"),
    "investable": ("Investable capital", "USD"),
    "capital_shortfall": ("Capital shortfall", "USD"),
    "year_one_profit": ("Year 1 GP operating profit", "USD"),
    "lifetime_profit": ("Lifetime GP operating profit", "USD"),
    "lifetime_gp_cost": ("Lifetime GP operating costs", "USD"),
    "first_loss": ("First GP operating deficit", "years"),
    "year_one_lp_break_even": ("Year 1 break-even LP commitments", "USD"),
    "year_one_break_even": ("Year 1 break-even fund", "USD"),
    "year_one_fee_break_even": ("Year 1 break-even fee", "fraction"),
    "lifetime_break_even": ("Lifetime break-even fund", "USD"),
    "max_lifetime_budget": ("Maximum initial GP budget for lifetime break-even", "USD"),
    "max_no_loss_budget": ("Maximum initial GP budget with no annual operating loss", "USD"),
    "minimum_cumulative": ("Minimum cumulative operating profit", "USD"),
    "minimum_cash": ("Minimum GP operating cash", "USD"),
    "cash_required": ("Additional GP operating cash", "USD"),
    "first_checks": ("Initial investment allocation", "USD"),
    "follow_on": ("Follow-on allocation", "USD"),
    "mean_first_check": ("Average first check", "USD"),
    "mean_total_check": ("Average total capital per company", "USD"),
    "company_capacity": ("Company capacity at benchmark", "companies"),
    "gross_exits": ("Gross portfolio exits", "USD"),
    "gross_multiple": ("Gross realized portfolio multiple", "multiple"),
    "lp_gross": ("Gross LP proceeds", "USD"),
    "capital_returned": ("LP capital returned", "USD"),
    "carry": ("Carried interest", "USD"),
    "preference_accrued": ("Accrued LP preference", "USD"),
    "preference_paid": ("LP preference paid", "USD"),
    "eligible_profit": ("Residual profit eligible for carry", "USD"),
    "lp_residual": ("LP residual profit", "USD"),
    "lp_distributions": ("Net LP distributions", "USD"),
    "average_distribution": ("Average LP distribution", "USD"),
    "average_lp_profit": ("Average LP profit", "USD"),
    "lp_multiple": ("Net LP multiple", "multiple"),
    "lp_irr": ("Net LP IRR", "fraction"),
    "lp_recovery": ("LP capital-recovery multiple", "multiple"),
    "dpi": ("Final DPI", "multiple"),
    "tvpi": ("Final TVPI", "multiple"),
    "rvpi": ("Final RVPI", "multiple"),
    "gp_distribution": ("GP investment distributions", "USD"),
    "gp_investment_profit": ("GP investment profit", "USD"),
    "gp_economic_profit": ("Total GP economic profit", "USD"),
}


def metrics(scenario: Scenario, result: ModelResult) -> dict[str, float | int | None]:
    values = dict.fromkeys(METRICS)
    values["lp_count"] = scenario.lp_count
    if capital := result.fundraising:
        values.update(
            total=capital.total, lp_capital=capital.lp, gp_capital=capital.gp,
            average=capital.average, required_count=capital.required_count,
            benchmark_capacity=capital.benchmark_capacity, fundraising_gap=capital.gap,
        )
    if budget := result.capital:
        values.update(lifetime_fees=budget.fees, fund_expenses=budget.expenses,
                      investable=budget.investable, capital_shortfall=budget.shortfall)
    if gp := result.gp:
        values.update(
            year_one_profit=result.years[0].operating_profit, lifetime_profit=gp.lifetime_profit,
            lifetime_gp_cost=gp.total_cost, first_loss=gp.first_loss,
            year_one_lp_break_even=gp.year_one_lp_break_even,
            year_one_break_even=gp.year_one_fund_break_even, lifetime_break_even=gp.lifetime_fund_break_even,
            year_one_fee_break_even=gp.year_one_fee_break_even, max_lifetime_budget=gp.max_lifetime_budget,
            max_no_loss_budget=gp.max_no_loss_budget, minimum_cumulative=gp.minimum_cumulative,
            minimum_cash=gp.minimum_cash, cash_required=gp.additional_cash,
        )
    if portfolio := result.portfolio:
        values.update(
            first_checks=portfolio.initial, follow_on=portfolio.follow_on,
            mean_first_check=portfolio.average_first, mean_total_check=portfolio.average_total,
            company_capacity=portfolio.check_capacity, gross_exits=portfolio.gross_exits,
            gross_multiple=portfolio.realized_moic, lp_recovery=portfolio.lp_recovery_moic,
        )
    if investors := result.investors:
        w = investors.waterfall
        values.update(
            lp_gross=w.lp_gross, capital_returned=w.capital_returned, carry=w.carry,
            preference_accrued=w.preference_accrued, preference_paid=w.preference_paid,
            eligible_profit=w.eligible_profit, lp_residual=w.lp_residual,
            lp_distributions=w.lp_net, average_distribution=investors.average_distribution,
            average_lp_profit=investors.average_profit, gp_distribution=w.gp_distribution,
            lp_multiple=investors.lp_moic, lp_irr=investors.lp_irr, dpi=investors.lp_moic,
            tvpi=investors.lp_moic, rvpi=0.0, gp_investment_profit=investors.gp_investment_profit,
            gp_economic_profit=investors.gp_economic_profit,
        )
    return values


def format_value(
    value: str | int | float | None, unit: str = "", *, delta: bool = False, exact: bool = False
) -> str:
    if value is None:
        return "Undefined"
    if isinstance(value, str):
        return value
    positive_sign = "+" if delta and value > 0 else ""
    sign = ("−" if value < 0 else positive_sign)
    magnitude = abs(value)
    if unit == "USD":
        if not exact and magnitude >= 1e6:
            return f"{sign}${magnitude / 1e6:,.2f}".rstrip("0").rstrip(".") + "M"
        if not exact and magnitude >= 1e3:
            return f"{sign}${magnitude / 1e3:,.2f}".rstrip("0").rstrip(".") + "K"
        return f"{sign}${magnitude:,.2f}".removesuffix(".00")
    if unit == "fraction":
        suffix = " pp" if delta else "%"
        return f"{sign}{magnitude * 100:,.2f}{suffix}"
    if unit == "multiple":
        return f"{sign}{magnitude:,.2f}×"
    return f"{sign}{magnitude:,.0f}"


def assumption_label(key: str) -> str:
    return PARAMETER_GUIDE[key].label


def assumption_display(key: str, value: str | int | float | None) -> str:
    if key == "initial_check" and value is None:
        return "Off"
    return format_value(value, INPUTS[key].unit if key in INPUTS else "")


ASSUMPTION_KEYS = ("mode", "budget_mode", *INPUTS)


def changed_assumptions(before: Scenario, after: Scenario) -> list[str]:
    return [key for key in ASSUMPTION_KEYS if assumption(before, key) != assumption(after, key)]


@dataclass(frozen=True)
class Diagnostic:
    level: Literal["critical", "attention", "note"]
    title: str
    body: str


def diagnostics(scenario: Scenario, result: ModelResult) -> list[Diagnostic]:
    messages = []
    if result.errors:
        return [Diagnostic("critical", "Review fund assumptions", error) for error in result.errors]

    budget, fund, gp = result.capital, result.fundraising, result.gp
    if budget.status == "shortfall":
        messages.append(Diagnostic(
            "critical", f"{format_value(budget.shortfall, 'USD')} capital shortfall",
            "Lifetime fees and fund expenses exceed commitments. Fundraising and GP operating results are available.",
        ))
    elif budget.status == "zero":
        messages.append(Diagnostic(
            "attention", "Zero investable capital",
            "Fees and expenses use the full fund budget. Investor proceeds are zero and IRR is undefined.",
        ))
    if gp.additional_cash > 0:
        messages.append(Diagnostic(
            "attention", f"{format_value(gp.additional_cash, 'USD')} additional operating cash required",
            f"The first annual operating deficit is in Year {gp.first_loss}. "
            "This estimate uses annual cash balances and retained surpluses.",
        ))
    if fund.required_count > PLANNING_LIMIT:
        messages.append(Diagnostic(
            "attention", "Above the 99-LP planning limit at this benchmark",
            f"The plan needs {fund.required_count:,} benchmark-size LPs. "
            f"The LP capital gap is {format_value(fund.gap, 'USD')}.",
        ))
    if gp.first_loss is not None and gp.additional_cash == 0:
        stepped_down = gp.fee_change_year == gp.first_loss and scenario.later_fee < scenario.initial_fee
        title = "Watch the fee step-down" if stepped_down else f"First annual operating deficit in Year {gp.first_loss}"
        cash_source = "Opening cash and retained surpluses" if scenario.starting_cash > 0 else "Retained operating surpluses"
        messages.append(Diagnostic(
            "note", title,
            f"The first annual deficit is in Year {gp.first_loss}. {cash_source} cover the later deficits at annual resolution.",
        ))
    if fund.total > INPUTS["target_size"].maximum or fund.average > INPUTS["average_commitment"].maximum:
        messages.append(Diagnostic(
            "note", "Derived commitments exceed an input range",
            "The model uses the calculated total and average commitments in full.",
        ))
    if result.portfolio and result.portfolio.check_capacity is not None:
        if result.portfolio.check_capacity < scenario.companies:
            messages.append(Diagnostic(
                "attention", "Initial checks fall short of the company target",
                f"The initial allocation supports {result.portfolio.check_capacity:,} benchmark checks "
                f"for a target of {scenario.companies} companies.",
            ))
    return messages


@dataclass(frozen=True)
class Edit:
    before: Scenario
    after: Scenario
    label: str
    linked: str = ""


@dataclass(frozen=True)
class Preview:
    before: Scenario
    after: Scenario
    topic: str


def initialize_state() -> None:
    for key, value in {
        "scenario": DEFAULT,
        "baseline": None,
        "edit": None,
        "undo": None,
        "preview": None,
        "topic": "initial_fee",
        "follow_topic": True,
        "notice": "",
    }.items():
        st.session_state.setdefault(key, value)


def commit(candidate: Scenario, label: str, topic: str | None = None) -> None:
    state = st.session_state
    before = state.scenario
    linked = ""
    if candidate.investment_period > candidate.life:
        candidate = replace(candidate, investment_period=candidate.life)
        linked = f"Investment period adjusted to {candidate.life} years to fit the fund life."
    if candidate != before:
        state.scenario = candidate
        state.edit = Edit(before, candidate, label, linked)
        state.undo = before
        state.notice = linked
        state.preview = None
        if topic is not None and state.follow_topic:
            state.topic = topic


def undo_edit() -> None:
    state = st.session_state
    if state.undo is not None:
        state.edit = Edit(state.scenario, state.undo, "Undo last edit")
        state.scenario = state.undo
        state.undo = None
        state.preview = None
        state.notice = "Previous assumptions restored."


def save_baseline() -> None:
    st.session_state.baseline = copy.deepcopy(st.session_state.scenario)
    st.session_state.notice = "Baseline saved for this session."


def reset_scenario() -> None:
    commit(DEFAULT, "Reset to default assumptions", "initial_fee")
    st.session_state.notice = "Default assumptions restored."


def load_walkthrough() -> None:
    commit(WALKTHROUGH, "Load design walkthrough", "initial_fee")
    st.session_state.notice = "The $50M design walkthrough is active."


def apply_target(amount: float) -> None:
    before = st.session_state.scenario
    commit(
        replace(before, mode=TARGET, target_size=amount),
        f"{format_value(amount, 'USD')} target preset",
        "target_size",
    )


def apply_return(value: float, title: str) -> None:
    commit(replace(st.session_state.scenario, gross_moic=value), f"{title} return preset", "gross_moic")


def set_widget(key: str, value) -> None:
    state = st.session_state
    if key not in state or state[key] != value:
        state[key] = value


def read_assumption_widget(key: str, widget_key: str, scale: float = 1.0) -> None:
    value = st.session_state[widget_key]
    if value is None:
        return
    if key in INPUTS:
        spec = INPUTS[key]
        if spec.unit == "fraction":
            value = round(value / scale, 15)
        elif spec.unit not in ("LPs", "years", "companies"):
            value = float(value * scale)
    commit(with_assumption(st.session_state.scenario, key, value), assumption_label(key), key)


def toggle_check() -> None:
    state = st.session_state
    commit(replace(state.scenario, initial_check=DEFAULT_CHECK if state.check_enabled else None),
           "Initial check benchmark", "initial_check")


def focus_topic(key: str) -> None:
    st.session_state.topic = key
    st.session_state.preview = None
    st.session_state.follow_topic = False


def change_topic() -> None:
    focus_topic(st.session_state.topic_picker)


def update_follow() -> None:
    st.session_state.follow_topic = st.session_state.follow_picker


def activate_preview(before: Scenario, after: Scenario, topic: str) -> None:
    st.session_state.preview = Preview(before, after, topic)


def close_preview() -> None:
    st.session_state.preview = None


def apply_preview() -> None:
    preview = st.session_state.preview
    if preview and preview.before == st.session_state.scenario:
        trial = calculate_scenario(preview.after)
        if not trial.errors and trial.capital.status != "shortfall":
            commit(preview.after, f"Apply preview · {assumption_label(preview.topic)}", preview.topic)


def widget_max(scenario: Scenario, key: str) -> float | None:
    if key == "investment_period":
        return min(scenario.life, 7)
    return INPUTS[key].maximum


def assumption_slider(scenario: Scenario, key: str) -> None:
    spec = INPUTS[key]
    value = assumption(scenario, key)
    upper = widget_max(scenario, key)
    if spec.unit in ("LPs", "years", "companies"):
        minimum, maximum, step = int(spec.minimum), int(upper), int(spec.slider_step)
        position, scale, unit, display = value, 1, "", "%d"
    else:
        if spec.unit == "fraction":
            scale, unit, display = 0.01, " (%)", "%.2f%%"
        elif key == "target_size":
            scale, unit, display = 1e6, " ($M)", "$%.0fM"
        elif spec.unit == "USD":
            scale, unit, display = 1e3, " ($K)", "$%.0fK"
        else:
            scale, unit, display = 1, " (×)", "%.1fx"
        minimum = float(spec.minimum / scale)
        maximum = float(upper / scale)
        step = round(spec.slider_step / scale, 12)
        steps = round((value / scale - minimum) / step)
        position = min(maximum, max(minimum, round(minimum + steps * step, 12)))
    widget_key = f"slider:{key}"
    set_widget(widget_key, position)
    read_scale = 100.0 if spec.unit == "fraction" else scale
    st.slider(
        f"{spec.label}{unit}", minimum, maximum, step=step, format=display, key=widget_key,
        help=PARAMETER_GUIDE[key].definition,
        on_change=read_assumption_widget, args=(key, widget_key, read_scale),
    )


def precise_input(scenario: Scenario, key: str) -> None:
    spec = INPUTS[key]
    rate = spec.unit == "fraction"
    multiplier = 100.0 if rate else 1.0
    upper = widget_max(scenario, key)
    value = assumption(scenario, key)
    widget_key = f"number:{key}"
    set_widget(widget_key, round(value * multiplier, 13) if rate else float(value))
    unit = "%" if rate else spec.unit
    st.number_input(
        f"{spec.label} ({unit})", min_value=float(spec.minimum * multiplier),
        max_value=float(upper * multiplier) if upper is not None else None,
        step=0.01, format="%.4f" if rate or spec.unit == "multiple" else "%.2f",
        key=widget_key, help=PARAMETER_GUIDE[key].definition,
        on_change=read_assumption_widget, args=(key, widget_key, multiplier),
    )


def mode_widget(scenario: Scenario, key: str, options: tuple[str, str]) -> None:
    widget_key = f"choice:{key}"
    set_widget(widget_key, assumption(scenario, key))
    st.selectbox(
        assumption_label(key), options, key=widget_key, help=PARAMETER_GUIDE[key].definition,
        on_change=read_assumption_widget, args=(key, widget_key),
    )


def render_sidebar(scenario: Scenario) -> None:
    with st.sidebar:
        st.header("Fund assumptions")
        mode_widget(scenario, "mode", (TARGET, LP_DRIVEN))
        capital_input = "target_size" if scenario.mode == TARGET else "average_commitment"
        assumption_slider(scenario, capital_input)
        assumption_slider(scenario, "lp_count")
        assumption_slider(scenario, "initial_fee")
        assumption_slider(scenario, "carry")
        if scenario.budget_mode == SIMPLE:
            assumption_slider(scenario, "gp_cost")
        else:
            st.markdown(f"**GP operating costs** · {format_value(scenario.operating_budget, 'USD', exact=True)} per year")
            st.caption("From the detailed operating budget")
        assumption_slider(scenario, "fund_cost")

        with st.expander("Precise entries"):
            for key in (capital_input, "initial_fee", "carry", "gp_cost", "fund_cost"):
                if key != "gp_cost" or scenario.budget_mode == SIMPLE:
                    precise_input(scenario, key)
            st.caption("A slider may round its position. The model uses the precise amount you enter.")

        with st.expander("Portfolio & timing"):
            for key in ("life", "investment_period", "gross_moic", "reserves", "companies"):
                assumption_slider(scenario, key)
            precise_input(scenario, "gross_moic")
            set_widget("check_enabled", scenario.initial_check is not None)
            st.toggle("Use an initial check benchmark", key="check_enabled", on_change=toggle_check)
            if scenario.initial_check is not None:
                precise_input(scenario, "initial_check")
            st.button("Explain follow-on reserves", on_click=focus_topic, args=("reserves",),
                      type="tertiary")

        with st.expander("Advanced assumptions"):
            for key in ("later_fee", "gp_commitment", "gp_inflation", "fund_inflation", "hurdle"):
                assumption_slider(scenario, key)
            for key in ("benchmark_commitment", "starting_cash", "organization"):
                precise_input(scenario, key)
            st.button("Explain the planning benchmark", on_click=focus_topic, args=("benchmark_commitment",),
                      type="tertiary")

        with st.expander("Detailed operating budget"):
            mode_widget(scenario, "budget_mode", (SIMPLE, DETAILED))
            st.caption("Detailed mode uses the total of the seven Year 1 costs below.")
            if scenario.budget_mode == DETAILED:
                for key in CATEGORY_LABELS:
                    precise_input(scenario, f"detailed.{key}")
                st.markdown(f"**Total** · {format_value(scenario.detailed.total, 'USD', exact=True)}")
                if not 50_000 <= scenario.detailed.total <= 10_000_000:
                    st.error("Enter a detailed total between $50,000 and $10,000,000.")
            st.button("Explain the GP budget", on_click=focus_topic, args=("budget_mode",),
                      type="tertiary")

        with st.expander("Scenario presets"):
            st.button("Load design walkthrough", on_click=load_walkthrough, width="stretch")
            st.caption("The walkthrough replaces the fund assumptions with the $50M design example.")
            st.caption("Return presets set only the gross portfolio multiple.")
            for label, value in (("Downside", 1.0), ("Base", 2.5), ("Upside", 4.0)):
                st.button(f"{label} · {value:g}×", on_click=apply_return, args=(value, label), width="stretch")
            st.caption("Target presets set the target amount and select Target fund size mode.")
            with st.container(horizontal=True, gap="xsmall"):
                for millions in (10, 25, 50, 100, 250, 500):
                    amount = millions * 1e6
                    st.button(format_value(amount, "USD"), on_click=apply_target, args=(amount,))
        st.toggle("Compact layout", key="compact", help="Stack the results and learning guide in a single column.")
        st.caption(f"{scenario.life}-year fund · {scenario.investment_period}-year investment period")


CSS = """
<style>
.lab-masthead, .lab-heading, .lab-scenario, .lab-kpi, .lab-panel, .lab-guide-head, .lab-guide-block,
.lab-diagnostic, .lab-comparison, .lab-footer, .lab-profit {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.lab-scenario, .lab-kpi, .lab-panel, .lab-guide-head, .lab-guide-block,
.lab-diagnostic, .lab-comparison, .lab-profit { color: #252a34; }
.lab-masthead { display: flex; gap: .85rem; align-items: center; }
.lab-mark { position: relative; display: block; flex: 0 0 2.5rem; height: 2.75rem; }
.lab-mark i { position: absolute; inset: 0; }
.lab-mark i:nth-child(1) { background: #4499e5; clip-path: polygon(50% 0, 100% 26%, 50% 53%, 0 26%); }
.lab-mark i:nth-child(2) { background: #2468b1; clip-path: polygon(0 26%, 50% 53%, 50% 100%, 0 73%); }
.lab-mark i:nth-child(3) { background: #184f88; clip-path: polygon(50% 53%, 100% 26%, 100% 73%, 50% 100%); }
.lab-masthead h1 { margin: 0; padding: 0; font-size: clamp(1.55rem, 2.6vw, 2.35rem); line-height: 1.08; letter-spacing: -.042em; }
.lab-masthead p { margin: .3rem 0 0; font-size: .96rem; }
.lab-masthead abbr { text-decoration: none; }
.lab-heading { margin: 0; padding: 0; font-size: 1.78rem; letter-spacing: -.035em; line-height: 1.2; }
.lab-heading.chart { font-size: 1.28rem; letter-spacing: -.025em; }
.lab-scenario { display: flex; flex-wrap: wrap; row-gap: .55rem; column-gap: 1.6rem;
    background: #f7f3eb; border: 1px solid #ddd7cc; border-radius: .8rem; padding: .68rem .9rem; margin: 0; }
.lab-scenario dt { font-size: .78rem; font-weight: 650; color: #514b49; }
.lab-scenario dd { margin: 0; font-size: .93rem; font-weight: 700; line-height: 1.35; }
.lab-kpi-wrap { container-type: inline-size; }
.lab-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .55rem; }
.lab-kpi { background: #fffcf7; border: 1px solid #ddd7cc; border-top: 4px solid #ddd7cc;
    border-radius: .8rem; padding: .78rem .72rem .65rem; min-width: 0; min-height: 7.25rem; }
.lab-kpi.primary { background: #edf4fc; border-top-color: #2468b1; }
.lab-kpi.positive { background: #eaf5ef; border-top-color: #008575; }
.lab-kpi.negative { background: #f9ecef; border-top-color: #b63d50; }
.lab-kpi h3 { margin: 0; padding: 0; font-size: .85rem; line-height: 1.25; }
.lab-kpi strong { display: block; font-size: clamp(1.35rem, 2.2vw, 2.15rem); line-height: 1.15;
    margin: .35rem 0 .25rem; letter-spacing: -.047em; overflow-wrap: anywhere; }
.lab-kpi small { display: block; font-size: .76rem; color: #514b49; line-height: 1.3; }
.lab-panel { border: 1px solid #ddd7cc; border-radius: .85rem; background: #fffcf7; padding: .9rem 1rem; }
.lab-panel h3, .lab-guide-head h2 { font-size: 1.28rem; letter-spacing: -.025em; line-height: 1.16; margin: 0; padding: 0; }
.lab-panel p { color: #514b49; font-size: .83rem; margin: .2rem 0 .66rem; }
.lab-allocation { display: flex; width: 100%; height: 1.7rem; overflow: hidden; border-radius: .35rem;
    border: 1px solid #755e44; background: #f7f3eb; }
.lab-allocation span { min-width: 1px; }
.lab-allocation span + span { border-left: 1px solid #584732; }
.lab-allocation .investment, .lab-legend .investment { background: #2468b1; }
.lab-allocation .fees, .lab-legend .fees { background: #e5a323; }
.lab-allocation .expenses, .lab-legend .expenses { background: #8754a1; }
.lab-legend { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: .55rem; margin: .75rem 0 0; padding: 0; list-style: none; }
.lab-legend li { display: flex; align-items: flex-start; gap: .42rem; font-size: .81rem; line-height: 1.3; }
.lab-legend li span:first-child { display: inline-block; flex: 0 0 .68rem; height: .68rem; border: 1px solid #795c47;
    border-radius: .15rem; margin-top: .16rem; }
.lab-legend strong { display: block; font-size: .99rem; overflow-wrap: anywhere; }
.lab-legend small { color: #514b49; }
.lab-guide-head { border: 1px solid #d0ddea; border-radius: .75rem; background: #e4effc; padding: .8rem .85rem; }
.lab-guide-head h2 span { color: #2468b1; margin-right: .4rem; }
.lab-guide-head p { margin: .3rem 0 0; line-height: 1.28; font-size: .9rem; }
.lab-guide-head small { color: #34485e; font-size: .78rem; }
.lab-guide-block { margin: 0 0 .42rem; border-radius: .5rem; padding: .53rem .65rem;
    background: #f7f3eb; font-size: .87rem; line-height: 1.42; }
.lab-guide-block h3 { color: #174e84; font-weight: 750; font-size: .76rem; letter-spacing: .025em;
    line-height: 1.2; margin: 0 0 .26rem; padding: 0; text-transform: uppercase; }
.lab-guide-block p { margin: 0; }
.lab-guide-block.question { background: #e4effc; color: #174e84; font-weight: 650; }
.lab-guide-block.question p { margin-top: .16rem; }
.lab-comparison { border-collapse: collapse; width: 100%; table-layout: fixed; font-size: .78rem; background: #fffcf7; }
.lab-comparison th, .lab-comparison td { border: 1px solid #ddd7cc; padding: .36rem .32rem; overflow-wrap: anywhere; }
.lab-comparison thead th { text-align: right; background: #f7f3eb; }
.lab-comparison thead th:first-child { width: 42%; text-align: left; }
.lab-comparison tbody th { text-align: left; font-weight: 600; }
.lab-comparison td { text-align: right; font-variant-numeric: tabular-nums; }
.lab-diagnostic { border-radius: .55rem; background: #f7f3eb; border-left: 4px solid #2468b1;
    margin: .46rem 0; padding: .55rem .7rem; line-height: 1.4; font-size: .85rem; }
.lab-diagnostic.attention { border-left-color: #946314; background: #fcf3df; }
.lab-diagnostic.critical { border-left-color: #b63d50; background: #f9ecef; }
.lab-diagnostic p { margin: .15rem 0 0; }
.lab-profit { display: flex; flex-wrap: wrap; gap: .35rem; font-size: .74rem; }
.lab-profit span { background: #f7f3eb; border-radius: .32rem; padding: .28rem .42rem; font-variant-numeric: tabular-nums; }
.lab-profit strong { display: block; }
.lab-profit .gain { color: #006960; }
.lab-profit .loss { color: #9b2d41; }
.lab-footer { border-top: 1px solid #ddd7cc; font-size: .78rem; padding-top: .65rem; text-align: center; }
@container (max-width: 38rem) { .lab-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 430px) {
    .lab-mark { flex-basis: 2rem; height: 2.25rem; }
    .lab-legend { grid-template-columns: 1fr; }
}
</style>
"""


def format_metric(key: str, value: float | int | None, *, delta: bool = False) -> str:
    return format_value(value, METRICS[key][1], delta=delta)


def masthead() -> None:
    st.html(
        '<div class="lab-masthead"><span class="lab-mark" aria-hidden="true"><i></i><i></i><i></i></span>'
        '<div><h1>Venture Fund Economics Lab</h1><p>Fund formation · '
        '<abbr title="General partner" aria-label="General partner">GP</abbr> sustainability · '
        '<abbr title="Limited partner" aria-label="Limited partner">LP</abbr> returns</p></div></div>'
    )


def scenario_strip(scenario: Scenario, result: ModelResult) -> None:
    fund = result.fundraising
    pairs = [
        ("Mode", scenario.mode),
        ("Commitments", format_value(fund.total, "USD") if fund else "Unavailable"),
        ("LPs", f"{scenario.lp_count}"),
        ("Average LP commitment", format_value(fund.average, "USD") if fund else "Unavailable"),
        ("Fund life", f"{scenario.life} years"),
    ]
    if fund:
        status = "Within planning limit" if fund.required_count <= PLANNING_LIMIT else "Above planning limit"
        pairs.append(("LP benchmark", f"{fund.required_count:,} needed · {status}"))
    body = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in pairs)
    st.html(f'<dl class="lab-scenario" aria-label="Active scenario">{body}</dl>')


def stat_card(label: str, value: str, detail: str, accent: str = "") -> str:
    return (
        f'<article class="lab-kpi {accent}"><h3>{escape(label)}</h3>'
        f"<strong>{escape(value)}</strong><small>{escape(detail)}</small></article>"
    )


def operating_status(value: float) -> tuple[str, str]:
    if value < -USD_TOLERANCE:
        return "Deficit", "negative"
    if value > USD_TOLERANCE:
        return "Surplus", "positive"
    return "Break-even", ""


def overview_kpis(scenario: Scenario, result: ModelResult) -> None:
    capital, fund, gp, investors = result.capital, result.fundraising, result.gp, result.investors
    if not capital or not fund or not gp:
        return
    profit = result.years[0].operating_profit
    status, accent = operating_status(profit)
    after = f" · First deficit Year {gp.first_loss}" if gp.first_loss and gp.first_loss > 1 else ""
    multiple = format_metric("lp_multiple", investors.lp_moic) if investors else "Unavailable"
    translation = f"$1 contributed → {format_value(investors.lp_moic, 'USD')} distributed" if investors else "Capital shortfall"
    investment = format_value(capital.investable, "USD")
    invest_detail = (
        f"{capital.investable / fund.total:.1%} of commitments"
        if capital.status != "shortfall" else "Commitments below costs"
    )
    cards = (
        stat_card("Investable capital", investment, invest_detail,
                  "negative" if capital.status == "shortfall" else "primary"),
        stat_card("Year 1 GP operating result", format_value(profit, "USD", delta=True), status + after, accent),
        stat_card("Net LP multiple", multiple, translation),
        stat_card("LP capacity", f"{scenario.lp_count} / {PLANNING_LIMIT}",
                  f"{format_value(fund.average, 'USD')} average commitment"),
    )
    st.html(f'<div class="lab-kpi-wrap"><div class="lab-kpis">{"".join(cards)}</div></div>')


def chart_base(fig: go.Figure, height: int, *, legend: bool = False) -> None:
    fig.update_layout(
        height=height, margin=dict(l=10, r=12, t=22 if legend else 14, b=10),
        paper_bgcolor=PAPER, plot_bgcolor=PAPER, font=dict(family="system-ui, sans-serif", color=INK, size=13),
        showlegend=legend, legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"),
    )
    fig.update_xaxes(automargin=True, gridcolor="#e8e0d4", zerolinecolor="#a89b87")
    fig.update_yaxes(automargin=True, gridcolor="#e8e0d4", zerolinecolor="#a89b87")


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def allocation_chart(result: ModelResult) -> None:
    budget, total = result.capital, result.fundraising.total
    figures = (
        ("investment", "Investments", budget.investable),
        ("fees", "Management fees", budget.fees),
        ("expenses", "Fund expenses", budget.expenses),
    )
    labels = []
    for style, name, value in figures:
        percent = ""
        if budget.status != "shortfall":
            share = value / total
            percentage = "<0.1%" if 0 < share < .001 else f"{share:.1%}"
            percent = f"{percentage} of commitments"
        labels.append(
            f'<li><span class="{style}" aria-hidden="true"></span><span>{name}'
            f"<strong>{escape(format_value(value, 'USD'))}</strong><small>{escape(percent)}</small></span></li>"
        )
    bar = ""
    detail = "Lifetime allocation · Fund expenses include organizational costs"
    if budget.status != "shortfall":
        segments = "".join(
            f'<span class="{style}" style="width:{100 * value / total:.12f}%"></span>'
            for style, _, value in figures if value > 0
        )
        bar = f'<div class="lab-allocation" aria-hidden="true">{segments}</div>'
    else:
        detail = f"Fund costs exceed commitments by {format_value(budget.shortfall, 'USD')}. Fund expenses include organizational costs."
    st.html(
        '<section class="lab-panel"><h3>Where the fund goes</h3>'
        f"<p>{escape(detail)}</p>{bar}<ul class='lab-legend'>{''.join(labels)}</ul></section>"
    )


def fee_chart(scenario: Scenario, result: ModelResult, key: str) -> None:
    years = [item.year for item in result.years]
    fees = [item.fees for item in result.years]
    costs = [item.operating_cost for item in result.years]
    fig = go.Figure()
    fig.add_scatter(
        x=years, y=fees, mode="lines", line=dict(color="#8A5C08", width=5.5, shape="hv"),
        hoverinfo="skip", showlegend=False,
    )
    fig.add_scatter(
        x=years, y=fees, name="Fee revenue", mode="lines+markers",
        line=dict(color=AMBER, width=3.0, shape="hv"),
        marker=dict(size=6, line=dict(color="#744a05", width=1)),
        hovertemplate="Year %{x}<br>Fee revenue %{y:$,.0f}<extra></extra>",
    )
    fig.add_scatter(
        x=years, y=costs, name="Operating costs", mode="lines+markers",
        line=dict(color=PLUM, width=2.5, dash="dash"), marker=dict(size=6, symbol="diamond"),
        hovertemplate="Year %{x}<br>Operating costs %{y:$,.0f}<extra></extra>",
    )
    change = result.gp.fee_change_year
    ticks = sorted({1, scenario.investment_period, change or scenario.life, scenario.life})
    if change:
        description = "step-down" if scenario.later_fee < scenario.initial_fee else "step-up"
        fig.add_vline(x=change, line_width=1, line_dash="dot", line_color="#655c52")
        fig.add_annotation(
            x=change, y=.92, yref="paper", text=f"Year {change} {description}",
            showarrow=False, xanchor="right" if change > scenario.life / 2 else "left",
            bgcolor=PAPER, font={"size": 11, "color": INK},
        )
    chart_base(fig, 235, legend=True)
    fig.update_layout(margin=dict(l=12, r=12, t=38, b=10))
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=[f"Year {year}" for year in ticks], fixedrange=True)
    fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero", fixedrange=True)
    plot(fig, key)


def profit_strip(result: ModelResult) -> None:
    items = []
    for year in result.years:
        status, _ = operating_status(year.operating_profit)
        style = "loss" if status == "Deficit" else "gain" if status == "Surplus" else ""
        value = format_value(year.operating_profit, "USD", delta=True)
        items.append(
            f'<span class="{style}" aria-label="Year {year.year} {status} {escape(value)}">'
            f"Y{year.year}<strong>{escape(value)}</strong></span>"
        )
    st.html(f'<div class="lab-profit" aria-label="Annual GP operating profit">{"".join(items)}</div>')


def diagnostic_panel(messages: list[Diagnostic]) -> None:
    body = "".join(
        f'<div class="lab-diagnostic {message.level}"><strong>{escape(message.title)}</strong>'
        f"<p>{escape(message.body)}</p></div>" for message in messages
    )
    if body:
        st.html(body)


def overview(scenario: Scenario, result: ModelResult) -> None:
    st.html('<h2 class="lab-heading">Your fund at a glance</h2>')
    if result.errors:
        diagnostic_panel(diagnostics(scenario, result)[:3])
        return

    overview_kpis(scenario, result)
    allocation_chart(result)
    with st.container(border=True):
        st.html('<h3 class="lab-heading chart">Can fees support the team?</h3>')
        fee_chart(scenario, result, "overview-fees")
        profit_strip(result)
        with st.expander("Annual fees and operating costs"):
            year_table(result, columns=[
                "Year", "Management fees", "GP operating costs", "Operating result",
            ])
    diagnostic_panel(diagnostics(scenario, result)[:3])


def year_table(result: ModelResult, columns: list[str] | None = None) -> None:
    rows = []
    for year in result.years:
        rows.append({
            "Year": year.year,
            "Management fees": format_value(year.fees, "USD", exact=True),
            "GP operating costs": format_value(year.operating_cost, "USD", exact=True),
            "Operating result": format_value(year.operating_profit, "USD", delta=True, exact=True),
            "Operating margin": format_value(year.margin, "fraction"),
            "Expense coverage": format_value(year.coverage, "multiple"),
            "Cumulative profit": format_value(year.cumulative_profit, "USD", exact=True),
            "Closing operating cash": format_value(year.operating_cash, "USD", exact=True),
            "Fund expenses": format_value(year.fund_cost, "USD", exact=True),
            "Invested": format_value(year.deployed, "USD", exact=True),
            "LP call": format_value(year.lp_call, "USD", exact=True),
            "GP call": format_value(year.gp_call, "USD", exact=True),
            "LP distributions": format_value(year.lp_distribution, "USD", exact=True),
            "GP investment distributions": format_value(year.gp_distribution, "USD", exact=True),
            "Carry distributions": format_value(year.carry_distribution, "USD", exact=True),
            "Net LP cash flow": format_value(year.net_lp_cash, "USD", exact=True),
        })
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True)


def guide_block(title: str, content: str, css_class: str = "") -> str:
    return (
        f'<section class="lab-guide-block {css_class}"><h3>{escape(title)}</h3>'
        f"<p>{escape(content)}</p></section>"
    )


def quick_comparison(rows: list[tuple[str, str, str, str]]) -> None:
    cells = "".join(
        f'<tr><th scope="row">{escape(label)}</th><td>{escape(current)}</td>'
        f"<td>{escape(preview)}</td><td>{escape(delta)}</td></tr>"
        for label, current, preview, delta in rows
    )
    st.html(
        '<table class="lab-comparison" aria-label="Isolated experiment">'
        '<thead><tr><th scope="col">Outcome</th><th scope="col">Current</th>'
        f'<th scope="col">Preview</th><th scope="col">Change</th></tr></thead><tbody>{cells}</tbody></table>'
    )


def reported_assumption(
    scenario: Scenario, result: ModelResult, key: str,
) -> str | int | float | None:
    """Use the effective modeled value when a stored input is inactive."""
    fund = result.fundraising
    if key == "average_commitment" and scenario.mode == TARGET:
        return fund.average if fund else None
    if key == "target_size" and scenario.mode == LP_DRIVEN:
        return fund.total if fund else None
    if key == "gp_cost":
        return scenario.operating_budget
    return assumption(scenario, key)


def topic_value(scenario: Scenario, result: ModelResult, topic: str) -> str:
    if topic in INPUTS and guide_classification(scenario, topic) in ("editable", "derived"):
        return assumption_display(topic, reported_assumption(scenario, result, topic))
    if topic in ("mode", "budget_mode"):
        return str(assumption(scenario, topic))
    if topic == "planning_limit":
        return f"{PLANNING_LIMIT} modeled LPs"
    if topic == "detailed_budget_total":
        return format_value(scenario.detailed.total, "USD")
    if topic in METRICS:
        return format_metric(topic, metrics(scenario, result)[topic])
    return ""


def experiment_note(
    topic: str, before: Scenario, after: Scenario, current: ModelResult, trial: ModelResult,
    unchanged: list[str],
) -> str:
    if not unchanged:
        return ""
    if topic == "lp_count" and before.mode == TARGET:
        reason = "The target fixes aggregate fund capital. LP count changes how it is shared."
    elif topic == "benchmark_commitment":
        reason = "The benchmark is used only for fundraising planning."
    elif topic == "carry" and trial.investors and trial.investors.waterfall.eligible_profit == 0:
        reason = "The current proceeds leave no eligible profit after contributions and preference."
    elif topic in ("gp_cost", "gp_inflation", "budget_mode") or topic.startswith("detailed."):
        reason = "GP operating costs are borne by the management company."
    elif topic == "starting_cash":
        reason = "Opening cash is a balance available for funding deficits."
    elif topic in ("reserves", "companies", "initial_check"):
        reason = "The scenario fixes total deployment and the assumed gross return."
    elif topic == "later_fee" and before.investment_period == before.life:
        reason = "Every modeled year falls inside the investment period."
    elif topic == "hurdle" and trial.investors and trial.investors.waterfall.lp_gross <= trial.fundraising.lp:
        reason = "LP capital has priority over the preference and carry."
    elif topic == "initial_fee" and current.investors and trial.investors and before.gross_moic == 0:
        reason = "The portfolio MOIC assumption yields zero proceeds in both cases."
    elif "cash_required" in unchanged and current.gp and current.gp.additional_cash == 0:
        reason = "Opening cash and annual surpluses cover all operating costs in both scenarios."
    elif topic in ("mode", "budget_mode") and changed_assumptions(before, after) == [topic]:
        reason = "Equivalent active assumptions can produce the same model output in either mode."
    else:
        reason = "The formulas below show the drivers for the outcome."
    labels = ", ".join(METRICS[key][0].lower() for key in unchanged)
    return f"No direct change in this simplified model for {labels}. {reason}"


def experiment(scenario: Scenario, result: ModelResult, topic: str, candidate: Scenario) -> None:
    entry = PARAMETER_GUIDE[topic]
    current_value = assumption(scenario, topic)
    proposed_value = assumption(candidate, topic)
    st.html(guide_block(
        "Try one change",
        f"{assumption_display(topic, current_value)} → {assumption_display(topic, proposed_value)}",
    ))

    trial = calculate_scenario(candidate)
    invalid = bool(trial.errors or (trial.capital and trial.capital.status == "shortfall"))
    if trial.errors:
        st.warning("This preview needs a valid input. " + " ".join(trial.errors))
    elif trial.capital.status == "shortfall":
        amount = format_value(trial.capital.shortfall, "USD")
        st.warning(f"The preview has a {amount} capital shortfall. Only available results are shown.")
    current, alternatives = metrics(scenario, result), metrics(candidate, trial)
    rows = []
    unchanged = []
    for key in entry.metrics:
        a, b = current[key], alternatives[key]
        if invalid and b is None:
            continue
        difference = b - a if a is not None and b is not None else None
        if difference is not None and abs(difference) < 1e-9:
            unchanged.append(key)
        rows.append((
            METRICS[key][0], format_metric(key, a), format_metric(key, b),
            format_metric(key, difference, delta=True),
        ))
    if rows:
        quick_comparison(rows)
    note = experiment_note(topic, scenario, candidate, result, trial, unchanged)
    if note:
        st.caption(note)
    if topic == "initial_fee" and result.gp and trial.gp:
        if proposed_value > current_value:
            st.caption("The higher fee creates more operating room and leaves less capital to invest.")
        else:
            st.caption("The lower fee reduces GP operating room and leaves more capital to invest.")
    fixed = {
        "mode": f"fundraising mode ({scenario.mode})",
        "later_fee": f"later management fee ({format_value(scenario.later_fee, 'fraction')})",
        "gross_moic": f"gross portfolio MOIC ({format_value(scenario.gross_moic, 'multiple')})",
    }
    held = ", ".join(label for key, label in fixed.items() if key != topic)
    st.caption(f"Fixed for this experiment · {held} and all other independent inputs.")

    preview = st.session_state.preview
    if preview and preview.topic == topic and preview.before == scenario:
        st.info("Preview active. Apply the assumption to use it in the live scenario.")
        with st.container(horizontal=True):
            st.button("Apply preview", type="primary", disabled=invalid, on_click=apply_preview)
            st.button("Close preview", on_click=close_preview)
    else:
        label = "Preview change"
        if isinstance(current_value, Real) and isinstance(proposed_value, Real):
            change = proposed_value - current_value
            label = "Preview " + format_value(change, INPUTS[topic].unit, delta=True)
        st.button(label, on_click=activate_preview, args=(scenario, candidate, topic), width="stretch")


def edit_summary(edit: Edit) -> None:
    keys = changed_assumptions(edit.before, edit.after)
    st.markdown(f"**{edit.label}**")
    if len(keys) > 1:
        st.caption("Multi-assumption change")
    if edit.linked:
        st.caption(edit.linked)
    for key in keys:
        old = assumption_display(key, assumption(edit.before, key))
        new = assumption_display(key, assumption(edit.after, key))
        st.write(f"{assumption_label(key)} · {old} → {new}")


def render_guide(scenario: Scenario, result: ModelResult) -> None:
    state = st.session_state
    topic = state.topic
    entry = PARAMETER_GUIDE[topic]
    with st.container(border=True):
        title = (
            '<header class="lab-guide-head"><h2><span aria-hidden="true">✧</span>What this changes</h2>'
            f"<p><strong>{escape(entry.label)}</strong><br><small>Lumi clarity guide</small></p></header>"
        )
        st.html(title)
        st.html(
            guide_block("In plain English", entry.definition)
            + guide_block("For the GP", entry.gp)
            + guide_block("For LPs", entry.lp)
        )
        candidate = propose(scenario, topic)
        if candidate is not None:
            experiment(scenario, result, topic, candidate)
        else:
            classification = guide_classification(scenario, topic)
            value = topic_value(scenario, result, topic)
            st.caption(f"{classification.capitalize()}" + (f" · {value}" if value else ""))
            with st.container(horizontal=True, gap="xsmall"):
                for driver in entry.drivers:
                    st.button(assumption_label(driver), key=f"driver:{topic}:{driver}",
                              on_click=focus_topic, args=(driver,), type="tertiary")
        with st.expander("Show formula & assumptions"):
            st.markdown("**Effect in this model**")
            st.write(entry.formula)
            st.markdown("**VC consideration outside the model**")
            st.write(entry.limitation)
            if topic in INPUTS:
                spec = INPUTS[topic]
                lower = format_value(spec.minimum, spec.unit)
                upper = widget_max(scenario, topic)
                bounds = f"{lower}–{format_value(upper, spec.unit)}" if upper is not None else f"{lower} and up"
                st.caption(f"Input range · {bounds}")
            if topic in ("planning_limit", "gp_commitment", "initial_fee", "later_fee", "carry", "hurdle", "fund_cost"):
                source_name = "SEC private funds overview" if topic == "planning_limit" else "ILPA Principles 3.0"
                st.link_button(source_name, SOURCES[source_name], type="tertiary")
        st.html(guide_block("Consider next", entry.question, "question"))
        with st.expander("Guide topics"):
            set_widget("follow_picker", state.follow_topic)
            st.toggle("Follow my changes", key="follow_picker", on_change=update_follow)
            set_widget("topic_picker", topic)
            st.selectbox("Assumption or result", PARAMETER_GUIDE, format_func=assumption_label,
                         key="topic_picker", on_change=change_topic)
        if state.edit is not None:
            with st.expander("Last edit"):
                edit_summary(state.edit)
        st.button("Undo last edit", on_click=undo_edit, disabled=state.undo is None, type="tertiary")


@dataclass(frozen=True)
class Comparison:
    kind: str
    label: str
    unit: str
    baseline: str | float | int | None
    current: str | float | int | None

    @property
    def difference(self) -> float | int | None:
        if isinstance(self.baseline, Real) and isinstance(self.current, Real):
            return self.current - self.baseline
        return None

    @property
    def relative(self) -> float | None:
        if self.difference is not None and self.baseline > 0:
            return self.difference / self.baseline
        return None


def baseline_rows(
    baseline: Scenario, scenario: Scenario, result: ModelResult,
) -> list[Comparison]:
    old = metrics(baseline, calculate_scenario(baseline))
    new = metrics(scenario, result)
    assumptions = [
        Comparison(
            "Assumption", assumption_label(key), INPUTS[key].unit if key in INPUTS else "choice",
            assumption(baseline, key), assumption(scenario, key),
        )
        for key in changed_assumptions(baseline, scenario)
    ]
    outcomes = [
        Comparison("Outcome", label, unit, old[key], new[key])
        for key, (label, unit) in METRICS.items()
    ]
    return assumptions + outcomes


def comparison_table(rows: list[Comparison]) -> None:
    data = [
        {
            "Measure": row.label,
            "Saved baseline": format_value(row.baseline, row.unit, exact=True),
            "Current": format_value(row.current, row.unit, exact=True),
            "Change": format_value(row.difference, row.unit, delta=True, exact=True)
            if row.difference is not None else "—",
            "Relative change": f"{row.relative:+.2%}" if row.relative is not None else "—",
        }
        for row in rows
    ]
    st.dataframe(pd.DataFrame(data), hide_index=True)


def compare_view(scenario: Scenario, result: ModelResult) -> None:
    st.header("Compare with saved baseline")
    baseline = st.session_state.baseline
    if baseline is None:
        st.info("Save a baseline to compare the current fund with a session snapshot.")
        return

    rows = baseline_rows(baseline, scenario, result)
    st.subheader("Changed assumptions")
    modified = [row for row in rows if row.kind == "Assumption"]
    if modified:
        if len(modified) > 1:
            st.caption(f"Multi-assumption comparison · {len(modified)} changes")
        comparison_table(modified)
    else:
        st.caption("The current assumptions match the saved baseline.")
    st.subheader("Outcome differences")
    comparison_table([row for row in rows if row.kind == "Outcome"])
    st.caption(
        "Rate differences use percentage points, multiples use ×, and relative change uses "
        "(current − baseline) ÷ baseline for positive baseline values."
    )
    diagnostic_panel(diagnostics(scenario, result)[:3])


def annual_export(scenario: Scenario, result: ModelResult) -> pd.DataFrame:
    columns = [
        "year", "fee_rate_fraction", "management_fees_USD", "gp_operating_cost_USD",
        "gp_operating_profit_USD", "gp_operating_margin_fraction", "gp_expense_coverage_multiple",
        "gp_cumulative_profit_USD", "gp_operating_cash_USD", "recurring_fund_expenses_USD",
        "organizational_expenses_USD", "total_fund_expenses_USD", "investment_deployment_USD",
        "lp_call_USD", "gp_call_USD", "net_lp_distributions_USD", "gp_investment_distributions_USD",
        "carry_distributions_USD", "net_lp_cash_flow_USD",
    ]
    rows = []
    if result.years:
        zero = {column: 0.0 for column in columns}
        zero.update(year=0, fee_rate_fraction=None, gp_operating_margin_fraction=None,
                    gp_expense_coverage_multiple=None, gp_operating_cash_USD=scenario.starting_cash)
        if not result.investors:
            for column in columns[12:]:
                zero[column] = None
        rows.append(zero)
    for year in result.years:
        rows.append(dict(zip(columns, (
            year.year, year.fee_rate, year.fees, year.operating_cost, year.operating_profit,
            year.margin, year.coverage, year.cumulative_profit, year.operating_cash,
            year.recurring_fund_cost, year.organization, year.fund_cost, year.deployed,
            year.lp_call, year.gp_call, year.lp_distribution, year.gp_distribution,
            year.carry_distribution, year.net_lp_cash,
        ), strict=True)))
    return pd.DataFrame(rows, columns=columns)


def export_frames(
    scenario: Scenario, result: ModelResult, baseline: Scenario | None,
) -> dict[str, pd.DataFrame]:
    assumptions = pd.DataFrame([
        {
            "key": key, "assumption": assumption_label(key), "value": reported_assumption(scenario, result, key),
            "unit": INPUTS[key].unit if key in INPUTS else "choice",
            "role": guide_classification(scenario, key),
        }
        for key in ASSUMPTION_KEYS
    ] + [{
        "key": "planning_limit", "assumption": "Modeled LP planning limit", "value": PLANNING_LIMIT,
        "unit": "LPs", "role": "fixed constraint",
    }])
    results = metrics(scenario, result)
    outcomes = pd.DataFrame([
        {"key": key, "metric": label, "value": results[key], "unit": unit}
        for key, (label, unit) in METRICS.items()
    ])
    frames = {"assumptions": assumptions, "annual-cash-flows": annual_export(scenario, result), "metrics": outcomes}
    if baseline is not None:
        rows = baseline_rows(baseline, scenario, result)
        frames["baseline-comparison"] = pd.DataFrame([
            {
                "kind": row.kind, "measure": row.label, "unit": row.unit,
                "baseline": row.baseline, "current": row.current, "relative_change_fraction": row.relative,
                "change": row.difference * 100 if row.unit == "fraction" and row.difference is not None else row.difference,
                "change_unit": "percentage points" if row.unit == "fraction" else row.unit,
            }
            for row in rows
        ])
    return frames


def scenario_summary(scenario: Scenario, result: ModelResult, topic: str, date: str) -> str:
    snapshot = metrics(scenario, result)
    guide = PARAMETER_GUIDE[topic]
    lines = [
        f"Venture Fund Economics Lab | model {MODEL_VERSION} | exported {date} (America/Chicago)",
        "", "CURRENT ASSUMPTIONS",
    ]
    lines.extend(
        f"{assumption_label(key)} | {assumption_display(key, reported_assumption(scenario, result, key))} | "
        f"{guide_classification(scenario, key)}"
        for key in ASSUMPTION_KEYS
    )
    lines.extend(("", "RESULTS"))
    lines.extend(f"{METRICS[key][0]} | {format_metric(key, value)}" for key, value in snapshot.items())
    lines.extend(("", "DIAGNOSTICS"))
    messages = diagnostics(scenario, result)
    lines.extend(f"{item.title} — {item.body}" for item in messages)
    if not messages:
        lines.append("The scenario has no flagged diagnostic.")
    lines.extend(("", "MODEL CONVENTIONS", *CONVENTIONS, "", f"GUIDE | {guide.label}"))
    lines.extend((guide.definition, guide.gp, guide.lp, guide.formula, guide.limitation, guide.question, "", DISCLAIMER))
    return "\n".join(lines) + "\n"


def exports(scenario: Scenario, result: ModelResult) -> None:
    menu = st.popover("Export", key="scenario_exports", on_change="rerun")
    if not menu.open:
        return
    date = datetime.now(ZoneInfo("America/Chicago")).date().isoformat()
    labels = {
        "assumptions": "Current assumptions CSV",
        "annual-cash-flows": "Annual cash flows CSV",
        "metrics": "Financial metrics CSV",
        "baseline-comparison": "Baseline comparison CSV",
    }
    with menu:
        for name, frame in export_frames(scenario, result, st.session_state.baseline).items():
            frame.insert(0, "export_date", date)
            frame.insert(0, "model_version", MODEL_VERSION)
            st.download_button(
                labels[name], frame.to_csv(index=False, na_rep="NA"),
                file_name=f"fund-{name}-{date}.csv", mime="text/csv", on_click="ignore", width="stretch",
            )
        st.download_button(
            "Plain-text scenario summary",
            scenario_summary(scenario, result, st.session_state.topic, date),
            file_name=f"fund-scenario-{date}.txt", mime="text/plain", on_click="ignore", width="stretch",
        )


def details_table(rows: list[tuple[str, str]]) -> None:
    st.dataframe(pd.DataFrame(rows, columns=["Measure", "Value"]), hide_index=True)


def explain_button(topic: str) -> None:
    st.button(f"Explain {assumption_label(topic).lower()}", key=f"explain:{topic}",
              on_click=focus_topic, args=(topic,), type="tertiary")


@st.cache_data(show_spinner=False, max_entries=16)
def fundraising_sweep(scenario: Scenario) -> tuple[list[int], list[float], list[list[float]], list[tuple[float, float]]]:
    counts = [*range(1, PLANNING_LIMIT, 7), PLANNING_LIMIT]
    checks = np.geomspace(INPUTS["average_commitment"].minimum, INPUTS["average_commitment"].maximum, 13).tolist()
    matrix = []
    for check in checks:
        row = []
        for count in counts:
            case = replace(scenario, mode=LP_DRIVEN, lp_count=count, average_commitment=check)
            row.append(calculate_scenario(case).fundraising.lp)
        matrix.append(row)

    targets = np.linspace(INPUTS["target_size"].minimum, INPUTS["target_size"].maximum, 24).tolist()
    target_rows = []
    for target in targets:
        case = replace(scenario, mode=TARGET, target_size=target)
        target_rows.append((target, calculate_scenario(case).fundraising.average))
    return counts, checks, matrix, target_rows


BLUE_SCALE = [[0, "#e9f2fb"], [.45, "#77a7d3"], [1, "#194f86"]]


def fundraising_view(scenario: Scenario, result: ModelResult) -> None:
    fund = result.fundraising
    st.subheader("Can I raise this fund?")
    within = fund.required_count <= PLANNING_LIMIT
    status = "Within the 99-LP planning limit at this benchmark" if within else "Above the 99-LP planning limit at this benchmark"
    if within:
        st.success(status)
    else:
        st.warning(status)
    details_table([
        ("Modeled total commitments", format_value(fund.total, "USD", exact=True)),
        ("Modeled LP commitments", format_value(fund.lp, "USD", exact=True)),
        ("Modeled GP commitment", format_value(fund.gp, "USD", exact=True)),
        ("Actual modeled LP count", f"{scenario.lp_count} / {PLANNING_LIMIT}"),
        ("Modeled average LP commitment", format_value(fund.average, "USD", exact=True)),
        ("Planning commitment per LP", format_value(scenario.benchmark_commitment, "USD", exact=True)),
        ("Required LP count at benchmark", f"{fund.required_count:,}"),
        ("Maximum LP capital at benchmark", format_value(fund.benchmark_capacity, "USD", exact=True)),
        ("LP capital gap at benchmark", format_value(fund.gap, "USD", exact=True)),
    ])
    if fund.total > INPUTS["target_size"].maximum or fund.average > INPUTS["average_commitment"].maximum:
        st.caption("The derived commitments exceed a named input range. The full calculated amounts are shown.")
    explain_button("planning_limit")

    counts, checks, values, target_rows = fundraising_sweep(scenario)
    st.subheader("How much LP capital could these commitments raise?")
    st.caption("Each cell uses LP-driven fundraising. The average commitment axis is logarithmic.")
    fig = go.Figure(go.Heatmap(
        x=counts, y=checks, z=values, zmin=0, colorscale=BLUE_SCALE, xgap=1, ygap=1,
        colorbar=dict(title="LP capital", tickprefix="$", tickformat="~s"),
        hovertemplate="%{x} LPs<br>Average %{y:$,.0f}<br>LP capital %{z:$,.0f}<extra></extra>",
    ))
    chart_base(fig, 340)
    fig.update_xaxes(title="Number of LPs", fixedrange=True)
    fig.update_yaxes(title="Average commitment", type="log", tickprefix="$", tickformat="~s", fixedrange=True)
    plot(fig, "fundraising-grid")
    with st.expander("LP capital grid data"):
        st.dataframe(
            pd.DataFrame(values, index=[format_value(check, "USD") for check in checks],
                         columns=[f"{count} LPs" for count in counts])
            .rename_axis("Average commitment"),
        )

    st.subheader("What average commitment would each target require?")
    targets, averages = zip(*target_rows, strict=True)
    fig = go.Figure(go.Scatter(
        x=targets, y=averages, mode="lines+markers", name="Required average",
        line=dict(color=BLUE, width=3), marker=dict(size=5),
        hovertemplate="Fund target %{x:$,.0f}<br>Required average %{y:$,.0f}<extra></extra>",
    ))
    fig.add_hline(y=scenario.benchmark_commitment, line_color=PLUM, line_dash="dash")
    chart_base(fig, 290)
    fig.update_xaxes(title="Target fund size", tickprefix="$", tickformat="~s", fixedrange=True)
    fig.update_yaxes(title="Required average LP commitment", tickprefix="$", tickformat="~s",
                    rangemode="tozero", fixedrange=True)
    plot(fig, "fundraising-targets")
    st.caption(
        f"The dashed line is the current {format_value(scenario.benchmark_commitment, 'USD')} planning benchmark. "
        f"The sweep keeps {scenario.lp_count} LPs and the selected GP share fixed."
    )
    with st.expander("Fund target data"):
        st.dataframe(pd.DataFrame(target_rows, columns=["Fund target (USD)", "Required average (USD)"]),
                     hide_index=True)


def break_even_table(scenario: Scenario, result: ModelResult) -> None:
    gp = result.gp
    rows = []
    for period, total in (("Year 1", gp.year_one_fund_break_even), ("Lifetime", gp.lifetime_fund_break_even)):
        if total is None:
            rows.append((f"{period} break-even fund", "No fee-funded break-even at these settings"))
            continue
        lp_amount = gp.year_one_lp_break_even if period == "Year 1" else total * (1 - scenario.gp_commitment)
        size = format_value(total, "USD", exact=True)
        if total > INPUTS["target_size"].maximum:
            size += " · Above $500M target input range"
        rows.extend([
            (f"{period} break-even fund", size),
            (f"{period} break-even LP commitments", format_value(lp_amount, "USD", exact=True)),
            (f"{period} break-even average at {scenario.lp_count} LPs", format_value(lp_amount / scenario.lp_count, "USD", exact=True)),
            (f"{period} required LP count at benchmark", f"{required_lps(lp_amount, scenario.benchmark_commitment):,}"),
        ])
    rows.extend([
        ("Year 1 break-even fee on LP commitments", format_value(gp.year_one_fee_break_even, "fraction")),
        ("Year 1 supported GP budget", format_value(gp.year_one_supported, "USD", exact=True)),
        ("Maximum initial GP budget for lifetime break-even", format_value(gp.max_lifetime_budget, "USD", exact=True)),
        ("Maximum initial GP budget for no annual operating loss", format_value(gp.max_no_loss_budget, "USD", exact=True)),
    ])
    details_table(rows)


def gp_view(scenario: Scenario, result: ModelResult) -> None:
    gp, investors = result.gp, result.investors
    st.subheader("Can fees support the team?")
    fee_chart(scenario, result, "deep-fees")
    profit_strip(result)
    status, _ = operating_status(gp.lifetime_profit)
    details_table([
        ("First annual deficit", f"Year {gp.first_loss}" if gp.first_loss else "Operating coverage in all years"),
        ("Lifetime operating costs", format_value(gp.total_cost, "USD", exact=True)),
        ("Lifetime operating result", f"{format_value(gp.lifetime_profit, 'USD', delta=True, exact=True)} · {status}"),
        ("Starting operating cash", format_value(scenario.starting_cash, "USD", exact=True)),
        ("Minimum cumulative operating result", format_value(gp.minimum_cumulative, "USD", exact=True)),
        ("Minimum operating cash balance", format_value(gp.minimum_cash, "USD", exact=True)),
        ("Additional operating cash required", format_value(gp.additional_cash, "USD", exact=True)),
    ])
    st.caption("Operating coverage uses fee revenue and annual netting. Retained surpluses can cover later deficits. Intra-year liquidity requires separate analysis.")

    years = [0, *(year.year for year in result.years)]
    fig = go.Figure(go.Scatter(
        x=years, y=[0, *(year.cumulative_profit for year in result.years)],
        name="Cumulative operating result", mode="lines+markers", line=dict(color=BLUE, width=3),
        hovertemplate="Year %{x}<br>Cumulative operating result %{y:$,.0f}<extra></extra>",
    ))
    if scenario.starting_cash > 0:
        fig.add_scatter(
            x=years, y=[scenario.starting_cash, *(year.operating_cash for year in result.years)],
            name="Operating cash balance", mode="lines+markers", line=dict(color=TEAL, width=2.5, dash="dash"),
            marker=dict(symbol="square"),
            hovertemplate="Year %{x}<br>Operating cash balance %{y:$,.0f}<extra></extra>",
        )
    chart_base(fig, 250, legend=True)
    fig.add_hline(y=0, line_color="#655c52", line_dash="dot")
    fig.update_xaxes(title="Fund year", fixedrange=True)
    fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero", fixedrange=True)
    plot(fig, "gp-cumulative")
    with st.expander("Annual GP operating schedule"):
        year_table(result, columns=[
            "Year", "Management fees", "GP operating costs", "Operating result", "Operating margin",
            "Expense coverage", "Cumulative profit", "Closing operating cash",
        ])

    st.subheader("What commitments or budget would break even?")
    break_even_table(scenario, result)
    explain_button("break_even")
    if scenario.budget_mode == DETAILED:
        with st.expander("Year 1 detailed operating budget"):
            details_table([
                (label, format_value(getattr(scenario.detailed, key), "USD", exact=True))
                for key, label in CATEGORY_LABELS.items()
            ])

    st.subheader("What could the sponsor earn at liquidation?")
    if investors:
        details_table([
            ("Lifetime management company operating profit", format_value(gp.lifetime_profit, "USD", exact=True)),
            ("GP investment distributions", format_value(investors.waterfall.gp_distribution, "USD", exact=True)),
            ("GP investment profit after GP contributed capital", format_value(investors.gp_investment_profit, "USD", exact=True)),
            ("Carried interest", format_value(investors.waterfall.carry, "USD", exact=True)),
            ("Total GP economic profit", format_value(investors.gp_economic_profit, "USD", exact=True)),
        ])
    else:
        st.info("Resolve the fund capital shortfall to calculate investment distributions and carry.")


def portfolio_view(scenario: Scenario, result: ModelResult) -> None:
    st.subheader("How much can the fund deploy?")
    allocation_chart(result)
    portfolio = result.portfolio
    if not portfolio:
        st.info("Resolve the capital shortfall to calculate portfolio construction.")
        return
    rows = [
        ("Initial investment allocation", format_value(portfolio.initial, "USD", exact=True)),
        ("Follow-on allocation", format_value(portfolio.follow_on, "USD", exact=True)),
        ("Target company count", str(scenario.companies)),
        ("Average first check", format_value(portfolio.average_first, "USD", exact=True)),
        ("Average total capital per company", format_value(portfolio.average_total, "USD", exact=True)),
        ("Gross portfolio MOIC assumption", format_value(scenario.gross_moic, "multiple")),
        ("Gross portfolio proceeds", format_value(portfolio.gross_exits, "USD", exact=True)),
    ]
    if portfolio.check_capacity is not None:
        capacity_status = "Supports target company count" if portfolio.check_capacity >= scenario.companies else "Short of target company count"
        rows.extend([
            ("Benchmark first check", format_value(scenario.initial_check, "USD", exact=True)),
            ("Capacity at benchmark check", f"{portfolio.check_capacity:,} · {capacity_status}"),
        ])
        if portfolio.check_capacity < scenario.companies:
            st.warning(
                f"The initial allocation covers {portfolio.check_capacity:,} benchmark checks "
                f"for a target of {scenario.companies} companies."
            )
    else:
        st.caption("Enable an initial check benchmark in Portfolio & timing to test company capacity.")
    if result.capital.status == "zero":
        st.warning("Zero investment capital. The gross MOIC assumption is unused.")
    details_table(rows)
    explain_button("reserves")


def lp_view(scenario: Scenario, result: ModelResult) -> None:
    st.subheader("What reaches the LPs?")
    investors, portfolio = result.investors, result.portfolio
    if not investors:
        st.info("Resolve the capital shortfall to calculate the distribution waterfall and LP returns.")
        return
    w = investors.waterfall
    details_table([
        ("Gross portfolio exit proceeds", format_value(portfolio.gross_exits, "USD", exact=True)),
        ("Gross realized portfolio MOIC", format_value(portfolio.realized_moic, "multiple")),
        ("LP gross proceeds before carry", format_value(w.lp_gross, "USD", exact=True)),
        ("Net LP distributions", format_value(w.lp_net, "USD", exact=True)),
        ("Net LP multiple", format_value(investors.lp_moic, "multiple")),
        ("Net LP IRR", format_value(investors.lp_irr, "fraction")),
        ("Average LP distribution", format_value(investors.average_distribution, "USD", exact=True)),
        ("Average LP profit", format_value(investors.average_profit, "USD", exact=True)),
        ("LP capital-recovery gross multiple", format_value(portfolio.lp_recovery_moic, "multiple")),
        ("DPI · Distributed / paid-in", format_value(investors.lp_moic, "multiple")),
        ("TVPI · Total value / paid-in", format_value(investors.lp_moic, "multiple")),
        ("RVPI · Residual value / paid-in", "0.00×"),
    ])
    st.caption(f"LP and GP calls occur at year-end. Full liquidation follows the final call in Year {scenario.life}.")
    explain_button("lp_irr")

    st.subheader("How does the waterfall split proceeds?")
    components = (
        ("LP capital returned", w.capital_returned, BLUE, ""),
        ("LP preferred return paid", w.preference_paid, PLUM, ""),
        ("LP residual profit", w.lp_residual, TEAL, ""),
        ("Carried interest", w.carry, CRIMSON, "/"),
        ("GP investment distributions", w.gp_distribution, "#174771", "x"),
    )
    fig = go.Figure()
    for name, value, color, pattern in components:
        fig.add_bar(
            x=[value], y=["Exit proceeds"], name=name, orientation="h",
            marker=dict(color=color, pattern=dict(shape=pattern), line=dict(color=INK, width=.65)),
            hovertemplate=f"{name}: %{{x:$,.0f}}<extra></extra>",
        )
    chart_base(fig, 185, legend=True)
    fig.update_layout(barmode="stack", margin=dict(l=8, r=8, t=55, b=8))
    fig.update_xaxes(tickprefix="$", tickformat="~s", fixedrange=True, rangemode="tozero")
    fig.update_yaxes(showticklabels=False, fixedrange=True)
    plot(fig, "lp-waterfall")
    details_table([
        *((name, format_value(value, "USD", exact=True)) for name, value, _, _ in components),
        ("Total gross portfolio exits", format_value(portfolio.gross_exits, "USD", exact=True)),
        ("Accrued LP preference", format_value(w.preference_accrued, "USD", exact=True)),
        ("Residual profit eligible for carry", format_value(w.eligible_profit, "USD", exact=True)),
        ("LP share of non-fee flows", format_value(investors.lp_share, "fraction")),
        ("GP share of non-fee flows", format_value(investors.gp_share, "fraction")),
    ])
    with st.expander("Annual LP and GP cash flows"):
        st.caption("Year 0 LP cash flow is $0. The cash flow export also includes the Year 0 row.")
        year_table(result, columns=[
            "Year", "Invested", "Fund expenses", "LP call", "GP call", "LP distributions",
            "GP investment distributions", "Carry distributions", "Net LP cash flow",
        ])


@dataclass(frozen=True)
class Sensitivity:
    x: str
    y: str
    outcome: str


SENSITIVITIES = {
    "Fund size × initial fee · Year 1 GP profit": Sensitivity("target_size", "initial_fee", "year_one_profit"),
    "Fund size × GP operating costs · Year 1 GP profit": Sensitivity("target_size", "gp_cost", "year_one_profit"),
    "Gross portfolio multiple × carry · Net LP multiple": Sensitivity("gross_moic", "carry", "lp_multiple"),
    "Initial fee × carry · Net LP multiple": Sensitivity("initial_fee", "carry", "lp_multiple"),
}


@st.cache_data(show_spinner="Calculating scenarios…", max_entries=25)
def sensitivity_grid(
    scenario: Scenario, study: Sensitivity, xs: tuple[float, ...], ys: tuple[float, ...],
) -> list[list[tuple[float | None, str]]]:
    grid = []
    for y in ys:
        row = []
        for x in xs:
            case = with_assumption(with_assumption(scenario, study.x, x), study.y, y)
            result = calculate_scenario(case)
            if result.errors:
                row.append((None, " ".join(result.errors)))
            elif result.capital.status == "shortfall":
                row.append((None, f"Capital shortfall · {format_value(result.capital.shortfall, 'USD')}"))
            else:
                value = metrics(case, result)[study.outcome]
                row.append((value, "Calculated" if value is not None else "Undefined"))
        grid.append(row)
    return grid


def sensitivity_bounds(key: str, view: str) -> tuple[float, float]:
    spec = INPUTS[key]
    if spec.unit == "USD":
        scale, unit, display = 1e6, " ($M)", "$%.3fM"
    elif spec.unit == "fraction":
        scale, unit, display = 0.01, " (%)", "%.2f%%"
    else:
        scale, unit, display = 1.0, " (×)", "%.1fx"
    minimum, maximum = float(spec.minimum / scale), float(spec.maximum / scale)
    lower, upper = st.slider(
        f"{spec.label} range{unit}", minimum, maximum, (minimum, maximum),
        step=round(spec.slider_step / scale, 12), format=display, key=f"sensitivity:{view}:{key}",
    )
    return round(lower * scale, 12), round(upper * scale, 12)


def sensitivity_chart(
    study: Sensitivity, x_values: tuple[float, ...], y_values: tuple[float, ...],
    grid: list[list[tuple[float | None, str]]],
) -> None:
    x_spec, y_spec = INPUTS[study.x], INPUTS[study.y]
    x_scale = 100 if x_spec.unit == "fraction" else 1
    y_scale = 100 if y_spec.unit == "fraction" else 1
    xs = [value * x_scale for value in x_values]
    ys = [value * y_scale for value in y_values]
    matrix = [[point[0] for point in row] for row in grid]
    valid = [value for row in matrix for value in row if value is not None]
    signed = study.outcome == "year_one_profit"
    extent = max(1, *(abs(value) for value in valid)) if valid else 1
    palette = [[0, CRIMSON], [.5, IVORY], [1, TEAL]] if signed else BLUE_SCALE
    outcome = METRICS[study.outcome][0]
    hover = [
        [
            f"{x_spec.label} {format_value(x, x_spec.unit)}<br>"
            f"{y_spec.label} {format_value(y, y_spec.unit)}<br>"
            + (f"{outcome} {format_metric(study.outcome, value)}" if value is not None else status)
            for x, (value, status) in zip(x_values, row, strict=True)
        ]
        for y, row in zip(y_values, grid, strict=True)
    ]
    fig = go.Figure(go.Heatmap(
        x=xs, y=ys, z=matrix, zmin=-extent if signed else 0, zmax=extent if signed else None,
        colorscale=palette, customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        hoverongaps=False, xgap=1, ygap=1,
        colorbar=dict(title="GP profit" if signed else "Net LP MOIC",
                      tickprefix="$" if signed else "", tickformat="~s" if signed else ".2f",
                      ticksuffix="" if signed else "×"),
    ))
    has_mask = any(value is None for row in matrix for value in row)
    if has_mask:
        fig.add_heatmap(
            x=xs, y=ys,
            z=[[1 if value is None else None for value in row] for row in matrix],
            colorscale=[[0, "#bdb5a9"], [1, "#bdb5a9"]], showscale=False,
            customdata=hover, hovertemplate="%{customdata}<extra></extra>", hoverongaps=False, xgap=1, ygap=1,
        )
    has_zero = signed and bool(valid) and min(valid) <= 0 <= max(valid) and min(valid) != max(valid)
    if has_zero:
        fig.add_contour(
            x=xs, y=ys, z=matrix, name="Break-even ($0)", showlegend=True, showscale=False,
            contours=dict(start=0, end=0, size=1, coloring="none", showlabels=True, labelformat="$,.0f",
                          labelfont=dict(color=INK, size=11)),
            line=dict(color=INK, width=2, dash="dash"), hoverinfo="skip", connectgaps=False,
        )
    chart_base(fig, 365, legend=has_zero)
    for axis, spec in (("xaxis", x_spec), ("yaxis", y_spec)):
        fig.update_layout({axis: dict(
            title=spec.label, fixedrange=True, tickprefix="$" if spec.unit == "USD" else "",
            tickformat="~s" if spec.unit == "USD" else None,
            ticksuffix={"fraction": "%", "multiple": "×"}.get(spec.unit, ""),
        )})
    plot(fig, f"sensitivity-chart:{study.x}:{study.y}")
    if has_zero:
        st.caption("The dashed contour marks break-even at $0 Year 1 GP operating profit.")
    if has_mask:
        st.caption("Gray cells have a capital shortfall or an unavailable outcome. The data table lists the reason.")
    if not valid:
        st.warning("This range contains no reportable outcomes. Adjust the bounds or the fund assumptions.")
    with st.expander("Sensitivity data"):
        records = [
            {f"{x_spec.label} ({x_spec.unit})": x, f"{y_spec.label} ({y_spec.unit})": y,
             f"{outcome} ({METRICS[study.outcome][1]})": value, "Status": status}
            for y, row in zip(y_values, grid, strict=True)
            for x, (value, status) in zip(x_values, row, strict=True)
        ]
        st.dataframe(pd.DataFrame(records), hide_index=True, height=320)


def sensitivity_view(scenario: Scenario) -> None:
    st.subheader("Which assumptions change the outcome most?")
    name = st.selectbox("Sensitivity study", list(SENSITIVITIES))
    study = SENSITIVITIES[name]
    case = scenario
    if study.x == "target_size":
        case = replace(case, mode=TARGET)
        st.caption(
            f"Each cell uses Target fund size mode with {scenario.lp_count} LPs and "
            f"{format_value(scenario.gp_commitment, 'fraction')} GP commitment. The average LP commitment is recalculated."
        )
    if study.y == "gp_cost":
        case = replace(case, budget_mode=SIMPLE)
        st.caption("Each cell uses the vertical-axis value as its total Year 1 GP budget, including when the live budget is detailed.")
    st.caption("All other independent inputs retain their current values. The study is a separate calculation.")
    x_bounds = sensitivity_bounds(study.x, name)
    y_bounds = sensitivity_bounds(study.y, name)
    resolution = st.select_slider("Grid resolution per axis", options=(9, 15, 25), value=15)
    if x_bounds[0] == x_bounds[1] or y_bounds[0] == y_bounds[1]:
        st.info("Select an interval with a different lower and upper value for each axis.")
        return
    xs = tuple(np.linspace(*x_bounds, num=resolution).tolist())
    ys = tuple(np.linspace(*y_bounds, num=resolution).tolist())
    grid = sensitivity_grid(case, study, xs, ys)
    sensitivity_chart(study, xs, ys, grid)


def deep_dive(scenario: Scenario, result: ModelResult) -> None:
    st.header("Deep dive")
    views = {
        "Fundraising": fundraising_view, "GP economics": gp_view,
        "Portfolio": portfolio_view, "LP returns": lp_view,
    }
    section = st.selectbox("Analysis section", (*views, "Sensitivity"))
    if result.errors:
        diagnostic_panel(diagnostics(scenario, result)[:3])
    elif section == "Sensitivity":
        sensitivity_view(scenario)
    else:
        views[section](scenario, result)


GLOSSARY = {
    "GP · General partner": "The sponsor that operates the fund, invests any GP commitment, and receives applicable fees and carry.",
    "LP · Limited partner": "An investor that commits capital to the fund under its partnership agreement.",
    "MOIC · Multiple on invested capital": "Proceeds divided by the relevant contributed or invested dollars. Gross portfolio MOIC and net LP MOIC use different bases.",
    "IRR · Internal rate of return": "A cash-flow-timing-sensitive annualized return. In this lab it uses year-end LP cash flows.",
    "Carry · Carried interest": "The sponsor's share of eligible profit under the modeled waterfall.",
    "DPI · Distributions to paid-in": "Distributed dollars divided by LP paid-in capital.",
    "TVPI · Total value to paid-in": "Distributions plus residual value divided by LP paid-in capital. At liquidation it equals DPI.",
    "RVPI · Residual value to paid-in": "Residual value divided by LP paid-in capital. It equals zero at full liquidation.",
    "Preferred return": "An LP preference based on the timing and amount of contributed capital, payable from available proceeds.",
}


def learn_view(scenario: Scenario) -> None:
    st.header("Learn the fund model")
    query = st.text_input("Search parameters and glossary", placeholder="Try carry, LP commitment, or IRR").strip().casefold()
    st.subheader("Parameter guide")
    entries = [
        (key, entry) for key, entry in PARAMETER_GUIDE.items()
        if all(term in f"{entry.label} {entry.definition} {entry.formula}".casefold() for term in query.split())
    ]
    if not entries:
        st.info("No parameter matches this search.")
    for key, entry in entries:
        with st.expander(entry.label):
            st.caption(guide_classification(scenario, key).capitalize())
            st.write(entry.definition)
            st.markdown(f"**For the GP** · {entry.gp}")
            st.markdown(f"**For LPs** · {entry.lp}")
            st.markdown(f"**Effect in this model** · {entry.formula}")
            st.markdown(f"**VC consideration outside the model** · {entry.limitation}")
            st.write(entry.question)
            st.button("Show in Lumi clarity guide", key=f"learn:{key}", on_click=focus_topic, args=(key,),
                      type="tertiary")
    st.subheader("Glossary")
    matching_terms = [
        (label, meaning) for label, meaning in GLOSSARY.items()
        if all(term in f"{label} {meaning}".casefold() for term in query.split())
    ]
    if matching_terms:
        details_table(matching_terms)
    else:
        st.caption("No glossary term matches this search.")
    with st.expander("Model assumptions and sources"):
        for convention in CONVENTIONS:
            st.markdown(f"- {convention}")
        st.write(
            "The model leaves interim valuations and exits, taxes, leverage, recycling, subscription lines, "
            "and company-level ownership outside the calculation."
        )
        for source, url in SOURCES.items():
            st.markdown(f"- [{source}]({url})")
    with st.expander("Model validation"):
        if st.button("Run model validation"):
            st.session_state.validation = run_self_tests()
        checks = st.session_state.get("validation")
        if checks is None:
            st.caption("Model checks are pending for this session.")
        else:
            passed = sum(error is None for _, error in checks)
            st.write(f"{passed} of {len(checks)} executable checks passed.")
            details_table([(name, error if error else "Passed") for name, error in checks])
        st.caption("This panel runs arithmetic and model regressions. Browser layout, keyboard, and download checks run separately.")


def main() -> None:
    st.set_page_config(
        page_title="Venture Fund Economics Lab", page_icon="📊", layout="wide", initial_sidebar_state="auto",
    )
    st.set_option("client.toolbarMode", "minimal")
    initialize_state()
    scenario = st.session_state.scenario
    result = calculate_scenario(scenario)
    st.html(CSS)
    render_sidebar(scenario)
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        masthead()
        st.button("Save baseline", on_click=save_baseline, disabled=bool(result.errors))
        st.button("Reset", on_click=reset_scenario)
        exports(scenario, result)
    active = st.segmented_control(
        "Main view", ("Overview", "Compare", "Deep dive", "Learn"), default="Overview",
        key="main_view", label_visibility="collapsed",
    ) or "Overview"
    if st.session_state.notice:
        st.caption(st.session_state.notice)
    scenario_strip(scenario, result)

    renderers = {
        "Overview": lambda: overview(scenario, result),
        "Compare": lambda: compare_view(scenario, result),
        "Deep dive": lambda: deep_dive(scenario, result),
        "Learn": lambda: learn_view(scenario),
    }
    if st.session_state.compact:
        renderers[active]()
        render_guide(scenario, result)
    else:
        center, right = st.columns([1.85, 1], gap="medium")
        with center:
            renderers[active]()
        with right:
            render_guide(scenario, result)
    st.html(f'<footer class="lab-footer">{escape(DISCLAIMER)}</footer>')


def check_close(actual: float | None, expected: float, *, tolerance: float = USD_TOLERANCE) -> None:
    assert actual is not None and math.isclose(actual, expected, abs_tol=tolerance, rel_tol=1e-12), (
        f"Expected {expected}, got {actual}"
    )


def test_lp_driven() -> None:
    scenario = replace(DEFAULT, mode=LP_DRIVEN)
    result = calculate_scenario(scenario)
    assert not result.errors
    check_close(result.fundraising.lp, 20e6)
    check_close(result.fundraising.total, 20e6)
    assert result.fundraising.required_count == 40


def test_benchmark_limit() -> None:
    scenario = replace(DEFAULT, target_size=50e6)
    result = calculate_scenario(scenario)
    assert result.fundraising.required_count == 100
    check_close(result.fundraising.gap, 500_000)
    assert scenario.lp_count == 40
    assert required_lps(0.1 + 0.2, 0.1) == 3
    assert required_lps(49_500_000 + 0.01, 500_000) == 100
    assert calculate_scenario(replace(scenario, target_size=49.5e6)).fundraising.required_count == 99


def test_default_economics() -> None:
    result = calculate_scenario(DEFAULT)
    for key, value in {
        "lifetime_fees": 3e6, "fund_expenses": 1e6, "investable": 16e6, "gross_exits": 40e6,
        "carry": 4e6, "lp_distributions": 36e6, "lp_multiple": 1.8,
    }.items():
        check_close(metrics(DEFAULT, result)[key], value)
    assert result.gp.total_cost > 3.5e6


def test_flat_gp_costs() -> None:
    scenario = replace(DEFAULT, gp_inflation=0)
    result = calculate_scenario(scenario)
    check_close(result.gp.lifetime_profit, -500_000)
    check_close(result.years[0].operating_profit, 50_000)
    check_close(result.years[5].operating_profit, -150_000)
    check_close(result.investors.gp_economic_profit, 3.5e6)
    check_close(result.gp.year_one_fund_break_even, 17.5e6)
    assert result.gp.first_loss == 6
    check_close(result.gp.additional_cash, 500_000)


def test_large_target() -> None:
    scenario = replace(
        DEFAULT, target_size=500e6, lp_count=99, gp_cost=10e6, fund_cost=5e6,
        organization=1e6, gp_inflation=0,
    )
    result = calculate_scenario(scenario)
    assert not result.errors
    values = metrics(scenario, result)
    for key, expected in {
        "average": 500e6 / 99, "year_one_profit": 0, "lifetime_fees": 75e6,
        "lifetime_profit": -25e6, "fund_expenses": 51e6, "investable": 374e6,
        "gross_exits": 935e6, "carry": 87e6, "lp_distributions": 848e6,
        "lp_multiple": 1.696, "gp_economic_profit": 62e6, "benchmark_capacity": 49.5e6,
        "fundraising_gap": 450.5e6, "required_count": 1_000,
    }.items():
        check_close(values[key], expected)
    check_close(result.years[0].fees, 10e6)
    check_close(result.gp.total_cost, 100e6)
    assert result.gp.lifetime_fund_break_even > 500e6


def test_shortfall_and_zero() -> None:
    scenario = replace(DEFAULT, target_size=10e6, initial_fee=0, later_fee=0, fund_cost=5e6, organization=1e6)
    result = calculate_scenario(scenario)
    assert result.capital.status == "shortfall"
    check_close(result.capital.expenses, 51e6)
    check_close(result.capital.investable, -41e6)
    check_close(result.capital.shortfall, 41e6)
    assert result.investors is None and result.portfolio is None
    assert all(year.lp_call is None for year in result.years)
    assert result.gp.year_one_fund_break_even is None and result.gp.lifetime_fund_break_even is None
    assert result.years[0].margin is None
    assert annual_export(scenario, result)["net_lp_cash_flow_USD"].isna().all()

    zero = calculate_scenario(replace(scenario, fund_cost=1e6, organization=0))
    assert zero.capital.status == "zero"
    assert zero.portfolio.realized_moic is None
    assert zero.portfolio.lp_recovery_moic is None
    assert zero.investors.lp_irr is None
    check_close(zero.investors.lp_moic, 0)
    check_close(zero.investors.waterfall.lp_net, 0)
    check_close(sum(year.lp_call for year in zero.years), 10e6)


def test_walkthrough() -> None:
    result = calculate_scenario(WALKTHROUGH)
    values = metrics(WALKTHROUGH, result)
    for key, expected in {
        "average": 1e6, "lifetime_fees": 7.5e6, "fund_expenses": 1e6, "investable": 41.5e6,
        "year_one_profit": 250_000, "lifetime_profit": 0, "cash_required": 0, "gross_exits": 103.75e6,
        "carry": 10.75e6, "lp_distributions": 93e6, "lp_multiple": 1.86,
        "first_checks": 24.9e6, "follow_on": 16.6e6, "mean_first_check": 1.245e6,
    }.items():
        check_close(values[key], expected)
    check_close(result.investors.lp_irr, 0.094875, tolerance=5e-7)
    check_close(result.capital.investable / result.fundraising.total, .83)
    assert result.gp.first_loss == 6 and result.gp.fee_change_year == 6
    for year in result.years:
        check_close(year.lp_call, 9.4e6 if year.year <= 5 else 600_000)
        check_close(year.operating_profit, 250_000 if year.year <= 5 else -250_000)
    check_close(result.years[-1].net_lp_cash, 92.4e6)
    assert any(item.title == "Watch the fee step-down" for item in diagnostics(WALKTHROUGH, result))

    comparison = propose(WALKTHROUGH, "initial_fee")
    assert changed_assumptions(WALKTHROUGH, comparison) == ["initial_fee"]
    check_close(comparison.initial_fee, 0.025)
    trial = calculate_scenario(comparison)
    for key, expected in {
        "year_one_profit": 500_000, "lifetime_fees": 8.75e6, "investable": 40.25e6,
        "lp_distributions": 90.5e6, "lp_multiple": 1.81,
    }.items():
        check_close(metrics(comparison, trial)[key], expected)
    assert WALKTHROUGH.initial_fee == .02


def test_gp_commitment() -> None:
    scenario = replace(DEFAULT, gp_commitment=.10, later_fee=.02, fund_cost=0)
    result = calculate_scenario(scenario)
    for key, value in {
        "lp_capital": 18e6, "gp_capital": 2e6, "lifetime_fees": 3.6e6,
        "investable": 16.4e6, "carry": 3.6e6, "lp_distributions": 32.4e6,
    }.items():
        check_close(metrics(scenario, result)[key], value)
    check_close(result.investors.waterfall.lp_gross, 36e6)
    check_close(result.investors.waterfall.gp_distribution, 5e6)
    check_close(sum(year.lp_call for year in result.years), 18e6)
    check_close(sum(year.gp_call for year in result.years), 2e6)
    check_close(result.portfolio.lp_recovery_moic, 1.25)
    lp_mode = calculate_scenario(replace(scenario, mode=LP_DRIVEN))
    check_close(lp_mode.fundraising.lp, 20e6)
    check_close(lp_mode.fundraising.total, 20e6 / .9)
    assert lp_mode.fundraising.gp > result.fundraising.gp


def test_preference() -> None:
    w = calculate_waterfall(100, (100, 0, 0), 130, 0, 0.10, 0.20)
    check_close(w.preference_accrued, 21)
    check_close(w.eligible_profit, 9)
    check_close(w.carry, 1.8)
    check_close(w.lp_net, 128.2)
    check_close(calculate_waterfall(100, (100, 0, 0), 121, 0, .1, .2).carry, 0)
    check_close(calculate_waterfall(100, (0, 0, 100), 130, 0, .1, .2).preference_accrued, 0)
    check_close(calculate_waterfall(100, (100, 0, 0), 112, 0, .1, .2).preference_paid, 12)


def test_fundraising_dependencies() -> None:
    base = calculate_scenario(DEFAULT)
    more_lps = calculate_scenario(replace(DEFAULT, lp_count=50))
    assert base.investors.lp_moic == more_lps.investors.lp_moic
    assert base.fundraising.average > more_lps.fundraising.average
    lp_driven = calculate_scenario(replace(DEFAULT, mode=LP_DRIVEN, lp_count=50))
    check_close(lp_driven.fundraising.total, 25e6)
    other_benchmark = calculate_scenario(replace(DEFAULT, benchmark_commitment=25_000))
    assert other_benchmark.fundraising.required_count != base.fundraising.required_count
    assert (other_benchmark.years, other_benchmark.investors, other_benchmark.gp) == (
        base.years, base.investors, base.gp,
    )


def test_independent_effects() -> None:
    base = calculate_scenario(DEFAULT)
    costing = calculate_scenario(replace(DEFAULT, gp_cost=425e3))
    assert costing.capital == base.capital and costing.gp.lifetime_profit < base.gp.lifetime_profit
    fund_costing = calculate_scenario(replace(DEFAULT, fund_cost=101e3))
    check_close(fund_costing.capital.investable, base.capital.investable - 10_000)
    reserves = calculate_scenario(replace(DEFAULT, reserves=.7, companies=50))
    assert reserves.portfolio.average_first < base.portfolio.average_first
    assert reserves.investors == base.investors
    cash = calculate_scenario(replace(DEFAULT, starting_cash=10e6))
    assert cash.gp.additional_cash == 0 and cash.gp.lifetime_profit == base.gp.lifetime_profit
    assert cash.investors == base.investors
    for gross in (0, .5):
        poor = calculate_scenario(replace(DEFAULT, gross_moic=gross, carry=.35))
        assert poor.investors.waterfall.carry == 0
        if gross == 0:
            assert poor.investors.lp_irr is None and poor.investors.lp_moic == 0
        else:
            assert poor.investors.lp_irr < 0 and poor.investors.average_profit < 0
    no_carry = calculate_scenario(replace(DEFAULT, carry=0))
    check_close(no_carry.investors.waterfall.lp_net, 40e6)
    no_fees = calculate_scenario(replace(DEFAULT, initial_fee=0, later_fee=0))
    assert no_fees.years[0].margin is None and no_fees.years[0].coverage == 0
    detail = calculate_scenario(replace(DEFAULT, budget_mode=DETAILED, gp_cost=2e6))
    check_close(detail.years[0].operating_cost, 350_000)


def test_reconciliation_and_ranges() -> None:
    inflated = replace(
        DEFAULT, mode=LP_DRIVEN, lp_count=99, average_commitment=10e6,
        gp_commitment=.1, life=15, investment_period=7, gp_cost=10e6,
        gp_inflation=.1, fund_cost=5e6, fund_inflation=.1, organization=1e6,
        hurdle=.12, initial_check=500_000,
    )
    result = calculate_scenario(inflated)
    check_close(result.fundraising.total, 1.1e9)
    assert result.years[-1].operating_cost > 10e6 and result.years[-1].recurring_fund_cost > 5e6
    assert result.years[0].organization == 1e6
    assert all(year.organization == 0 for year in result.years[1:])
    assert calculate_scenario(replace(DEFAULT, life=5, investment_period=7)).errors
    assert calculate_scenario(replace(DEFAULT, lp_count=100)).errors
    assert calculate_scenario(replace(DEFAULT, fund_cost=float("nan"))).errors
    assert calculate_scenario(replace(
        DEFAULT, budget_mode=DETAILED, detailed=OperatingBudget(compensation=10e6)
    )).errors

    cases = (
        DEFAULT, WALKTHROUGH, inflated,
        replace(DEFAULT, target_size=500e6, gp_commitment=.1, gross_moic=10, hurdle=.12,
                initial_fee=.04, later_fee=.03, carry=.35),
        replace(DEFAULT, life=5, investment_period=5, initial_fee=0, gross_moic=0),
        replace(WALKTHROUGH, initial_fee=.005, later_fee=.02),
    )
    for case in cases:
        result = calculate_scenario(case)
        f, b, gp, p, investor = result.fundraising, result.capital, result.gp, result.portfolio, result.investors
        w = investor.waterfall
        check_close(b.investable + b.fees + b.expenses, f.total)
        check_close(sum(year.deployed for year in result.years), b.investable)
        check_close(sum(year.lp_call for year in result.years), f.lp)
        check_close(sum(year.gp_call for year in result.years), f.gp)
        check_close(sum(year.fees for year in result.years), b.fees)
        check_close(sum(year.fund_cost for year in result.years), b.expenses)
        check_close(w.capital_returned + w.preference_paid + w.lp_residual + w.carry + w.gp_distribution, p.gross_exits)
        check_close(w.lp_net + w.carry + w.gp_distribution, p.gross_exits)
        check_close(investor.gp_economic_profit, gp.lifetime_profit + w.carry + w.gp_distribution - f.gp)
    assert calculate_scenario(cases[-2]).gp.fee_change_year is None
    assert calculate_scenario(cases[-1]).gp.fee_change_year == 6


def test_guide_previews() -> None:
    assert set(ASSUMPTION_KEYS).issubset(PARAMETER_GUIDE)
    assert all(entry.definition and entry.gp and entry.lp and entry.formula and entry.question and entry.limitation
               for entry in PARAMETER_GUIDE.values())
    modes = (DEFAULT, WALKTHROUGH, replace(DEFAULT, mode=LP_DRIVEN, budget_mode=DETAILED),
             replace(DEFAULT, initial_fee=.04, lp_count=99, investment_period=7, life=7))
    for scenario in modes:
        for key in PARAMETER_GUIDE:
            trial = propose(scenario, key)
            if guide_classification(scenario, key) == "editable":
                assert trial is not None, f"Missing experiment for {key}"
                assert changed_assumptions(scenario, trial) == [key]
                assert not validate(trial), f"Invalid experiment for {key}"
            else:
                assert trial is None
    near_shortfall = replace(DEFAULT, target_size=1e6, fund_cost=79_900)
    trial = propose(near_shortfall, "fund_cost")
    before, after = calculate_scenario(near_shortfall), calculate_scenario(trial)
    assert before.investors and after.capital.shortfall > 0 and after.investors is None
    low_return = replace(DEFAULT, gross_moic=0.5)
    more_carry = propose(low_return, "carry")
    note = experiment_note(
        "carry", low_return, more_carry, calculate_scenario(low_return), calculate_scenario(more_carry), ["carry"],
    )
    assert "no eligible profit" in note


def test_comparisons_and_exports() -> None:
    baseline = copy.deepcopy(WALKTHROUGH)
    trial = propose(WALKTHROUGH, "initial_fee")
    trial = replace(trial, gross_moic=4)
    result = calculate_scenario(trial)
    rows = baseline_rows(baseline, trial, result)
    assert len([row for row in rows if row.kind == "Assumption"]) == 2
    assert baseline == WALKTHROUGH and baseline.initial_fee == .02
    assert Comparison("Outcome", "profit", "USD", -1, 2).relative is None
    assert Comparison("Outcome", "profit", "USD", 0, 2).relative is None

    frames = export_frames(trial, result, baseline)
    assumptions = frames["assumptions"].set_index("key")
    check_close(float(assumptions.loc["initial_fee", "value"]), 0.025)
    annual = frames["annual-cash-flows"]
    assert annual.shape[0] == 11 and annual.loc[0, "net_lp_cash_flow_USD"] == 0
    check_close(annual["lp_call_USD"].sum(), 50e6)
    fee_row = frames["baseline-comparison"].query('measure == "Initial management fee"').iloc[0]
    check_close(fee_row["change"], .5)
    assert fee_row["change_unit"] == "percentage points"
    summary = scenario_summary(trial, result, "initial_fee", "2026-12-01")
    assert "2026-12-01" in summary and MODEL_VERSION in summary and "Initial management fee" in summary


def test_exported_derived_values() -> None:
    lp_driven = replace(
        DEFAULT, mode=LP_DRIVEN, average_commitment=610_000, gp_commitment=.05,
        budget_mode=DETAILED, detailed=OperatingBudget(compensation=400_000),
    )
    cases = (
        (WALKTHROUGH, "average_commitment", "Average LP commitment", 1_000_000.0, "$1M"),
        (lp_driven, "target_size", "Target fund size", 24_400_000 / .95, "$25.68M"),
        (lp_driven, "gp_cost", "GP operating costs", 525_000.0, "$525K"),
    )
    for case, key, label, expected, displayed in cases:
        result = calculate_scenario(case)
        row = export_frames(case, result, None)["assumptions"].set_index("key").loc[key]
        assert row["role"] == "derived"
        check_close(float(row["value"]), expected)
        summary = scenario_summary(case, result, key, "2026-12-01")
        assert f"{label} | {displayed} | derived" in summary


def test_exact_portfolio_check_capacity() -> None:
    case = replace(
        DEFAULT, initial_fee=0, later_fee=0, fund_cost=0, reserves=.56,
        initial_check=400_000, companies=22,
    )
    result = calculate_scenario(case)
    check_close(result.portfolio.initial, 8_800_000)
    assert result.portfolio.check_capacity == 22
    assert all(item.title != "Initial checks fall short of the company target" for item in diagnostics(case, result))

    smaller_fund = replace(case, target_size=case.target_size - .01)
    smaller_result = calculate_scenario(smaller_fund)
    assert smaller_result.portfolio.check_capacity == 21
    assert any(
        item.title == "Initial checks fall short of the company target"
        for item in diagnostics(smaller_fund, smaller_result)
    )


TESTS: tuple[tuple[str, Callable[[], None]], ...] = (
    ("LP-driven commitments", test_lp_driven),
    ("Benchmark boundary and count", test_benchmark_limit),
    ("Default fund economics", test_default_economics),
    ("Flat GP operating costs and break-even", test_flat_gp_costs),
    ("$500M scenario and fundraising gap", test_large_target),
    ("Capital shortfall, zero deployment, and zero fees", test_shortfall_and_zero),
    ("$50M walkthrough and one-fee experiment", test_walkthrough),
    ("GP commitments and reconciled capital calls", test_gp_commitment),
    ("Preferred return, carry priority, and final-year calls", test_preference),
    ("Mode-aware fundraising dependencies", test_fundraising_dependencies),
    ("Independent cost, budget, reserve, cash, and carry effects", test_independent_effects),
    ("Allocation reconciliation, input ranges, and inflation", test_reconciliation_and_ranges),
    ("Guide coverage, boundary previews, and invalid outcomes", test_guide_previews),
    ("Baseline comparison and export data", test_comparisons_and_exports),
    ("Derived assumptions agree across exports", test_exported_derived_values),
    ("Portfolio check capacity at an exact boundary", test_exact_portfolio_check_capacity),
)


def run_self_tests() -> list[tuple[str, str | None]]:
    outcomes = []
    for name, check in TESTS:
        try:
            check()
        except Exception as error:
            outcomes.append((name, f"{type(error).__name__}: {error}"))
        else:
            outcomes.append((name, None))
    return outcomes


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        outcomes = run_self_tests()
        for name, error in outcomes:
            print(f"FAIL  {name}: {error}" if error else f"PASS  {name}")
        failures = sum(error is not None for _, error in outcomes)
        print(f"{len(outcomes) - failures}/{len(outcomes)} model checks passed.")
        raise SystemExit(bool(failures))
    main()
