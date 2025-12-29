"""
Advanced Financial Model for Margin-Based Wealth Management
Supports Monte Carlo simulation, scenario analysis, and comprehensive risk assessment
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class HousingScenario(Enum):
    """Housing strategy options"""
    RENT = "rent"
    BUY = "buy"


@dataclass
class PortfolioHolding:
    """Represents a single investment holding"""
    name: str
    description: str
    allocation: float  # Percentage of total portfolio (0-1)
    expected_appreciation: float  # Annual expected return
    annual_yield: float  # Annual dividend/interest yield
    volatility: float = 0.15  # Annual volatility for Monte Carlo

    def __post_init__(self):
        """Validate inputs"""
        assert 0 <= self.allocation <= 1, "Allocation must be between 0 and 1"
        assert self.volatility >= 0, "Volatility must be non-negative"


@dataclass
class ModelParameters:
    """Core parameters for financial model"""

    # Portfolio
    starting_portfolio: float
    holdings: List[PortfolioHolding] = field(default_factory=list)

    # Expenses
    annual_nondiscretionary_spend: float = 60000
    annual_discretionary_spend: float = 30000
    inflation_rate: float = 0.03
    large_purchases: List[Tuple[int, float]] = field(default_factory=list)  # List of (month, amount)

    # Backward compatibility (deprecated - use annual_nondiscretionary_spend + annual_discretionary_spend)
    annual_nonhousing_spend: Optional[float] = None

    # Margin
    margin_interest_rate: float = 0.06
    max_ltv_ratio: float = 0.50  # Maximum loan-to-value for margin

    # Housing - Rent scenario
    monthly_rent: float = 6500

    # Housing - Buy scenario
    home_purchase_price: float = 1150000
    initial_margin_for_home: float = 400000
    mortgage_amount: float = 750000
    mortgage_rate: float = 0.0625
    mortgage_term_years: int = 30
    property_tax_rate: float = 0.0085
    insurance_rate: float = 0.005
    maintenance_rate: float = 0.02
    monthly_hoa: float = 2799
    home_appreciation_rate: float = 0.03
    home_volatility: float = 0.05  # For Monte Carlo

    # Simulation
    projection_years: int = 10
    monte_carlo_iterations: int = 10000
    random_seed: Optional[int] = 42

    # Crisis/Market Regime Parameters
    enable_crisis_scenarios: bool = True
    crisis_probability: float = 0.08  # 8% chance per year
    crisis_mean_return: float = -0.20  # -20% average return during crisis
    crisis_volatility_multiplier: float = 2.0  # 2x normal volatility during crisis
    crisis_min_duration_months: int = 6  # Minimum crisis length
    crisis_max_duration_months: int = 24  # Maximum crisis length
    crisis_home_impact: float = 0.5  # Home values decline 50% as much as stocks

    def __post_init__(self):
        """Validate and compute derived parameters"""
        # Handle backward compatibility for annual_nonhousing_spend
        if self.annual_nonhousing_spend is not None:
            # Old parameter provided - split it 2/3 non-discretionary, 1/3 discretionary
            self.annual_nondiscretionary_spend = self.annual_nonhousing_spend * 2/3
            self.annual_discretionary_spend = self.annual_nonhousing_spend * 1/3

        # Ensure holdings sum to 100%
        if self.holdings:
            total_allocation = sum(h.allocation for h in self.holdings)
            assert abs(total_allocation - 1.0) < 0.001, f"Holdings must sum to 100%, got {total_allocation:.2%}"

    @property
    def total_annual_nonhousing_spend(self) -> float:
        """Total annual non-housing spending (discretionary + non-discretionary)"""
        return self.annual_nondiscretionary_spend + self.annual_discretionary_spend

    @property
    def weighted_expected_return(self) -> float:
        """Calculate portfolio-weighted expected return"""
        return sum(h.allocation * h.expected_appreciation for h in self.holdings)

    @property
    def weighted_yield(self) -> float:
        """Calculate portfolio-weighted dividend/interest yield"""
        return sum(h.allocation * h.annual_yield for h in self.holdings)

    @property
    def weighted_volatility(self) -> float:
        """Calculate portfolio-weighted volatility (simplified - assumes no correlation)"""
        variance = sum((h.allocation * h.volatility) ** 2 for h in self.holdings)
        return np.sqrt(variance)

    @property
    def monthly_mortgage_payment(self) -> float:
        """Calculate monthly mortgage payment using amortization formula"""
        if self.mortgage_amount == 0:
            return 0
        # Convert annual effective rate to monthly rate
        r = (1 + self.mortgage_rate) ** (1/12) - 1
        n = self.mortgage_term_years * 12
        payment = self.mortgage_amount * (r * (1 + r)**n) / ((1 + r)**n - 1)
        return payment

    @property
    def monthly_nonmortgage_housing_costs(self) -> float:
        """Calculate recurring housing costs excluding mortgage"""
        annual_costs = (self.property_tax_rate + self.insurance_rate + self.maintenance_rate) * self.home_purchase_price
        return annual_costs / 12 + self.monthly_hoa

    @property
    def total_monthly_housing_cost_buy(self) -> float:
        """Total monthly cost for buy scenario"""
        return self.monthly_mortgage_payment + self.monthly_nonmortgage_housing_costs


class FinancialModel:
    """
    Advanced financial model for analyzing wealth sustainability with margin loans
    """

    def __init__(self, params: ModelParameters):
        self.params = params
        self.rng = np.random.default_rng(params.random_seed)

    @staticmethod
    def annual_to_monthly_rate(annual_rate: float) -> float:
        """
        Convert effective annual rate to monthly rate

        If user enters 10% annual, this calculates the monthly rate that
        compounds to exactly 10% annually.

        Formula: monthly_rate = (1 + annual_rate)^(1/12) - 1
        """
        return (1 + annual_rate) ** (1/12) - 1

    @staticmethod
    def monthly_to_annual_rate(monthly_rate: float) -> float:
        """
        Convert monthly rate to effective annual rate

        Formula: annual_rate = (1 + monthly_rate)^12 - 1
        """
        return (1 + monthly_rate) ** 12 - 1

    def _generate_crisis_periods(self, months: int, params: ModelParameters) -> set:
        """
        Generate crisis periods for a Monte Carlo simulation path

        Uses a regime-switching model:
        - Each year has crisis_probability chance of entering crisis
        - Crisis lasts between min and max duration months
        - Multiple crises can occur over the simulation period

        Returns:
            Set of month indices (0-based) that are in crisis
        """
        crisis_months = set()

        # Convert monthly probability
        # If 8% chance per year, that's approximately 0.67% chance per month
        monthly_crisis_prob = 1 - (1 - params.crisis_probability) ** (1/12)

        in_crisis = False
        crisis_end_month = 0

        for month in range(months):
            if in_crisis:
                # Currently in crisis - check if it should end
                if month >= crisis_end_month:
                    in_crisis = False
                else:
                    crisis_months.add(month)
            else:
                # Not in crisis - check if one should start
                if self.rng.random() < monthly_crisis_prob:
                    in_crisis = True
                    # Random crisis duration between min and max
                    duration = self.rng.integers(
                        params.crisis_min_duration_months,
                        params.crisis_max_duration_months + 1
                    )
                    crisis_end_month = month + duration
                    crisis_months.add(month)

        return crisis_months

    def run_deterministic_scenario(
        self,
        scenario: HousingScenario,
        custom_params: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Run a single deterministic scenario with specified parameters

        Args:
            scenario: Housing scenario (rent or buy)
            custom_params: Optional dict to override default parameters

        Returns:
            DataFrame with monthly projections
        """
        params = self._apply_custom_params(custom_params)
        months = params.projection_years * 12

        # Initialize tracking arrays
        results = {
            'month': np.arange(months + 1),
            'portfolio_balance': np.zeros(months + 1),
            'portfolio_income': np.zeros(months + 1),
            'monthly_spend': np.zeros(months + 1),
            'margin_balance': np.zeros(months + 1),
            'margin_interest': np.zeros(months + 1),
            'ltv_ratio': np.zeros(months + 1),
            'net_worth': np.zeros(months + 1),
        }

        # Scenario-specific fields
        if scenario == HousingScenario.BUY:
            results['home_value'] = np.zeros(months + 1)
            results['mortgage_balance'] = np.zeros(months + 1)
            results['home_equity'] = np.zeros(months + 1)
            results['mortgage_payment'] = np.zeros(months + 1)
            results['mortgage_principal'] = np.zeros(months + 1)
            results['mortgage_interest'] = np.zeros(months + 1)

        # Initial conditions
        results['portfolio_balance'][0] = params.starting_portfolio
        results['margin_balance'][0] = -params.initial_margin_for_home if scenario == HousingScenario.BUY else 0

        if scenario == HousingScenario.BUY:
            results['home_value'][0] = params.home_purchase_price
            results['mortgage_balance'][0] = -params.mortgage_amount
            results['home_equity'][0] = 0
            results['net_worth'][0] = (results['portfolio_balance'][0] +
                                      results['margin_balance'][0] +
                                      results['mortgage_balance'][0])
        else:
            results['net_worth'][0] = results['portfolio_balance'][0] + results['margin_balance'][0]

        # Monthly simulation
        for month in range(1, months + 1):
            # Portfolio growth (deterministic)
            prev_portfolio = results['portfolio_balance'][month - 1]
            # Convert annual effective rates to monthly rates that compound correctly
            monthly_return = self.annual_to_monthly_rate(params.weighted_expected_return)
            monthly_yield = self.annual_to_monthly_rate(params.weighted_yield)

            results['portfolio_income'][month] = prev_portfolio * monthly_yield
            portfolio_growth = prev_portfolio * monthly_return

            # Monthly expenses
            annual_inflation = (1 + params.inflation_rate) ** ((month - 1) / 12)
            monthly_nonhousing = params.total_annual_nonhousing_spend / 12 * annual_inflation

            # Add large purchases for this month
            large_purchase_amount = sum(amount for purchase_month, amount in params.large_purchases if purchase_month == month)

            if scenario == HousingScenario.RENT:
                monthly_housing = params.monthly_rent * annual_inflation
            else:
                # Update home value
                home_monthly_growth = self.annual_to_monthly_rate(params.home_appreciation_rate)
                results['home_value'][month] = results['home_value'][month - 1] * (1 + home_monthly_growth)

                # Mortgage amortization
                if results['mortgage_balance'][month - 1] < 0:
                    mortgage_monthly_rate = self.annual_to_monthly_rate(params.mortgage_rate)
                    mortgage_interest = -results['mortgage_balance'][month - 1] * mortgage_monthly_rate
                    mortgage_principal = params.monthly_mortgage_payment - mortgage_interest
                    results['mortgage_balance'][month] = results['mortgage_balance'][month - 1] + mortgage_principal
                    results['mortgage_payment'][month] = params.monthly_mortgage_payment
                    results['mortgage_principal'][month] = mortgage_principal
                    results['mortgage_interest'][month] = mortgage_interest
                else:
                    results['mortgage_balance'][month] = 0

                monthly_housing = (params.monthly_mortgage_payment +
                                 params.monthly_nonmortgage_housing_costs * annual_inflation)

            results['monthly_spend'][month] = monthly_nonhousing + monthly_housing + large_purchase_amount

            # Cash flow and margin
            # Only portfolio income (dividends/interest) is spendable, not capital gains
            cash_flow = (results['portfolio_income'][month] -
                        results['monthly_spend'][month])

            # Update margin balance
            prev_margin = results['margin_balance'][month - 1]
            margin_monthly_rate = self.annual_to_monthly_rate(params.margin_interest_rate)
            margin_interest = -prev_margin * margin_monthly_rate if prev_margin < 0 else 0
            results['margin_interest'][month] = margin_interest

            # If cash flow is negative, need to draw margin
            if cash_flow < 0:
                results['margin_balance'][month] = prev_margin + cash_flow - margin_interest
            else:
                # Pay down margin if positive cash flow
                margin_paydown = min(cash_flow, -prev_margin) if prev_margin < 0 else 0
                results['margin_balance'][month] = prev_margin + margin_paydown - margin_interest
                cash_flow -= margin_paydown

            # Update portfolio
            results['portfolio_balance'][month] = prev_portfolio + portfolio_growth

            # Calculate metrics
            results['ltv_ratio'][month] = (-results['margin_balance'][month] /
                                          results['portfolio_balance'][month]
                                          if results['portfolio_balance'][month] > 0 else 0)

            if scenario == HousingScenario.BUY:
                results['home_equity'][month] = (results['home_value'][month] +
                                                results['mortgage_balance'][month])
                results['net_worth'][month] = (results['portfolio_balance'][month] +
                                              results['margin_balance'][month] +
                                              results['home_equity'][month])
            else:
                results['net_worth'][month] = (results['portfolio_balance'][month] +
                                              results['margin_balance'][month])

        return pd.DataFrame(results)

    def run_monte_carlo(
        self,
        scenario: HousingScenario,
        iterations: Optional[int] = None,
        custom_params: Optional[Dict] = None
    ) -> Dict[str, np.ndarray]:
        """
        Run Monte Carlo simulation with stochastic returns

        Args:
            scenario: Housing scenario (rent or buy)
            iterations: Number of Monte Carlo iterations (default from params)
            custom_params: Optional dict to override default parameters

        Returns:
            Dictionary containing simulation results:
            - portfolio_paths: Array of portfolio balance paths (iterations x months)
            - net_worth_paths: Array of net worth paths
            - margin_paths: Array of margin balance paths
            - final_net_worth: Array of final net worth values
            - ruin_probability: Probability of portfolio depletion
            - percentiles: Dict of percentile paths (5, 25, 50, 75, 95)
        """
        params = self._apply_custom_params(custom_params)
        n_iter = iterations or params.monte_carlo_iterations
        months = params.projection_years * 12

        # Initialize result arrays
        portfolio_paths = np.zeros((n_iter, months + 1))
        net_worth_paths = np.zeros((n_iter, months + 1))
        margin_paths = np.zeros((n_iter, months + 1))
        ltv_paths = np.zeros((n_iter, months + 1))

        # Additional paths for detailed export
        monthly_return_paths = np.zeros((n_iter, months))  # Portfolio return for each month
        monthly_yield_paths = np.zeros((n_iter, months))   # Portfolio yield for each month
        new_margin_paths = np.zeros((n_iter, months))      # New margin drawn this month
        monthly_spend_paths = np.zeros((n_iter, months))   # Total spending this month

        if scenario == HousingScenario.BUY:
            home_value_paths = np.zeros((n_iter, months + 1))
            home_equity_paths = np.zeros((n_iter, months + 1))

        # Run simulations
        for i in range(n_iter):
            # Generate crisis regime if enabled
            if params.enable_crisis_scenarios:
                crisis_months = self._generate_crisis_periods(months, params)
            else:
                crisis_months = set()

            # Generate random returns for each month
            # Mean: convert annual effective rate to monthly rate
            # Volatility: scale annual volatility to monthly (divide by sqrt(12))
            monthly_expected_return = self.annual_to_monthly_rate(params.weighted_expected_return)
            normal_volatility = params.weighted_volatility / np.sqrt(12)

            # Generate returns month by month, switching between normal and crisis
            monthly_returns = np.zeros(months)
            for month_idx in range(months):
                if month_idx in crisis_months:
                    # Crisis: worse mean, higher volatility
                    crisis_monthly_return = self.annual_to_monthly_rate(params.crisis_mean_return)
                    crisis_volatility = normal_volatility * params.crisis_volatility_multiplier
                    monthly_returns[month_idx] = self.rng.normal(crisis_monthly_return, crisis_volatility)
                else:
                    # Normal market conditions
                    monthly_returns[month_idx] = self.rng.normal(monthly_expected_return, normal_volatility)

            if scenario == HousingScenario.BUY:
                monthly_home_growth = self.annual_to_monthly_rate(params.home_appreciation_rate)
                home_normal_volatility = params.home_volatility / np.sqrt(12)

                # Home returns also affected by crisis, but less severely
                home_returns = np.zeros(months)
                for month_idx in range(months):
                    if month_idx in crisis_months:
                        # Home crisis: mean return scaled by crisis_home_impact
                        home_crisis_return = self.annual_to_monthly_rate(
                            params.crisis_mean_return * params.crisis_home_impact
                        )
                        home_crisis_volatility = home_normal_volatility * params.crisis_volatility_multiplier
                        home_returns[month_idx] = self.rng.normal(home_crisis_return, home_crisis_volatility)
                    else:
                        home_returns[month_idx] = self.rng.normal(monthly_home_growth, home_normal_volatility)

            # Initial conditions
            portfolio_paths[i, 0] = params.starting_portfolio
            margin_paths[i, 0] = -params.initial_margin_for_home if scenario == HousingScenario.BUY else 0

            if scenario == HousingScenario.BUY:
                home_value_paths[i, 0] = params.home_purchase_price
                mortgage_balance = -params.mortgage_amount
                home_equity_paths[i, 0] = 0
                net_worth_paths[i, 0] = portfolio_paths[i, 0] + margin_paths[i, 0] + mortgage_balance
            else:
                net_worth_paths[i, 0] = portfolio_paths[i, 0] + margin_paths[i, 0]

            # Monthly simulation
            for month in range(1, months + 1):
                # Portfolio growth with stochastic returns
                prev_portfolio = portfolio_paths[i, month - 1]
                monthly_yield = self.annual_to_monthly_rate(params.weighted_yield)
                portfolio_income = prev_portfolio * monthly_yield
                portfolio_growth = prev_portfolio * monthly_returns[month - 1]

                # Expenses
                annual_inflation = (1 + params.inflation_rate) ** ((month - 1) / 12)
                monthly_nonhousing = params.total_annual_nonhousing_spend / 12 * annual_inflation

                # Add large purchases for this month
                large_purchase_amount = sum(amount for purchase_month, amount in params.large_purchases if purchase_month == month)

                if scenario == HousingScenario.RENT:
                    monthly_housing = params.monthly_rent * annual_inflation
                else:
                    # Home value with stochastic returns
                    home_value_paths[i, month] = home_value_paths[i, month - 1] * (1 + home_returns[month - 1])

                    # Mortgage amortization
                    if mortgage_balance < 0:
                        mortgage_monthly_rate = self.annual_to_monthly_rate(params.mortgage_rate)
                        mortgage_interest = -mortgage_balance * mortgage_monthly_rate
                        mortgage_principal = params.monthly_mortgage_payment - mortgage_interest
                        mortgage_balance += mortgage_principal

                    monthly_housing = (params.monthly_mortgage_payment +
                                     params.monthly_nonmortgage_housing_costs * annual_inflation)

                total_spend = monthly_nonhousing + monthly_housing + large_purchase_amount

                # Store intermediate values for detailed export
                monthly_return_paths[i, month - 1] = monthly_returns[month - 1]
                monthly_yield_paths[i, month - 1] = monthly_yield
                monthly_spend_paths[i, month - 1] = total_spend

                # Cash flow
                # Only portfolio income (dividends/interest) is spendable, not capital gains
                cash_flow = portfolio_income - total_spend

                # Margin dynamics
                prev_margin = margin_paths[i, month - 1]
                margin_monthly_rate = self.annual_to_monthly_rate(params.margin_interest_rate)
                margin_interest = -prev_margin * margin_monthly_rate if prev_margin < 0 else 0

                # Track new margin drawn this month
                if cash_flow < 0:
                    new_margin_paths[i, month - 1] = cash_flow  # Negative value = new margin drawn
                    margin_paths[i, month] = prev_margin + cash_flow - margin_interest
                else:
                    new_margin_paths[i, month - 1] = 0  # No new margin drawn
                    margin_paydown = min(cash_flow, -prev_margin) if prev_margin < 0 else 0
                    margin_paths[i, month] = prev_margin + margin_paydown - margin_interest

                # Update portfolio
                portfolio_paths[i, month] = prev_portfolio + portfolio_growth

                # Calculate LTV
                ltv_paths[i, month] = (-margin_paths[i, month] / portfolio_paths[i, month]
                                       if portfolio_paths[i, month] > 0 else 0)

                # Net worth
                if scenario == HousingScenario.BUY:
                    home_equity_paths[i, month] = home_value_paths[i, month] + mortgage_balance
                    net_worth_paths[i, month] = (portfolio_paths[i, month] +
                                                margin_paths[i, month] +
                                                home_equity_paths[i, month])
                else:
                    net_worth_paths[i, month] = portfolio_paths[i, month] + margin_paths[i, month]

        # Calculate summary statistics
        results = {
            'portfolio_paths': portfolio_paths,
            'net_worth_paths': net_worth_paths,
            'margin_paths': margin_paths,
            'ltv_paths': ltv_paths,
            'monthly_return_paths': monthly_return_paths,
            'monthly_yield_paths': monthly_yield_paths,
            'new_margin_paths': new_margin_paths,
            'monthly_spend_paths': monthly_spend_paths,
            'final_net_worth': net_worth_paths[:, -1],
            'final_portfolio': portfolio_paths[:, -1],
            'final_margin': margin_paths[:, -1],
            'ruin_probability': np.mean(net_worth_paths[:, -1] <= 0),
            'median_final_net_worth': np.median(net_worth_paths[:, -1]),
            'mean_final_net_worth': np.mean(net_worth_paths[:, -1]),
            'percentiles': {
                5: np.percentile(net_worth_paths, 5, axis=0),
                25: np.percentile(net_worth_paths, 25, axis=0),
                50: np.percentile(net_worth_paths, 50, axis=0),
                75: np.percentile(net_worth_paths, 75, axis=0),
                95: np.percentile(net_worth_paths, 95, axis=0),
            }
        }

        if scenario == HousingScenario.BUY:
            results['home_value_paths'] = home_value_paths
            results['home_equity_paths'] = home_equity_paths

        return results

    def compare_scenarios(
        self,
        scenarios: List[Tuple[str, HousingScenario, Optional[Dict]]],
        use_monte_carlo: bool = True
    ) -> pd.DataFrame:
        """
        Compare multiple scenarios side-by-side

        Args:
            scenarios: List of (name, scenario_type, custom_params) tuples
            use_monte_carlo: If True, use MC simulation; otherwise deterministic

        Returns:
            DataFrame comparing key metrics across scenarios
        """
        comparison = []

        for name, scenario_type, custom_params in scenarios:
            if use_monte_carlo:
                results = self.run_monte_carlo(scenario_type, custom_params=custom_params)
                comparison.append({
                    'Scenario': name,
                    'Mean Final Net Worth': results['mean_final_net_worth'],
                    'Median Final Net Worth': results['median_final_net_worth'],
                    '5th Percentile NW': results['percentiles'][5][-1],
                    '95th Percentile NW': results['percentiles'][95][-1],
                    'Probability of Ruin': results['ruin_probability'],
                    'Final Portfolio (median)': np.median(results['final_portfolio']),
                    'Final Margin (median)': np.median(results['final_margin']),
                })
            else:
                results = self.run_deterministic_scenario(scenario_type, custom_params=custom_params)
                comparison.append({
                    'Scenario': name,
                    'Final Net Worth': results['net_worth'].iloc[-1],
                    'Final Portfolio': results['portfolio_balance'].iloc[-1],
                    'Final Margin': results['margin_balance'].iloc[-1],
                    'Max LTV': results['ltv_ratio'].max(),
                })

        return pd.DataFrame(comparison)

    def sensitivity_analysis(
        self,
        scenario: HousingScenario,
        parameter: str,
        values: np.ndarray,
        metric: str = 'final_net_worth'
    ) -> pd.DataFrame:
        """
        Analyze sensitivity of outcomes to parameter changes

        Args:
            scenario: Housing scenario
            parameter: Parameter name to vary
            values: Array of parameter values to test
            metric: Metric to track ('final_net_worth', 'ruin_probability', etc.)

        Returns:
            DataFrame with parameter values and corresponding metrics
        """
        results = []

        for value in values:
            custom_params = {parameter: value}
            mc_results = self.run_monte_carlo(scenario, custom_params=custom_params)

            results.append({
                'parameter_value': value,
                'mean': mc_results['mean_final_net_worth'],
                'median': mc_results['median_final_net_worth'],
                'p5': mc_results['percentiles'][5][-1],
                'p95': mc_results['percentiles'][95][-1],
                'ruin_probability': mc_results['ruin_probability'],
            })

        df = pd.DataFrame(results)
        df['parameter'] = parameter
        return df

    def _apply_custom_params(self, custom_params: Optional[Dict]) -> ModelParameters:
        """Apply custom parameter overrides to base parameters"""
        if custom_params is None:
            return self.params

        # Create a copy of params
        import copy
        params = copy.deepcopy(self.params)

        # Apply overrides
        for key, value in custom_params.items():
            if hasattr(params, key):
                setattr(params, key, value)

        return params


def create_default_model() -> FinancialModel:
    """
    Create a financial model with default parameters matching the Excel spreadsheet
    """
    holdings = [
        PortfolioHolding(
            name="SPAXX",
            description="Money Market Fund",
            allocation=0.10,
            expected_appreciation=0.00,
            annual_yield=0.035,
            volatility=0.01
        ),
        PortfolioHolding(
            name="SP500",
            description="VOO Index Fund",
            allocation=0.40,
            expected_appreciation=0.10,
            annual_yield=0.012,
            volatility=0.18
        ),
        PortfolioHolding(
            name="SpaceX",
            description="SpaceX Private Equity",
            allocation=0.50,
            expected_appreciation=0.15,
            annual_yield=0.00,
            volatility=0.30
        ),
    ]

    params = ModelParameters(
        starting_portfolio=5_800_000,
        holdings=holdings,
        annual_nonhousing_spend=90_000,
        inflation_rate=0.03,
        margin_interest_rate=0.06,
        monthly_rent=6_500,
        home_purchase_price=1_150_000,
        initial_margin_for_home=400_000,
        mortgage_amount=750_000,
        mortgage_rate=0.0625,
        mortgage_term_years=30,
        property_tax_rate=0.0085,
        insurance_rate=0.005,
        maintenance_rate=0.02,
        monthly_hoa=2_799,
        home_appreciation_rate=0.03,
        projection_years=10,
        monte_carlo_iterations=10_000,
        random_seed=42,
    )

    return FinancialModel(params)
