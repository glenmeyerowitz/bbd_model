"""
Financial Model Dashboard
Interactive web interface for margin-based wealth management analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from financial_model import (
    FinancialModel,
    ModelParameters,
    PortfolioHolding,
    HousingScenario
)

# Page configuration
st.set_page_config(
    page_title="Financial Model Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .risk-low { color: #28a745; font-weight: bold; }
    .risk-medium { color: #ffc107; font-weight: bold; }
    .risk-high { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


def format_currency(value):
    """Format value as currency"""
    if abs(value) >= 1e6:
        return f"${value/1e6:.2f}M"
    elif abs(value) >= 1e3:
        return f"${value/1e3:.1f}K"
    else:
        return f"${value:.0f}"


def format_percent(value):
    """Format value as percentage"""
    return f"{value:.2%}"


def get_risk_label(ltv_ratio):
    """Get risk label based on LTV ratio"""
    if ltv_ratio < 0.20:
        return "LOW RISK", "risk-low"
    elif ltv_ratio < 0.35:
        return "MODERATE RISK", "risk-medium"
    else:
        return "HIGH RISK", "risk-high"


def create_plotly_percentile_chart(years, percentiles, title, y_label):
    """Create a Plotly chart with percentile bands"""
    fig = go.Figure()

    # Add percentile bands
    fig.add_trace(go.Scatter(
        x=years, y=percentiles[95]/1e6,
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=years, y=percentiles[5]/1e6,
        mode='lines',
        line=dict(width=0),
        fillcolor='rgba(68, 68, 68, 0.1)',
        fill='tonexty',
        name='5th-95th percentile',
        hovertemplate='%{y:.2f}M<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=years, y=percentiles[75]/1e6,
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=years, y=percentiles[25]/1e6,
        mode='lines',
        line=dict(width=0),
        fillcolor='rgba(68, 68, 68, 0.2)',
        fill='tonexty',
        name='25th-75th percentile',
        hovertemplate='%{y:.2f}M<extra></extra>'
    ))

    # Median line
    fig.add_trace(go.Scatter(
        x=years, y=percentiles[50]/1e6,
        mode='lines',
        line=dict(color='#1f77b4', width=3),
        name='Median (50th percentile)',
        hovertemplate='%{y:.2f}M<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Years",
        yaxis_title=y_label,
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


# ============================================================================
# SIDEBAR - INPUT PARAMETERS
# ============================================================================

st.sidebar.markdown("## 📊 Model Parameters")

# Portfolio Settings
with st.sidebar.expander("💼 Portfolio Settings", expanded=True):
    starting_portfolio = st.number_input(
        "Starting Portfolio ($)",
        min_value=100_000,
        max_value=50_000_000,
        value=10_000_000,
        step=100_000,
        format="%d",
        help="Enter portfolio value"
    )
    st.caption(f"Portfolio: **${starting_portfolio:,}**")

    st.markdown("### Holdings Allocation")

    # Portfolio holdings with dynamic allocation
    num_holdings = st.number_input("Number of Holdings", min_value=1, max_value=10, value=1, step=1)

    holdings_data = []
    total_allocation = 0.0

    for i in range(num_holdings):
        st.markdown(f"**Holding {i+1}**")
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input(
                f"Name {i+1}",
                value=["SP500", "SPAXX", "SpaceX", "Holding4", "Holding5"][i] if i < 5 else f"Holding{i+1}",
                key=f"name_{i}"
            )
            allocation = st.number_input(
                f"Allocation % {i+1}",
                min_value=0.0,
                max_value=100.0,
                value=[100.0, 10.0, 50.0, 0.0, 0.0][i] if i < 5 else 0.0,
                step=1.0,
                key=f"allocation_{i}"
            ) / 100.0

        with col2:
            expected_return = st.number_input(
                f"Expected Return % {i+1}",
                min_value=-50.0,
                max_value=100.0,
                value=[10.0, 0.0, 15.0, 8.0, 8.0][i] if i < 5 else 8.0,
                step=1.0,
                key=f"return_{i}"
            ) / 100.0

            annual_yield = st.number_input(
                f"Annual Yield % {i+1}",
                min_value=0.0,
                max_value=50.0,
                value=[1.2, 3.5, 0.0, 2.0, 2.0][i] if i < 5 else 2.0,
                step=0.1,
                key=f"yield_{i}"
            ) / 100.0

        volatility = st.slider(
            f"Volatility % {i+1}",
            min_value=0.0,
            max_value=100.0,
            value=[18.0, 1.0, 30.0, 15.0, 15.0][i] if i < 5 else 15.0,
            step=1.0,
            key=f"volatility_{i}"
        ) / 100.0

        holdings_data.append({
            'name': name,
            'allocation': allocation,
            'expected_return': expected_return,
            'annual_yield': annual_yield,
            'volatility': volatility
        })

        total_allocation += allocation
        st.markdown("---")

    # Show allocation warning
    if abs(total_allocation - 1.0) > 0.01:
        st.warning(f"⚠️ Total allocation: {total_allocation:.1%} (should be 100%)")
    else:
        st.success(f"✓ Total allocation: {total_allocation:.1%}")

# Spending & Inflation
with st.sidebar.expander("💵 Spending & Inflation", expanded=True):
    st.markdown("### Annual Spending")

    annual_nondiscretionary_spend = st.number_input(
        "Annual Non-Discretionary Spend ($)",
        min_value=0,
        max_value=1_000_000,
        value=75_000,
        step=5_000,
        format="%d",
        help="Essential expenses that cannot be reduced (food, utilities, insurance, etc.)"
    )

    annual_discretionary_spend = st.number_input(
        "Annual Discretionary Spend ($)",
        min_value=0,
        max_value=1_000_000,
        value=25_000,
        step=5_000,
        format="%d",
        help="Optional expenses that can be adjusted (entertainment, travel, dining, etc.)"
    )

    st.markdown(f"**Total Annual Spending: ${annual_nondiscretionary_spend + annual_discretionary_spend:,}**")

    st.markdown("### Large Purchases")

    num_large_purchases = st.number_input(
        "Number of Large Purchases",
        min_value=0,
        max_value=20,
        value=0,
        step=1,
        help="One-time large expenses (home, boat, taxes, etc.)"
    )

    large_purchases = []
    for i in range(num_large_purchases):
        st.markdown(f"**Purchase {i+1}**")
        col1, col2 = st.columns(2)

        with col1:
            purchase_year = st.number_input(
                f"Year {i+1}",
                min_value=1,
                max_value=50,
                value=1,
                step=1,
                key=f"purchase_year_{i}"
            )
            purchase_month_in_year = st.selectbox(
                f"Month {i+1}",
                options=list(range(1, 13)),
                index=0,
                key=f"purchase_month_{i}"
            )

        with col2:
            purchase_amount = st.number_input(
                f"Amount ($) {i+1}",
                min_value=0,
                max_value=10_000_000,
                value=100_000,
                step=10_000,
                format="%d",
                key=f"purchase_amount_{i}"
            )

        # Calculate absolute month from start of simulation
        purchase_month = (purchase_year - 1) * 12 + purchase_month_in_year
        large_purchases.append((purchase_month, purchase_amount))
        st.markdown("---")

    st.markdown("### Inflation")

    inflation_rate = st.slider(
        "Inflation Rate (%)",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=0.1
    ) / 100.0

# Margin Settings
with st.sidebar.expander("💳 Margin Settings", expanded=True):
    margin_interest_rate = st.slider(
        "Margin Interest Rate (%)",
        min_value=0.0,
        max_value=15.0,
        value=5.0,
        step=0.25
    ) / 100.0

    max_ltv_ratio = st.slider(
        "Max LTV Ratio (%)",
        min_value=10.0,
        max_value=100.0,
        value=50.0,
        step=5.0
    ) / 100.0

# Housing Costs (Optional - can be modeled as recurring spend or large purchase)
with st.sidebar.expander("🏠 Housing Costs (Optional)", expanded=False):
    st.markdown("""
    **Note:** Housing costs can be modeled in multiple ways:
    - **Rent**: Add to annual discretionary or non-discretionary spending above
    - **Mortgage**: Add monthly payment to spending above
    - **Home Purchase**: Use large purchases feature for down payment

    This section provides optional parameters for tracking home value appreciation if you own.
    """)

    track_home_value = st.checkbox(
        "Track Home Value (for net worth calculation)",
        value=False,
        help="Enable if you own a home and want to track its value in net worth"
    )

    if track_home_value:
        home_purchase_price = st.number_input(
            "Current Home Value ($)",
            min_value=100_000,
            max_value=10_000_000,
            value=1_150_000,
            step=50_000,
            format="%d",
            help="Current market value of your home (for net worth tracking only)"
        )

        home_appreciation_rate = st.slider(
            "Home Appreciation Rate (%)",
            min_value=-5.0,
            max_value=10.0,
            value=3.0,
            step=0.1,
            help="Expected annual home value growth"
        ) / 100.0

        home_volatility = st.slider(
            "Home Value Volatility (%)",
            min_value=0.0,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="Volatility for Monte Carlo simulation"
        ) / 100.0
    else:
        # Set defaults when not tracking
        home_purchase_price = 0
        home_appreciation_rate = 0.03
        home_volatility = 0.05

# Simulation Settings
with st.sidebar.expander("⚙️ Simulation Settings", expanded=True):
    projection_years = st.slider(
        "Projection Years",
        min_value=1,
        max_value=50,
        value=30,
        step=1
    )

    monte_carlo_iterations = st.selectbox(
        "Monte Carlo Iterations",
        [100, 500, 1000, 5000, 10000],
        index=4
    )

    random_seed = st.number_input(
        "Random Seed (for reproducibility)",
        min_value=0,
        max_value=9999,
        value=42,
        step=1
    )

# Crisis/Market Crash Scenarios
with st.sidebar.expander("📉 Crisis Scenarios", expanded=True):
    enable_crisis_scenarios = st.checkbox(
        "Enable Crisis/Market Crash Scenarios",
        value=True,
        help="Include market crashes and bear markets in Monte Carlo simulation"
    )

    if enable_crisis_scenarios:
        st.markdown("### Crisis Parameters")

        crisis_probability = st.slider(
            "Annual Crisis Probability (%)",
            min_value=0.0,
            max_value=50.0,
            value=8.0,
            step=1.0,
            help="Probability of entering a crisis in any given year (historically ~8%)"
        ) / 100.0

        crisis_mean_return = st.slider(
            "Crisis Mean Return (%)",
            min_value=-50.0,
            max_value=0.0,
            value=-20.0,
            step=5.0,
            help="Average annual return during crisis (e.g., -20% for severe recession)"
        ) / 100.0

        crisis_volatility_multiplier = st.slider(
            "Crisis Volatility Multiplier",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.5,
            help="How much more volatile markets are during crisis (2x = double volatility)"
        )

        col1, col2 = st.columns(2)
        with col1:
            crisis_min_duration_months = st.number_input(
                "Min Crisis Duration (months)",
                min_value=1,
                max_value=36,
                value=6,
                step=1,
                help="Minimum length of a crisis period"
            )

        with col2:
            crisis_max_duration_months = st.number_input(
                "Max Crisis Duration (months)",
                min_value=1,
                max_value=60,
                value=24,
                step=1,
                help="Maximum length of a crisis period"
            )

        crisis_home_impact = st.slider(
            "Home Value Crisis Impact",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="How much home values are affected vs stocks (0.5 = half the impact)"
        )
    else:
        # Set defaults when disabled
        crisis_probability = 0.0
        crisis_mean_return = -0.20
        crisis_volatility_multiplier = 2.0
        crisis_min_duration_months = 6
        crisis_max_duration_months = 24
        crisis_home_impact = 0.5

# ============================================================================
# MAIN PANEL
# ============================================================================

st.markdown('<p class="main-header">💰 Financial Model Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Margin-Based Wealth Management Analysis</p>', unsafe_allow_html=True)

# Run Model Button
col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    run_model = st.button("🚀 Run Model", type="primary", use_container_width=True)

# ============================================================================
# MODEL EXECUTION
# ============================================================================

if run_model:
    # Validate allocations
    if abs(total_allocation - 1.0) > 0.01:
        st.error("❌ Error: Portfolio allocations must sum to 100%")
        st.stop()

    # Create holdings
    try:
        holdings = [
            PortfolioHolding(
                name=h['name'],
                description=h['name'],
                allocation=h['allocation'],
                expected_appreciation=h['expected_return'],
                annual_yield=h['annual_yield'],
                volatility=h['volatility']
            )
            for h in holdings_data if h['allocation'] > 0
        ]
    except Exception as e:
        st.error(f"❌ Error creating portfolio holdings: {e}")
        st.stop()

    # Clear previous results from session state when running new model
    if 'model_results' in st.session_state:
        del st.session_state['model_results']

    # Create model parameters
    params_dict = {
        'starting_portfolio': starting_portfolio,
        'holdings': holdings,
        'annual_nondiscretionary_spend': annual_nondiscretionary_spend,
        'annual_discretionary_spend': annual_discretionary_spend,
        'large_purchases': large_purchases,
        'inflation_rate': inflation_rate,
        'margin_interest_rate': margin_interest_rate,
        'max_ltv_ratio': max_ltv_ratio,
        'projection_years': projection_years,
        'monte_carlo_iterations': monte_carlo_iterations,
        'random_seed': random_seed,
        'enable_crisis_scenarios': enable_crisis_scenarios,
        'crisis_probability': crisis_probability,
        'crisis_mean_return': crisis_mean_return,
        'crisis_volatility_multiplier': crisis_volatility_multiplier,
        'crisis_min_duration_months': crisis_min_duration_months,
        'crisis_max_duration_months': crisis_max_duration_months,
        'crisis_home_impact': crisis_home_impact,
    }

    # Add home tracking parameters if enabled
    if track_home_value:
        params_dict.update({
            'home_purchase_price': home_purchase_price,
            'home_appreciation_rate': home_appreciation_rate,
            'home_volatility': home_volatility,
        })

    # Since housing is now part of spending, set monthly_rent to 0
    # (User should include rent in their annual spending if applicable)
    params_dict['monthly_rent'] = 0

    try:
        params = ModelParameters(**params_dict)
        model = FinancialModel(params)
    except Exception as e:
        st.error(f"❌ Error creating model: {e}")
        st.stop()

    # Run simulations (always use RENT scenario since housing is now just spending)
    # Home value tracking is independent of spending
    scenario = HousingScenario.RENT

    with st.spinner("Running deterministic projection..."):
        deterministic_results = model.run_deterministic_scenario(scenario)

    with st.spinner(f"Running Monte Carlo simulation ({monte_carlo_iterations:,} iterations)..."):
        mc_results = model.run_monte_carlo(scenario)

    st.success("✅ Model completed successfully!")

    # Store results in session state for persistence across reruns
    st.session_state['model_results'] = {
        'deterministic_results': deterministic_results,
        'mc_results': mc_results,
        'params': params,
        'projection_years': projection_years,
        'monte_carlo_iterations': monte_carlo_iterations,
        'starting_portfolio': starting_portfolio
    }

# ============================================================================
# RESULTS DISPLAY
# ============================================================================

# Check if we have results to display (either just computed or from session state)
if 'model_results' in st.session_state:
    # Load results from session state
    results_data = st.session_state['model_results']
    deterministic_results = results_data['deterministic_results']
    mc_results = results_data['mc_results']
    params = results_data['params']
    projection_years = results_data['projection_years']
    monte_carlo_iterations = results_data['monte_carlo_iterations']
    starting_portfolio = results_data['starting_portfolio']

    st.markdown("---")
    st.markdown("## 📊 Results Summary")

    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)

    final_det = deterministic_results.iloc[-1]

    with col1:
        st.metric(
            "Final Net Worth (Deterministic)",
            format_currency(final_det['net_worth']),
            delta=format_currency(final_det['net_worth'] - starting_portfolio)
        )

    with col2:
        st.metric(
            "Final Net Worth (MC Median)",
            format_currency(mc_results['median_final_net_worth']),
            delta=format_currency(mc_results['median_final_net_worth'] - starting_portfolio)
        )

    with col3:
        # Use Monte Carlo median LTV instead of deterministic
        median_final_ltv = np.median(mc_results['ltv_paths'][:, -1])
        risk_label, risk_class = get_risk_label(median_final_ltv)
        st.metric(
            "Final LTV Ratio (MC Median)",
            format_percent(median_final_ltv),
            delta=None
        )
        st.markdown(f'<p class="{risk_class}">{risk_label}</p>', unsafe_allow_html=True)

    with col4:
        st.metric(
            "Probability of Ruin",
            format_percent(mc_results['ruin_probability']),
            delta=None,
            delta_color="inverse"
        )

    # Risk metrics row
    st.markdown("### Risk Metrics")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Maximum LTV ever reached across all paths (95th percentile)
        max_ltv_95th = np.percentile(np.max(mc_results['ltv_paths'], axis=1), 95)
        st.metric(
            "Max LTV (95th percentile)",
            format_percent(max_ltv_95th),
            delta=None,
            help="Worst-case LTV reached during simulation (95% of scenarios)"
        )

    with col2:
        # 5th percentile final net worth (worst case)
        worst_case_nw = np.percentile(mc_results['net_worth_paths'][:, -1], 5)
        st.metric(
            "Worst Case Net Worth (5th %ile)",
            format_currency(worst_case_nw),
            delta=format_currency(worst_case_nw - starting_portfolio),
            help="Net worth in worst 5% of scenarios"
        )

    with col3:
        # Maximum margin balance reached (95th percentile)
        max_margin_95th = np.percentile(np.min(mc_results['margin_paths'], axis=1), 5)
        st.metric(
            "Max Margin Debt (95th %ile)",
            format_currency(abs(max_margin_95th)),
            delta=None,
            help="Maximum margin borrowed in worst 5% of scenarios"
        )

    with col4:
        # Years until potential depletion (if ruin > 0)
        if mc_results['ruin_probability'] > 0:
            # Find when portfolios deplete in ruined scenarios
            ruined_paths = mc_results['net_worth_paths'][mc_results['net_worth_paths'][:, -1] <= 0]
            if len(ruined_paths) > 0:
                # Find first month where net worth <= 0 for each ruined path
                depletion_months = []
                for path in ruined_paths:
                    depletion_month = np.argmax(path <= 0)
                    if depletion_month > 0:  # Ignore if already 0 at start
                        depletion_months.append(depletion_month)
                if depletion_months:
                    median_depletion = np.median(depletion_months) / 12
                    st.metric(
                        "Median Depletion Time",
                        f"{median_depletion:.1f} years",
                        delta=None,
                        help="Median time to portfolio depletion in ruined scenarios"
                    )
                else:
                    st.metric("Median Depletion Time", "N/A", delta=None)
            else:
                st.metric("Median Depletion Time", "N/A", delta=None)
        else:
            st.metric("Median Depletion Time", "Never", delta=None, help="No scenarios resulted in ruin")

    # Additional metrics
    st.markdown("### Portfolio Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Expected Annual Return", format_percent(params.weighted_expected_return))

    with col2:
        st.metric("Portfolio Yield", format_percent(params.weighted_yield))

    with col3:
        st.metric("Portfolio Volatility", format_percent(params.weighted_volatility))

    with col4:
        # Total spending is now just what user configured (includes housing if they added it)
        st.metric("Total Annual Spending", format_currency(params.total_annual_nonhousing_spend))

    with col5:
        crisis_label = "✅ Enabled" if params.enable_crisis_scenarios else "❌ Disabled"
        crisis_help = f"Crisis: {params.crisis_probability:.0%}/yr, {params.crisis_mean_return:.0%} return" if params.enable_crisis_scenarios else "Normal market conditions only"
        st.metric("Crisis Scenarios", crisis_label, delta=None, help=crisis_help)

    # ========================================================================
    # CHARTS
    # ========================================================================

    st.markdown("---")
    st.markdown("## 📈 Visualizations")

    # Tab layout for different views
    tab1, tab2, tab3, tab4 = st.tabs(["Monte Carlo", "Deterministic", "Risk Analysis", "Data Tables"])

    with tab1:
        st.markdown("### Monte Carlo Simulation Results")

        years = np.arange(mc_results['net_worth_paths'].shape[1]) / 12

        # Net Worth Distribution
        fig_nw = create_plotly_percentile_chart(
            years,
            mc_results['percentiles'],
            "Net Worth Distribution Over Time",
            "Net Worth ($ Millions)"
        )
        st.plotly_chart(fig_nw, use_container_width=True)

        # Portfolio Balance Distribution
        portfolio_percentiles = {
            5: np.percentile(mc_results['portfolio_paths'], 5, axis=0),
            25: np.percentile(mc_results['portfolio_paths'], 25, axis=0),
            50: np.percentile(mc_results['portfolio_paths'], 50, axis=0),
            75: np.percentile(mc_results['portfolio_paths'], 75, axis=0),
            95: np.percentile(mc_results['portfolio_paths'], 95, axis=0),
        }

        fig_portfolio = create_plotly_percentile_chart(
            years,
            portfolio_percentiles,
            "Portfolio Balance Distribution Over Time",
            "Portfolio Balance ($ Millions)"
        )
        st.plotly_chart(fig_portfolio, use_container_width=True)

        # Final Net Worth Histogram
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=mc_results['final_net_worth']/1e6,
            nbinsx=50,
            name='Final Net Worth',
            marker_color='#1f77b4'
        ))

        fig_hist.add_vline(
            x=mc_results['median_final_net_worth']/1e6,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Median: {format_currency(mc_results['median_final_net_worth'])}",
            annotation_position="top"
        )

        fig_hist.update_layout(
            title=f"Distribution of Final Net Worth (Year {projection_years})",
            xaxis_title="Final Net Worth ($ Millions)",
            yaxis_title="Frequency",
            template='plotly_white',
            height=400
        )

        st.plotly_chart(fig_hist, use_container_width=True)

    with tab2:
        st.markdown("### Deterministic Projection")

        years_det = deterministic_results['month'] / 12

        # Create subplots
        fig_det = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Net Worth & Portfolio', 'Margin Balance & LTV Ratio',
                          'Monthly Cash Flow', 'Cumulative Spending'),
            specs=[[{"secondary_y": False}, {"secondary_y": True}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )

        # Net Worth & Portfolio
        fig_det.add_trace(
            go.Scatter(x=years_det, y=deterministic_results['portfolio_balance']/1e6,
                      name='Portfolio', line=dict(color='blue')),
            row=1, col=1
        )
        fig_det.add_trace(
            go.Scatter(x=years_det, y=deterministic_results['net_worth']/1e6,
                      name='Net Worth', line=dict(color='green', dash='dash')),
            row=1, col=1
        )

        # Margin & LTV
        fig_det.add_trace(
            go.Scatter(x=years_det, y=-deterministic_results['margin_balance']/1e3,
                      name='Margin Balance', line=dict(color='red')),
            row=1, col=2
        )
        fig_det.add_trace(
            go.Scatter(x=years_det, y=deterministic_results['ltv_ratio']*100,
                      name='LTV %', line=dict(color='orange', dash='dot')),
            row=1, col=2, secondary_y=True
        )

        # Cash Flow
        fig_det.add_trace(
            go.Scatter(x=years_det, y=deterministic_results['monthly_spend'],
                      name='Monthly Spending', line=dict(color='purple')),
            row=2, col=1
        )
        fig_det.add_trace(
            go.Scatter(x=years_det, y=deterministic_results['portfolio_income'],
                      name='Portfolio Income', line=dict(color='cyan')),
            row=2, col=1
        )

        # Cumulative spending
        cumulative_spend = deterministic_results['monthly_spend'].cumsum()
        fig_det.add_trace(
            go.Scatter(x=years_det, y=cumulative_spend/1e6,
                      name='Cumulative Spending', line=dict(color='brown'), fill='tozeroy'),
            row=2, col=2
        )

        fig_det.update_xaxes(title_text="Years", row=2, col=1)
        fig_det.update_xaxes(title_text="Years", row=2, col=2)
        fig_det.update_yaxes(title_text="$ Millions", row=1, col=1)
        fig_det.update_yaxes(title_text="$ Thousands", row=1, col=2)
        fig_det.update_yaxes(title_text="LTV %", row=1, col=2, secondary_y=True)
        fig_det.update_yaxes(title_text="$ per Month", row=2, col=1)
        fig_det.update_yaxes(title_text="$ Millions", row=2, col=2)

        fig_det.update_layout(height=800, template='plotly_white', showlegend=True)

        st.plotly_chart(fig_det, use_container_width=True)

    with tab3:
        st.markdown("### Risk Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Risk Metrics")

            var_5 = np.percentile(mc_results['final_net_worth'], 5)
            cvar_5 = mc_results['final_net_worth'][mc_results['final_net_worth'] <= var_5].mean()

            risk_metrics = pd.DataFrame({
                'Metric': [
                    'Mean Final Net Worth',
                    'Median Final Net Worth',
                    '5th Percentile (VaR)',
                    'Conditional VaR (CVaR)',
                    '95th Percentile',
                    'Standard Deviation',
                    'Probability of Ruin',
                    'Max LTV (Median)',
                ],
                'Value': [
                    format_currency(mc_results['mean_final_net_worth']),
                    format_currency(mc_results['median_final_net_worth']),
                    format_currency(var_5),
                    format_currency(cvar_5),
                    format_currency(mc_results['percentiles'][95][-1]),
                    format_currency(np.std(mc_results['final_net_worth'])),
                    format_percent(mc_results['ruin_probability']),
                    format_percent(np.median(mc_results['ltv_paths'].max(axis=1))),
                ]
            })

            st.dataframe(risk_metrics, hide_index=True, use_container_width=True)

        with col2:
            st.markdown("#### LTV Ratio Over Time")

            ltv_percentiles = {
                5: np.percentile(mc_results['ltv_paths'], 5, axis=0),
                25: np.percentile(mc_results['ltv_paths'], 25, axis=0),
                50: np.percentile(mc_results['ltv_paths'], 50, axis=0),
                75: np.percentile(mc_results['ltv_paths'], 75, axis=0),
                95: np.percentile(mc_results['ltv_paths'], 95, axis=0),
            }

            fig_ltv = go.Figure()

            fig_ltv.add_trace(go.Scatter(
                x=years, y=ltv_percentiles[95]*100,
                mode='lines', line=dict(width=0),
                showlegend=False, hoverinfo='skip'
            ))

            fig_ltv.add_trace(go.Scatter(
                x=years, y=ltv_percentiles[5]*100,
                mode='lines', line=dict(width=0),
                fillcolor='rgba(68, 68, 68, 0.1)',
                fill='tonexty', name='5th-95th percentile'
            ))

            fig_ltv.add_trace(go.Scatter(
                x=years, y=ltv_percentiles[50]*100,
                mode='lines', line=dict(color='#1f77b4', width=3),
                name='Median'
            ))

            fig_ltv.add_hline(
                y=50, line_dash="dash", line_color="red",
                annotation_text="50% LTV Threshold"
            )

            fig_ltv.update_layout(
                title="LTV Ratio Distribution",
                xaxis_title="Years",
                yaxis_title="LTV Ratio (%)",
                template='plotly_white',
                height=400
            )

            st.plotly_chart(fig_ltv, use_container_width=True)

    with tab4:
        st.markdown("### Data Tables")

        # Deterministic results table
        st.markdown("#### Deterministic Projection")
        det_annual = deterministic_results[deterministic_results['month'] % 12 == 0].copy()
        det_annual['year'] = (det_annual['month'] / 12).astype(int)

        display_cols = ['year', 'portfolio_balance', 'margin_balance', 'ltv_ratio', 'net_worth', 'monthly_spend']
        det_display = det_annual[display_cols].copy()
        det_display.columns = ['Year', 'Portfolio', 'Margin', 'LTV', 'Net Worth', 'Monthly Spend']

        # Format currency columns
        for col in ['Portfolio', 'Margin', 'Net Worth', 'Monthly Spend']:
            det_display[col] = det_display[col].apply(lambda x: format_currency(x))
        det_display['LTV'] = det_display['LTV'].apply(lambda x: format_percent(x))

        st.dataframe(det_display, hide_index=True, use_container_width=True)

        # Monte Carlo percentiles table with margin in parentheses
        st.markdown("#### Monte Carlo Results [NW (Margin) | LTV]")
        mc_annual_years = list(range(0, projection_years + 1))
        mc_annual_months = [y * 12 for y in mc_annual_years]

        # Calculate margin percentiles
        margin_percentiles = {
            5: np.percentile(mc_results['margin_paths'], 5, axis=0),
            25: np.percentile(mc_results['margin_paths'], 25, axis=0),
            50: np.percentile(mc_results['margin_paths'], 50, axis=0),
            75: np.percentile(mc_results['margin_paths'], 75, axis=0),
            95: np.percentile(mc_results['margin_paths'], 95, axis=0),
        }

        # Calculate LTV percentiles (proper median of LTVs, not ratio of medians)
        ltv_percentiles = {
            5: np.percentile(mc_results['ltv_paths'], 5, axis=0),
            25: np.percentile(mc_results['ltv_paths'], 25, axis=0),
            50: np.percentile(mc_results['ltv_paths'], 50, axis=0),
            75: np.percentile(mc_results['ltv_paths'], 75, axis=0),
            95: np.percentile(mc_results['ltv_paths'], 95, axis=0),
        }

        # Format as "NW (Margin) | LTV"
        def format_nw_margin_ltv(nw, margin, ltv):
            return f"{format_currency(nw)} ({format_currency(margin)}) | {format_percent(ltv)}"

        mc_table = pd.DataFrame({
            'Year': mc_annual_years,
            'P5': [format_nw_margin_ltv(mc_results['percentiles'][5][m], margin_percentiles[5][m], ltv_percentiles[5][m]) for m in mc_annual_months],
            'P25': [format_nw_margin_ltv(mc_results['percentiles'][25][m], margin_percentiles[25][m], ltv_percentiles[25][m]) for m in mc_annual_months],
            'Median': [format_nw_margin_ltv(mc_results['percentiles'][50][m], margin_percentiles[50][m], ltv_percentiles[50][m]) for m in mc_annual_months],
            'P75': [format_nw_margin_ltv(mc_results['percentiles'][75][m], margin_percentiles[75][m], ltv_percentiles[75][m]) for m in mc_annual_months],
            'P95': [format_nw_margin_ltv(mc_results['percentiles'][95][m], margin_percentiles[95][m], ltv_percentiles[95][m]) for m in mc_annual_months],
        })

        st.dataframe(mc_table, hide_index=True, use_container_width=True)

        # Download options
        st.markdown("#### Export Data")

        col1, col2 = st.columns(2)

        with col1:
            csv_det = deterministic_results.to_csv(index=False)
            st.download_button(
                label="📥 Download Deterministic Results (CSV)",
                data=csv_det,
                file_name=f"financial_model_deterministic_{projection_years}yr.csv",
                mime="text/csv"
            )

        with col2:
            # Create comprehensive Monte Carlo export with all paths
            st.markdown("**Monte Carlo Export Options:**")
            export_type = st.radio(
                "Select export type:",
                ["Summary Only", "Full Paths (All Iterations)"],
                index=0,
                help="Summary: percentiles only. Full: all simulation paths (large file)"
            )

            if export_type == "Summary Only":
                # Export percentile paths
                mc_export_data = {
                    'Month': list(range(len(mc_results['percentiles'][50]))),
                    'Year': [m/12 for m in range(len(mc_results['percentiles'][50]))],
                    'NW_5th': mc_results['percentiles'][5],
                    'NW_25th': mc_results['percentiles'][25],
                    'NW_Median': mc_results['percentiles'][50],
                    'NW_75th': mc_results['percentiles'][75],
                    'NW_95th': mc_results['percentiles'][95],
                }
                mc_export_df = pd.DataFrame(mc_export_data)
                csv_mc = mc_export_df.to_csv(index=False)
                file_name = f"financial_model_mc_summary_{projection_years}yr.csv"
            else:
                # Export full paths - each row is one iteration, columns are months
                months = params.projection_years * 12 + 1
                iterations = monte_carlo_iterations

                # Create comprehensive export with all data
                export_data = []

                for i in range(iterations):
                    for month in range(months):
                        row = {
                            'iteration': i + 1,
                            'month': month,
                            'year': month / 12,
                            'portfolio_balance': mc_results['portfolio_paths'][i, month],
                            'net_worth': mc_results['net_worth_paths'][i, month],
                            'margin_balance': mc_results['margin_paths'][i, month],
                            'ltv_ratio': mc_results['ltv_paths'][i, month],
                        }

                        # Add intermediate calculation columns (only for months 1+, not initial state)
                        if month > 0:
                            row['monthly_return'] = mc_results['monthly_return_paths'][i, month - 1]
                            row['monthly_yield'] = mc_results['monthly_yield_paths'][i, month - 1]
                            row['new_margin_drawn'] = mc_results['new_margin_paths'][i, month - 1]
                            row['monthly_spend'] = mc_results['monthly_spend_paths'][i, month - 1]
                        else:
                            # Month 0 is initial state, no returns/yields/spending yet
                            row['monthly_return'] = 0.0
                            row['monthly_yield'] = 0.0
                            row['new_margin_drawn'] = 0.0
                            row['monthly_spend'] = 0.0

                        export_data.append(row)

                mc_export_df = pd.DataFrame(export_data)
                csv_mc = mc_export_df.to_csv(index=False)
                file_name = f"financial_model_mc_full_{projection_years}yr_{iterations}iter.csv"

            st.download_button(
                label=f"📥 Download Monte Carlo Results (CSV)",
                data=csv_mc,
                file_name=file_name,
                mime="text/csv",
                help=f"File size: {'~50KB' if export_type == 'Summary Only' else f'~{iterations * months // 100}MB'}"
            )

else:
    # Initial state - show instructions
    st.info("👈 Configure your parameters in the sidebar and click **Run Model** to see results")

    st.markdown("### 📖 How to Use")
    st.markdown("""
    1. **Configure Portfolio**: Set your starting portfolio size and allocation across different holdings
    2. **Set Spending**: Define your annual non-housing spending and expected inflation
    3. **Configure Margin**: Set margin interest rate and maximum LTV ratio
    4. **Choose Housing**: Select rent or buy scenario with relevant parameters
    5. **Simulation Settings**: Choose projection timeframe and Monte Carlo iterations
    6. **Run Model**: Click the button to execute the analysis
    7. **Review Results**: Explore the charts, metrics, and data tables

    The model will show you:
    - Expected net worth trajectories with uncertainty bands
    - Margin usage and LTV ratios over time
    - Probability of portfolio depletion
    - Risk metrics (VaR, CVaR, etc.)
    - Detailed cash flow projections
    """)

    st.markdown("### 💡 Tips")
    st.markdown("""
    - Start with default values to understand the model
    - Adjust one parameter at a time to see its impact
    - Higher Monte Carlo iterations = more accurate but slower
    - Watch the LTV ratio - keep it below 50% for safety
    - Probability of ruin below 5% is generally considered safe
    """)

# Footer removed
