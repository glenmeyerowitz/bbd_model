# Financial Model Dashboard

A sophisticated Monte Carlo financial planning tool for margin-based wealth management.

## 🚀 Live Demo

[Deploy on Streamlit Community Cloud](https://streamlit.io/cloud)

## 📊 Features

- **Monte Carlo Simulation**: Run thousands of scenarios with stochastic returns
- **Crisis Scenarios**: Model market crashes and bear markets with regime-switching
- **Margin-Based Strategy**: Stay fully invested, use margin for spending shortfalls
- **Risk Metrics**: Comprehensive analysis including probability of ruin, LTV ratios, and worst-case scenarios
- **Interactive Visualizations**: Plotly charts with percentile bands and distributions
- **Detailed Export**: Download full simulation data for verification and analysis

## 🎯 Use Cases

- Retirement planning with portfolio drawdown
- Margin-based wealth management
- Sequence of returns risk analysis
- Crisis scenario stress testing
- Long-term financial projections (1-50 years)

## 🛠️ Installation

### Local Development

```bash
# Clone the repository
git clone https://github.com/yourusername/financial-model-dashboard.git
cd financial-model-dashboard

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run dashboard.py
```

### Deploy to Streamlit Community Cloud

1. Fork this repository
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Click "New app"
4. Select your repository and `dashboard.py`
5. Click "Deploy"

## 📖 Usage

### Basic Setup

1. **Portfolio Settings**: Set starting portfolio value and asset allocation
2. **Spending & Inflation**: Configure annual spending (discretionary and non-discretionary)
3. **Margin Settings**: Set margin interest rate and max LTV ratio
4. **Simulation Settings**: Choose projection years and number of Monte Carlo iterations
5. Click **Run Model** to see results

### Key Metrics

- **Probability of Ruin**: Chance of portfolio depletion
- **Final LTV Ratio**: Median loan-to-value ratio at end of projection
- **Max LTV (95th percentile)**: Worst-case margin usage
- **Median Depletion Time**: When ruin occurs in failed scenarios

### Advanced Features

- **Crisis Scenarios**: Enable market crash modeling (8% annual probability by default)
- **Large Purchases**: Model one-time expenses (home, boat, taxes, etc.)
- **Home Value Tracking**: Optional tracking of real estate for net worth calculation
- **Full Data Export**: Download all Monte Carlo paths with intermediate calculations

## 📁 File Structure

```
├── dashboard.py              # Main Streamlit dashboard
├── financial_model.py        # Core simulation engine
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── docs/                     # Documentation
    ├── GETTING_STARTED.md
    ├── CRISIS_SCENARIOS.md
    └── DETAILED_EXPORT_UPDATE.md
```

## 🔬 Model Details

### Return Generation

- **Normal Markets**: Returns sampled from normal distribution with user-defined mean and volatility
- **Crisis Markets**: Regime-switching model with lower mean returns and higher volatility
- **Crisis Duration**: 6-18 months per crisis event

### Margin Strategy

1. Portfolio stays **fully invested** (no forced selling)
2. Spending comes from **portfolio income** (dividends/interest)
3. When income < spending, **margin covers the shortfall**
4. Margin interest compounds at user-defined rate
5. When income > spending, **excess pays down margin**

### Key Assumptions

- Returns follow log-normal distribution
- Crisis scenarios follow regime-switching model
- Inflation compounds annually
- No taxes (can be added as future enhancement)
- No transaction costs

## 📊 Example Results

### Conservative Profile
- **Starting Portfolio**: $10M
- **Annual Spending**: $100K (1% withdrawal rate)
- **30-Year Projection**
- **Probability of Ruin**: < 1%
- **Median Final Net Worth**: $45M

### Aggressive Profile
- **Starting Portfolio**: $10M
- **Annual Spending**: $400K (4% withdrawal rate)
- **30-Year Projection**
- **Probability of Ruin**: 18%
- **Median Final Net Worth**: $12M

## ⚠️ Disclaimer

This tool is for educational and planning purposes only. It is not financial advice. Consult with a qualified financial advisor before making investment decisions.

**Important Limitations:**
- Does not account for taxes
- Assumes constant spending (no dynamic adjustment)
- Does not model Required Minimum Distributions (RMDs)
- Historical volatility may not predict future volatility
- Model assumes margin availability at all times

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Suggested Enhancements

- Tax modeling (capital gains, income tax)
- Dynamic spending rules (reduce spending in bad markets)
- Social Security / pension income
- Multiple account types (taxable, IRA, Roth)
- Required Minimum Distributions (RMDs)

## 📄 License

MIT License - feel free to use and modify for your own purposes.

## 👏 Acknowledgments

Built with:
- [Streamlit](https://streamlit.io/) - Web framework
- [Plotly](https://plotly.com/) - Interactive visualizations
- [NumPy](https://numpy.org/) - Numerical computing
- [Pandas](https://pandas.pydata.org/) - Data analysis

## 📧 Contact

Questions or suggestions? Open an issue on GitHub!

---

**Built with Streamlit** • **Powered by Python** • **Open Source**
