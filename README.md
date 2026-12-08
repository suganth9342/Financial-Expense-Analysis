# Financial Expense Analysis and Spending Prediction System

An end-to-end data analytics and machine learning application built with **Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SQLite, Jupyter Notebook, and Streamlit** to analyze personal financial transactions, monitor monthly budgets, segment spending behaviors, auto-classify expenses, and predict future spending.

---

## Project Architecture

```text
Financial Expense Analysis/
├── app.py                              # Interactive 5-tab Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Documentation & Resume Project Description
├── data/
│   ├── transactions.csv                # 24-month transaction ledger (Date, Category, Description, Amount, Type)
│   ├── finance.db                      # Auto-created SQLite database (transactions & budgets)
│   └── synthetic_personal_finance_dataset.csv  # Auto-copied from Downloads on first run (32,424 rows)
├── notebooks/
│   └── expense_analysis_and_ml.ipynb   # Steps 1–6: Cleaning, EDA, Visualizations, & 4 ML models
└── src/
    ├── __init__.py
    ├── data_generator.py               # Kaggle CSV locator & 24-month transaction generator
    ├── db.py                           # SQLite CRUD & budget persistence layer
    ├── preprocessing.py                # Cleaning, KPIs, monthly aggregation, budget utilisation, currency helpers
    ├── ml_models.py                    # Linear Regression, Random Forest, K-Means, Decision Tree
    └── reporting.py                    # Executive insights, HTML & Markdown report generators
```

---

## Machine Learning Pipeline (`Scikit-learn`)

| Algorithm | Dataset | Purpose |
| :--- | :--- | :--- |
| **Linear Regression** | Transaction Ledger + 32k Kaggle Dataset | Baseline time-series monthly expense forecast & profile-based monthly spend prediction |
| **Random Forest Regressor** | Transaction Ledger + 32k Kaggle Dataset | Non-linear spending pattern modeling, multi-month forecast, & feature importance ranking |
| **K-Means Clustering** | 32k Kaggle Dataset | Segments financial profiles into 4 behavioral clusters (*Frugal Savers*, *Balanced Spenders*, *High-Income Lifestyle*, *Debt & EMI Stretched*) |
| **Decision Tree Classifier** | Transaction Ledger | TF-IDF + amount/date classification to auto-tag expense categories for new & uploaded transactions |

---

## Quick Start

1. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Launch the Streamlit Dashboard**
   ```powershell
   streamlit run app.py
   ```
   On first run, the app automatically:
   - Copies `c:\Users\venka\Downloads\archive\synthetic_personal_finance_dataset.csv` into `data/` (if present).
   - Seeds `data/finance.db` from `data/transactions.csv` and initializes editable monthly budgets.

3. **Run the Jupyter Notebook (Optional)**
   ```powershell
   jupyter notebook notebooks/expense_analysis_and_ml.ipynb
   ```

---

## Key Dashboard Outputs
- **Total Income, Total Expenses & Monthly Savings** (with USD `$` / INR `₹` currency toggle)
- **Highest Spending Category** & Category Breakdown
- **Monthly Expense Trends** (Income vs Expenses vs Savings)
- **Future Expense Predictions** (1–6 month time-series forecast + interactive What-If Profile Predictor)
- **Budget Utilisation** (per-category & overall progress bars, overspend alerts, SQLite persistence)
- **Downloadable Financial Reports** (`.html`, `.md`, and `.csv` exports)

---

## Resume Project Description

**Financial Expense Analysis and Spending Prediction System** | *Python, Pandas, Scikit-learn, SQLite, Streamlit, Matplotlib, Seaborn*
- Engineered an end-to-end personal finance analytics and ML prediction platform processing a 32,424-profile financial dataset alongside a 24-month transaction ledger persisted in SQLite.
- Built supervised and unsupervised Scikit-learn pipelines: **Linear Regression** and **Random Forest** for multi-month expense forecasting and profile-based spending prediction, **K-Means Clustering** (with 2D PCA visualization) to segment user spending behaviors, and a **Decision Tree Classifier** (TF-IDF + numerical features) to auto-categorize newly entered or uploaded CSV/Excel transactions.
- Designed an interactive **Streamlit** dashboard featuring real-time KPIs, USD/INR currency switching, configurable per-category budget utilisation tracking with overspend alerts, and one-click HTML/Markdown/CSV financial report exports.
