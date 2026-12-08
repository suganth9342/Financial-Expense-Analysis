"""Interactive Streamlit Dashboard for Financial Expense Analysis & Spending Prediction."""

from __future__ import annotations

from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_generator import DEFAULT_CATEGORY_BUDGETS_USD, ensure_kaggle_dataset
from src.db import (
    add_transactions,
    load_budgets,
    load_transactions_df,
    replace_transactions_from_df,
    reset_transactions_to_default,
    save_budgets,
)
from src.ml_models import (
    assign_user_cluster,
    classify_transactions,
    predict_profile_spending,
    train_and_forecast_expenses,
    train_category_classifier,
    train_kaggle_spending_models,
    train_kmeans_clustering,
)
from src.preprocessing import (
    CURRENCY_SYMBOLS,
    DEFAULT_USD_TO_INR,
    clean_transactions,
    compute_budget_utilisation,
    compute_kpis,
    compute_monthly_summary,
    convert_amount,
    format_money,
    load_and_clean_kaggle_dataset,
)
from src.reporting import (
    build_financial_insights,
    generate_html_report,
    generate_markdown_report,
)

st.set_page_config(
    page_title="Financial Expense Analysis & Spending Prediction",
    page_icon="📊",
    layout="wide",
)
sns.set_theme(style="whitegrid")


@st.cache_data(show_spinner=False)
def get_clean_transactions_cached(cache_nonce: int):
    raw_df = load_transactions_df()
    return clean_transactions(raw_df)


@st.cache_data(show_spinner="Loading 32,424-row Kaggle personal finance dataset...")
def get_kaggle_data_cached():
    ensure_kaggle_dataset()
    return load_and_clean_kaggle_dataset()


@st.cache_resource(show_spinner="Training Kaggle ML models (Linear Regression, Random Forest, K-Means)...")
def get_kaggle_ml_bundles():
    kaggle_df, _ = get_kaggle_data_cached()
    spending_bundle = train_kaggle_spending_models(kaggle_df)
    kmeans_bundle = train_kmeans_clustering(kaggle_df, n_clusters=4)
    return spending_bundle, kmeans_bundle


@st.cache_resource(show_spinner=False)
def get_decision_tree_bundle(cache_nonce: int):
    tx_df, _ = get_clean_transactions_cached(cache_nonce)
    return train_category_classifier(tx_df)


def _bump_tx_nonce() -> None:
    st.session_state["tx_nonce"] = st.session_state.get("tx_nonce", 0) + 1


def _money(amount_usd: float, currency: str, rate: float, decimals: int = 2) -> str:
    return format_money(amount_usd, currency=currency, usd_to_inr=rate, decimals=decimals)


def _scale_df_amounts(df: pd.DataFrame, cols: list[str], currency: str, rate: float) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].apply(lambda v: round(convert_amount(float(v), currency, rate), 2))
    return out


def render_overview_tab(
    filtered_df: pd.DataFrame,
    full_df: pd.DataFrame,
    kpis: Dict[str, Any],
    monthly_df: pd.DataFrame,
    budget_summary: Dict[str, Any],
    currency: str,
    rate: float,
) -> None:
    """Render main KPIs, monthly trend charts, and category breakdowns."""
    sym = CURRENCY_SYMBOLS[currency]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Income", _money(kpis["total_income"], currency, rate, 0))
    c2.metric("Total Expenses", _money(kpis["total_expenses"], currency, rate, 0))
    c3.metric(
        f"Monthly Savings ({kpis['target_month']})",
        _money(kpis["month_savings"], currency, rate, 0),
        delta=f"Avg: {_money(kpis['avg_monthly_savings'], currency, rate, 0)}/mo",
    )
    c4.metric(
        "Highest Spending Category",
        kpis["highest_spending_category"],
        delta=_money(kpis["highest_spending_amount"], currency, rate, 0),
        delta_color="off",
    )
    c5.metric(
        f"Budget Utilisation ({budget_summary['month']})",
        f"{budget_summary['overall_utilisation_pct']:.1f}%",
        delta=_money(budget_summary["remaining"], currency, rate, 0) + " left",
        delta_color="normal" if budget_summary["remaining"] >= 0 else "inverse",
    )

    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Monthly Income, Expenses & Savings Trends")
        if not monthly_df.empty:
            fig, ax = plt.subplots(figsize=(9, 4.3))
            x = monthly_df["YearMonth"]
            ax.plot(
                x,
                [convert_amount(v, currency, rate) for v in monthly_df["Income"]],
                marker="o",
                linewidth=2,
                label="Income",
                color="#16a34a",
            )
            ax.plot(
                x,
                [convert_amount(v, currency, rate) for v in monthly_df["Expenses"]],
                marker="s",
                linewidth=2,
                label="Expenses",
                color="#dc2626",
            )
            ax.plot(
                x,
                [convert_amount(v, currency, rate) for v in monthly_df["Savings"]],
                marker="^",
                linestyle="--",
                linewidth=2,
                label="Savings",
                color="#2563eb",
            )
            ax.set_ylabel(f"Amount ({sym})")
            ax.tick_params(axis="x", rotation=45)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No monthly data available for the current filter.")

    with right:
        st.subheader("Spending by Category")
        exp_df = filtered_df[filtered_df["Type"] == "Expense"]
        if not exp_df.empty:
            cat_sum = exp_df.groupby("Category")["Amount"].sum().sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(6.5, 4.3))
            vals = [convert_amount(v, currency, rate) for v in cat_sum.values]
            colors = sns.color_palette("viridis", len(cat_sum))
            ax.barh(cat_sum.index, vals, color=colors)
            ax.set_xlabel(f"Total Spent ({sym})")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No expense rows match the selected filters.")

    st.subheader("Recent Transactions")
    disp = filtered_df.sort_values("Date", ascending=False).head(25).copy()
    disp["Date"] = disp["Date"].dt.strftime("%d-%m-%Y")
    disp = _scale_df_amounts(disp, ["Amount"], currency, rate)
    st.dataframe(
        disp[["Date", "Category", "Description", "Amount", "Type", "Source"]],
        use_container_width=True,
        hide_index=True,
    )


def render_budget_tab(
    full_df: pd.DataFrame,
    target_month: str,
    category_budgets: Dict[str, float],
    overall_budget: float,
    currency: str,
    rate: float,
) -> None:
    """Render budget utilisation bars, alerts, and interactive SQLite budget editor."""
    budget_df, budget_summary = compute_budget_utilisation(
        full_df, category_budgets, overall_budget, target_month=target_month
    )
    sym = CURRENCY_SYMBOLS[currency]

    st.subheader(f"Monthly Budget Utilisation — {budget_summary['month']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Overall Monthly Budget", _money(budget_summary["overall_budget"], currency, rate, 0))
    m2.metric("Month Spent", _money(budget_summary["total_spent"], currency, rate, 0))
    m3.metric("Remaining / Variance", _money(budget_summary["remaining"], currency, rate, 0))

    overall_ratio = min(1.0, max(0.0, budget_summary["overall_utilisation_pct"] / 100.0))
    st.progress(overall_ratio, text=f"Overall Utilisation: {budget_summary['overall_utilisation_pct']:.1f}%")

    if budget_summary["over_budget_categories"]:
        st.error(
            "Over-budget alert in "
            f"{budget_summary['month']}: {', '.join(budget_summary['over_budget_categories'])}"
        )
    else:
        st.success(f"All categories are within budget for {budget_summary['month']}.")

    if not budget_df.empty:
        disp_budget = _scale_df_amounts(budget_df, ["Spent", "Budget", "Remaining"], currency, rate)
        st.dataframe(disp_budget, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(10, 4.2))
        plot_df = budget_df.copy()
        x = np.arange(len(plot_df))
        width = 0.38
        ax.bar(
            x - width / 2,
            [convert_amount(v, currency, rate) for v in plot_df["Budget"]],
            width,
            label="Budget",
            color="#94a3b8",
        )
        ax.bar(
            x + width / 2,
            [convert_amount(v, currency, rate) for v in plot_df["Spent"]],
            width,
            label="Actual Spent",
            color=["#dc2626" if s == "Over Budget" else "#2563eb" for s in plot_df["Status"]],
        )
        ax.set_xticks(x)
        ax.set_xticklabels(plot_df["Category"], rotation=30, ha="right")
        ax.set_ylabel(f"Amount ({sym})")
        ax.set_title(f"Budget vs Actual Spend ({budget_summary['month']})")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("Configure Monthly Budgets (Saved in SQLite)")
    with st.form("budget_editor_form"):
        new_overall_disp = st.number_input(
            f"Overall Monthly Budget ({sym})",
            min_value=0.0,
            value=round(convert_amount(overall_budget, currency, rate), 2),
            step=50.0 if currency == "USD" else 1000.0,
            key=f"b_overall_{currency}",
        )
        cols = st.columns(4)
        all_cats = sorted(set(DEFAULT_CATEGORY_BUDGETS_USD.keys()) | set(category_budgets.keys()))
        new_cat_disp: Dict[str, float] = {}
        for idx, cat in enumerate(all_cats):
            default_usd = category_budgets.get(cat, DEFAULT_CATEGORY_BUDGETS_USD.get(cat, 200.0))
            with cols[idx % 4]:
                new_cat_disp[cat] = st.number_input(
                    f"{cat} ({sym})",
                    min_value=0.0,
                    value=round(convert_amount(default_usd, currency, rate), 2),
                    step=25.0 if currency == "USD" else 500.0,
                    key=f"b_input_{cat}_{currency}",
                )

        if st.form_submit_button("Save Budgets"):
            divisor = rate if currency == "INR" else 1.0
            saved_cats = {k: round(v / divisor, 2) for k, v in new_cat_disp.items()}
            saved_overall = round(new_overall_disp / divisor, 2)
            save_budgets(saved_cats, saved_overall)
            st.success("Budgets updated in SQLite!")
            st.rerun()


def render_predictions_tab(
    monthly_df: pd.DataFrame,
    currency: str,
    rate: float,
) -> Dict[str, Any]:
    """Render time-series expense forecast and Kaggle What-If spending predictor."""
    sym = CURRENCY_SYMBOLS[currency]
    combined_metrics: Dict[str, Any] = {}

    st.subheader("1. Transaction Ledger Time-Series Expense Forecast")
    horizon = st.slider("Forecast Horizon (Months Ahead)", min_value=1, max_value=6, value=4)
    try:
        ts_bundle = train_and_forecast_expenses(monthly_df, horizon=horizon)
        combined_metrics.update(ts_bundle.metrics)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Linear Regression MAE", _money(ts_bundle.metrics["ts_lr_mae"], currency, rate))
        m2.metric("Linear Regression R²", f"{ts_bundle.metrics['ts_lr_r2']:.3f}")
        m3.metric("Random Forest MAE", _money(ts_bundle.metrics["ts_rf_mae"], currency, rate))
        m4.metric("Random Forest R²", f"{ts_bundle.metrics['ts_rf_r2']:.3f}")

        fig, ax = plt.subplots(figsize=(11, 4.3))
        hist = ts_bundle.history_df
        fc = ts_bundle.forecast_df
        ax.plot(
            hist["YearMonth"],
            [convert_amount(v, currency, rate) for v in hist["Expenses"]],
            marker="o",
            linewidth=2,
            label="Actual Expenses",
            color="#0f172a",
        )
        ax.plot(
            fc["YearMonth"],
            [convert_amount(v, currency, rate) for v in fc["Linear_Regression_Pred"]],
            marker="s",
            linestyle="--",
            linewidth=2,
            label="Linear Regression Forecast",
            color="#2563eb",
        )
        ax.plot(
            fc["YearMonth"],
            [convert_amount(v, currency, rate) for v in fc["Random_Forest_Pred"]],
            marker="^",
            linestyle="--",
            linewidth=2,
            label="Random Forest Forecast",
            color="#16a34a",
        )
        ax.set_ylabel(f"Monthly Expenses ({sym})")
        ax.set_title("Historical vs Predicted Future Monthly Expenses")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        disp_fc = _scale_df_amounts(
            fc,
            ["Linear_Regression_Pred", "Random_Forest_Pred", "Projected_Income"],
            currency,
            rate,
        )
        st.dataframe(disp_fc, use_container_width=True, hide_index=True)
    except ValueError as exc:
        st.warning(str(exc))

    st.divider()
    st.subheader("2. What-If Spending Predictor & Cluster Profiler (Trained on 32,424 Kaggle Profiles)")
    try:
        kaggle_df, _ = get_kaggle_data_cached()
        spending_bundle, kmeans_bundle = get_kaggle_ml_bundles()
        combined_metrics.update(spending_bundle.metrics)
        combined_metrics["kmeans_silhouette"] = kmeans_bundle.silhouette

        km1, km2, km3, km4 = st.columns(4)
        km1.metric("Kaggle LR MAE", _money(spending_bundle.metrics["kaggle_lr_mae"], currency, rate))
        km2.metric("Kaggle LR R²", f"{spending_bundle.metrics['kaggle_lr_r2']:.3f}")
        km3.metric("Kaggle RF MAE", _money(spending_bundle.metrics["kaggle_rf_mae"], currency, rate))
        km4.metric("Kaggle RF R²", f"{spending_bundle.metrics['kaggle_rf_r2']:.3f}")

        p_left, p_right = st.columns([1.3, 1.0])
        with p_left:
            c1, c2, c3 = st.columns(3)
            age = c1.slider("Age", 18, 70, 32)
            income_disp = c2.number_input(
                f"Monthly Income ({sym})",
                min_value=100.0,
                value=round(convert_amount(4500.0, currency, rate), 2),
                step=100.0 if currency == "USD" else 2000.0,
                key=f"whatif_income_{currency}",
            )
            savings_disp = c3.number_input(
                f"Current Savings ({sym})",
                min_value=0.0,
                value=round(convert_amount(35000.0, currency, rate), 2),
                step=1000.0 if currency == "USD" else 25000.0,
                key=f"whatif_savings_{currency}",
            )

            c4, c5, c6 = st.columns(3)
            has_loan = c4.selectbox("Has Loan?", ["No", "Yes"])
            loan_type = c5.selectbox(
                "Loan Type",
                sorted(kaggle_df["loan_type"].unique().tolist()),
                index=0,
            )
            emi_disp = c6.number_input(
                f"Monthly EMI ({sym})",
                min_value=0.0,
                value=round(convert_amount(350.0 if has_loan == "Yes" else 0.0, currency, rate), 2),
                step=50.0 if currency == "USD" else 1000.0,
                key=f"whatif_emi_{currency}",
            )

            c7, c8, c9 = st.columns(3)
            credit_score = c7.slider("Credit Score", 300, 850, 710)
            employment = c8.selectbox(
                "Employment Status",
                sorted(kaggle_df["employment_status"].unique().tolist()),
            )
            region = c9.selectbox(
                "Region",
                sorted(kaggle_df["region"].unique().tolist()),
            )

            divisor = rate if currency == "INR" else 1.0
            income_usd = income_disp / divisor
            savings_usd = savings_disp / divisor
            emi_usd = emi_disp / divisor
            dti = round(emi_usd / max(income_usd, 1.0), 2)
            sav_ratio = round(savings_usd / max(income_usd * 12.0, 1.0), 2)

            profile = {
                "age": age,
                "monthly_income_usd": income_usd,
                "savings_usd": savings_usd,
                "has_loan": has_loan,
                "loan_type": "None" if has_loan == "No" else loan_type,
                "monthly_emi_usd": 0.0 if has_loan == "No" else emi_usd,
                "debt_to_income_ratio": 0.0 if has_loan == "No" else dti,
                "credit_score": credit_score,
                "employment_status": employment,
                "region": region,
                "savings_to_income_ratio": sav_ratio,
            }
            lr_pred_usd, rf_pred_usd = predict_profile_spending(spending_bundle, profile)
            cid, cname = assign_user_cluster(
                kmeans_bundle,
                {**profile, "monthly_expenses_usd": rf_pred_usd},
            )

            r1, r2, r3 = st.columns(3)
            r1.metric("LR Predicted Monthly Spend", _money(lr_pred_usd, currency, rate))
            r2.metric("RF Predicted Monthly Spend", _money(rf_pred_usd, currency, rate))
            r3.metric("K-Means Behavior Segment", cname, delta=f"Cluster {cid}", delta_color="off")

        with p_right:
            st.markdown("**Top Random Forest Predictors**")
            fig, ax = plt.subplots(figsize=(6, 4))
            fi = spending_bundle.feature_importance_df.sort_values("Importance", ascending=True)
            ax.barh(fi["Feature"], fi["Importance"], color="#2563eb")
            ax.set_xlabel("Relative Importance")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    except FileNotFoundError as exc:
        st.error(str(exc))

    return combined_metrics


def render_clusters_and_classifier_tab(
    tx_nonce: int,
    currency: str,
    rate: float,
) -> Dict[str, Any]:
    """Render K-Means behavior clusters and Decision Tree auto-categorizer + CSV upload."""
    metrics: Dict[str, Any] = {}

    st.subheader("1. K-Means Spending Behavior Clustering (32,424 Profiles)")
    try:
        _, kmeans_bundle = get_kaggle_ml_bundles()
        metrics["kmeans_silhouette"] = kmeans_bundle.silhouette
        st.caption(f"Model: `KMeans(n_clusters=4)` | Silhouette Score: **{kmeans_bundle.silhouette:.4f}**")

        c_left, c_right = st.columns([1.2, 1.3])
        with c_left:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.scatterplot(
                data=kmeans_bundle.pca_sample_df,
                x="PC1",
                y="PC2",
                hue="Behavior_Segment",
                alpha=0.65,
                s=30,
                ax=ax,
            )
            ax.set_title("User Spending Clusters (2D PCA Projection)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c_right:
            disp_sum = _scale_df_amounts(
                kmeans_bundle.cluster_summary_df,
                ["monthly_income_usd", "monthly_expenses_usd", "savings_usd", "monthly_emi_usd"],
                currency,
                rate,
            )
            st.dataframe(disp_sum, use_container_width=True, hide_index=True)
    except FileNotFoundError as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("2. Decision Tree Expense Category Classifier & Live Transaction Entry")

    dt_bundle = None
    try:
        dt_bundle = get_decision_tree_bundle(tx_nonce)
        metrics["dt_accuracy"] = dt_bundle.accuracy
        metrics["dt_macro_f1"] = dt_bundle.macro_f1

        d1, d2 = st.columns([1, 1.2])
        with d1:
            st.metric("Decision Tree Accuracy", f"{dt_bundle.accuracy:.2%}")
            st.metric("Macro F1-Score", f"{dt_bundle.macro_f1:.2%}")
            with st.expander("View Classification Report"):
                st.code(dt_bundle.report_text)

        with d2:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.heatmap(dt_bundle.confusion_df, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("Decision Tree Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    except ValueError as exc:
        st.warning(str(exc))

    st.markdown("### Add & Auto-Categorize New Transaction")
    sym = CURRENCY_SYMBOLS[currency]
    a_col1, a_col2, a_col3, a_col4 = st.columns([1.2, 2.0, 1.0, 1.0])
    tx_date = a_col1.date_input("Date", value=pd.Timestamp.today())
    tx_desc = a_col2.text_input("Description", placeholder="e.g., Restaurant Dinner, Airport Uber, Course Fee")
    tx_amt_disp = a_col3.number_input(f"Amount ({sym})", min_value=0.0, value=45.0, step=5.0)
    tx_type = a_col4.selectbox("Type", ["Expense", "Income"])

    suggested_cat = "Food"
    confidence_pct = None
    if dt_bundle is not None and tx_desc.strip() and tx_type == "Expense":
        pred_df = classify_transactions(
            dt_bundle,
            [tx_desc],
            [tx_amt_disp / (rate if currency == "INR" else 1.0)],
            [pd.Timestamp(tx_date)],
        )
        suggested_cat = str(pred_df["Predicted_Category"].iloc[0])
        confidence_pct = float(pred_df["Confidence_Pct"].iloc[0])
        st.info(f"Decision Tree Suggested Category: **{suggested_cat}** ({confidence_pct:.1f}% confidence)")

    override_cat = st.text_input(
        "Category (auto-filled by Decision Tree for expenses; edit if needed)",
        value=suggested_cat if tx_type == "Expense" else "Salary",
    )
    if st.button("Save Transaction to SQLite", type="primary"):
        if not tx_desc.strip():
            st.error("Please enter a transaction description.")
        else:
            amt_usd = round(tx_amt_disp / (rate if currency == "INR" else 1.0), 2)
            new_row = pd.DataFrame(
                [
                    {
                        "Date": pd.Timestamp(tx_date).strftime("%d-%m-%Y"),
                        "Category": override_cat.strip() or suggested_cat,
                        "Description": tx_desc.strip(),
                        "Amount": amt_usd,
                        "Type": tx_type,
                    }
                ]
            )
            add_transactions(new_row, source="manual_dt")
            _bump_tx_nonce()
            st.success("Transaction saved to SQLite and models refreshed!")
            st.rerun()

    st.markdown("### Upload CSV or Excel Transactions (Auto-Tags Missing Categories)")
    uploaded = st.file_uploader(
        "Upload CSV/XLSX with columns: Date, Description, Amount, Type (Category optional)",
        type=["csv", "xlsx", "xls"],
    )
    if uploaded is not None:
        up_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
        up_df.columns = [str(c).strip() for c in up_df.columns]
        if "Type" not in up_df.columns:
            up_df["Type"] = "Expense"
        if "Category" not in up_df.columns or up_df["Category"].isna().any():
            if "Category" not in up_df.columns:
                up_df["Category"] = ""
            needs_cat = up_df["Category"].isna() | (up_df["Category"].astype(str).str.strip() == "")
            if needs_cat.any() and dt_bundle is not None:
                parsed_dates = pd.to_datetime(up_df.loc[needs_cat, "Date"], dayfirst=True, errors="coerce").fillna(
                    pd.Timestamp.today()
                )
                preds = classify_transactions(
                    dt_bundle,
                    up_df.loc[needs_cat, "Description"].astype(str).tolist(),
                    pd.to_numeric(up_df.loc[needs_cat, "Amount"], errors="coerce").fillna(0.0).tolist(),
                    parsed_dates.tolist(),
                )
                up_df.loc[needs_cat, "Category"] = preds["Predicted_Category"].values
                st.info(f"Decision Tree auto-classified {int(needs_cat.sum())} uncategorized rows.")

        st.dataframe(up_df.head(10), use_container_width=True, hide_index=True)
        u1, u2 = st.columns(2)
        if u1.button("Append Uploaded Rows to SQLite"):
            inserted = add_transactions(up_df, source="csv_upload")
            _bump_tx_nonce()
            st.success(f"Appended {inserted} transactions to SQLite.")
            st.rerun()
        if u2.button("Replace Database with Uploaded File"):
            inserted = replace_transactions_from_df(up_df, source="csv_upload")
            _bump_tx_nonce()
            st.success(f"Replaced database with {inserted} uploaded transactions.")
            st.rerun()

    return metrics


def render_reports_and_eda_tab(
    full_df: pd.DataFrame,
    clean_summary: Dict[str, Any],
    kpis: Dict[str, Any],
    monthly_df: pd.DataFrame,
    budget_df: pd.DataFrame,
    budget_summary: Dict[str, Any],
    model_metrics: Dict[str, Any],
    currency: str,
    rate: float,
) -> None:
    """Render EDA summaries and downloadable financial reports."""
    st.subheader("1. Executive Financial Insights")
    forecast_df = pd.DataFrame()
    try:
        ts_bundle = train_and_forecast_expenses(monthly_df, horizon=4)
        forecast_df = ts_bundle.forecast_df
        model_metrics = {**ts_bundle.metrics, **model_metrics}
    except ValueError:
        pass

    insights = build_financial_insights(kpis, budget_summary, forecast_df, currency, rate)
    for item in insights:
        st.markdown(f"- {item}")

    st.subheader("2. Download Reports & Datasets")
    md_report = generate_markdown_report(
        kpis, monthly_df, budget_df, budget_summary, forecast_df, model_metrics, currency, rate
    )
    html_report = generate_html_report(
        kpis, monthly_df, budget_df, budget_summary, forecast_df, model_metrics, currency, rate
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Download HTML Report",
        data=html_report,
        file_name="financial_expense_report.html",
        mime="text/html",
    )
    d2.download_button(
        "Download Markdown Report",
        data=md_report,
        file_name="financial_expense_report.md",
        mime="text/markdown",
    )
    d3.download_button(
        "Export Transactions CSV",
        data=full_df.to_csv(index=False),
        file_name="transactions_export.csv",
        mime="text/csv",
    )
    d4.download_button(
        "Export Monthly Summary CSV",
        data=monthly_df.to_csv(index=False),
        file_name="monthly_summary_export.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("3. Preprocessing & Kaggle Macro EDA Summary")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Transaction Preprocessing Summary**")
        st.json(clean_summary)
    with e2:
        try:
            kaggle_df, kaggle_summary = get_kaggle_data_cached()
            st.markdown("**Kaggle Dataset Preprocessing Summary**")
            st.json(kaggle_summary)
        except FileNotFoundError:
            kaggle_df = pd.DataFrame()

    if not kaggle_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
        corr_cols = [
            "age",
            "monthly_income_usd",
            "monthly_expenses_usd",
            "savings_usd",
            "monthly_emi_usd",
            "debt_to_income_ratio",
            "credit_score",
        ]
        sns.heatmap(kaggle_df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0])
        axes[0].set_title("Kaggle Financial Feature Correlations")

        sample = kaggle_df.sample(min(1500, len(kaggle_df)), random_state=42)
        sns.scatterplot(
            data=sample,
            x="monthly_income_usd",
            y="monthly_expenses_usd",
            hue="has_loan",
            alpha=0.5,
            ax=axes[1],
        )
        axes[1].set_title("Income vs Monthly Expenses (Loan vs No Loan)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def main() -> None:
    """Application entrypoint."""
    st.title("Financial Expense Analysis & Spending Prediction System")
    st.caption(
        "Interactive analytics, SQLite transaction & budget tracking, and Scikit-learn ML "
        "(Linear Regression, Random Forest, K-Means Clustering, Decision Tree)"
    )

    tx_nonce = st.session_state.get("tx_nonce", 0)
    full_df, clean_summary = get_clean_transactions_cached(tx_nonce)
    category_budgets, overall_budget = load_budgets()

    with st.sidebar:
        st.header("Display & Filters")
        currency = st.radio("Display Currency", ["USD", "INR"], horizontal=True)
        rate = (
            st.number_input("USD to INR Rate", min_value=50.0, max_value=120.0, value=DEFAULT_USD_TO_INR, step=0.5)
            if currency == "INR"
            else 1.0
        )

        months = sorted(full_df["YearMonth"].unique().tolist())
        selected_month = st.selectbox("Active Month (KPIs & Budgets)", months, index=len(months) - 1)
        selected_cats = st.multiselect(
            "Filter Categories",
            sorted(full_df["Category"].unique().tolist()),
            default=sorted(full_df["Category"].unique().tolist()),
        )

        min_d, max_d = full_df["Date"].min().date(), full_df["Date"].max().date()
        date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

        st.divider()
        if st.button("Reset SQLite to Default Dataset"):
            reset_transactions_to_default()
            _bump_tx_nonce()
            st.success("Restored default 24-month transactions.")
            st.rerun()

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = full_df["Date"].min(), full_df["Date"].max()

    filtered_df = full_df[
        (full_df["Date"] >= start_d)
        & (full_df["Date"] <= end_d)
        & (full_df["Category"].isin(selected_cats))
    ].copy()

    kpis = compute_kpis(filtered_df if not filtered_df.empty else full_df, target_month=selected_month)
    monthly_df = compute_monthly_summary(filtered_df if not filtered_df.empty else full_df)
    budget_df, budget_summary = compute_budget_utilisation(
        full_df, category_budgets, overall_budget, target_month=selected_month
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview & KPIs",
            "Budget Utilisation",
            "Future Predictions (LR & RF)",
            "Clusters & Auto-Categorizer",
            "EDA & Reports",
        ]
    )

    with tab1:
        render_overview_tab(filtered_df, full_df, kpis, monthly_df, budget_summary, currency, rate)
    with tab2:
        render_budget_tab(full_df, selected_month, category_budgets, overall_budget, currency, rate)
    with tab3:
        pred_metrics = render_predictions_tab(monthly_df, currency, rate)
    with tab4:
        cls_metrics = render_clusters_and_classifier_tab(tx_nonce, currency, rate)
    with tab5:
        combined = {**pred_metrics, **cls_metrics}
        render_reports_and_eda_tab(
            full_df, clean_summary, kpis, monthly_df, budget_df, budget_summary, combined, currency, rate
        )


if __name__ == "__main__":
    main()
