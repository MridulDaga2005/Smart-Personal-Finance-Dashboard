import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import preprocess_data, get_monthly_data, predict_next_month, generate_insights

st.set_page_config(page_title="Finance Dashboard", layout="wide")

st.title("💰 Smart Personal Finance Dashboard")

file = st.file_uploader("Upload your finance dataset", type=["csv"])

if file:
    df = pd.read_csv(file)

    df = preprocess_data(df)
    monthly = get_monthly_data(df)

    expense_df = df[
        (df["Flow"] == "Expense") &
        (df["Category"] != "Salary")
    ]
    income_df = df[df["Flow"] == "Income"]

    # -------------------
    # OVERVIEW
    # -------------------
    st.subheader("📊 Overview")

    col1, col2, col3 = st.columns(3)

    income = income_df["Amount"].sum()
    expense = expense_df["Amount"].sum()
    savings = income - expense

    col1.metric("Total Income", f"₹{income:,.0f}")
    col2.metric("Total Expense", f"₹{expense:,.0f}")
    col3.metric("Savings", f"₹{savings:,.0f}")

    if savings > 0:
        st.success(f"💰 You saved ₹{savings:,.0f}")
    else:
        st.error(f"⚠️ You overspent by ₹{abs(savings):,.0f}")

    # -------------------
    # CATEGORY SPENDING
    # -------------------
    st.subheader("📊 Spending by Category")

    category_spend = expense_df.groupby("Category")["Amount"].sum()

    fig1, ax1 = plt.subplots()
    category_spend.plot(kind="bar", ax=ax1)
    plt.xticks(rotation=45)
    st.pyplot(fig1)

    # -------------------
    # MONTHLY TREND
    # -------------------
    st.subheader("📈 Monthly Spending Trend")

    monthly_total = expense_df.groupby("year_month")["Amount"].sum()

    fig2, ax2 = plt.subplots()
    monthly_total.plot(ax=ax2)
    st.pyplot(fig2)

    # -------------------
    # CATEGORY ANALYSIS (YEAR + CATEGORY FILTER)
    # -------------------
    st.subheader("🔍 Category Analysis")

    monthly["year"] = monthly["year_month"].dt.year

    colA, colB = st.columns(2)

    with colA:
        year = st.selectbox("Select Year", sorted(monthly["year"].unique()))

    with colB:
        category = st.selectbox("Select Category", expense_df["Category"].unique())

    cat_data = monthly[
        (monthly["Category"] == category) &
        (monthly["Flow"] == "Expense") &
        (monthly["year"] == year)
    ].sort_values(by="year_month")

    if cat_data.empty:
        st.warning("No data available for selected year and category")
    else:
        fig3, ax3 = plt.subplots()

        months = cat_data["year_month"].dt.strftime("%b")

        ax3.bar(months, cat_data["Amount"])

        ax3.set_title(f"{category} Spending in {year}")
        ax3.set_xlabel("Month")
        ax3.set_ylabel("Amount")

        # Value labels
        for i, v in enumerate(cat_data["Amount"]):
            ax3.text(i, v, f"{int(v)}", ha='center', va='bottom', fontsize=8)

        st.pyplot(fig3)

    # -------------------
    # PREDICTIONS
    # -------------------
    st.subheader("🔮 Next Month Predictions")

    preds = predict_next_month(monthly)

    for cat, val in preds:
        st.write(f"{cat} → ₹{val}")

    # -------------------
    # SMART ALERTS
    # -------------------
    st.subheader("🚨 Alerts")

    alerts_found = False

    for cat, val in preds:
        cat_data = expense_df[
            expense_df["Category"] == cat
        ].sort_values(by="year_month")

        values = cat_data["Amount"].values

        if len(values) >= 6:
            long_avg = values.mean()
            recent_avg = values[-3:].mean()
            baseline = (long_avg + recent_avg) / 2
        else:
            baseline = values.mean()

        if val > baseline * 1.6 and (val - baseline) > 1500:
            st.warning(
                f"⚠️ {cat}: Expected ₹{val} is higher than normal (baseline ₹{round(baseline,2)})"
            )
            alerts_found = True

    if not alerts_found:
        st.success("✅ No unusual spending expected next month")

    # -------------------
    # INSIGHTS
    # -------------------
    st.subheader("💡 Insights")

    insights = generate_insights(monthly)

    for i in insights:
        st.info(i)