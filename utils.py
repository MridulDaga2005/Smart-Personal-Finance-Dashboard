import pandas as pd

# -----------------------------
# PREPROCESS DATA
# -----------------------------
def preprocess_data(df):
    df = df.drop(columns=["Transaction Description"], errors="ignore")
    df["Date"] = pd.to_datetime(df["Date"])
    df["year_month"] = df["Date"].dt.to_period("M")

    df["Type"] = df["Type"].astype(str).str.lower().str.strip()

    def classify_flow(x):
        if x in ["credit", "cr", "income"]:
            return "Income"
        else:
            return "Expense"

    df["Flow"] = df["Type"].apply(classify_flow)

    return df


# -----------------------------
# MONTHLY AGGREGATION
# -----------------------------
def get_monthly_data(df):
    monthly = df.groupby(["Category", "year_month", "Flow"])["Amount"].sum().reset_index()
    monthly["year_month"] = monthly["year_month"].astype(str)
    monthly["year_month"] = pd.to_datetime(monthly["year_month"])
    return monthly


# -----------------------------
# PREDICT NEXT MONTH (STABLE)
# -----------------------------
def predict_next_month(monthly):
    predictions = []

    expense_data = monthly[
        (monthly["Flow"] == "Expense") &
        (monthly["Category"] != "Salary")
    ]

    for cat in expense_data["Category"].unique():
        cat_data = expense_data[
            expense_data["Category"] == cat
        ].sort_values(by="year_month")

        values = cat_data["Amount"].values

        if len(values) == 0:
            continue

        if len(values) < 3:
            pred = values.mean()

        else:
            last3 = values[-3:]

            # Weighted moving average
            weights = [0.5, 0.3, 0.2]
            weighted_avg = sum(w * v for w, v in zip(weights, last3[::-1]))

            # Median (robust)
            median_val = pd.Series(values).median()

            # Combine for stability
            pred = (weighted_avg + median_val) / 2

            # Cap to avoid spikes
            pred = min(pred, median_val * 1.25)

        predictions.append((cat, round(pred, 2)))

    return predictions


# -----------------------------
# GENERATE INSIGHTS
# -----------------------------
def generate_insights(monthly):
    insights = []

    expense_data = monthly[
        (monthly["Flow"] == "Expense") &
        (monthly["Category"] != "Salary")
    ]

    total = expense_data.groupby("Category")["Amount"].sum()
    if not total.empty:
        insights.append(f"Highest spending category: {total.idxmax()}")

    monthly_total = expense_data.groupby("year_month")["Amount"].sum()

    if len(monthly_total) >= 2:
        prev = monthly_total.iloc[-2]
        curr = monthly_total.iloc[-1]

        if prev != 0:
            growth = ((curr - prev) / prev) * 100
            insights.append(f"Spending changed by {round(growth,2)}% from last month")

    return insights