import sqlite3
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
SQL_PATH.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------
# AUDIT FUNCTIONS
# -----------------------------------------------------

def audit_subscribers(df):
    print("\n=== SUBSCRIBERS AUDIT ===")

    print("Shape:", df.shape)

    print("Duplicate Rows:", df.duplicated().sum())

    print("Distinct subscriber_id:",
          df["subscriber_id"].nunique())

    print("Blank age:",
          (df["age"].astype(str).str.strip() == "").sum())

    age_num = pd.to_numeric(df["age"], errors="coerce")

    print(
        "Invalid age:",
        ((age_num < 10) | (age_num > 100)).sum()
    )

    print(
        "Blank payment_mode:",
        (df["payment_mode"].astype(str).str.strip() == "").sum()
    )

    print(
        "Distinct city spellings:",
        df["city"].nunique()
    )

    print(
        "Distinct auto_renew spellings:",
        df["auto_renew"].nunique()
    )

    print(
        "Blank next_cycle_recharge_inr:",
        (
            df["next_cycle_recharge_inr"]
            .astype(str)
            .str.strip()
            .isin(["", "nan"])
        ).sum()
    )


def audit_recharges(df, subscribers_df):

    print("\n=== RECHARGES AUDIT ===")

    print("Shape:", df.shape)

    print(
        "Duplicate Rows:",
        df.duplicated().sum()
    )

    print(
        "Distinct recharge_id:",
        df["recharge_id"].nunique()
    )

    amount_numeric = pd.to_numeric(
        df["amount_inr"],
        errors="coerce"
    )

    print(
        "Non numeric amounts:",
        amount_numeric.isna().sum()
    )

    print(
        "Distinct status spellings:",
        df["status"].nunique()
    )

    valid_subs = set(subscribers_df["subscriber_id"])

    orphan_rows = (
        ~df["subscriber_id"].isin(valid_subs)
    ).sum()

    print("Orphan rows:", orphan_rows)


# -----------------------------------------------------
# CLEAN SUBSCRIBERS
# -----------------------------------------------------

def clean_subscribers(df):

    df = df.drop_duplicates().copy()

    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune"
    }

    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(city_map)
    )

    auto_map = {
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    }

    df["auto_renew"] = (
        df["auto_renew"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(auto_map)
    )

    df["age"] = pd.to_numeric(
        df["age"],
        errors="coerce"
    )

    df.loc[
        (df["age"] < 10) |
        (df["age"] > 100),
        "age"
    ] = pd.NA

    return df


# -----------------------------------------------------
# CLEAN RECHARGES
# -----------------------------------------------------

def clean_recharges(recharges, subscribers):

    recharges = recharges.drop_duplicates().copy()

    valid_ids = set(
        subscribers["subscriber_id"]
    )

    recharges = recharges[
        recharges["subscriber_id"].isin(valid_ids)
    ]

    recharges["status"] = (
        recharges["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    monthly_lookup = (
        subscribers
        .set_index("subscriber_id")
        ["monthly_recharge_inr"]
        .to_dict()
    )

    rebuilt_count = 0

    clean_amounts = []

    for _, row in recharges.iterrows():

        value = row["amount_inr"]

        try:
            numeric = float(value)
            clean_amounts.append(numeric)

        except Exception:

            rebuilt_count += 1

            clean_amounts.append(
                monthly_lookup[
                    row["subscriber_id"]
                ]
            )

    recharges["amount_inr"] = clean_amounts

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    print(
        f"\nAmounts rebuilt: {rebuilt_count}"
    )

    return recharges


# -----------------------------------------------------
# DATABASE
# -----------------------------------------------------

def write_database(
    subscribers,
    recharges,
    plans
):

    conn = sqlite3.connect(DB_PATH)

    subscribers.to_sql(
        "subscribers",
        conn,
        index=False,
        if_exists="replace"
    )

    recharges.to_sql(
        "recharges",
        conn,
        index=False,
        if_exists="replace"
    )

    plans.to_sql(
        "plans",
        conn,
        index=False,
        if_exists="replace"
    )

    conn.close()


# -----------------------------------------------------
# SQL FILE
# -----------------------------------------------------

def create_queries_file():

    sql = """
-- Q1 Revenue By Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) revenue,
    AVG(r.amount_inr) avg_amount,
    COUNT(DISTINCT s.subscriber_id) subscriber_count
FROM recharges r
JOIN subscribers s
ON r.subscriber_id = s.subscriber_id
JOIN plans p
ON p.plan_id = s.plan_id
WHERE r.status='success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

-- Q2 Never Successfully Recharged

SELECT s.*
FROM subscribers s
LEFT JOIN (
    SELECT DISTINCT subscriber_id
    FROM recharges
    WHERE status='success'
) r
ON s.subscriber_id = r.subscriber_id
WHERE r.subscriber_id IS NULL;

-- Q3 Ranking Per City

WITH spend AS
(
SELECT
s.subscriber_id,
s.city,
SUM(r.amount_inr) total
FROM subscribers s
JOIN recharges r
ON s.subscriber_id=r.subscriber_id
WHERE r.status='success'
GROUP BY s.subscriber_id,s.city
)
SELECT
*,
RANK() OVER(
PARTITION BY city
ORDER BY total DESC
) rank_value,

DENSE_RANK() OVER(
PARTITION BY city
ORDER BY total DESC
) dense_rank_value,

ROW_NUMBER() OVER(
PARTITION BY city
ORDER BY total DESC,
subscriber_id
) row_num
FROM spend;

-- Q4 Running Total

SELECT
subscriber_id,
recharge_date,
amount_inr,

SUM(amount_inr)
OVER(
ORDER BY recharge_date,
recharge_id
)
AS running_total

FROM recharges

WHERE subscriber_id='TP00010'
AND status='success';
"""

    with open(SQL_PATH, "w") as f:
        f.write(sql)


# -----------------------------------------------------
# MAIN
# -----------------------------------------------------

def main():

    subscribers = pd.read_csv(
        RAW_DIR / "subscribers.csv"
    )

    recharges = pd.read_csv(
        RAW_DIR / "recharges.csv"
    )

    plans = pd.read_csv(
        RAW_DIR / "plans.csv"
    )

    audit_subscribers(subscribers)

    audit_recharges(
        recharges,
        subscribers
    )

    subscribers_clean = clean_subscribers(
        subscribers
    )

    recharges_clean = clean_recharges(
        recharges,
        subscribers_clean
    )

    subscribers_clean.to_csv(
        CLEAN_DIR / "subscribers.csv",
        index=False
    )

    recharges_clean.to_csv(
        CLEAN_DIR / "recharges.csv",
        index=False
    )

    plans.to_csv(
        CLEAN_DIR / "plans.csv",
        index=False
    )

    write_database(
        subscribers_clean,
        recharges_clean,
        plans
    )

    create_queries_file()

    print("\nPart A Complete")


if __name__ == "__main__":
    main()