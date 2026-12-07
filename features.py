import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def build_recharge_features(recharges_df):
    """
    Build recharge aggregates as of 2026-03-31.
    """

    success = (
        recharges_df[
            recharges_df["status"] == "success"
        ]
        .groupby("subscriber_id")
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success=("recharge_date", "max")
        )
    )

    failed = (
        recharges_df[
            recharges_df["status"] == "failed"
        ]
        .groupby("subscriber_id")
        .agg(
            n_failed_6m=("recharge_id", "count")
        )
    )

    features = (
        success
        .merge(
            failed,
            left_index=True,
            right_index=True,
            how="outer"
        )
        .reset_index()
    )

    features["n_success_6m"] = (
        features["n_success_6m"]
        .fillna(0)
        .astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"]
        .fillna(0)
        .astype(int)
    )

    features["recency_days"] = (
        SNAPSHOT_DATE -
        pd.to_datetime(features["last_success"])
    ).dt.days

    return features[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ]