import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading data...")

subs = pd.read_csv(
    "data/clean/subscribers.csv"
)

scores = pd.read_csv(
    "outputs/test_scores.csv"
)

# --------------------------------------------------
# PART C1
# KMEANS
# --------------------------------------------------

print("\n" + "=" * 50)
print("PART C1 - SEGMENTATION")
print("=" * 50)

segment_columns = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subs[segment_columns]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_cluster
)

results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(
        X_scaled
    )

    inertia = model.inertia_

    sil = silhouette_score(
        X_scaled,
        labels
    )

    results.append(
        [k, inertia, sil]
    )

k_table = pd.DataFrame(
    results,
    columns=[
        "k",
        "inertia",
        "silhouette"
    ]
)

print(k_table)

# --------------------------------------------------
# FINAL K
# --------------------------------------------------

FINAL_K = 4

print(
    f"\nUsing K={FINAL_K}"
)

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

subs["segment_id"] = (
    kmeans.fit_predict(
        X_scaled
    )
)

# --------------------------------------------------
# PROFILE SEGMENTS
# --------------------------------------------------

profile = (
    subs
    .groupby("segment_id")
    .agg(
        size=(
            "subscriber_id",
            "count"
        ),
        tenure=(
            "tenure_months",
            "mean"
        ),
        hours=(
            "hours_watched_per_week",
            "mean"
        ),
        recharge=(
            "monthly_recharge_inr",
            "mean"
        ),
        churn_rate=(
            "churned",
            "mean"
        )
    )
)

print("\nSegment Profiles")
print(profile)

premium_cluster = (
    profile["recharge"]
    .idxmax()
)

risk_cluster = (
    profile["churn_rate"]
    .idxmax()
)

segment_names = {}

for seg in profile.index:

    if seg == premium_cluster:

        segment_names[seg] = (
            "Premium"
        )

    elif seg == risk_cluster:

        segment_names[seg] = (
            "At-Risk"
        )

    else:

        segment_names[seg] = (
            f"Segment_{seg}"
        )

subs["segment_name"] = (
    subs["segment_id"]
    .map(segment_names)
)

# --------------------------------------------------
# MANUAL NEW SUBSCRIBER ASSIGNMENT
# --------------------------------------------------

print("\n" + "=" * 50)
print("NEW SUBSCRIBER ASSIGNMENT")
print("=" * 50)

new_subscriber = np.array(
    [[4, 15, 520]]
)

scaled_subscriber = (
    scaler.transform(
        new_subscriber
    )
)

distances = np.linalg.norm(
    kmeans.cluster_centers_
    - scaled_subscriber,
    axis=1
)

manual_cluster = (
    np.argmin(
        distances
    )
)

predicted_cluster = (
    kmeans.predict(
        scaled_subscriber
    )[0]
)

print(
    "Manual:",
    manual_cluster
)

print(
    "Predict:",
    predicted_cluster
)

# --------------------------------------------------
# SAVE SEGMENTS
# --------------------------------------------------

segments_file = subs[
    [
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]
]

segments_file.to_csv(
    "outputs/segments.csv",
    index=False
)

print(
    "\nSaved outputs/segments.csv"
)

# --------------------------------------------------
# PART C2
# CORRELATION ANALYSIS
# -----------------------------------