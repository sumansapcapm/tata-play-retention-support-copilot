import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from features import build_recharge_features


OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


FN_COST = 1200
FP_COST = 300


def threshold_cost(
        y_true,
        probs,
        threshold
):
    pred = (probs >= threshold).astype(int)

    fp = (
        (pred == 1)
        &
        (y_true == 0)
    ).sum()

    fn = (
        (pred == 0)
        &
        (y_true == 1)
    ).sum()

    return (
        FP_COST * fp
        +
        FN_COST * fn
    )


def find_best_threshold(
        y_true,
        probs
):
    thresholds = np.arange(
        0.10,
        0.91,
        0.05
    )

    best_threshold = None
    best_cost = np.inf

    for t in thresholds:

        cost = threshold_cost(
            y_true,
            probs,
            t
        )

        if cost < best_cost:
            best_cost = cost
            best_threshold = t

    return (
        best_threshold,
        best_cost
    )


def evaluate_model(
        name,
        model,
        threshold,
        X_test,
        y_test
):
    probs = (
        model
        .predict_proba(X_test)
        [:, 1]
    )

    pred = (
        probs >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        pred
    ).ravel()

    precision = precision_score(
        y_test,
        pred
    )

    recall = recall_score(
        y_test,
        pred
    )

    f1 = f1_score(
        y_test,
        pred
    )

    cost = (
        FP_COST * fp
        +
        FN_COST * fn
    )

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(
        f"TN={tn} FP={fp} "
        f"FN={fn} TP={tp}"
    )

    print(
        f"Precision={precision:.3f}"
    )

    print(
        f"Recall={recall:.3f}"
    )

    print(
        f"F1={f1:.3f}"
    )

    print(
        f"Cost={cost}"
    )

    return {
        "model": name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost": cost,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def main():

    print("Loading data...")

    subs = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    rech = pd.read_csv(
        "data/clean/recharges.csv"
    )

    rech["recharge_date"] = pd.to_datetime(
        rech["recharge_date"]
    )

    recharge_features = (
        build_recharge_features(
            rech
        )
    )

    df = subs.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    df["n_success_6m"] = (
        df["n_success_6m"]
        .fillna(0)
    )

    df["n_failed_6m"] = (
        df["n_failed_6m"]
        .fillna(0)
    )

    print(
        "\nClass balance"
    )

    churn_count = (
        df["churned"]
        .sum()
    )

    print(
        f"{churn_count}/"
        f"{len(df)}"
    )

    numeric_features = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "n_success_6m",
        "n_failed_6m",
        "recency_days"
    ]

    categorical_features = [
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew"
    ]

    leakage_columns = [
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]

    target = "churned"

    X = df[
        numeric_features
        +
        categorical_features
    ]

    y = df[target]

    X_train_val, X_test, y_train_val, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_train_val,
            y_train_val,
            test_size=0.25,
            random_state=42,
            stratify=y_train_val
        )
    )

    print(
        "\nSplit sizes"
    )

    print(
        len(X_train),
        len(X_val),
        len(X_test)
    )

    preprocessor = (
        ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="median"
                                )
                            ),
                            (
                                "scaler",
                                StandardScaler()
                            )
                        ]
                    ),
                    numeric_features
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="most_frequent"
                                )
                            ),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore"
                                )
                            )
                        ]
                    ),
                    categorical_features
                )
            ]
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    logistic_pipe = Pipeline(
        [
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000
                )
            )
        ]
    )

    logistic_grid = GridSearchCV(
        logistic_pipe,
        {
            "model__C":
                [
                    0.01,
                    0.1,
                    1,
                    10,
                    100
                ]
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    rf_pipe = Pipeline(
        [
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                RandomForestClassifier(
                    random_state=42
                )
            )
        ]
    )

    rf_grid = GridSearchCV(
        rf_pipe,
        {
            "model__n_estimators":
                [50, 100, 150],

            "model__max_depth":
                [3, 4, 5, 6, 8],

            "model__max_features":
                [3, 4, 5]
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    print(
        "\nTraining Logistic Grid..."
    )

    logistic_grid.fit(
        X_train,
        y_train
    )

    print(
        "\nTraining RF Grid..."
    )

    rf_grid.fit(
        X_train,
        y_train
    )

    print(
        "\nBest Logistic:"
    )

    print(
        logistic_grid.best_params_
    )

    print(
        logistic_grid.best_score_
    )

    print(
        "\nBest RF:"
    )

    print(
        rf_grid.best_params_
    )

    print(
        rf_grid.best_score_
    )

    logistic_probs = (
        logistic_grid
        .best_estimator_
        .predict_proba(X_val)
        [:, 1]
    )

    rf_probs = (
        rf_grid
        .best_estimator_
        .predict_proba(X_val)
        [:, 1]
    )

    logistic_threshold, logistic_cost = (
        find_best_threshold(
            y_val,
            logistic_probs
        )
    )

    rf_threshold, rf_cost = (
        find_best_threshold(
            y_val,
            rf_probs
        )
    )

    print(
        "\nThreshold Search"
    )

    print(
        "Logistic:",
        logistic_threshold,
        logistic_cost
    )

    print(
        "RF:",
        rf_threshold,
        rf_cost
    )

    if rf_cost < logistic_cost:
        selected_model = (
            rf_grid.best_estimator_
        )

        selected_threshold = (
            rf_threshold
        )

        selected_name = (
            "RandomForest"
        )

    else:
        selected_model = (
            logistic_grid.best_estimator_
        )

        selected_threshold = (
            logistic_threshold
        )

        selected_name = (
            "LogisticRegression"
        )

    print(
        "\nSelected:"
    )

    print(
        selected_name
    )

    evaluate_model(
        selected_name,
        selected_model,
        selected_threshold,
        X_test,
        y_test
    )

    probs = (
        selected_model
        .predict_proba(X_test)
        [:, 1]
    )

    output = pd.DataFrame(
        {
            "subscriber_id":
                subs.loc[
                    X_test.index,
                    "subscriber_id"
                ].values,

            "churn_probability":
                probs,

            "churned":
                y_test.values
        }
    )

    output.to_csv(
        "outputs/test_scores.csv",
        index=False
    )

    joblib.dump(
        selected_model,
        "outputs/churn_model.joblib"
    )

    loaded = joblib.load(
        "outputs/churn_model.joblib"
    )

    original = (
        selected_model
        .predict(X_test)
    )

    reloaded = (
        loaded
        .predict(X_test)
    )

    assert np.array_equal(
        original,
        reloaded
    )

    print(
        "\nPart B Complete"
    )

    print(
        "Saved:"
    )

    print(
        "outputs/churn_model.joblib"
    )

    print(
        "outputs/test_scores.csv"
    )


if __name__ == "__main__":
    main()