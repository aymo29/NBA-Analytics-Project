from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


# Allow this script to import src/config.py when run directly.
SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR


NUMERIC_FEATURES = [
    "shot_distance",
    "loc_x",
    "loc_y",
]

CATEGORICAL_FEATURES = [
    "shot_type",
    "shot_zone_basic",
    "shot_zone_area",
    "shot_zone_range",
    "action_type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "shot_made"


def load_data():
    shots = pd.read_csv(
        RAW_DATA_DIR / "shots.csv",
        dtype={"game_id": str},
    )

    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
        usecols=["game_id", "game_date"],
    )

    if shots.empty:
        raise RuntimeError("shots.csv is empty")

    if games.empty:
        raise RuntimeError("games.csv is empty")

    shots["game_id"] = shots["game_id"].astype(str).str.zfill(10)
    games["game_id"] = games["game_id"].astype(str).str.zfill(10)
    games["game_date"] = pd.to_datetime(games["game_date"])

    data = shots.merge(
        games,
        on="game_id",
        how="left",
        validate="many_to_one",
    )

    if data["game_date"].isna().any():
        raise RuntimeError(
            "Some shots could not be matched to a game date."
        )

    return data


def split_data_by_game(data, train_fraction=0.80):
    unique_games = (
        data[["game_id", "game_date"]]
        .drop_duplicates()
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )

    split_position = int(len(unique_games) * train_fraction)

    training_game_ids = set(
        unique_games.iloc[:split_position]["game_id"]
    )
    testing_game_ids = set(
        unique_games.iloc[split_position:]["game_id"]
    )

    training_data = data[
        data["game_id"].isin(training_game_ids)
    ].copy()
    testing_data = data[
        data["game_id"].isin(testing_game_ids)
    ].copy()

    return training_data, testing_data


def create_model_inputs(training_data, testing_data):
    X_train = training_data[ALL_FEATURES].copy()
    y_train = training_data[TARGET].astype(int)

    X_test = testing_data[ALL_FEATURES].copy()
    y_test = testing_data[TARGET].astype(int)

    return X_train, X_test, y_train, y_test


def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_logistic_regression():
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_random_forest():
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_xgboost():
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=500,
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_model(
    model_name,
    model,
    X_train,
    y_train,
    X_test,
    y_test,
):
    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)
    predicted_probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "log_loss": log_loss(
            y_test,
            predicted_probabilities,
        ),
        "brier_score": brier_score_loss(
            y_test,
            predicted_probabilities,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            predicted_probabilities,
        ),
    }

    return metrics, predicted_probabilities


def save_calibration_plot(y_test, model_probabilities):
    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        label="Perfect calibration",
    )

    for model_name, probabilities in model_probabilities.items():
        actual_make_rate, mean_predicted_probability = calibration_curve(
            y_test,
            probabilities,
            n_bins=10,
            strategy="quantile",
        )

        plt.plot(
            mean_predicted_probability,
            actual_make_rate,
            marker="o",
            linewidth=2,
            label=model_name,
        )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed make percentage")
    plt.title("Shot Model Calibration Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = PROCESSED_DATA_DIR / "shot_model_calibration.png"

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    print(f"\nSaved calibration curve to {plot_path}")


def main():
    data = load_data()
    training_data, testing_data = split_data_by_game(data)

    X_train, X_test, y_train, y_test = create_model_inputs(
        training_data,
        testing_data,
    )

    print("Total shots:", len(data))
    print("Training shots:", len(X_train))
    print("Testing shots:", len(X_test))
    print("Training games:", training_data["game_id"].nunique())
    print("Testing games:", testing_data["game_id"].nunique())
    print(
        "Training date range:",
        training_data["game_date"].min().date(),
        "to",
        training_data["game_date"].max().date(),
    )
    print(
        "Testing date range:",
        testing_data["game_date"].min().date(),
        "to",
        testing_data["game_date"].max().date(),
    )
    print("Training make rate:", round(y_train.mean(), 4))
    print("Testing make rate:", round(y_test.mean(), 4))

    models = {
        "Logistic Regression": build_logistic_regression(),
        "Random Forest": build_random_forest(),
        "XGBoost": build_xgboost(),
    }

    results = []
    model_probabilities = {}

    for model_name, model in models.items():
        metrics, probabilities = evaluate_model(
            model_name=model_name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )

        results.append(metrics)
        model_probabilities[model_name] = probabilities

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="log_loss", ascending=True)
        .reset_index(drop=True)
    )

    print("\nModel comparison:")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    save_calibration_plot(
        y_test=y_test,
        model_probabilities=model_probabilities,
    )


if __name__ == "__main__":
    main()