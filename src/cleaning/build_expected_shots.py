"""Train the production shot-quality model and score every shot.

The Random Forest estimates make probability using shot distance, court
coordinates, shot type, action type, and NBA shot-zone labels.

Player identity is intentionally excluded so expected shot quality remains
independent of the player who attempted the shot.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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

ALL_FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

TARGET = "shot_made"

MODEL_NAME = "location_random_forest"
MODEL_VERSION = "2.0"


def load_shots() -> pd.DataFrame:
    shots_path = RAW_DATA_DIR / "shots.csv"

    shots = pd.read_csv(
        shots_path,
        dtype={"game_id": str},
    )

    if shots.empty:
        raise RuntimeError("shots.csv is empty")

    required_columns = {
        "game_id",
        "event_number",
        "points_value",
        TARGET,
        *ALL_FEATURES,
    }

    missing_columns = sorted(
        required_columns
        - set(shots.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "shots.csv is missing required columns: "
            + ", ".join(missing_columns)
        )

    shots["game_id"] = (
        shots["game_id"]
        .astype(str)
        .str.zfill(10)
    )

    return shots


def validate_input(shots: pd.DataFrame) -> None:
    duplicate_shots = shots.duplicated(
        subset=[
            "game_id",
            "event_number",
        ]
    ).sum()

    if duplicate_shots > 0:
        raise RuntimeError(
            f"Found {duplicate_shots} duplicate shot identifiers."
        )

    invalid_targets = (
        ~shots[TARGET].isin([0, 1])
    ).sum()

    if invalid_targets > 0:
        raise RuntimeError(
            f"Found {invalid_targets} invalid shot outcomes."
        )

    invalid_point_values = (
        ~shots["points_value"].isin([2, 3])
    ).sum()

    if invalid_point_values > 0:
        raise RuntimeError(
            f"Found {invalid_point_values} invalid point values."
        )


def build_model() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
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

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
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

    return model


def create_scored_shots(
    shots: pd.DataFrame,
    probability,
) -> pd.DataFrame:
    scored = shots[
        [
            "game_id",
            "event_number",
            "points_value",
        ]
    ].copy()

    scored["expected_make_probability"] = probability

    scored["expected_points"] = (
        scored["expected_make_probability"]
        * scored["points_value"]
    )

    scored["model_name"] = MODEL_NAME
    scored["model_version"] = MODEL_VERSION

    # Preserve the existing database/CSV schema.
    scored = scored.drop(
        columns=["points_value"]
    )

    return scored


def validate_scored_shots(
    shots: pd.DataFrame,
    scored: pd.DataFrame,
) -> None:
    if len(scored) != len(shots):
        raise RuntimeError(
            "Scored-shot count does not match the input-shot count."
        )

    duplicate_predictions = scored.duplicated(
        subset=[
            "game_id",
            "event_number",
        ]
    ).sum()

    if duplicate_predictions > 0:
        raise RuntimeError(
            f"Found {duplicate_predictions} duplicate predictions."
        )

    missing_probabilities = (
        scored["expected_make_probability"]
        .isna()
        .sum()
    )

    if missing_probabilities > 0:
        raise RuntimeError(
            f"Found {missing_probabilities} missing probabilities."
        )

    invalid_probabilities = (
        ~scored["expected_make_probability"]
        .between(0, 1)
    ).sum()

    if invalid_probabilities > 0:
        raise RuntimeError(
            f"Found {invalid_probabilities} probabilities "
            "outside the range [0, 1]."
        )

    missing_expected_points = (
        scored["expected_points"]
        .isna()
        .sum()
    )

    if missing_expected_points > 0:
        raise RuntimeError(
            f"Found {missing_expected_points} missing "
            "expected-point values."
        )


def save_outputs(
    model: Pipeline,
    scored: pd.DataFrame,
) -> None:
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path = (
        RAW_DATA_DIR
        / "shot_expected_values.csv"
    )

    temporary_predictions_path = (
        RAW_DATA_DIR
        / "shot_expected_values.tmp"
    )

    model_path = (
        PROCESSED_DATA_DIR
        / "shot_quality_model.joblib"
    )

    temporary_model_path = (
        PROCESSED_DATA_DIR
        / "shot_quality_model.tmp"
    )

    # Write temporary files first so an interrupted run does not
    # leave incomplete production outputs.
    scored.to_csv(
        temporary_predictions_path,
        index=False,
    )

    joblib.dump(
        model,
        temporary_model_path,
    )

    temporary_predictions_path.replace(
        predictions_path
    )

    temporary_model_path.replace(
        model_path
    )

    print(
        f"Saved expected-shot values to {predictions_path}"
    )

    print(
        f"Saved production model to {model_path}"
    )


def main() -> None:
    started_at = datetime.now(timezone.utc)

    shots = load_shots()
    validate_input(shots)

    X = shots[ALL_FEATURES].copy()
    y = shots[TARGET].astype(int)

    print(f"Training {MODEL_NAME} on {len(shots)} shots...")

    model = build_model()
    model.fit(X, y)

    probability = model.predict_proba(X)[:, 1]

    scored = create_scored_shots(
        shots=shots,
        probability=probability,
    )

    validate_scored_shots(
        shots=shots,
        scored=scored,
    )

    save_outputs(
        model=model,
        scored=scored,
    )

    completed_at = datetime.now(timezone.utc)
    duration = (
        completed_at
        - started_at
    ).total_seconds()

    print("\nProduction scoring complete.")
    print("Input shots:", len(shots))
    print("Scored shots:", len(scored))
    print(
        "Probability range:",
        f"{scored['expected_make_probability'].min():.4f}",
        "to",
        f"{scored['expected_make_probability'].max():.4f}",
    )
    print(
        "Mean expected FG%:",
        f"{scored['expected_make_probability'].mean():.4f}",
    )
    print("Model:", MODEL_NAME)
    print("Version:", MODEL_VERSION)
    print(f"Runtime: {duration:.2f} seconds")


if __name__ == "__main__":
    main()