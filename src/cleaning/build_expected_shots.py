"""Fit a transparent shot-quality model and score every shot.

The model estimates make probability from shot distance, coordinates, shot type,
and NBA shot-zone labels. It intentionally does not use player identity, allowing
"shooting over expected" to compare a player's results with location-based shot quality.
"""
from __future__ import annotations

from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR

NUMERIC = ["shot_distance", "loc_x", "loc_y"]
CATEGORICAL = ["shot_type", "shot_zone_basic", "shot_zone_area", "shot_zone_range", "action_type"]


def main() -> None:
    shots = pd.read_csv(RAW_DATA_DIR / "shots.csv", dtype={"game_id": str})
    if shots.empty:
        raise RuntimeError("shots.csv is empty")

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transform = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    model = Pipeline([
        ("features", transform),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(shots[NUMERIC + CATEGORICAL], shots["shot_made"].astype(int))
    probability = model.predict_proba(shots[NUMERIC + CATEGORICAL])[:, 1]

    scored = shots[["game_id", "event_number", "points_value"]].copy()
    scored["expected_make_probability"] = probability
    scored["expected_points"] = scored["expected_make_probability"] * scored["points_value"]
    scored["model_name"] = "location_logistic_regression"
    scored["model_version"] = "1.0"
    scored = scored.drop(columns=["points_value"])
    scored.to_csv(RAW_DATA_DIR / "shot_expected_values.csv", index=False)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, PROCESSED_DATA_DIR / "shot_quality_model.joblib")
    print(f"Scored {len(scored)} shots at {datetime.now(timezone.utc).isoformat()}.")


if __name__ == "__main__":
    main()
