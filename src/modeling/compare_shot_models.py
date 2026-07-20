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
from sklearn.inspection import permutation_importance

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

def save_feature_impact_plot(
    random_forest_model,
    X_test,
    y_test,
):
    print("\nCalculating Random Forest feature impact...")

    feature_impact = permutation_importance(
        random_forest_model,
        X_test,
        y_test,
        scoring="neg_log_loss",
        n_repeats=10,
        random_state=42,
        n_jobs=1,
    )

    feature_names = {
        "shot_distance": "Shot Distance",
        "loc_x": "Horizontal Location",
        "loc_y": "Vertical Location",
        "shot_type": "Shot Type",
        "shot_zone_basic": "Basic Shot Zone",
        "shot_zone_area": "Shot Zone Area",
        "shot_zone_range": "Shot Zone Range",
        "action_type": "Action Type",
    }

    impact_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "impact": feature_impact.importances_mean,
        }
    )

    impact_df["feature"] = impact_df["feature"].replace(
        feature_names
    )

    impact_df = impact_df.sort_values(
        by="impact",
        ascending=True,
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        impact_df["feature"],
        impact_df["impact"],
        color="steelblue",
    )

    plt.axvline(
        x=0,
        color="black",
        linewidth=1,
    )

    plt.xlabel(
        "Increase in Log Loss When Feature Is Shuffled"
    )
    plt.ylabel("Shot Feature")
    plt.title(
        "Random Forest Shot Model Feature Impact"
    )
    plt.grid(
        axis="x",
        alpha=0.3,
    )
    plt.tight_layout()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_path = (
        PROCESSED_DATA_DIR
        / "random_forest_feature_impact.png"
    )

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("\nFeature impact ranking:")

    print(
        impact_df.sort_values(
            by="impact",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(
        f"\nSaved feature impact plot to {plot_path}"
    )
def save_feature_effects_plot(
    testing_data,
    random_forest_probabilities,
):
    print("\nCalculating Random Forest feature effects...")

    effects_data = testing_data.copy().reset_index(drop=True)

    effects_data["expected_fg"] = (
        random_forest_probabilities
    )

    # Action-type results.
    action_effects = (
        effects_data.groupby(
            "action_type",
            observed=True,
        )
        .agg(
            attempts=("shot_made", "size"),
            actual_fg=("shot_made", "mean"),
            expected_fg=("expected_fg", "mean"),
        )
        .reset_index()
    )

    # Keep action types with a meaningful sample.
    action_effects = action_effects[
        action_effects["attempts"] >= 30
    ]

    # Display the 10 most frequently attempted actions.
    action_effects = (
        action_effects.nlargest(
            10,
            "attempts",
        )
        .sort_values(
            "expected_fg",
            ascending=True,
        )
    )

    # Shot-zone results.
    zone_effects = (
        effects_data.groupby(
            "shot_zone_basic",
            observed=True,
        )
        .agg(
            attempts=("shot_made", "size"),
            actual_fg=("shot_made", "mean"),
            expected_fg=("expected_fg", "mean"),
        )
        .reset_index()
        .sort_values(
            "expected_fg",
            ascending=True,
        )
    )

    # Create useful distance groups.
    effects_data["distance_group"] = pd.cut(
        effects_data["shot_distance"],
        bins=[
            -1,
            3,
            9,
            15,
            22,
            24,
            29,
            float("inf"),
        ],
        labels=[
            "0–3 ft",
            "4–9 ft",
            "10–15 ft",
            "16–22 ft",
            "23–24 ft",
            "25–29 ft",
            "30+ ft",
        ],
    )

    distance_effects = (
        effects_data.groupby(
            "distance_group",
            observed=True,
        )
        .agg(
            attempts=("shot_made", "size"),
            actual_fg=("shot_made", "mean"),
            expected_fg=("expected_fg", "mean"),
        )
        .reset_index()
    )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(19, 7),
    )

    # Action-type plot.
    action_positions = range(len(action_effects))

    axes[0].barh(
        action_positions,
        action_effects["actual_fg"],
        height=0.7,
        color="steelblue",
        alpha=0.75,
        label="Actual FG%",
    )

    axes[0].scatter(
        action_effects["expected_fg"],
        action_positions,
        color="darkorange",
        marker="D",
        s=55,
        label="Expected FG%",
        zorder=3,
    )

    axes[0].set_yticks(
        list(action_positions)
    )

    axes[0].set_yticklabels(
        action_effects["action_type"]
    )

    axes[0].set_xlabel("Field-goal percentage")
    axes[0].set_title("Most Common Action Types")
    axes[0].set_xlim(0, 1)
    axes[0].legend()

    # Shot-zone plot.
    zone_positions = range(len(zone_effects))

    axes[1].barh(
        zone_positions,
        zone_effects["actual_fg"],
        height=0.7,
        color="steelblue",
        alpha=0.75,
        label="Actual FG%",
    )

    axes[1].scatter(
        zone_effects["expected_fg"],
        zone_positions,
        color="darkorange",
        marker="D",
        s=55,
        label="Expected FG%",
        zorder=3,
    )

    axes[1].set_yticks(
        list(zone_positions)
    )

    axes[1].set_yticklabels(
        zone_effects["shot_zone_basic"]
    )

    axes[1].set_xlabel("Field-goal percentage")
    axes[1].set_title("Shot Zones")
    axes[1].set_xlim(0, 1)
    axes[1].legend()

    # Distance plot.
    axes[2].plot(
        distance_effects["distance_group"].astype(str),
        distance_effects["actual_fg"],
        marker="o",
        linewidth=2,
        color="steelblue",
        label="Actual FG%",
    )

    axes[2].plot(
        distance_effects["distance_group"].astype(str),
        distance_effects["expected_fg"],
        marker="D",
        linewidth=2,
        color="darkorange",
        label="Expected FG%",
    )

    axes[2].set_xlabel("Shot distance")
    axes[2].set_ylabel("Field-goal percentage")
    axes[2].set_title("Shot Distance")
    axes[2].set_ylim(0, 1)
    axes[2].tick_params(
        axis="x",
        rotation=45,
    )
    axes[2].legend()

    for axis in axes:
        axis.grid(
            axis="x",
            alpha=0.25,
        )

    figure.suptitle(
        "How Shot Features Affect Make Probability",
        fontsize=16,
    )

    figure.tight_layout()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_path = (
        PROCESSED_DATA_DIR
        / "random_forest_feature_effects.png"
    )

    figure.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("\nExpected FG% by action type:")
    print(
        action_effects.sort_values(
            "expected_fg",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nExpected FG% by shot zone:")
    print(
        zone_effects.sort_values(
            "expected_fg",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nExpected FG% by shot distance:")
    print(
        distance_effects.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(f"\nSaved feature-effects plot to {plot_path}")

def save_expected_points_by_zone_plot(
    testing_data,
    random_forest_probabilities,
):
    print("\nCalculating expected points by shot zone...")

    value_data = testing_data.copy().reset_index(drop=True)

    value_data["expected_fg"] = (
        random_forest_probabilities
    )

    # Assign each shot its point value.
    value_data["shot_value"] = 2

    value_data.loc[
        value_data["shot_type"]
        .astype(str)
        .str.contains(
            "3PT",
            case=False,
            na=False,
        ),
        "shot_value",
    ] = 3

    # Actual points scored on each attempt.
    value_data["actual_points"] = (
        value_data["shot_made"]
        * value_data["shot_value"]
    )

    # Expected points based on model probability.
    value_data["expected_points"] = (
        value_data["expected_fg"]
        * value_data["shot_value"]
    )

    zone_value = (
        value_data.groupby(
            "shot_zone_basic",
            observed=True,
        )
        .agg(
            attempts=("shot_made", "size"),
            actual_fg=("shot_made", "mean"),
            expected_fg=("expected_fg", "mean"),
            actual_pps=("actual_points", "mean"),
            expected_pps=("expected_points", "mean"),
        )
        .reset_index()
    )

    # Remove extremely small groups.
    zone_value = zone_value[
        zone_value["attempts"] >= 25
    ].copy()

    zone_value["points_over_expected"] = (
        zone_value["actual_pps"]
        - zone_value["expected_pps"]
    )

    zone_value = zone_value.sort_values(
        by="expected_pps",
        ascending=True,
    )

    positions = list(range(len(zone_value)))
    bar_height = 0.35

    figure, axis = plt.subplots(
        figsize=(10, 7)
    )

    axis.barh(
        [
            position - bar_height / 2
            for position in positions
        ],
        zone_value["actual_pps"],
        height=bar_height,
        color="steelblue",
        label="Actual points per shot",
    )

    axis.barh(
        [
            position + bar_height / 2
            for position in positions
        ],
        zone_value["expected_pps"],
        height=bar_height,
        color="darkorange",
        label="Expected points per shot",
    )

    axis.set_yticks(positions)

    axis.set_yticklabels(
        zone_value["shot_zone_basic"]
    )

    axis.set_xlabel("Points per shot")
    axis.set_ylabel("Shot zone")

    axis.set_title(
        "Actual vs. Expected Points per Shot by Zone"
    )

    axis.legend()
    axis.grid(
        axis="x",
        alpha=0.3,
    )

    figure.tight_layout()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_path = (
        PROCESSED_DATA_DIR
        / "expected_points_by_zone.png"
    )

    figure.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("\nExpected points per shot by zone:")

    print(
        zone_value.sort_values(
            by="expected_pps",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        f"\nSaved expected-points plot to {plot_path}"
    )
def save_player_shooting_over_expectation_plot(
    testing_data,
    random_forest_probabilities,
    minimum_attempts=50,
):
    print("\nCalculating player shooting over expectation...")

    player_data = testing_data.copy().reset_index(drop=True)

    if "player_name" not in player_data.columns:
        players = pd.read_csv(
            RAW_DATA_DIR / "players.csv"
        )

        # Find the ID column in the shot data.
        shot_id_candidates = [
            "player_id",
            "person_id",
            "playerId",
        ]

        shot_id_column = next(
            (
                column
                for column in shot_id_candidates
                if column in player_data.columns
            ),
            None,
        )

        # Find the ID column in players.csv.
        player_id_candidates = [
            "player_id",
            "id",
            "person_id",
            "playerId",
        ]

        player_id_column = next(
            (
                column
                for column in player_id_candidates
                if column in players.columns
            ),
            None,
        )

        # Find the player-name column.
        name_candidates = [
            "player_name",
            "full_name",
            "display_first_last",
            "name",
        ]

        name_column = next(
            (
                column
                for column in name_candidates
                if column in players.columns
            ),
            None,
        )

        if shot_id_column is None:
            raise RuntimeError(
                "Could not find a player ID column in shots.csv."
            )

        if player_id_column is None:
            raise RuntimeError(
                "Could not find a player ID column in players.csv."
            )

        if name_column is None:
            raise RuntimeError(
                "Could not find a player-name column in players.csv."
            )

        player_lookup = (
            players[
                [
                    player_id_column,
                    name_column,
                ]
            ]
            .drop_duplicates(
                subset=player_id_column
            )
            .rename(
                columns={
                    player_id_column: "_player_id",
                    name_column: "player_name",
                }
            )
        )

        # Standardize IDs before merging.
        player_data["_player_id"] = (
            player_data[shot_id_column]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True,
            )
        )

        player_lookup["_player_id"] = (
            player_lookup["_player_id"]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True,
            )
        )

        player_data = player_data.merge(
            player_lookup,
            on="_player_id",
            how="left",
            validate="many_to_one",
        )

        missing_names = player_data["player_name"].isna().sum()

        if missing_names > 0:
            print(
                f"Warning: {missing_names} shots could not "
                "be matched to a player name."
            )

        player_data["player_name"] = (
            player_data["player_name"]
            .fillna("Unknown Player")
        )

    player_data["expected_fg"] = (
        random_forest_probabilities
    )

    player_data["shot_value"] = 2

    player_data.loc[
        player_data["shot_type"]
        .astype(str)
        .str.contains(
            "3PT",
            case=False,
            na=False,
        ),
        "shot_value",
    ] = 3

    player_data["actual_points"] = (
        player_data["shot_made"]
        * player_data["shot_value"]
    )

    player_data["expected_points"] = (
        player_data["expected_fg"]
        * player_data["shot_value"]
    )

    player_results = (
        player_data.groupby(
            "player_name",
            observed=True,
        )
        .agg(
            attempts=("shot_made", "size"),
            made_shots=("shot_made", "sum"),
            actual_fg=("shot_made", "mean"),
            expected_fg=("expected_fg", "mean"),
            actual_points=("actual_points", "sum"),
            expected_points=("expected_points", "sum"),
        )
        .reset_index()
    )

    player_results = player_results[
        player_results["attempts"] >= minimum_attempts
    ].copy()

    player_results["fg_over_expected"] = (
        player_results["actual_fg"]
        - player_results["expected_fg"]
    )

    player_results["fg_over_expected_pct"] = (
        player_results["fg_over_expected"]
        * 100
    )

    player_results["actual_pps"] = (
        player_results["actual_points"]
        / player_results["attempts"]
    )

    player_results["expected_pps"] = (
        player_results["expected_points"]
        / player_results["attempts"]
    )

    player_results["points_above_expected"] = (
        player_results["actual_points"]
        - player_results["expected_points"]
    )

    player_results = player_results.sort_values(
        by="fg_over_expected_pct",
        ascending=True,
    )

    colors = [
        "seagreen" if value >= 0 else "indianred"
        for value in player_results["fg_over_expected_pct"]
    ]

    figure, axis = plt.subplots(
        figsize=(10, 8)
    )

    axis.barh(
        player_results["player_name"],
        player_results["fg_over_expected_pct"],
        color=colors,
        alpha=0.9,
    )

    axis.axvline(
        x=0,
        color="black",
        linewidth=1,
    )

    axis.set_xlabel(
        "Field-goal percentage points above/below expectation"
    )

    axis.set_ylabel("Player")

    axis.set_title(
        "Player Shooting Over Expectation\n"
        f"Minimum {minimum_attempts} Attempts"
    )

    axis.grid(
        axis="x",
        alpha=0.3,
    )

    figure.tight_layout()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_path = (
        PROCESSED_DATA_DIR
        / "player_shooting_over_expectation.png"
    )

    figure.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("\nPlayer shooting over expectation:")

    print(
        player_results.sort_values(
            by="fg_over_expected",
            ascending=False,
        )[
            [
                "player_name",
                "attempts",
                "actual_fg",
                "expected_fg",
                "fg_over_expected",
                "actual_pps",
                "expected_pps",
                "points_above_expected",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print(
        f"\nSaved player shooting plot to {plot_path}"
    )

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
    save_feature_impact_plot(
        random_forest_model=models["Random Forest"],
        X_test=X_test,
        y_test=y_test,
    )
    save_feature_effects_plot(
        testing_data=testing_data,
        random_forest_probabilities=(
            model_probabilities["Random Forest"]
        ),
    )
    save_expected_points_by_zone_plot(
        testing_data=testing_data,
        random_forest_probabilities=(
            model_probabilities["Random Forest"]
        ),
    )
    save_player_shooting_over_expectation_plot(
        testing_data=testing_data,
        random_forest_probabilities=(
            model_probabilities["Random Forest"]
        ),
        minimum_attempts=50,
    )


if __name__ == "__main__":
    main()