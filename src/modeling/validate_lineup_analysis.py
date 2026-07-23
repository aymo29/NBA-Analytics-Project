"""Chronologically validate Phase 4 lineup prediction methods.

Every estimate is trained on the earlier game block. The later game block is
used only to measure future performance, preventing leakage from full-season
lineup results or full-season Ridge APM coefficients.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


MODELING_DIR = Path(__file__).resolve().parent
SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

for directory in (MODELING_DIR, SRC_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from build_lineup_analysis import (
    DEFAULT_LINEUP_PLAYERS_PATH,
    DEFAULT_LINEUP_STINTS_PATH,
    DEFAULT_PLAYERS_PATH,
    DEFAULT_RANKING_MIN_POSSESSIONS,
    DEFAULT_SHRINKAGE_K,
    DEFAULT_TEAMS_PATH,
    PROCESSED_DATA_DIR,
    add_sample_size_categories,
    add_team_comparisons,
    apply_empirical_bayes_shrinkage,
    aggregate_lineups,
    build_stint_lineup_identities,
    calculate_team_baselines,
    load_inputs,
    require_columns,
)
from build_ridge_adjusted_plus_minus import (
    MINIMUM_POSSESSIONS as RIDGE_MINIMUM_POSSESSIONS,
    build_design_matrix,
    cross_validate_alpha,
    fit_final_model,
)


DEFAULT_GAMES_PATH = PROJECT_ROOT / "data" / "raw" / "games.csv"
DEFAULT_PREDICTIONS_PATH = (
    PROCESSED_DATA_DIR / "lineup_validation_predictions.csv"
)
DEFAULT_METRICS_PATH = (
    PROCESSED_DATA_DIR / "lineup_validation_metrics.csv"
)

DEFAULT_TRAIN_FRACTION = 0.80
FUTURE_RELIABILITY_POSSESSIONS = 25.0

METHOD_COLUMNS = {
    "raw_lineup_net_rating": "prediction_raw_net_rating",
    "raw_100_plus_only": "prediction_raw_100_plus",
    "team_shrunk_net_rating": "prediction_team_shrunk",
    "player_impact_projection": "prediction_player_impact",
    "blended_projection": "prediction_blended",
}

CORE_METHOD_COLUMNS = {
    method: column
    for method, column in METHOD_COLUMNS.items()
    if method != "raw_100_plus_only"
}
MINIMUM_COMMON_COMPARISON_LINEUPS = 10


def load_games(games_path: Path = DEFAULT_GAMES_PATH) -> pd.DataFrame:
    """Load the game dates required for a chronological split."""
    games = pd.read_csv(games_path, dtype={"game_id": str})
    require_columns(
        games,
        {"game_id", "game_date", "home_team_id", "away_team_id"},
        games_path.name,
    )
    games = games.copy()
    games["game_id"] = games["game_id"].astype(str).str.zfill(10)
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise")

    duplicate_games = games.duplicated("game_id", keep=False)
    if duplicate_games.any():
        raise ValueError("games.csv contains duplicate game IDs.")

    return games


def split_games_chronologically(
    games: pd.DataFrame,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole game dates so a calendar date never crosses the boundary."""
    if not 0.50 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be at least 0.50 and below 1.0.")

    ordered_games = (
        games[["game_id", "game_date"]]
        .drop_duplicates("game_id")
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    if len(ordered_games) < 10:
        raise ValueError("At least 10 games are required for validation.")

    target_position = int(len(ordered_games) * train_fraction)
    target_position = min(max(target_position, 1), len(ordered_games) - 1)
    testing_start_date = ordered_games.iloc[target_position]["game_date"]

    training_games = ordered_games[
        ordered_games["game_date"] < testing_start_date
    ].copy()
    testing_games = ordered_games[
        ordered_games["game_date"] >= testing_start_date
    ].copy()

    if training_games.empty or testing_games.empty:
        raise ValueError("Chronological split produced an empty game block.")
    if training_games["game_date"].max() >= testing_games["game_date"].min():
        raise RuntimeError("Training and testing dates overlap.")

    return training_games, testing_games


def subset_stint_data(
    lineup_stints: pd.DataFrame,
    lineup_players: pd.DataFrame,
    game_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return stints and memberships for exactly one game block."""
    stints = lineup_stints[
        lineup_stints["game_id"].isin(game_ids)
    ].copy()
    stint_ids = set(stints["stint_id"].astype(int))
    memberships = lineup_players[
        lineup_players["stint_id"].isin(stint_ids)
    ].copy()

    if stints.empty or memberships.empty:
        raise ValueError("A chronological game block contains no lineup data.")

    return stints, memberships


def fit_training_player_impacts(
    training_stints: pd.DataFrame,
    training_memberships: pd.DataFrame,
    training_games: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    """Refit the Phase 3 Ridge model using training games only."""
    datasets = {
        "lineup_stints": training_stints,
        "lineup_stint_players": training_memberships,
        "games": training_games,
        "players": players,
        "teams": teams,
    }

    (
        model_frame,
        design_matrix,
        target,
        sample_weights,
        player_columns,
        feature_columns,
    ) = build_design_matrix(datasets)

    best_alpha, cross_validation_results, _ = cross_validate_alpha(
        model_frame,
        design_matrix,
        target,
        sample_weights,
    )
    model = fit_final_model(
        design_matrix,
        target,
        sample_weights,
        best_alpha,
    )

    player_column_indices = [
        feature_columns.index(column) for column in player_columns
    ]
    coefficients = pd.DataFrame(
        {
            "player_id": [
                int(column.replace("player_", ""))
                for column in player_columns
            ],
            "ridge_apm": model.coef_[player_column_indices],
        }
    )

    exposure = (
        training_memberships.merge(
            training_stints[
                [
                    "stint_id",
                    "team_id",
                    "estimated_possessions",
                ]
            ],
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
        .groupby(["team_id", "player_id"], as_index=False)
        .agg(
            modeling_possessions=("estimated_possessions", "sum"),
            modeling_stints=("stint_id", "nunique"),
        )
    )
    player_impacts = exposure.merge(
        coefficients,
        on="player_id",
        how="left",
        validate="many_to_one",
    )
    if player_impacts["ridge_apm"].isna().any():
        raise RuntimeError("Training Ridge model missed an exposed player.")

    player_impacts["meets_threshold"] = (
        player_impacts["modeling_possessions"]
        >= RIDGE_MINIMUM_POSSESSIONS
    )
    player_impacts["ridge_alpha"] = best_alpha

    return player_impacts, best_alpha, cross_validation_results


def build_test_lineup_impact_components(
    testing_stints: pd.DataFrame,
    testing_memberships: pd.DataFrame,
    players: pd.DataFrame,
    training_player_impacts: pd.DataFrame,
) -> pd.DataFrame:
    """Sum training-only player effects for every future lineup possible."""
    identities = build_stint_lineup_identities(
        testing_stints,
        testing_memberships,
        players,
    )
    membership = (
        testing_memberships[["stint_id", "team_id", "player_id"]]
        .merge(
            identities[["stint_id", "lineup_key"]],
            on="stint_id",
            how="left",
            validate="many_to_one",
        )
        .drop_duplicates(["team_id", "lineup_key", "player_id"])
        .merge(
            training_player_impacts[
                [
                    "team_id",
                    "player_id",
                    "ridge_apm",
                    "meets_threshold",
                ]
            ],
            on=["team_id", "player_id"],
            how="left",
            validate="many_to_one",
        )
    )

    impact_components = (
        membership.groupby(
            ["team_id", "lineup_key"],
            as_index=False,
            sort=True,
        )
        .agg(
            lineup_player_impact=(
                "ridge_apm",
                lambda values: values.sum(min_count=5),
            ),
            training_player_impacts_available=("ridge_apm", "count"),
            qualified_training_player_impacts=(
                "meets_threshold",
                lambda values: int(values.eq(True).sum()),
            ),
            future_lineup_players=("player_id", "nunique"),
        )
    )
    impact_components["all_training_player_impacts_available"] = (
        impact_components["training_player_impacts_available"] == 5
    )
    impact_components["all_training_player_impacts_qualified"] = (
        impact_components["qualified_training_player_impacts"] == 5
    )
    return impact_components


def build_future_predictions(
    training_stints: pd.DataFrame,
    training_memberships: pd.DataFrame,
    testing_stints: pd.DataFrame,
    testing_memberships: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
    training_player_impacts: pd.DataFrame,
) -> pd.DataFrame:
    """Build five training-only predictions for later lineup performance."""
    training_lineups = aggregate_lineups(
        training_stints,
        training_memberships,
        players,
        teams,
    )
    training_baselines = calculate_team_baselines(training_stints, teams)
    training_lineups = add_team_comparisons(
        training_lineups,
        training_baselines,
    )
    training_lineups = add_sample_size_categories(training_lineups)
    training_lineups = apply_empirical_bayes_shrinkage(training_lineups)

    testing_lineups = aggregate_lineups(
        testing_stints,
        testing_memberships,
        players,
        teams,
    )

    training_columns = [
        "team_id",
        "lineup_key",
        "games_played",
        "stints_played",
        "possessions",
        "net_rating",
        "shrunk_net_rating",
        "sample_size_category",
    ]
    training_estimates = training_lineups[training_columns].rename(
        columns={
            "games_played": "training_games_played",
            "stints_played": "training_stints_played",
            "possessions": "training_possessions",
            "net_rating": "prediction_raw_net_rating",
            "shrunk_net_rating": "training_shrunk_net_rating",
            "sample_size_category": "training_sample_size_category",
        }
    )

    future_columns = [
        "team_id",
        "team",
        "team_name",
        "lineup_key",
        "player_names",
        "games_played",
        "stints_played",
        "possessions",
        "net_rating",
        "raw_plus_minus",
    ]
    predictions = testing_lineups[future_columns].rename(
        columns={
            "games_played": "future_games_played",
            "stints_played": "future_stints_played",
            "possessions": "future_possessions",
            "net_rating": "future_net_rating",
            "raw_plus_minus": "future_raw_plus_minus",
        }
    )
    predictions = predictions.merge(
        training_estimates,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )

    baseline_columns = [
        "team_id",
        "team_net_rating",
        "team_offensive_rating",
        "team_defensive_rating",
    ]
    predictions = predictions.merge(
        training_baselines[baseline_columns].rename(
            columns={
                "team_net_rating": "training_team_net_rating",
                "team_offensive_rating": "training_team_offensive_rating",
                "team_defensive_rating": "training_team_defensive_rating",
            }
        ),
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    predictions["lineup_seen_in_training"] = predictions[
        "training_stints_played"
    ].notna()
    for column in [
        "training_games_played",
        "training_stints_played",
        "training_possessions",
    ]:
        predictions[column] = predictions[column].fillna(0)

    predictions["prediction_raw_100_plus"] = predictions[
        "prediction_raw_net_rating"
    ].where(
        predictions["training_possessions"]
        >= DEFAULT_RANKING_MIN_POSSESSIONS
    )
    predictions["prediction_team_shrunk"] = predictions[
        "training_shrunk_net_rating"
    ].fillna(predictions["training_team_net_rating"])

    impact_components = build_test_lineup_impact_components(
        testing_stints,
        testing_memberships,
        players,
        training_player_impacts,
    )
    predictions = predictions.merge(
        impact_components,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )
    predictions["prediction_player_impact"] = (
        predictions["training_team_net_rating"]
        + predictions["lineup_player_impact"]
    )
    predictions["projection_history_weight"] = predictions[
        "training_possessions"
    ].div(predictions["training_possessions"] + DEFAULT_SHRINKAGE_K)
    predictions["prediction_blended"] = (
        predictions["projection_history_weight"]
        * predictions["prediction_team_shrunk"]
        + (1.0 - predictions["projection_history_weight"])
        * predictions["prediction_player_impact"]
    )

    round_columns = [
        "prediction_raw_net_rating",
        "prediction_raw_100_plus",
        "training_shrunk_net_rating",
        "training_team_net_rating",
        "training_team_offensive_rating",
        "training_team_defensive_rating",
        "lineup_player_impact",
        "prediction_team_shrunk",
        "prediction_player_impact",
        "prediction_blended",
        "future_net_rating",
    ]
    predictions[round_columns] = predictions[round_columns].round(3)
    predictions["projection_history_weight"] = predictions[
        "projection_history_weight"
    ].round(4)

    return predictions.sort_values(
        ["team", "future_possessions", "lineup_key"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _metric_row(
    predictions: pd.DataFrame,
    method: str,
    prediction_column: str,
    evaluation_scope: str,
    base_mask: pd.Series,
    denominator: int,
) -> dict[str, object]:
    valid = (
        base_mask
        & predictions["future_net_rating"].notna()
        & predictions[prediction_column].notna()
        & (predictions["future_possessions"] > 0)
    )
    sample = predictions[valid]

    if sample.empty:
        return {
            "method": method,
            "evaluation_scope": evaluation_scope,
            "lineups": 0,
            "coverage": 0.0,
            "future_possessions": 0.0,
            "mae": np.nan,
            "rmse": np.nan,
            "weighted_mae": np.nan,
            "weighted_rmse": np.nan,
            "correlation": np.nan,
            "ranking_stability": np.nan,
        }

    actual = sample["future_net_rating"].to_numpy(dtype=float)
    predicted = sample[prediction_column].to_numpy(dtype=float)
    weights = sample["future_possessions"].to_numpy(dtype=float)
    errors = predicted - actual

    correlation = np.nan
    ranking_stability = np.nan
    if len(sample) >= 2 and np.std(actual) > 0 and np.std(predicted) > 0:
        correlation = float(np.corrcoef(predicted, actual)[0, 1])
        ranking_stability = float(
            pd.Series(predicted).rank().corr(pd.Series(actual).rank())
        )

    return {
        "method": method,
        "evaluation_scope": evaluation_scope,
        "lineups": int(len(sample)),
        "coverage": float(len(sample) / denominator) if denominator else 0.0,
        "future_possessions": float(weights.sum()),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "weighted_mae": float(np.average(np.abs(errors), weights=weights)),
        "weighted_rmse": float(
            np.sqrt(np.average(errors**2, weights=weights))
        ),
        "correlation": correlation,
        "ranking_stability": ranking_stability,
    }


def calculate_validation_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate error, correlation, coverage, and ranking stability."""
    require_columns(
        predictions,
        {
            "future_net_rating",
            "future_possessions",
            *METHOD_COLUMNS.values(),
        },
        "lineup validation predictions",
    )

    all_future = (
        predictions["future_net_rating"].notna()
        & (predictions["future_possessions"] > 0)
    )
    reliable_future = (
        all_future
        & (
            predictions["future_possessions"]
            >= FUTURE_RELIABILITY_POSSESSIONS
        )
    )
    core_methods_available = predictions[
        list(CORE_METHOD_COLUMNS.values())
    ].notna().all(axis=1)

    scopes = [
        ("available_all", all_future, False, METHOD_COLUMNS),
        (
            "available_future_25_plus",
            reliable_future,
            False,
            METHOD_COLUMNS,
        ),
        (
            "common_modeling_all",
            all_future & core_methods_available,
            True,
            CORE_METHOD_COLUMNS,
        ),
        (
            "common_modeling_future_25_plus",
            reliable_future & core_methods_available,
            True,
            CORE_METHOD_COLUMNS,
        ),
    ]

    rows = []
    for scope_name, scope_mask, is_common, scope_methods in scopes:
        denominator_mask = (
            (all_future if "25_plus" not in scope_name else reliable_future)
        )
        denominator = int(denominator_mask.sum())

        for method, prediction_column in scope_methods.items():
            method_mask = scope_mask
            if not is_common:
                method_mask = scope_mask & predictions[prediction_column].notna()
            rows.append(
                _metric_row(
                    predictions,
                    method,
                    prediction_column,
                    scope_name,
                    method_mask,
                    denominator,
                )
            )

    metrics = pd.DataFrame(rows)
    numeric_columns = [
        "coverage",
        "future_possessions",
        "mae",
        "rmse",
        "weighted_mae",
        "weighted_rmse",
        "correlation",
        "ranking_stability",
    ]
    metrics[numeric_columns] = metrics[numeric_columns].round(4)
    return metrics


def print_validation_summary(
    training_games: pd.DataFrame,
    testing_games: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    ridge_alpha: float,
) -> None:
    """Print the split, coverage, and fair common-sample comparison."""
    print("\nPhase 4 chronological validation")
    print(
        f"Training games: {len(training_games):,} "
        f"({training_games['game_date'].min().date()} to "
        f"{training_games['game_date'].max().date()})"
    )
    print(
        f"Testing games: {len(testing_games):,} "
        f"({testing_games['game_date'].min().date()} to "
        f"{testing_games['game_date'].max().date()})"
    )
    print(f"Training-only Ridge alpha: {ridge_alpha:g}")
    print(f"Future lineups: {len(predictions):,}")
    print(
        "Future lineups seen during training: "
        f"{int(predictions['lineup_seen_in_training'].sum()):,}"
    )
    print(
        "Future lineups with all player impacts available: "
        f"{int(predictions['all_training_player_impacts_available'].sum()):,}"
    )

    print("\nMethod-specific coverage and error")
    available = metrics[metrics["evaluation_scope"] == "available_all"]
    print(
        available[
            [
                "method",
                "lineups",
                "coverage",
                "weighted_mae",
                "weighted_rmse",
                "correlation",
                "ranking_stability",
            ]
        ].to_string(index=False)
    )

    preferred_scope = "common_modeling_future_25_plus"
    comparison = metrics[
        metrics["evaluation_scope"] == preferred_scope
    ]
    if comparison["lineups"].max() < MINIMUM_COMMON_COMPARISON_LINEUPS:
        preferred_scope = "common_modeling_all"
        comparison = metrics[
            metrics["evaluation_scope"] == preferred_scope
        ]

    print(f"\nFair comparison scope: {preferred_scope}")
    print(
        comparison[
            [
                "method",
                "lineups",
                "weighted_mae",
                "weighted_rmse",
                "correlation",
                "ranking_stability",
            ]
        ]
        .sort_values("weighted_rmse")
        .to_string(index=False)
    )

    eligible_winners = comparison.dropna(subset=["weighted_rmse"])
    if not eligible_winners.empty:
        winner = eligible_winners.sort_values("weighted_rmse").iloc[0]
        print(
            "\nLowest future possession-weighted RMSE: "
            f"{winner['method']} ({winner['weighted_rmse']:.4f})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chronologically validate Phase 4 lineup predictions."
    )
    parser.add_argument(
        "--lineup-stints", type=Path, default=DEFAULT_LINEUP_STINTS_PATH
    )
    parser.add_argument(
        "--lineup-players", type=Path, default=DEFAULT_LINEUP_PLAYERS_PATH
    )
    parser.add_argument("--players", type=Path, default=DEFAULT_PLAYERS_PATH)
    parser.add_argument("--teams", type=Path, default=DEFAULT_TEAMS_PATH)
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_PATH)
    parser.add_argument(
        "--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION
    )
    parser.add_argument(
        "--output-predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--output-metrics",
        type=Path,
        default=DEFAULT_METRICS_PATH,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lineup_stints, lineup_players, players, teams = load_inputs(
        lineup_stints_path=args.lineup_stints,
        lineup_players_path=args.lineup_players,
        players_path=args.players,
        teams_path=args.teams,
    )
    if teams is None:
        raise ValueError("teams.csv is required for chronological validation.")
    games = load_games(args.games)
    training_game_index, testing_game_index = split_games_chronologically(
        games,
        train_fraction=args.train_fraction,
    )
    training_game_ids = set(training_game_index["game_id"])
    testing_game_ids = set(testing_game_index["game_id"])

    training_stints, training_memberships = subset_stint_data(
        lineup_stints,
        lineup_players,
        training_game_ids,
    )
    testing_stints, testing_memberships = subset_stint_data(
        lineup_stints,
        lineup_players,
        testing_game_ids,
    )

    training_games = games[games["game_id"].isin(training_game_ids)].copy()
    training_player_impacts, ridge_alpha, _ = fit_training_player_impacts(
        training_stints,
        training_memberships,
        training_games,
        players,
        teams,
    )
    predictions = build_future_predictions(
        training_stints,
        training_memberships,
        testing_stints,
        testing_memberships,
        players,
        teams,
        training_player_impacts,
    )
    metrics = calculate_validation_metrics(predictions)

    args.output_predictions.parent.mkdir(parents=True, exist_ok=True)
    args.output_metrics.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_predictions, index=False)
    metrics.to_csv(args.output_metrics, index=False)

    print_validation_summary(
        training_game_index,
        testing_game_index,
        predictions,
        metrics,
        ridge_alpha,
    )
    print(f"\nSaved predictions: {args.output_predictions}")
    print(f"Saved metrics: {args.output_metrics}")


if __name__ == "__main__":
    main()
