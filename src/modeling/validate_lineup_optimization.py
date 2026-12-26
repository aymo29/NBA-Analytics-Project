"""Chronologically validate Phase 5 lineup optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.build_lineup_analysis import (
    add_sample_size_categories,
    add_team_comparisons,
    aggregate_lineups,
    apply_empirical_bayes_shrinkage,
    calculate_team_baselines,
    load_inputs as load_lineup_inputs,
)
from src.modeling.build_lineup_candidates import (
    generate_candidates,
)
from src.modeling.build_lineup_context import (
    build_lineup_identities as build_context_identities,
    build_teammate_pair_metrics,
)
from src.modeling.build_lineup_evidence import (
    build_candidate_evidence,
    build_pair_evidence,
)
from src.modeling.build_optimization_features import (
    build_features,
)
from src.modeling.optimize_lineups import (
    SCENARIOS,
    score_scenarios,
)
from src.modeling.validate_lineup_analysis import (
    DEFAULT_TRAIN_FRACTION,
    fit_training_player_impacts,
    load_games,
    split_games_chronologically,
    subset_stint_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAINING_SCORES_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_training_scores.csv"
)
PREDICTIONS_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_validation_predictions.csv"
)
METRICS_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_validation_metrics.csv"
)

FUTURE_RELIABILITY_POSSESSIONS = 25.0

METHOD_COLUMNS = {
    "base_scenario_score": "weighted_z_score",
    "evidence_adjusted_score": (
        "evidence_adjusted_score"
    ),
}


def normalize_game_ids(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = frame.copy()

    frame["game_id"] = (
        frame["game_id"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(10)
    )

    return frame


def safe_rating(
    points: pd.Series,
    possessions: pd.Series,
) -> pd.Series:
    return (
        100.0
        * points
        / possessions.replace(0, np.nan)
    )


def weighted_correlation(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> float:
    if len(x) < 2:
        return np.nan

    if (
        np.std(x) <= 0
        or np.std(y) <= 0
        or weights.sum() <= 0
    ):
        return np.nan

    mean_x = np.average(x, weights=weights)
    mean_y = np.average(y, weights=weights)

    covariance = np.average(
        (x - mean_x) * (y - mean_y),
        weights=weights,
    )

    variance_x = np.average(
        (x - mean_x) ** 2,
        weights=weights,
    )

    variance_y = np.average(
        (y - mean_y) ** 2,
        weights=weights,
    )

    denominator = np.sqrt(
        variance_x * variance_y
    )

    if denominator <= 0:
        return np.nan

    return float(covariance / denominator)


def build_training_impact_metrics(
    training_stints: pd.DataFrame,
    training_memberships: pd.DataFrame,
    training_ridge_impacts: pd.DataFrame,
) -> pd.DataFrame:
    stint_columns = [
        "stint_id",
        "team_id",
        "estimated_possessions",
        "points_for",
        "points_against",
    ]

    on_court = (
        training_memberships[
            ["stint_id", "team_id", "player_id"]
        ]
        .merge(
            training_stints[stint_columns],
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            on_possessions=(
                "estimated_possessions",
                "sum",
            ),
            on_points_for=("points_for", "sum"),
            on_points_against=(
                "points_against",
                "sum",
            ),
        )
    )

    team_totals = (
        training_stints.groupby(
            "team_id",
            as_index=False,
        )
        .agg(
            team_possessions=(
                "estimated_possessions",
                "sum",
            ),
            team_points_for=(
                "points_for",
                "sum",
            ),
            team_points_against=(
                "points_against",
                "sum",
            ),
        )
    )

    impact = on_court.merge(
        team_totals,
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    impact["off_possessions"] = (
        impact["team_possessions"]
        - impact["on_possessions"]
    )

    impact["off_points_for"] = (
        impact["team_points_for"]
        - impact["on_points_for"]
    )

    impact["off_points_against"] = (
        impact["team_points_against"]
        - impact["on_points_against"]
    )

    impact["on_offensive_rating"] = safe_rating(
        impact["on_points_for"],
        impact["on_possessions"],
    )

    impact["on_defensive_rating"] = safe_rating(
        impact["on_points_against"],
        impact["on_possessions"],
    )

    impact["off_offensive_rating"] = safe_rating(
        impact["off_points_for"],
        impact["off_possessions"],
    )

    impact["off_defensive_rating"] = safe_rating(
        impact["off_points_against"],
        impact["off_possessions"],
    )

    impact["on_offensive_rating_swing"] = (
        impact["on_offensive_rating"]
        - impact["off_offensive_rating"]
    )

    impact["on_defensive_rating_swing"] = (
        impact["off_defensive_rating"]
        - impact["on_defensive_rating"]
    )

    impact["on_net_rating"] = (
        impact["on_offensive_rating"]
        - impact["on_defensive_rating"]
    )

    impact["off_net_rating"] = (
        impact["off_offensive_rating"]
        - impact["off_defensive_rating"]
    )

    impact["on_off_net_rating_swing"] = (
        impact["on_net_rating"]
        - impact["off_net_rating"]
    )

    ridge_columns = [
        "team_id",
        "player_id",
        "ridge_apm",
        "meets_threshold",
    ]

    impact = impact.merge(
        training_ridge_impacts[ridge_columns],
        on=["team_id", "player_id"],
        how="left",
        validate="one_to_one",
    )

    impact["possessions"] = (
        impact["on_possessions"]
    )

    impact["sign_consistency"] = 1.0

    swing_columns = [
        "on_offensive_rating_swing",
        "on_defensive_rating_swing",
        "on_off_net_rating_swing",
    ]

    impact[swing_columns] = (
        impact[swing_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    return impact[
        [
            "team_id",
            "player_id",
            "possessions",
            "on_offensive_rating_swing",
            "on_defensive_rating_swing",
            "on_off_net_rating_swing",
            "ridge_apm",
            "sign_consistency",
            "meets_threshold",
        ]
    ]


def load_training_feature_inputs(
    training_game_ids: set[str],
    players: pd.DataFrame,
    teams: pd.DataFrame,
    training_impact_metrics: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    boxscores = normalize_game_ids(
        pd.read_csv(
            RAW_DIR / "player_game_boxscores.csv"
        )
    )

    game_teams = normalize_game_ids(
        pd.read_csv(
            RAW_DIR / "game_teams.csv"
        )
    )

    shots = normalize_game_ids(
        pd.read_csv(RAW_DIR / "shots.csv")
    )

    expected_values = normalize_game_ids(
        pd.read_csv(
            RAW_DIR / "shot_expected_values.csv"
        )
    )

    boxscores = boxscores[
        boxscores["game_id"].isin(
            training_game_ids
        )
    ].copy()

    game_teams = game_teams[
        game_teams["game_id"].isin(
            training_game_ids
        )
    ].copy()

    shots = shots[
        shots["game_id"].isin(
            training_game_ids
        )
    ].copy()

    return {
        "boxscores": boxscores,
        "game_teams": game_teams,
        "players": players,
        "teams": teams,
        "shots": shots,
        "shot_expected_values": expected_values,
        "player_impact": training_impact_metrics,
    }


def build_training_history(
    training_stints: pd.DataFrame,
    training_memberships: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = aggregate_lineups(
        training_stints,
        training_memberships,
        players,
        teams,
    )

    baselines = calculate_team_baselines(
        training_stints,
        teams,
    )

    history = add_team_comparisons(
        history,
        baselines,
    )

    history = add_sample_size_categories(
        history
    )

    history = apply_empirical_bayes_shrinkage(
        history
    )

    return history, baselines


def add_training_history(
    candidates: pd.DataFrame,
    history: pd.DataFrame,
    baselines: pd.DataFrame,
) -> pd.DataFrame:
    baseline_columns = [
        "team_id",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    ]

    candidates = candidates.merge(
        baselines[baseline_columns],
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    candidates[
        "player_impact_projected_net_rating"
    ] = (
        candidates["team_net_rating"]
        + candidates["lineup_ridge_apm"]
    )

    history_columns = [
        "team_id",
        "lineup_key",
        "games_played",
        "stints_played",
        "minutes",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "sample_size_category",
        "shrinkage_weight",
        "shrunk_net_rating",
        "shrunk_net_rating_vs_team",
    ]

    training_history = history[
        history_columns
    ].rename(
        columns={
            "games_played": (
                "historical_games_played"
            ),
            "stints_played": (
                "historical_stints_played"
            ),
            "minutes": "historical_minutes",
            "possessions": (
                "historical_possessions"
            ),
            "offensive_rating": (
                "historical_offensive_rating"
            ),
            "defensive_rating": (
                "historical_defensive_rating"
            ),
            "net_rating": (
                "historical_net_rating"
            ),
            "sample_size_category": (
                "historical_sample_size_category"
            ),
            "shrinkage_weight": (
                "historical_shrinkage_weight"
            ),
            "shrunk_net_rating": (
                "historical_production_rating"
            ),
            "shrunk_net_rating_vs_team": (
                "historical_production_rating_vs_team"
            ),
        }
    )

    candidates = candidates.merge(
        training_history,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
        indicator="_training_history_merge",
    )

    candidates["historically_observed"] = (
        candidates[
            "_training_history_merge"
        ].eq("both")
    )

    candidates = candidates.drop(
        columns="_training_history_merge"
    )

    zero_columns = [
        "historical_games_played",
        "historical_stints_played",
        "historical_minutes",
        "historical_possessions",
        "historical_shrinkage_weight",
    ]

    candidates[zero_columns] = (
        candidates[zero_columns].fillna(0.0)
    )

    candidates[
        "historical_sample_size_category"
    ] = (
        candidates[
            "historical_sample_size_category"
        ]
        .fillna("Unobserved")
    )

    return candidates


def build_training_candidates(
    training_features: pd.DataFrame,
    training_stints: pd.DataFrame,
    training_memberships: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    available = training_features[
        training_features[
            "is_eligible_for_optimization"
        ]
        & training_features["is_available"]
    ].copy()

    candidates = generate_candidates(available)

    history, baselines = build_training_history(
        training_stints,
        training_memberships,
        players,
        teams,
    )

    candidates = add_training_history(
        candidates,
        history,
        baselines,
    )

    _, context_membership = (
        build_context_identities(
            training_memberships,
            players,
        )
    )

    pair_metrics = build_teammate_pair_metrics(
        training_stints,
        context_membership,
        players,
        teams,
    )

    pair_evidence = build_pair_evidence(
        pair_metrics,
        candidates,
    )

    candidate_evidence = (
        build_candidate_evidence(
            candidates,
            pair_evidence,
        )
    )

    evidence_columns = [
        "team_id",
        "lineup_key",
        "historical_lineup_evidence",
        "historical_evidence_reliability",
        "pair_chemistry_score",
        "pair_evidence_reliability",
        "pair_coverage",
        "reliable_pair_count",
        "established_pair_count",
    ]

    candidates = candidates.merge(
        candidate_evidence[evidence_columns],
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )

    candidates[
        "historical_reliability_adjusted_evidence"
    ] = (
        candidates[
            "historical_lineup_evidence"
        ]
        * candidates[
            "historical_evidence_reliability"
        ]
    )

    required_evidence = [
        "historical_reliability_adjusted_evidence",
        "pair_chemistry_score",
        "pair_evidence_reliability",
    ]

    if candidates[
        required_evidence
    ].isna().any().any():
        raise ValueError(
            "Training candidates are missing evidence: " + str(candidates[required_evidence].isna().sum().to_dict())
        )

    return candidates


def build_future_lineups(
    testing_stints: pd.DataFrame,
    testing_memberships: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    future = aggregate_lineups(
        testing_stints,
        testing_memberships,
        players,
        teams,
    )

    future_baselines = calculate_team_baselines(
        testing_stints,
        teams,
    )

    future = future.merge(
        future_baselines[
            ["team_id", "team_net_rating"]
        ].rename(
            columns={
                "team_net_rating": (
                    "future_team_net_rating"
                )
            }
        ),
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    future = future.rename(
        columns={
            "team": "team_abbreviation",
            "player_names": (
                "future_player_names"
            ),
            "games_played": (
                "future_games_played"
            ),
            "stints_played": (
                "future_stints_played"
            ),
            "possessions": (
                "future_possessions"
            ),
            "net_rating": "future_net_rating",
        }
    )

    future[
        "future_net_rating_vs_team"
    ] = (
        future["future_net_rating"]
        - future["future_team_net_rating"]
    )

    return future


def build_validation_predictions(
    future_lineups: pd.DataFrame,
    scored_candidates: pd.DataFrame,
) -> pd.DataFrame:
    future_frames = []

    for scenario in SCENARIOS:
        frame = future_lineups.copy()
        frame["scenario"] = scenario
        future_frames.append(frame)

    future_long = pd.concat(
        future_frames,
        ignore_index=True,
    )

    valid_scores = scored_candidates[
        scored_candidates[
            "meets_scenario_constraints"
        ]
    ].copy()

    score_columns = [
        "team_id",
        "lineup_key",
        "scenario",
        "player_names",
        "scenario_rank",
        "lineup_score",
        "weighted_z_score",
        "evidence_adjusted_score",
        "historical_evidence_z",
        "pair_chemistry_z",
        "historical_reliability_adjusted_evidence",
        "pair_chemistry_score",
        "pair_evidence_reliability",
        "historically_observed",
        "historical_possessions",
    ]

    predictions = future_long.merge(
        valid_scores[score_columns],
        on=["team_id", "lineup_key", "scenario"],
        how="left",
        validate="one_to_one",
    )

    predictions[
        "training_score_available"
    ] = predictions[
        "evidence_adjusted_score"
    ].notna()

    return predictions


def metric_row(
    sample: pd.DataFrame,
    denominator: int,
    method: str,
    score_column: str,
    scope: str,
    team: str,
    scenario: str,
) -> dict:
    valid = sample[
        sample[score_column].notna()
        & sample["future_net_rating_vs_team"]
        .notna()
        & sample["future_possessions"].gt(0)
    ].copy()

    if valid.empty:
        return {
            "team_abbreviation": team,
            "scenario": scenario,
            "method": method,
            "evaluation_scope": scope,
            "lineups": 0,
            "coverage": 0.0,
            "future_possessions": 0.0,
            "correlation": np.nan,
            "weighted_correlation": np.nan,
            "ranking_stability": np.nan,
        }

    predicted = valid[
        score_column
    ].to_numpy(dtype=float)

    actual = valid[
        "future_net_rating_vs_team"
    ].to_numpy(dtype=float)

    weights = valid[
        "future_possessions"
    ].to_numpy(dtype=float)

    correlation = np.nan
    ranking_stability = np.nan

    if (
        len(valid) >= 2
        and np.std(predicted) > 0
        and np.std(actual) > 0
    ):
        correlation = float(
            np.corrcoef(
                predicted,
                actual,
            )[0, 1]
        )

        ranking_stability = float(
            pd.Series(predicted)
            .rank()
            .corr(
                pd.Series(actual).rank()
            )
        )

    return {
        "team_abbreviation": team,
        "scenario": scenario,
        "method": method,
        "evaluation_scope": scope,
        "lineups": int(len(valid)),
        "coverage": (
            float(len(valid) / denominator)
            if denominator
            else 0.0
        ),
        "future_possessions": float(
            weights.sum()
        ),
        "correlation": correlation,
        "weighted_correlation": (
            weighted_correlation(
                predicted,
                actual,
                weights,
            )
        ),
        "ranking_stability": (
            ranking_stability
        ),
    }


def calculate_metrics(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    grouping_options = [
        ("ALL", "ALL", predictions)
    ]

    for scenario, group in predictions.groupby(
        "scenario"
    ):
        grouping_options.append(
            ("ALL", scenario, group)
        )

    for (
        team,
        scenario,
    ), group in predictions.groupby(
        ["team_abbreviation", "scenario"]
    ):
        grouping_options.append(
            (team, scenario, group)
        )

    for team, scenario, group in grouping_options:
        scopes = {
            "future_all": group[
                group["future_possessions"].gt(0)
            ],
            "future_25_plus": group[
                group["future_possessions"].ge(
                    FUTURE_RELIABILITY_POSSESSIONS
                )
            ],
        }

        for scope, scoped in scopes.items():
            denominator = len(scoped)

            for method, score_column in (
                METHOD_COLUMNS.items()
            ):
                rows.append(
                    metric_row(
                        scoped,
                        denominator,
                        method,
                        score_column,
                        scope,
                        team,
                        scenario,
                    )
                )

    metrics = pd.DataFrame(rows)

    numeric_columns = [
        "coverage",
        "future_possessions",
        "correlation",
        "weighted_correlation",
        "ranking_stability",
    ]

    metrics[numeric_columns] = (
        metrics[numeric_columns].round(4)
    )

    return metrics


def print_summary(
    training_games: pd.DataFrame,
    testing_games: pd.DataFrame,
    training_features: pd.DataFrame,
    training_candidates: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    ridge_alpha: float,
) -> None:
    print("\nPhase 5 chronological validation")
    print("=" * 70)

    print(
        f"Training games: {len(training_games)} "
        f"({training_games['game_date'].min().date()} "
        f"to "
        f"{training_games['game_date'].max().date()})"
    )

    print(
        f"Testing games: {len(testing_games)} "
        f"({testing_games['game_date'].min().date()} "
        f"to "
        f"{testing_games['game_date'].max().date()})"
    )

    print(f"Training-only Ridge alpha: {ridge_alpha:g}")

    eligible_counts = (
        training_features[
            training_features[
                "is_eligible_for_optimization"
            ]
            & training_features["is_available"]
        ]
        .groupby("team_abbreviation")
        .size()
    )

    print("\nTraining-eligible players:")
    print(eligible_counts.to_string())

    print(
        f"\nTraining candidates: "
        f"{len(training_candidates)}"
    )

    print(
        f"Future lineup-scenario rows: "
        f"{len(predictions)}"
    )

    coverage = (
        predictions.groupby(
            ["team_abbreviation", "scenario"]
        )["training_score_available"]
        .mean()
        .unstack()
        .round(4)
    )

    print("\nFuture score coverage:")
    print(coverage.to_string())

    overall = metrics[
        metrics["team_abbreviation"].eq("ALL")
        & metrics["scenario"].eq("ALL")
        & metrics["evaluation_scope"].eq(
            "future_25_plus"
        )
    ]

    print("\nOverall reliable-future comparison:")
    print(
        overall[
            [
                "method",
                "lineups",
                "coverage",
                "future_possessions",
                "correlation",
                "weighted_correlation",
                "ranking_stability",
            ]
        ].to_string(index=False)
    )

    scenario_metrics = metrics[
        metrics["team_abbreviation"].eq("ALL")
        & metrics["scenario"].ne("ALL")
        & metrics["method"].eq(
            "evidence_adjusted_score"
        )
        & metrics["evaluation_scope"].eq(
            "future_25_plus"
        )
    ]

    print("\nEvidence-adjusted results by scenario:")
    print(
        scenario_metrics[
            [
                "scenario",
                "lineups",
                "coverage",
                "weighted_correlation",
                "ranking_stability",
            ]
        ].to_string(index=False)
    )


def main() -> None:
    (
        lineup_stints,
        lineup_memberships,
        players,
        teams,
    ) = load_lineup_inputs()

    if teams is None:
        raise ValueError(
            "teams.csv is required."
        )

    games = load_games()

    (
        training_game_index,
        testing_game_index,
    ) = split_games_chronologically(
        games,
        train_fraction=DEFAULT_TRAIN_FRACTION,
    )

    training_game_ids = set(
        training_game_index["game_id"]
    )

    testing_game_ids = set(
        testing_game_index["game_id"]
    )

    (
        training_stints,
        training_memberships,
    ) = subset_stint_data(
        lineup_stints,
        lineup_memberships,
        training_game_ids,
    )

    (
        testing_stints,
        testing_memberships,
    ) = subset_stint_data(
        lineup_stints,
        lineup_memberships,
        testing_game_ids,
    )

    training_games = games[
        games["game_id"].isin(
            training_game_ids
        )
    ].copy()

    (
        training_ridge_impacts,
        ridge_alpha,
        _,
    ) = fit_training_player_impacts(
        training_stints,
        training_memberships,
        training_games,
        players,
        teams,
    )

    training_impact_metrics = (
        build_training_impact_metrics(
            training_stints,
            training_memberships,
            training_ridge_impacts,
        )
    )

    feature_inputs = (
        load_training_feature_inputs(
            training_game_ids,
            players,
            teams,
            training_impact_metrics,
        )
    )

    training_features = build_features(
        inputs=feature_inputs
    )

    training_candidates = (
        build_training_candidates(
            training_features,
            training_stints,
            training_memberships,
            players,
            teams,
        )
    )

    scoring_candidates = training_candidates[
        training_candidates[
            "meets_core_constraints"
        ]
    ].copy()

    scored_candidates = score_scenarios(
        scoring_candidates
    )

    future_lineups = build_future_lineups(
        testing_stints,
        testing_memberships,
        players,
        teams,
    )

    predictions = build_validation_predictions(
        future_lineups,
        scored_candidates,
    )

    metrics = calculate_metrics(predictions)

    scored_candidates.to_csv(
        TRAINING_SCORES_PATH,
        index=False,
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False,
    )

    print_summary(
        training_game_index,
        testing_game_index,
        training_features,
        training_candidates,
        predictions,
        metrics,
        ridge_alpha,
    )

    print(f"\nSaved: {TRAINING_SCORES_PATH}")
    print(f"Saved: {PREDICTIONS_PATH}")
    print(f"Saved: {METRICS_PATH}")


if __name__ == "__main__":
    from src.modeling.benchmark_lineup_optimization import main as current_benchmark
    current_benchmark()