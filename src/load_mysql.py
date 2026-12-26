from __future__ import annotations

from getpass import getpass
import json
import os

import mysql.connector
import numpy as np
import pandas as pd
from mysql.connector import Error

from config import (
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SQL_DIR,
)


SCHEMA_PATH = SQL_DIR / "create_tables.sql"

LINEUP_ANALYSIS_COLUMNS = [
    "team_id",
    "team",
    "team_name",
    "lineup_key",
    "player_names",
    "games_played",
    "stints_played",
    "minutes",
    "possessions",
    "points_for",
    "points_against",
    "offensive_rating",
    "defensive_rating",
    "net_rating",
    "expected_points_for",
    "expected_offensive_rating",
    "raw_plus_minus",
    "team_total_possessions",
    "team_points_per_possession",
    "team_offensive_rating",
    "team_defensive_rating",
    "team_net_rating",
    "offensive_rating_vs_team",
    "defensive_rating_vs_team",
    "net_rating_vs_team",
    "sample_size_category",
    "sample_size_usage",
    "qualifies_for_default_ranking",
    "shrinkage_k",
    "shrinkage_weight",
    "shrunk_offensive_rating",
    "shrunk_defensive_rating",
    "shrunk_net_rating",
    "shrunk_net_rating_vs_team",
    "bootstrap_samples",
    "bootstrap_seed",
    "bootstrap_valid_samples",
    "bootstrap_ci_eligible",
    "raw_net_rating_ci_lower",
    "raw_net_rating_ci_upper",
    "shrunk_net_rating_ci_lower",
    "shrunk_net_rating_ci_upper",
    "shrunk_net_rating_ci_width",
    "lineup_player_impact",
    "player_impact_players",
    "qualified_player_impacts",
    "player_impact_ridge_alpha",
    "all_player_impacts_qualified",
    "player_impact_projected_net_rating",
    "projection_history_weight",
    "projected_lineup_rating",
    "projected_lineup_rating_vs_team",
    "history_player_projection_gap",
    "production_rating_method",
    "production_rating",
    "production_rating_vs_team",
    "production_ranking_eligible",
    "production_rank_team",
]

PLAYER_OPTIMIZATION_COLUMNS = [
    "team_id",
    "player_id",
    "team_abbreviation",
    "full_name",
    "position",
    "position_group",
    "games",
    "starts",
    "minutes",
    "days_since_last_appearance",
    "impact_possessions",
    "on_off_net_rating_swing",
    "ridge_apm",
    "sign_consistency",
    "impact_meets_threshold",
    "impact_data_available",
    "impact_reliability",
    "three_point_percentage",
    "three_point_attempts_per_36",
    "shrunk_three_point_percentage",
    "shooting_over_expected_per_100_attempts",
    "assist_to_turnover_ratio",
    "turnover_rate_proxy",
    "offensive_impact_projection",
    "defensive_impact_projection",
    "is_guard",
    "is_wing",
    "is_big",
    "is_eligible_for_optimization",
    "is_available",
    "data_driven_ball_handler_candidate",
    "is_primary_ball_handler",
    "is_capable_shooter",
    "ball_handler_score",
    "spacing_score",
    "turnover_risk_score",
    "projected_offense_score",
    "projected_defense_score",
]

LINEUP_SCENARIO_COLUMNS = [
    "team_id",
    "team_abbreviation",
    "lineup_key",
    "player_ids",
    "player_names",
    "position_groups",
    "player_1_id",
    "player_2_id",
    "player_3_id",
    "player_4_id",
    "player_5_id",
    "primary_ball_handler_count",
    "capable_shooter_count",
    "guard_count",
    "wing_count",
    "big_count",
    "meets_core_constraints",
    "core_constraint_status",
    "projected_offense_score",
    "projected_defense_score",
    "spacing_score",
    "turnover_risk_score",
    "lineup_ridge_apm",
    "mean_impact_reliability",
    "player_impact_projected_net_rating",
    "player_impact_projection_vs_team",
    "historical_possessions",
    "historical_shrunk_net_rating",
    "historical_production_rating_vs_team",
    "historically_observed",
    "historical_confidence",
    "historical_lineup_evidence",
    "historical_evidence_reliability",
    "historical_reliability_adjusted_evidence",
    "pair_chemistry_score",
    "pair_evidence_reliability",
    "pair_coverage",
    "reliable_pair_count",
    "established_pair_count",
    "scenario",
    "scenario_constraint_status",
    "meets_scenario_constraints",
    "weighted_z_score",
    "base_score_contribution",
    "historical_evidence_contribution",
    "pair_chemistry_contribution",
    "evidence_adjusted_score",
    "offense_weight",
    "defense_weight",
    "spacing_weight",
    "turnover_weight",
    "constraints_applied",
    "lineup_score",
    "scenario_rank",
]

LINEUP_BLEND_WEIGHT_COLUMNS = [
    "feature",
    "weight_name",
    "learned_weight",
    "bootstrap_mean",
    "bootstrap_std",
    "bootstrap_ci_lower",
    "bootstrap_ci_upper",
    "bootstrap_samples",
]

LINEUP_OPTIMIZATION_VALIDATION_COLUMNS = [
    "team_abbreviation",
    "scenario",
    "method",
    "evaluation_scope",
    "lineups",
    "coverage",
    "future_possessions",
    "correlation",
    "weighted_correlation",
    "ranking_stability",
]

OPTIMIZATION_SCENARIOS = {
    "balanced",
    "offensive",
    "defensive",
    "closing",
    "small_ball",
}


def connect_without_database():
    """Connect to MySQL before selecting a database."""

    password = (
        os.getenv("MYSQL_PASSWORD")
        or getpass(
            f"Enter the MySQL password "
            f"for {MYSQL_USER}: "
        )
    )

    return mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=password,
        autocommit=False,
    )


def execute_schema(connection) -> None:
    """Execute the schema file one statement at a time."""

    sql_text = SCHEMA_PATH.read_text(
        encoding="utf-8"
    )

    cursor = connection.cursor()

    try:
        for statement in sql_text.split(";"):
            statement = statement.strip()

            if statement:
                cursor.execute(statement)

        connection.commit()

    finally:
        cursor.close()


def convert_value(value):
    """Convert pandas and NumPy values for MySQL."""

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    if hasattr(value, "item"):
        return value.item()

    return value


def insert_dataframe(
    cursor,
    table: str,
    frame: pd.DataFrame,
    columns: list[str],
    batch_size: int = 1000,
) -> None:
    """Insert a DataFrame into MySQL in bounded batches."""

    if frame.empty:
        return

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    missing_columns = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"{table} input is missing columns: "
            f"{missing_columns}"
        )

    placeholders = ", ".join(
        ["%s"] * len(columns)
    )

    column_sql = ", ".join(columns)

    query = (
        f"INSERT INTO {table} "
        f"({column_sql}) "
        f"VALUES ({placeholders})"
    )

    batch = []

    for row in frame[
        columns
    ].itertuples(
        index=False,
        name=None,
    ):
        batch.append(
            tuple(
                convert_value(value)
                for value in row
            )
        )

        if len(batch) >= batch_size:
            cursor.executemany(
                query,
                batch,
            )
            batch.clear()

    if batch:
        cursor.executemany(
            query,
            batch,
        )


def read_raw_csv(
    name: str,
    required: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Read a CSV from data/raw."""

    path = RAW_DATA_DIR / name

    if not path.exists():
        if required:
            raise FileNotFoundError(path)

        print(
            f"Skipping optional raw file: {name}"
        )

        return pd.DataFrame()

    return pd.read_csv(
        path,
        **kwargs,
    )


def read_processed_csv(
    name: str,
    required: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Read a CSV from data/processed."""

    path = PROCESSED_DATA_DIR / name
    if name in {"lineup_scenario_scores.csv", "lineup_recommendations.csv", "lineup_blend_learned_weights.csv", "player_optimization_features.csv"}:
        pointer_path = PROCESSED_DATA_DIR / "lineup_model_releases/prepared.json"
        if pointer_path.is_file():
            pointer = json.loads(pointer_path.read_text())
            root = PROCESSED_DATA_DIR / "lineup_model_releases"
            candidate = (root / pointer["release_id"] / name).resolve()
            if not candidate.is_relative_to(root.resolve()):
                raise ValueError("The prepared MySQL release points outside its release directory")
            path = candidate
        elif (PROCESSED_DATA_DIR / "lineup_optimizer_benchmark/metadata.json").is_file():
            metadata = json.loads((PROCESSED_DATA_DIR / "lineup_optimizer_benchmark/metadata.json").read_text())
            if str(metadata.get("benchmark_version", "")).startswith("3.0-"):
                raise ValueError("Prepare the all-team model release before loading MySQL: python -m src.modeling.build_lineup_release")

    if not path.exists():
        if required:
            raise FileNotFoundError(path)

        print(
            "Skipping optional processed file: "
            f"{name}"
        )

        return pd.DataFrame()

    return pd.read_csv(
        path,
        **kwargs,
    )


def validate_lineup_analysis(
    lineup_analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the Phase 4 production dataset before database insertion."""
    if lineup_analysis.empty:
        return lineup_analysis

    missing_columns = [
        column
        for column in LINEUP_ANALYSIS_COLUMNS
        if column not in lineup_analysis.columns
    ]
    if missing_columns:
        raise RuntimeError(
            "lineup_analysis.csv is missing columns: "
            f"{missing_columns}"
        )

    lineup_analysis = lineup_analysis.copy()
    boolean_columns = [
        "qualifies_for_default_ranking",
        "bootstrap_ci_eligible",
        "all_player_impacts_qualified",
        "production_ranking_eligible",
    ]
    for column in boolean_columns:
        if lineup_analysis[column].dtype != bool:
            normalized = (
                lineup_analysis[column]
                .astype(str)
                .str.strip()
                .str.lower()
            )
            invalid = ~normalized.isin(["true", "false"])
            if invalid.any():
                raise RuntimeError(
                    f"{column} contains values other than True or False."
                )
            lineup_analysis[column] = normalized.eq("true")

    duplicate_lineups = lineup_analysis.duplicated(
        subset=["team_id", "lineup_key"],
        keep=False,
    )
    if duplicate_lineups.any():
        raise RuntimeError(
            "lineup_analysis.csv contains duplicate team/lineup identities."
        )

    if (lineup_analysis["player_impact_players"] != 5).any():
        raise RuntimeError(
            "Every lineup_analysis row must contain five player impacts."
        )

    invalid_method = (
        lineup_analysis["production_rating_method"]
        != "team_shrunk_net_rating"
    )
    if invalid_method.any():
        raise RuntimeError(
            "The production rating method must be team_shrunk_net_rating."
        )

    rating_difference = (
        pd.to_numeric(
            lineup_analysis["production_rating"],
            errors="coerce",
        )
        - pd.to_numeric(
            lineup_analysis["shrunk_net_rating"],
            errors="coerce",
        )
    ).abs()
    if (rating_difference > 0.001).any():
        raise RuntimeError(
            "Production ratings disagree with shrunk net ratings."
        )

    expected_ranking_eligibility = (
        pd.to_numeric(
            lineup_analysis["possessions"],
            errors="coerce",
        )
        >= 100
    )
    if not expected_ranking_eligibility.equals(
        lineup_analysis["production_ranking_eligible"]
    ):
        raise RuntimeError(
            "Production ranking eligibility must match the 100-possession "
            "threshold."
        )

    eligible = lineup_analysis["production_ranking_eligible"]
    if lineup_analysis.loc[eligible, "production_rank_team"].isna().any():
        raise RuntimeError("An eligible lineup is missing its production rank.")
    if lineup_analysis.loc[~eligible, "production_rank_team"].notna().any():
        raise RuntimeError("An ineligible lineup has a production rank.")

    return lineup_analysis


def require_frame_columns(
    frame: pd.DataFrame,
    columns: list[str],
    dataset_name: str,
) -> None:
    """Require the database-facing columns for one processed dataset."""
    missing_columns = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"{dataset_name} is missing columns: "
            f"{missing_columns}"
        )


def normalize_boolean_columns(
    frame: pd.DataFrame,
    columns: list[str],
    dataset_name: str,
) -> pd.DataFrame:
    """Normalize strict True/False columns before MySQL insertion."""
    frame = frame.copy()

    for column in columns:
        if frame[column].dtype == bool:
            continue

        normalized = (
            frame[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid = ~normalized.isin(
            ["true", "false"]
        )

        if invalid.any():
            invalid_values = sorted(
                frame.loc[
                    invalid,
                    column,
                ]
                .astype(str)
                .unique()
                .tolist()
            )
            raise RuntimeError(
                f"{dataset_name} column "
                f"{column} contains invalid "
                f"boolean values: "
                f"{invalid_values}"
            )

        frame[column] = normalized.eq(
            "true"
        )

    return frame


def validate_player_optimization_features(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the Phase 5 player pool before database insertion."""
    if features.empty:
        return features

    require_frame_columns(
        features,
        PLAYER_OPTIMIZATION_COLUMNS,
        "player_optimization_features.csv",
    )

    boolean_columns = [
        "impact_meets_threshold",
        "impact_data_available",
        "is_guard",
        "is_wing",
        "is_big",
        "is_eligible_for_optimization",
        "is_available",
        "data_driven_ball_handler_candidate",
        "is_primary_ball_handler",
        "is_capable_shooter",
    ]

    features = normalize_boolean_columns(
        features,
        boolean_columns,
        "player_optimization_features.csv",
    )

    if features.duplicated(
        ["team_id", "player_id"]
    ).any():
        raise RuntimeError(
            "player_optimization_features.csv "
            "contains duplicate team-player rows."
        )

    position_tokens = (
        features["position_group"]
        .astype(str)
        .str.split("-")
    )

    expected_guard = position_tokens.map(
        lambda values: "G" in values
    )
    expected_wing = position_tokens.map(
        lambda values: "F" in values
    )
    expected_big = position_tokens.map(
        lambda values: "C" in values
    )

    invalid_position_flags = (
        features["is_guard"].ne(
            expected_guard
        )
        | features["is_wing"].ne(
            expected_wing
        )
        | features["is_big"].ne(
            expected_big
        )
    )

    if invalid_position_flags.any():
        raise RuntimeError(
            "Optimization position flags "
            "do not match position_group."
        )

    eligible = features[
        "is_eligible_for_optimization"
    ]

    if features.loc[
        eligible,
        [
            "ball_handler_score",
            "spacing_score",
            "turnover_risk_score",
            "projected_offense_score",
            "projected_defense_score",
        ],
    ].isna().any().any():
        raise RuntimeError(
            "Eligible optimization players "
            "cannot have missing component scores."
        )

    return features


def validate_lineup_scenario_scores(
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Validate all Phase 5 lineup-scenario score rows."""
    if scores.empty:
        return scores

    require_frame_columns(
        scores,
        LINEUP_SCENARIO_COLUMNS,
        "lineup_scenario_scores.csv",
    )

    scores = normalize_boolean_columns(
        scores,
        [
            "meets_core_constraints",
            "historically_observed",
            "meets_scenario_constraints",
        ],
        "lineup_scenario_scores.csv",
    )

    if scores.duplicated(
        ["team_id", "lineup_key", "scenario"]
    ).any():
        raise RuntimeError(
            "lineup_scenario_scores.csv "
            "contains duplicate scenario keys."
        )

    scenarios = set(
        scores["scenario"]
        .dropna()
        .astype(str)
        .unique()
    )

    if scenarios != OPTIMIZATION_SCENARIOS:
        raise RuntimeError(
            "lineup_scenario_scores.csv "
            "contains an unexpected scenario set: "
            f"{sorted(scenarios)}"
        )

    player_columns = [
        "player_1_id",
        "player_2_id",
        "player_3_id",
        "player_4_id",
        "player_5_id",
    ]

    distinct_player_counts = scores[
        player_columns
    ].nunique(axis=1)

    if not distinct_player_counts.eq(5).all():
        raise RuntimeError(
            "Every scenario score row must "
            "contain five distinct players."
        )

    scenario_weight_sum = scores[
        [
            "offense_weight",
            "defense_weight",
            "spacing_weight",
            "turnover_weight",
        ]
    ].sum(axis=1)

    if not np.allclose(
        scenario_weight_sum,
        1.0,
        atol=0.000001,
    ):
        raise RuntimeError(
            "Scenario component weights "
            "must sum to one."
        )

    valid = scores[
        "meets_scenario_constraints"
    ]

    if scores.loc[
        valid,
        ["lineup_score", "scenario_rank"],
    ].isna().any().any():
        raise RuntimeError(
            "Valid scenario rows must "
            "have a score and rank."
        )

    if scores.loc[
        ~valid,
        "scenario_rank",
    ].notna().any():
        raise RuntimeError(
            "Invalid scenario rows cannot "
            "have a scenario rank."
        )

    if not scores.loc[
        valid,
        "lineup_score",
    ].between(0.0, 100.0).all():
        raise RuntimeError(
            "Valid lineup scores must "
            "fall between zero and 100."
        )

    duplicate_ranks = scores.loc[
        valid
    ].duplicated(
        [
            "team_id",
            "scenario",
            "scenario_rank",
        ]
    )

    if duplicate_ranks.any():
        raise RuntimeError(
            "Scenario ranks must be unique "
            "within each team and scenario."
        )

    return scores


def validate_lineup_recommendations(
    recommendations: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the materialized top-ten recommendation output."""
    if recommendations.empty:
        return recommendations

    require_frame_columns(
        recommendations,
        LINEUP_SCENARIO_COLUMNS,
        "lineup_recommendations.csv",
    )

    recommendations = (
        normalize_boolean_columns(
            recommendations,
            [
                "meets_core_constraints",
                "historically_observed",
                "meets_scenario_constraints",
            ],
            "lineup_recommendations.csv",
        )
    )

    if recommendations.duplicated(
        ["team_id", "lineup_key", "scenario"]
    ).any():
        raise RuntimeError(
            "lineup_recommendations.csv "
            "contains duplicate lineup-scenario rows."
        )

    if not recommendations[
        "meets_scenario_constraints"
    ].all():
        raise RuntimeError(
            "Every recommendation must "
            "satisfy its scenario constraints."
        )

    group_sizes = recommendations.groupby(
        ["team_id", "scenario"]
    ).size()

    if not group_sizes.eq(10).all():
        raise RuntimeError(
            "Every team-scenario recommendation "
            "group must contain exactly 10 rows."
        )

    expected_ranks = set(
        range(1, 11)
    )

    for _, group in recommendations.groupby(
        ["team_id", "scenario"]
    ):
        actual_ranks = set(
            pd.to_numeric(
                group["scenario_rank"],
                errors="raise",
            ).astype(int)
        )

        if actual_ranks != expected_ranks:
            raise RuntimeError(
                "Recommendation ranks must "
                "contain each integer from 1 to 10."
            )

    if not scores.empty:
        score_keys = pd.MultiIndex.from_frame(
            scores[
                ["team_id", "lineup_key", "scenario"]
            ]
        )
        recommendation_keys = (
            pd.MultiIndex.from_frame(
                recommendations[
                    [
                        "team_id",
                        "lineup_key",
                        "scenario",
                    ]
                ]
            )
        )

        if not recommendation_keys.isin(
            score_keys
        ).all():
            raise RuntimeError(
                "Every recommendation must "
                "exist in lineup_scenario_scores.csv."
            )

    return recommendations


def validate_lineup_blend_weights(
    weights: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the three learned production blend weights."""
    if weights.empty:
        return weights

    require_frame_columns(
        weights,
        LINEUP_BLEND_WEIGHT_COLUMNS,
        "lineup_blend_learned_weights.csv",
    )

    expected_names = {
        "base_weight",
        "history_weight",
        "pair_weight",
    }

    actual_names = set(
        weights["weight_name"]
        .astype(str)
        .unique()
    )

    if actual_names != expected_names:
        raise RuntimeError(
            "Learned blend weights must "
            f"contain {sorted(expected_names)}."
        )

    if weights["feature"].duplicated().any():
        raise RuntimeError(
            "Learned blend feature names "
            "must be unique."
        )

    if not weights[
        "learned_weight"
    ].between(0.0, 1.0).all():
        raise RuntimeError(
            "Learned blend weights must "
            "fall between zero and one."
        )

    if not np.isclose(
        weights["learned_weight"].sum(),
        1.0,
        atol=0.000001,
    ):
        raise RuntimeError(
            "Learned blend weights "
            "must sum to one."
        )

    if (
        weights["bootstrap_ci_lower"]
        > weights["bootstrap_ci_upper"]
    ).any():
        raise RuntimeError(
            "A learned weight has "
            "an inverted bootstrap interval."
        )

    return weights


def validate_optimization_metrics(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the chronological Phase 5 evaluation metrics."""
    if metrics.empty:
        return metrics

    require_frame_columns(
        metrics,
        LINEUP_OPTIMIZATION_VALIDATION_COLUMNS,
        "lineup_optimization_validation_metrics.csv",
    )

    key_columns = [
        "team_abbreviation",
        "scenario",
        "method",
        "evaluation_scope",
    ]

    if metrics.duplicated(
        key_columns
    ).any():
        raise RuntimeError(
            "Optimization validation metric "
            "keys must be unique."
        )

    if not metrics["coverage"].between(
        0.0,
        1.0,
    ).all():
        raise RuntimeError(
            "Optimization validation coverage "
            "must fall between zero and one."
        )

    for column in [
        "correlation",
        "weighted_correlation",
        "ranking_stability",
    ]:
        nonmissing = metrics[
            column
        ].dropna()

        if not nonmissing.between(
            -1.0,
            1.0,
        ).all():
            raise RuntimeError(
                f"{column} must fall "
                "between -1 and 1."
            )

    return metrics


def load_data(connection) -> None:
    """Load all project tables into MySQL."""

    connection.database = MYSQL_DATABASE
    cursor = connection.cursor()

    teams = read_raw_csv(
        "teams.csv"
    )

    players = read_raw_csv(
        "players.csv"
    )

    games = read_raw_csv(
        "games.csv",
        dtype={"game_id": str},
    )

    game_teams = read_raw_csv(
        "game_teams.csv",
        dtype={"game_id": str},
    )

    boxscores = read_raw_csv(
        "player_game_boxscores.csv",
        required=False,
        dtype={"game_id": str},
    )

    shots = read_raw_csv(
        "shots.csv",
        required=False,
        dtype={"game_id": str},
    )

    play_by_play = read_raw_csv(
        "play_by_play.csv",
        required=False,
        dtype={"game_id": str},
        low_memory=False,
    )

    lineup_stints = read_raw_csv(
        "lineup_stints.csv",
        required=False,
        dtype={"game_id": str},
    )

    lineup_stint_players = read_raw_csv(
        "lineup_stint_players.csv",
        required=False,
    )

    expected_shots = read_raw_csv(
        "shot_expected_values.csv",
        required=False,
        dtype={"game_id": str},
    )

    player_impact = read_processed_csv(
        "player_impact_metrics.csv",
        required=False,
    )

    lineup_analysis = read_processed_csv(
        "lineup_analysis.csv",
        required=False,
    )
    lineup_analysis = validate_lineup_analysis(
        lineup_analysis
    )

    player_optimization_features = (
        read_processed_csv(
            "player_optimization_features.csv",
            required=False,
        )
    )
    player_optimization_features = (
        validate_player_optimization_features(
            player_optimization_features
        )
    )

    lineup_scenario_scores = (
        read_processed_csv(
            "lineup_scenario_scores.csv",
            required=False,
            dtype={"lineup_key": str},
            low_memory=False,
        )
    )
    lineup_scenario_scores = (
        validate_lineup_scenario_scores(
            lineup_scenario_scores
        )
    )

    lineup_recommendations = (
        read_processed_csv(
            "lineup_recommendations.csv",
            required=False,
            dtype={"lineup_key": str},
            low_memory=False,
        )
    )
    lineup_recommendations = (
        validate_lineup_recommendations(
            lineup_recommendations,
            lineup_scenario_scores,
        )
    )

    lineup_blend_weights = (
        read_processed_csv(
            "lineup_blend_learned_weights.csv",
            required=False,
        )
    )
    lineup_blend_weights = (
        validate_lineup_blend_weights(
            lineup_blend_weights
        )
    )

    lineup_optimization_metrics = (
        read_processed_csv(
            "lineup_optimization_validation_metrics.csv",
            required=False,
        )
    )
    lineup_optimization_metrics = (
        validate_optimization_metrics(
            lineup_optimization_metrics
        )
    )

    game_frames = [
        games,
        game_teams,
        boxscores,
        shots,
        play_by_play,
        lineup_stints,
        expected_shots,
    ]

    for frame in game_frames:
        if (
            not frame.empty
            and "game_id" in frame.columns
        ):
            frame["game_id"] = (
                frame["game_id"]
                .astype(str)
                .str.zfill(10)
            )

    try:
        insert_dataframe(
            cursor,
            "teams",
            teams,
            [
                "team_id",
                "team_name",
                "abbreviation",
                "city",
                "state",
            ],
        )

        insert_dataframe(
            cursor,
            "players",
            players,
            [
                "player_id",
                "full_name",
                "first_name",
                "last_name",
                "is_active",
            ],
        )

        insert_dataframe(
            cursor,
            "games",
            games,
            [
                "game_id",
                "game_date",
                "season",
                "season_type",
                "home_team_id",
                "away_team_id",
                "home_points",
                "away_points",
                "source_id",
            ],
        )

        insert_dataframe(
            cursor,
            "game_teams",
            game_teams,
            [
                "game_id",
                "team_id",
                "opponent_team_id",
                "opponent_abbreviation",
                "matchup",
                "home_away",
                "team_points",
                "opponent_points",
                "win_loss",
            ],
        )

        if not boxscores.empty:
            insert_dataframe(
                cursor,
                "player_game_boxscores",
                boxscores,
                [
                    "game_id",
                    "team_id",
                    "player_id",
                    "starter",
                    "position",
                    "minutes",
                    "points",
                    "field_goals_made",
                    "field_goals_attempted",
                    "three_pointers_made",
                    "three_pointers_attempted",
                    "free_throws_made",
                    "free_throws_attempted",
                    "offensive_rebounds",
                    "defensive_rebounds",
                    "assists",
                    "steals",
                    "blocks",
                    "turnovers",
                    "personal_fouls",
                    "plus_minus",
                ],
            )

        if not shots.empty:
            insert_dataframe(
                cursor,
                "shots",
                shots,
                [
                    "game_id",
                    "event_number",
                    "team_id",
                    "player_id",
                    "period",
                    "minutes_remaining",
                    "seconds_remaining",
                    "action_type",
                    "shot_type",
                    "shot_zone_basic",
                    "shot_zone_area",
                    "shot_zone_range",
                    "shot_distance",
                    "loc_x",
                    "loc_y",
                    "shot_made",
                    "points_value",
                ],
            )

        if not play_by_play.empty:
            insert_dataframe(
                cursor,
                "play_by_play",
                play_by_play,
                [
                    "game_id",
                    "event_number",
                    "action_id",
                    "period",
                    "clock",
                    "seconds_elapsed_game",
                    "event_type",
                    "event_action_type",
                    "team_id",
                    "player1_id",
                    "player2_id",
                    "player3_id",
                    "home_description",
                    "neutral_description",
                    "visitor_description",
                    "score",
                    "score_margin",
                ],
            )

        if not lineup_stints.empty:
            insert_dataframe(
                cursor,
                "lineup_stints",
                lineup_stints,
                [
                    "stint_id",
                    "game_id",
                    "team_id",
                    "opponent_team_id",
                    "period",
                    "start_event_number",
                    "end_event_number",
                    "start_action_id",
                    "end_action_id",
                    "start_seconds_elapsed",
                    "end_seconds_elapsed",
                    "seconds_played",
                    "points_for",
                    "points_against",
                    "estimated_possessions",
                    "offensive_rating",
                    "defensive_rating",
                    "net_rating",
                    "expected_points_for",
                    "shot_quality_per_attempt",
                ],
            )

        if not lineup_stint_players.empty:
            insert_dataframe(
                cursor,
                "lineup_stint_players",
                lineup_stint_players,
                [
                    "stint_id",
                    "team_id",
                    "player_id",
                    "lineup_slot",
                ],
            )

        if not expected_shots.empty:
            insert_dataframe(
                cursor,
                "shot_expected_values",
                expected_shots,
                [
                    "game_id",
                    "event_number",
                    "expected_make_probability",
                    "expected_points",
                    "model_name",
                    "model_version",
                ],
            )

        if not player_impact.empty:
            insert_dataframe(
                cursor,
                "player_impact_metrics",
                player_impact,
                [
                    "team_id",
                    "player_id",
                    "games",
                    "minutes",
                    "stints",
                    "possessions",
                    "points_for",
                    "points_against",
                    "raw_plus_minus",
                    "stint_plus_minus",
                    "plus_minus_per_game",
                    "plus_minus_per_100_possessions",
                    "raw_offensive_rating",
                    "raw_defensive_rating",
                    "raw_net_rating",
                    "on_minutes",
                    "on_possessions",
                    "on_offensive_rating",
                    "on_defensive_rating",
                    "on_net_rating",
                    "off_minutes",
                    "off_possessions",
                    "off_offensive_rating",
                    "off_defensive_rating",
                    "off_net_rating",
                    "on_offensive_rating_swing",
                    "on_defensive_rating_swing",
                    "on_off_net_rating_swing",
                    "ridge_apm",
                    "fold_coefficient_mean",
                    "coefficient_stability_std",
                    "sign_consistency",
                    "ridge_alpha",
                    "raw_rank",
                    "on_off_rank",
                    "ridge_rank",
                    "consensus_score",
                    "consensus_rank",
                    "raw_ridge_gap",
                    "on_off_ridge_gap",
                    "lineup_context_flag",
                    "stability_flag",
                    "high_across_metrics",
                    "meets_threshold",
                ],
            )

        if not lineup_analysis.empty:
            insert_dataframe(
                cursor,
                "lineup_analysis",
                lineup_analysis,
                LINEUP_ANALYSIS_COLUMNS,
            )

        if not player_optimization_features.empty:
            insert_dataframe(
                cursor,
                "player_optimization_features",
                player_optimization_features,
                PLAYER_OPTIMIZATION_COLUMNS,
            )

        if not lineup_scenario_scores.empty:
            insert_dataframe(
                cursor,
                "lineup_scenario_scores",
                lineup_scenario_scores,
                LINEUP_SCENARIO_COLUMNS,
            )

        if not lineup_recommendations.empty:
            insert_dataframe(
                cursor,
                "lineup_recommendations",
                lineup_recommendations,
                LINEUP_SCENARIO_COLUMNS,
            )

        if not lineup_blend_weights.empty:
            insert_dataframe(
                cursor,
                "lineup_blend_learned_weights",
                lineup_blend_weights,
                LINEUP_BLEND_WEIGHT_COLUMNS,
            )

        if not lineup_optimization_metrics.empty:
            insert_dataframe(
                cursor,
                "lineup_optimization_validation_metrics",
                lineup_optimization_metrics,
                LINEUP_OPTIMIZATION_VALIDATION_COLUMNS,
            )

        # Fill expected-shot fields after both the
        # stints and expected-shot records exist.
        cursor.execute(
            """
            UPDATE lineup_stints ls

            LEFT JOIN (
                SELECT
                    ls2.stint_id,
                    SUM(
                        expected.expected_points
                    ) AS expected_points_for,
                    AVG(
                        expected.expected_points
                    ) AS shot_quality_per_attempt

                FROM lineup_stints ls2

                JOIN shots shots
                    ON shots.game_id
                        = ls2.game_id
                    AND shots.team_id
                        = ls2.team_id

                JOIN (
                    SELECT
                        game_id,
                        event_number,
                        MIN(action_id) AS action_id

                    FROM play_by_play

                    WHERE event_type IN (1, 2)

                    GROUP BY
                        game_id,
                        event_number
                ) shot_actions
                    ON shot_actions.game_id
                        = shots.game_id
                    AND shot_actions.event_number
                        = shots.event_number
                    AND shot_actions.action_id
                        BETWEEN
                            ls2.start_action_id
                            AND ls2.end_action_id

                JOIN shot_expected_values expected
                    ON expected.game_id
                        = shots.game_id
                    AND expected.event_number
                        = shots.event_number

                GROUP BY ls2.stint_id
            ) quality
                ON quality.stint_id
                    = ls.stint_id

            SET
                ls.expected_points_for
                    = quality.expected_points_for,
                ls.shot_quality_per_attempt
                    = quality.shot_quality_per_attempt
            """
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()


def print_counts(connection) -> None:
    """Print the final table row counts."""

    connection.database = MYSQL_DATABASE
    cursor = connection.cursor()

    tables = [
        "teams",
        "players",
        "games",
        "game_teams",
        "player_game_boxscores",
        "shots",
        "play_by_play",
        "lineup_stints",
        "lineup_stint_players",
        "shot_expected_values",
        "player_impact_metrics",
        "lineup_analysis",
        "player_optimization_features",
        "lineup_scenario_scores",
        "lineup_recommendations",
        "lineup_blend_learned_weights",
        "lineup_optimization_validation_metrics",
    ]

    try:
        for table in tables:
            cursor.execute(
                f"SELECT COUNT(*) FROM {table}"
            )

            row_count = cursor.fetchone()[0]

            print(
                f"{table}: {row_count} rows"
            )

    finally:
        cursor.close()


def main() -> None:
    """Create the schema and load all project data."""

    connection = None

    try:
        connection = (
            connect_without_database()
        )

        print("Creating schema...")

        execute_schema(connection)

        print("Loading data...")

        load_data(connection)

        print(
            "\nDatabase created successfully."
        )

        print_counts(connection)

    except FileNotFoundError as error:
        print(f"Missing file: {error}")

    except Error as error:
        print(f"MySQL error: {error}")

    except Exception as error:
        print(
            f"Database load failed: {error}"
        )

    finally:
        if (
            connection
            and connection.is_connected()
        ):
            connection.close()


if __name__ == "__main__":
    main()
