from __future__ import annotations

from getpass import getpass
import os

import mysql.connector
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
) -> None:
    """Insert a DataFrame into a MySQL table."""

    if frame.empty:
        return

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

    rows = [
        tuple(
            convert_value(value)
            for value in row
        )
        for row in frame[columns].itertuples(
            index=False,
            name=None,
        )
    ]

    cursor.executemany(
        query,
        rows,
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
