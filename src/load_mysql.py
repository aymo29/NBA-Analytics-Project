from __future__ import annotations

from getpass import getpass
from pathlib import Path
from typing import Iterable, Sequence
import os

import mysql.connector
import pandas as pd
from mysql.connector import Error

from config import (
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
    RAW_DATA_DIR,
    SQL_DIR,
)

SCHEMA_PATH = SQL_DIR / "create_tables.sql"


def connect_without_database():
    password = os.getenv("MYSQL_PASSWORD") or getpass(
        f"Enter the MySQL password for {MYSQL_USER}: "
    )
    connection = mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=password,
        autocommit=False,
    )
    return connection


def execute_schema(connection) -> None:
    sql_text = SCHEMA_PATH.read_text(encoding="utf-8")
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
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return value.item()
    return value


def insert_dataframe(cursor, table: str, frame: pd.DataFrame, columns: list[str]) -> None:
    if frame.empty:
        return
    placeholders = ", ".join(["%s"] * len(columns))
    column_sql = ", ".join(columns)
    query = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders})"
    rows = [
        tuple(convert_value(value) for value in row)
        for row in frame[columns].itertuples(index=False, name=None)
    ]
    cursor.executemany(query, rows)


def read_csv(name: str, required: bool = True, **kwargs) -> pd.DataFrame:
    path = RAW_DATA_DIR / name
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        print(f"Skipping optional file: {name}")
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def load_data(connection) -> None:
    connection.database = MYSQL_DATABASE
    cursor = connection.cursor()

    teams = read_csv("teams.csv")
    players = read_csv("players.csv")
    games = read_csv("games.csv", dtype={"game_id": str})
    game_teams = read_csv("game_teams.csv", dtype={"game_id": str})
    box = read_csv("player_game_boxscores.csv", required=False, dtype={"game_id": str})
    shots = read_csv("shots.csv", required=False, dtype={"game_id": str})
    pbp = read_csv("play_by_play.csv", required=False, dtype={"game_id": str})
    stints = read_csv("lineup_stints.csv", required=False, dtype={"game_id": str})
    stint_players = read_csv("lineup_stint_players.csv", required=False)
    xshots = read_csv("shot_expected_values.csv", required=False, dtype={"game_id": str})

    for frame in (games, game_teams, box, shots, pbp, stints, xshots):
        if not frame.empty and "game_id" in frame:
            frame["game_id"] = frame["game_id"].astype(str).str.zfill(10)

    try:
        insert_dataframe(cursor, "teams", teams, [
            "team_id", "team_name", "abbreviation", "city", "state"
        ])
        insert_dataframe(cursor, "players", players, [
            "player_id", "full_name", "first_name", "last_name", "is_active"
        ])
        insert_dataframe(cursor, "games", games, [
            "game_id", "game_date", "season", "season_type", "home_team_id",
            "away_team_id", "home_points", "away_points", "source_id"
        ])
        insert_dataframe(cursor, "game_teams", game_teams, [
            "game_id", "team_id", "opponent_team_id", "opponent_abbreviation",
            "matchup", "home_away", "team_points", "opponent_points", "win_loss"
        ])
        if not box.empty:
            insert_dataframe(cursor, "player_game_boxscores", box, [
                "game_id", "team_id", "player_id", "starter", "position", "minutes",
                "points", "field_goals_made", "field_goals_attempted",
                "three_pointers_made", "three_pointers_attempted", "free_throws_made",
                "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
                "assists", "steals", "blocks", "turnovers", "personal_fouls", "plus_minus"
            ])
        if not shots.empty:
            insert_dataframe(cursor, "shots", shots, [
                "game_id", "event_number", "team_id", "player_id", "period",
                "minutes_remaining", "seconds_remaining", "action_type", "shot_type",
                "shot_zone_basic", "shot_zone_area", "shot_zone_range", "shot_distance",
                "loc_x", "loc_y", "shot_made", "points_value"
            ])
        if not pbp.empty:
            insert_dataframe(cursor, "play_by_play", pbp, [
    "game_id", "event_number", "action_id", "period", "clock",
    "seconds_elapsed_game", "event_type", "event_action_type",
    "team_id", "player1_id", "player2_id", "player3_id",
    "home_description", "neutral_description",
    "visitor_description", "score", "score_margin"
])
        if not stints.empty:
            insert_dataframe(cursor, "lineup_stints", stints, [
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
            ])
        if not stint_players.empty:
            insert_dataframe(cursor, "lineup_stint_players", stint_players, [
                "stint_id", "team_id", "player_id", "lineup_slot"
            ])
        if not xshots.empty:
            insert_dataframe(cursor, "shot_expected_values", xshots, [
                "game_id", "event_number", "expected_make_probability",
                "expected_points", "model_name", "model_version"
            ])

        # Fill lineup shot-quality fields after both stints and expected shots exist.
        cursor.execute(
            """
            UPDATE lineup_stints ls
                LEFT JOIN (
                    SELECT
                        ls2.stint_id,
                        SUM(x.expected_points) AS expected_points_for,
                        AVG(x.expected_points) AS shot_quality_per_attempt
                    FROM lineup_stints ls2
                    JOIN shots s
                    ON s.game_id = ls2.game_id
                    AND s.team_id = ls2.team_id
                    JOIN (
                        SELECT
                            game_id,
                            event_number,
                            MIN(action_id) AS action_id
                        FROM play_by_play
                        WHERE event_type IN (1, 2)
                        GROUP BY game_id, event_number
                    ) shot_actions
                    ON shot_actions.game_id = s.game_id
                    AND shot_actions.event_number = s.event_number
                    AND shot_actions.action_id
                        BETWEEN ls2.start_action_id AND ls2.end_action_id
                    JOIN shot_expected_values x
                    ON x.game_id = s.game_id
                    AND x.event_number = s.event_number
                    GROUP BY ls2.stint_id
                ) q
                ON q.stint_id = ls.stint_id
                SET
                    ls.expected_points_for = q.expected_points_for,
                    ls.shot_quality_per_attempt = q.shot_quality_per_attempt
            """
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()


def print_counts(connection) -> None:
    connection.database = MYSQL_DATABASE
    cursor = connection.cursor()
    tables = [
        "teams", "players", "games", "game_teams", "player_game_boxscores",
        "shots", "play_by_play", "lineup_stints", "lineup_stint_players",
        "shot_expected_values",
    ]
    try:
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            print(f"{table}: {cursor.fetchone()[0]} rows")
    finally:
        cursor.close()


def main() -> None:
    connection = None
    try:
        connection = connect_without_database()
        print("Creating schema...")
        execute_schema(connection)
        print("Loading data...")
        load_data(connection)
        print("\nDatabase created successfully.")
        print_counts(connection)
    except FileNotFoundError as exc:
        print(f"Missing file: {exc}")
    except Error as exc:
        print(f"MySQL error: {exc}")
    finally:
        if connection and connection.is_connected():
            connection.close()


if __name__ == "__main__":
    main()
