from getpass import getpass
from pathlib import Path
from typing import Iterable, Sequence

import mysql.connector
import pandas as pd
from mysql.connector import Error


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "create_tables.sql"

DATABASE_NAME = "nba_analytics"


def connect_without_database():
    password = getpass("Enter your MySQL root password: ")

    connection = mysql.connector.connect(
        host="127.0.0.1",
        port=3000,
        user="aymo",
        password=password,
        autocommit=False,
    )

    return connection, password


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

    if hasattr(value, "item"):
        return value.item()

    return value


def insert_rows(
    cursor,
    query: str,
    rows: Iterable[Sequence],
) -> None:
    cleaned_rows = [
        tuple(convert_value(value) for value in row)
        for row in rows
    ]
    cursor.executemany(query, cleaned_rows)


def load_data(connection) -> None:
    connection.database = DATABASE_NAME
    cursor = connection.cursor()

    teams_df = pd.read_csv(RAW_DATA_DIR / "teams.csv")
    players_df = pd.read_csv(RAW_DATA_DIR / "players.csv")
    games_df = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
    )

    games_df["game_id"] = games_df["game_id"].str.zfill(10)

    try:
        insert_rows(
            cursor,
            """
            INSERT INTO teams (
                team_id,
                team_name,
                abbreviation,
                city,
                state
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            teams_df[
                [
                    "team_id",
                    "team_name",
                    "abbreviation",
                    "city",
                    "state",
                ]
            ].itertuples(index=False, name=None),
        )

        insert_rows(
            cursor,
            """
            INSERT INTO players (
                player_id,
                full_name,
                first_name,
                last_name,
                is_active
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            players_df[
                [
                    "player_id",
                    "full_name",
                    "first_name",
                    "last_name",
                    "is_active",
                ]
            ].itertuples(index=False, name=None),
        )

        insert_rows(
            cursor,
            """
            INSERT INTO games (
                game_id,
                game_date,
                season,
                season_type,
                team_id,
                opponent_abbreviation,
                matchup,
                home_away,
                team_points,
                opponent_points,
                win_loss
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
            """,
            games_df[
                [
                    "game_id",
                    "game_date",
                    "season",
                    "season_type",
                    "team_id",
                    "opponent_abbreviation",
                    "matchup",
                    "home_away",
                    "team_points",
                    "opponent_points",
                    "win_loss",
                ]
            ].itertuples(index=False, name=None),
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()


def print_counts(connection) -> None:
    connection.database = DATABASE_NAME
    cursor = connection.cursor()

    try:
        for table_name in ("teams", "players", "games"):
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            print(f"{table_name}: {count} rows")
    finally:
        cursor.close()


def main() -> None:
    connection = None

    try:
        connection, _ = connect_without_database()

        print("Creating the database and tables...")
        execute_schema(connection)

        print("Loading CSV data into MySQL...")
        load_data(connection)

        print("\nDatabase created successfully.")
        print_counts(connection)

    except FileNotFoundError as exc:
        print(f"Missing file: {exc}")
        print("Run src/extract_data.py first.")

    except Error as exc:
        print(f"MySQL error: {exc}")

    finally:
        if connection and connection.is_connected():
            connection.close()


if __name__ == "__main__":
    main()
