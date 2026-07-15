from pathlib import Path
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
from nba_api.stats.static import players, teams


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_ABBREVIATIONS = ["HOU", "OKC"]
SEASON = "2024-25"
SEASON_TYPE = "Regular Season"


def build_teams_table() -> pd.DataFrame:
    teams_df = pd.DataFrame(teams.get_teams())

    teams_table = teams_df[
        teams_df["abbreviation"].isin(SELECTED_ABBREVIATIONS)
    ][
        ["id", "full_name", "abbreviation", "city", "state"]
    ].copy()

    teams_table = teams_table.rename(
        columns={
            "id": "team_id",
            "full_name": "team_name",
        }
    )

    teams_table["team_id"] = teams_table["team_id"].astype("int64")
    return teams_table


def build_players_table() -> pd.DataFrame:
    players_df = pd.DataFrame(players.get_players())

    players_table = players_df[
        ["id", "full_name", "first_name", "last_name", "is_active"]
    ].copy()

    players_table = players_table.rename(
        columns={"id": "player_id"}
    )

    players_table["player_id"] = players_table["player_id"].astype("int64")
    players_table["is_active"] = players_table["is_active"].astype(bool)

    return players_table


def download_games(teams_table: pd.DataFrame) -> pd.DataFrame:
    downloaded_games = []

    for row in teams_table.itertuples(index=False):
        print(f"Downloading {SEASON} games for {row.abbreviation}...")

        finder = leaguegamefinder.LeagueGameFinder(
            team_id_nullable=int(row.team_id),
            season_nullable=SEASON,
            season_type_nullable=SEASON_TYPE,
            league_id_nullable="00",
            timeout=60,
        )

        team_games = finder.get_data_frames()[0]

        if team_games.empty:
            print(f"No games returned for {row.abbreviation}.")
            continue

        team_games = team_games[
            team_games["TEAM_ID"].astype("int64") == int(row.team_id)
        ].copy()

        downloaded_games.append(team_games)
        print(f"Downloaded {len(team_games)} rows.")
        time.sleep(1)

    if not downloaded_games:
        raise RuntimeError(
            "No games were downloaded. Check your internet connection "
            "and try again."
        )

    raw_games = pd.concat(downloaded_games, ignore_index=True)

    games_table = raw_games[
        [
            "GAME_ID",
            "GAME_DATE",
            "TEAM_ID",
            "MATCHUP",
            "PTS",
            "PLUS_MINUS",
            "WL",
        ]
    ].copy()

    games_table = games_table.rename(
        columns={
            "GAME_ID": "game_id",
            "GAME_DATE": "game_date",
            "TEAM_ID": "team_id",
            "MATCHUP": "matchup",
            "PTS": "team_points",
            "WL": "win_loss",
        }
    )

    games_table["game_id"] = (
        games_table["game_id"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(10)
    )

    games_table["game_date"] = pd.to_datetime(
        games_table["game_date"]
    ).dt.strftime("%Y-%m-%d")

    games_table["team_id"] = games_table["team_id"].astype("int64")
    games_table["season"] = SEASON
    games_table["season_type"] = SEASON_TYPE

    games_table["home_away"] = games_table["matchup"].apply(
        lambda value: "Away" if "@" in value else "Home"
    )

    games_table["opponent_abbreviation"] = (
        games_table["matchup"]
        .str.extract(r"(?:vs\.|@)\s+([A-Z]{2,3})", expand=False)
    )

    games_table["opponent_points"] = (
        games_table["team_points"] - games_table["PLUS_MINUS"]
    ).round().astype("Int64")

    games_table["team_points"] = games_table["team_points"].astype("Int64")

    games_table = games_table[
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
    ]

    games_table = games_table.drop_duplicates(
        subset=["game_id", "team_id"]
    ).sort_values(["game_date", "team_id"])

    return games_table.reset_index(drop=True)


def main() -> None:
    teams_table = build_teams_table()
    players_table = build_players_table()
    games_table = download_games(teams_table)

    teams_table.to_csv(RAW_DATA_DIR / "teams.csv", index=False)
    players_table.to_csv(RAW_DATA_DIR / "players.csv", index=False)
    games_table.to_csv(RAW_DATA_DIR / "games.csv", index=False)

    print("\nCreated:")
    print(RAW_DATA_DIR / "teams.csv")
    print(RAW_DATA_DIR / "players.csv")
    print(RAW_DATA_DIR / "games.csv")
    print(f"\nGames downloaded: {len(games_table)}")


if __name__ == "__main__":
    main()
