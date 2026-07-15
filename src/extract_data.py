from pathlib import Path
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
from nba_api.stats.static import players, teams

from config import RAW_DATA_DIR, SEASON, SEASON_TYPE, TEAM_ABBREVIATIONS


def build_teams_table() -> pd.DataFrame:
    """Store all NBA teams so opponent foreign keys always resolve."""
    teams_df = pd.DataFrame(teams.get_teams())
    table = teams_df[["id", "full_name", "abbreviation", "city", "state"]].copy()
    table = table.rename(columns={"id": "team_id", "full_name": "team_name"})
    table["team_id"] = table["team_id"].astype("int64")
    return table


def build_players_table() -> pd.DataFrame:
    players_df = pd.DataFrame(players.get_players())
    table = players_df[["id", "full_name", "first_name", "last_name", "is_active"]].copy()
    table = table.rename(columns={"id": "player_id"})
    table["player_id"] = table["player_id"].astype("int64")
    table["is_active"] = table["is_active"].astype(bool)
    return table


def download_game_teams(teams_table: pd.DataFrame) -> pd.DataFrame:
    selected = teams_table[teams_table["abbreviation"].isin(TEAM_ABBREVIATIONS)]
    frames: list[pd.DataFrame] = []

    for row in selected.itertuples(index=False):
        print(f"Downloading {SEASON} games for {row.abbreviation}...")
        finder = leaguegamefinder.LeagueGameFinder(
            team_id_nullable=int(row.team_id),
            season_nullable=SEASON,
            season_type_nullable=SEASON_TYPE,
            league_id_nullable="00",
            timeout=60,
        )
        frame = finder.get_data_frames()[0]
        frame = frame[frame["TEAM_ID"].astype("int64") == int(row.team_id)].copy()
        if not frame.empty:
            frames.append(frame)
        print(f"Downloaded {len(frame)} team-game rows.")
        time.sleep(1.2)

    if not frames:
        raise RuntimeError("No games were downloaded.")

    raw = pd.concat(frames, ignore_index=True)
    table = raw[["GAME_ID", "GAME_DATE", "TEAM_ID", "MATCHUP", "PTS", "PLUS_MINUS", "WL"]].copy()
    table = table.rename(columns={
        "GAME_ID": "game_id",
        "GAME_DATE": "game_date",
        "TEAM_ID": "team_id",
        "MATCHUP": "matchup",
        "PTS": "team_points",
        "WL": "win_loss",
    })
    table["game_id"] = table["game_id"].astype(str).str.replace(".0", "", regex=False).str.zfill(10)
    table["game_date"] = pd.to_datetime(table["game_date"]).dt.strftime("%Y-%m-%d")
    table["team_id"] = table["team_id"].astype("int64")
    table["season"] = SEASON
    table["season_type"] = SEASON_TYPE
    table["home_away"] = table["matchup"].apply(lambda value: "Away" if "@" in value else "Home")
    table["team_abbreviation"] = table["matchup"].str.extract(r"^([A-Z]{2,3})")
    table["opponent_abbreviation"] = table["matchup"].str.extract(r"(?:vs\.|@)\s+([A-Z]{2,3})")
    team_map = teams_table.set_index("abbreviation")["team_id"].to_dict()
    table["opponent_team_id"] = table["opponent_abbreviation"].map(team_map).astype("Int64")
    table["opponent_points"] = (table["team_points"] - table["PLUS_MINUS"]).round().astype("Int64")
    table["team_points"] = table["team_points"].astype("Int64")

    table = table[[
        "game_id", "game_date", "season", "season_type", "team_id",
        "opponent_team_id", "opponent_abbreviation", "matchup", "home_away",
        "team_points", "opponent_points", "win_loss",
    ]].drop_duplicates(["game_id", "team_id"])
    return table.sort_values(["game_date", "team_id"]).reset_index(drop=True)


def build_games_table(game_teams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game_id, group in game_teams.groupby("game_id"):
        first = group.iloc[0]
        home = group[group["home_away"] == "Home"]
        away = group[group["home_away"] == "Away"]

        if not home.empty:
            home_team_id = int(home.iloc[0]["team_id"])
            home_points = home.iloc[0]["team_points"]
            away_team_id = int(home.iloc[0]["opponent_team_id"])
            away_points = home.iloc[0]["opponent_points"]
        else:
            away_team_id = int(away.iloc[0]["team_id"])
            away_points = away.iloc[0]["team_points"]
            home_team_id = int(away.iloc[0]["opponent_team_id"])
            home_points = away.iloc[0]["opponent_points"]

        rows.append({
            "game_id": game_id,
            "game_date": first["game_date"],
            "season": first["season"],
            "season_type": first["season_type"],
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "home_points": home_points,
            "away_points": away_points,
            "source_id": 1,
        })
    return pd.DataFrame(rows).sort_values("game_date").reset_index(drop=True)


def main() -> None:
    teams_table = build_teams_table()
    players_table = build_players_table()
    game_teams = download_game_teams(teams_table)
    games_table = build_games_table(game_teams)

    teams_table.to_csv(RAW_DATA_DIR / "teams.csv", index=False)
    players_table.to_csv(RAW_DATA_DIR / "players.csv", index=False)
    game_teams.to_csv(RAW_DATA_DIR / "game_teams.csv", index=False)
    games_table.to_csv(RAW_DATA_DIR / "games.csv", index=False)

    print(f"Created reference and game files in {RAW_DATA_DIR}")
    print(f"Unique games: {len(games_table)}")


if __name__ == "__main__":
    main()
