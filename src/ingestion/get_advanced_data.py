"""Download box scores, play-by-play, and shot charts from NBA.com Stats via nba_api."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv2, playbyplayv2, shotchartdetail

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import RAW_DATA_DIR, SEASON, SEASON_TYPE, TEAM_ABBREVIATIONS


def retry(call: Callable[[], list[pd.DataFrame]], label: str, attempts: int = 4):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as exc:  # NBA.com may throttle or time out.
            last_error = exc
            wait = attempt * 3
            print(f"{label} failed ({attempt}/{attempts}): {exc}. Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Unable to download {label}") from last_error


def value(row: pd.Series, *names, default=None):
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    return default


def parse_minutes(raw) -> float | None:
    if pd.isna(raw):
        return None
    text = str(raw)
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return round(float(minutes) + float(seconds) / 60.0, 3)
    try:
        return float(text)
    except ValueError:
        return None


def download_boxscores(game_ids: list[str]) -> pd.DataFrame:
    rows = []
    for index, game_id in enumerate(game_ids, 1):
        print(f"Box score {index}/{len(game_ids)}: {game_id}")
        frames = retry(
            lambda: boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=game_id, timeout=60).get_data_frames(),
            f"box score {game_id}",
        )
        players = frames[0]
        for _, row in players.iterrows():
            player_id = value(row, "PLAYER_ID")
            if not player_id or int(player_id) == 0:
                continue
            start_position = value(row, "START_POSITION", default="") or ""
            rows.append({
                "game_id": game_id,
                "team_id": int(value(row, "TEAM_ID")),
                "player_id": int(player_id),
                "starter": bool(str(start_position).strip()),
                "position": start_position or None,
                "minutes": parse_minutes(value(row, "MIN")),
                "points": value(row, "PTS"),
                "field_goals_made": value(row, "FGM"),
                "field_goals_attempted": value(row, "FGA"),
                "three_pointers_made": value(row, "FG3M"),
                "three_pointers_attempted": value(row, "FG3A"),
                "free_throws_made": value(row, "FTM"),
                "free_throws_attempted": value(row, "FTA"),
                "offensive_rebounds": value(row, "OREB"),
                "defensive_rebounds": value(row, "DREB"),
                "assists": value(row, "AST"),
                "steals": value(row, "STL"),
                "blocks": value(row, "BLK"),
                "turnovers": value(row, "TO"),
                "personal_fouls": value(row, "PF"),
                "plus_minus": value(row, "PLUS_MINUS"),
            })
        time.sleep(0.8)
    return pd.DataFrame(rows)


def elapsed_seconds(period: int, clock: str) -> int:
    try:
        minute, second = str(clock).split(":")
        remaining = int(minute) * 60 + int(float(second))
    except Exception:
        remaining = 0
    period_length = 720 if period <= 4 else 300
    prior = min(period - 1, 4) * 720 + max(period - 5, 0) * 300
    return prior + period_length - remaining


def download_play_by_play(game_ids: list[str]) -> pd.DataFrame:
    frames_out = []
    for index, game_id in enumerate(game_ids, 1):
        print(f"Play-by-play {index}/{len(game_ids)}: {game_id}")
        frames = retry(
            lambda: playbyplayv2.PlayByPlayV2(game_id=game_id, timeout=60).get_data_frames(),
            f"play-by-play {game_id}",
        )
        frame = frames[0].copy()
        frame["game_id"] = game_id
        frame["seconds_elapsed_game"] = frame.apply(
            lambda r: elapsed_seconds(int(r["PERIOD"]), r["PCTIMESTRING"]), axis=1
        )
        renamed = frame.rename(columns={
            "EVENTNUM": "event_number",
            "PERIOD": "period",
            "PCTIMESTRING": "clock",
            "EVENTMSGTYPE": "event_type",
            "EVENTMSGACTIONTYPE": "event_action_type",
            "PLAYER1_TEAM_ID": "team_id",
            "PLAYER1_ID": "player1_id",
            "PLAYER2_ID": "player2_id",
            "PLAYER3_ID": "player3_id",
            "HOMEDESCRIPTION": "home_description",
            "NEUTRALDESCRIPTION": "neutral_description",
            "VISITORDESCRIPTION": "visitor_description",
            "SCORE": "score",
            "SCOREMARGIN": "score_margin",
        })
        cols = [
            "game_id", "event_number", "period", "clock", "seconds_elapsed_game",
            "event_type", "event_action_type", "team_id", "player1_id", "player2_id",
            "player3_id", "home_description", "neutral_description",
            "visitor_description", "score", "score_margin",
        ]
        frames_out.append(renamed[cols])
        time.sleep(0.8)
    return pd.concat(frames_out, ignore_index=True) if frames_out else pd.DataFrame()


def download_shots(teams_df: pd.DataFrame) -> pd.DataFrame:
    selected = teams_df[teams_df["abbreviation"].isin(TEAM_ABBREVIATIONS)]
    frames_out = []
    for row in selected.itertuples(index=False):
        print(f"Shot chart: {row.abbreviation} {SEASON}")
        frames = retry(
            lambda: shotchartdetail.ShotChartDetail(
                team_id=int(row.team_id),
                player_id=0,
                season_nullable=SEASON,
                season_type_all_star=SEASON_TYPE,
                context_measure_simple="FGA",
                timeout=60,
            ).get_data_frames(),
            f"shot chart {row.abbreviation}",
        )
        frame = frames[0].copy()
        frames_out.append(frame)
        time.sleep(1.2)

    raw = pd.concat(frames_out, ignore_index=True)
    raw["GAME_ID"] = raw["GAME_ID"].astype(str).str.zfill(10)
    raw["points_value"] = raw["SHOT_TYPE"].astype(str).str.extract(r"(2|3)").fillna(2).astype(int)
    table = raw.rename(columns={
        "GAME_ID": "game_id",
        "GAME_EVENT_ID": "event_number",
        "TEAM_ID": "team_id",
        "PLAYER_ID": "player_id",
        "PERIOD": "period",
        "MINUTES_REMAINING": "minutes_remaining",
        "SECONDS_REMAINING": "seconds_remaining",
        "ACTION_TYPE": "action_type",
        "SHOT_TYPE": "shot_type",
        "SHOT_ZONE_BASIC": "shot_zone_basic",
        "SHOT_ZONE_AREA": "shot_zone_area",
        "SHOT_ZONE_RANGE": "shot_zone_range",
        "SHOT_DISTANCE": "shot_distance",
        "LOC_X": "loc_x",
        "LOC_Y": "loc_y",
        "SHOT_MADE_FLAG": "shot_made",
    })
    cols = [
        "game_id", "event_number", "team_id", "player_id", "period",
        "minutes_remaining", "seconds_remaining", "action_type", "shot_type",
        "shot_zone_basic", "shot_zone_area", "shot_zone_range", "shot_distance",
        "loc_x", "loc_y", "shot_made", "points_value",
    ]
    return table[cols].drop_duplicates(["game_id", "event_number"])


def main() -> None:
    games = pd.read_csv(RAW_DATA_DIR / "games.csv", dtype={"game_id": str})
    teams = pd.read_csv(RAW_DATA_DIR / "teams.csv")
    game_ids = games["game_id"].str.zfill(10).tolist()

    download_boxscores(game_ids).to_csv(RAW_DATA_DIR / "player_game_boxscores.csv", index=False)
    download_play_by_play(game_ids).to_csv(RAW_DATA_DIR / "play_by_play.csv", index=False)
    download_shots(teams).to_csv(RAW_DATA_DIR / "shots.csv", index=False)
    print("Advanced NBA.com data downloaded.")


if __name__ == "__main__":
    main()
