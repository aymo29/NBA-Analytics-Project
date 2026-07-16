"""Download box scores, play-by-play, and shot charts from NBA.com Stats via nba_api."""
from __future__ import annotations

import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Callable

import pandas as pd
from nba_api.stats.endpoints import (
    boxscoretraditionalv2,
    playbyplayv3,
    shotchartdetail,
)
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


def convert_v3_clock(raw_clock: str) -> str:
    """Convert PT11M42.00S into 11:42."""
    match = re.match(r"PT(\d+)M([\d.]+)S", str(raw_clock))

    if not match:
        return "0:00"

    minutes = int(match.group(1))
    seconds = int(float(match.group(2)))

    return f"{minutes}:{seconds:02d}"


def elapsed_seconds(period: int, clock: str) -> int:
    regular_periods_before = min(period - 1, 4)
    overtime_periods_before = max(period - 5, 0)

    prior_seconds = (
        regular_periods_before * 720
        + overtime_periods_before * 300
    )

    match = re.match(r"PT(\d+)M([\d.]+)S", str(clock))

    if not match:
        remaining = 0
    else:
        minutes = int(match.group(1))
        seconds = int(float(match.group(2)))
        remaining = minutes * 60 + seconds

    period_length = 720 if period <= 4 else 300

    return prior_seconds + period_length - remaining

EVENT_TYPE_MAP = {
    "Made Shot": 1,
    "Missed Shot": 2,
    "Free Throw": 3,
    "Rebound": 4,
    "Turnover": 5,
    "Foul": 6,
    "Violation": 7,
    "Substitution": 8,
    "Timeout": 9,
    "Jump Ball": 10,
    "Ejection": 11,
    "Period": 12,
}


def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.lower().replace(".", "").replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def resolve_incoming_player(
    description,
    game_id,
    team_id,
    boxscores,
    players,
):
    """Resolve 'SUB: Brooks FOR Thompson' to Brooks's player ID."""
    match = re.search(r"SUB:\s*(.*?)\s+FOR\s+", str(description), flags=re.IGNORECASE)

    if not match:
        return None

    incoming_name = normalize_name(match.group(1))

    roster = boxscores[
        (boxscores["game_id"] == str(game_id).zfill(10))
        & (boxscores["team_id"].astype(int) == int(team_id))
    ]

    roster = roster.merge(
        players[["player_id", "full_name"]],
        on="player_id",
        how="left",
    )

    candidates = []

    for player in roster.itertuples(index=False):
        full_name = normalize_name(player.full_name)
        parts = full_name.split()

        if not parts:
            continue

        # Handles Brooks, VanVleet, Smith Jr., Diabaté, etc.
        if full_name.endswith(incoming_name):
            candidates.append(player)
            continue

        incoming_parts = incoming_name.split()

        if incoming_parts and parts[-1] == incoming_parts[-1]:
            if len(incoming_parts) == 1:
                candidates.append(player)
            elif parts[0].startswith(incoming_parts[0]):
                candidates.append(player)

    if len(candidates) == 1:
        return int(candidates[0].player_id)

    # Prefer players who recorded minutes when a name is ambiguous.
    active_candidates = [
        player for player in candidates
        if pd.notna(player.minutes) and float(player.minutes) > 0
    ]

    if len(active_candidates) == 1:
        return int(active_candidates[0].player_id)

    return None

def download_play_by_play(game_ids: list[str]) -> pd.DataFrame:
    boxscores = pd.read_csv(
        RAW_DATA_DIR / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )
    players = pd.read_csv(RAW_DATA_DIR / "players.csv")

    boxscores["game_id"] = boxscores["game_id"].str.zfill(10)

    frames_out = []

    for index, game_id in enumerate(game_ids, 1):
        print(f"Play-by-play {index}/{len(game_ids)}: {game_id}")

        frames = retry(
            lambda: playbyplayv3.PlayByPlayV3(
                game_id=game_id,
                timeout=60,
            ).get_data_frames(),
            f"play-by-play {game_id}",
        )

        frame = frames[0].copy()

        frame["game_id"] = str(game_id).zfill(10)
        frame["event_number"] = frame["actionNumber"]
        frame["seconds_elapsed_game"] = frame.apply(
            lambda row: elapsed_seconds(int(row["period"]), row["clock"]),
                axis=1,
        )

        frame["clock"] = frame["clock"].apply(convert_v3_clock)
        frame["event_type"] = frame["actionType"].map(EVENT_TYPE_MAP).fillna(0).astype(int)
        frame["event_action_type"] = 0
        frame["team_id"] = pd.to_numeric(frame["teamId"], errors="coerce")
        frame["player1_id"] = pd.to_numeric(frame["personId"], errors="coerce")
        frame["player2_id"] = None
        frame["player3_id"] = None
        frame["action_id"] = frame["actionId"]

        substitution_mask = frame["actionType"].eq("Substitution")

        for row_index in frame[substitution_mask].index:
            row = frame.loc[row_index]

            frame.at[row_index, "player2_id"] = resolve_incoming_player(
                description=row["description"],
                game_id=game_id,
                team_id=row["teamId"],
                boxscores=boxscores,
                players=players,
            )

        frame["home_description"] = frame["description"].where(frame["location"] == "h")
        frame["visitor_description"] = frame["description"].where(frame["location"] == "v")
        frame["neutral_description"] = frame["description"].where(
            ~frame["location"].isin(["h", "v"])
        )

        # Existing pipeline expects visitor-home format.
        frame["score"] = frame.apply(
            lambda row: (
                f"{row['scoreAway']} - {row['scoreHome']}"
                if str(row["scoreAway"]).strip() and str(row["scoreHome"]).strip()
                else None
            ),
            axis=1,
        )

        frame["score_margin"] = frame.apply(
            lambda row: (
                int(row["scoreHome"]) - int(row["scoreAway"])
                if str(row["scoreHome"]).isdigit()
                and str(row["scoreAway"]).isdigit()
                else None
            ),
            axis=1,
        )

        columns = [
            "game_id",
            "event_number",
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
            "action_id",
        ]

        frames_out.append(frame[columns])
        time.sleep(0.8)

    if not frames_out:
        return pd.DataFrame()

    result = pd.concat(frames_out, ignore_index=True)

    unresolved = result[
        (result["event_type"] == 8)
        & result["player2_id"].isna()
    ]

    print(f"Unresolved substitutions: {len(unresolved)}")

    return result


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

    boxscore_path = RAW_DATA_DIR / "player_game_boxscores.csv"
    play_by_play_path = RAW_DATA_DIR / "play_by_play.csv"
    shots_path = RAW_DATA_DIR / "shots.csv"

    if boxscore_path.exists():
        print("Box-score file already exists—skipping download.")
    else:
        download_boxscores(game_ids).to_csv(boxscore_path, index=False)

    if play_by_play_path.exists():
        print("Play-by-play file already exists—skipping download.")
    else:
        download_play_by_play(game_ids).to_csv(play_by_play_path, index=False)

    if shots_path.exists():
        print("Shot file already exists—skipping download.")
    else:
        download_shots(teams).to_csv(shots_path, index=False)

    print("Advanced NBA.com data downloaded.")

if __name__ == "__main__":
    main()
