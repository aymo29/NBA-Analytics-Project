"""Refresh the complete 2024–25 regular season from official NBA feeds.

Responses are cached individually so interrupted downloads resume. Raw CSVs
are built in a staging directory and validated before the pipeline publishes
anything. The NBA Cup championship is excluded by the regular-season game log.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import logging
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEASON = "2024-25"
LOGGER = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nba.com/"}
EVENTS = {"freethrow": 3, "rebound": 4, "turnover": 5, "foul": 6,
          "violation": 7, "substitution": 8, "timeout": 9, "jumpball": 10, "ejection": 11}
STAT_KEYS = {
    "points": "points", "field_goals_made": "fieldGoalsMade",
    "field_goals_attempted": "fieldGoalsAttempted", "three_pointers_made": "threePointersMade",
    "three_pointers_attempted": "threePointersAttempted", "free_throws_made": "freeThrowsMade",
    "free_throws_attempted": "freeThrowsAttempted", "offensive_rebounds": "reboundsOffensive",
    "defensive_rebounds": "reboundsDefensive", "assists": "assists", "steals": "steals",
    "blocks": "blocks", "turnovers": "turnovers", "personal_fouls": "foulsPersonal",
    "plus_minus": "plusMinusPoints",
}


class NBAFeed:
    def __init__(self, directory, minimum_gap=0.30):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.minimum_gap = minimum_gap

    def pace(self, extra_delay=0.0):
        with self.lock:
            delay = max(0, self.next_request - time.monotonic(), extra_delay)
            if delay:
                time.sleep(delay)
            self.next_request = time.monotonic() + self.minimum_gap

    def get(self, name, url, refresh=False):
        path = self.directory / (name + ".json.gz")
        if path.is_file() and not refresh:
            return json.loads(gzip.decompress(path.read_bytes()))
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            self.pace()
            try:
                request = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(request, timeout=45) as response:
                    payload = response.read()
                result = json.loads(payload)
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(gzip.compress(payload, mtime=0))
                temporary.replace(path)
                return result
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                    raise
                delay = max(float(error.headers.get("Retry-After", 0) or 0), 2 ** (attempt + 1))
                LOGGER.warning("NBA feed %s returned %s; waiting %.0fs", name, error.code, delay)
                self.pace(delay)
            except (OSError, ValueError) as error:
                if attempt == 3:
                    raise RuntimeError(f"Could not load NBA feed {name}") from error
                self.pace(2 ** (attempt + 1))
        raise RuntimeError(f"NBA feed {name} was not downloaded")


def result_frame(payload):
    result = payload["resultSets"][0]
    return pd.DataFrame(result["rowSet"], columns=result["headers"])


def game_catalog(feed, teams, refresh=True):
    parameters = {"Counter": 0, "DateFrom": "", "DateTo": "", "Direction": "ASC",
                  "LeagueID": "00", "PlayerOrTeam": "T", "Season": SEASON,
                  "SeasonType": "Regular Season", "Sorter": "DATE"}
    url = "https://stats.nba.com/stats/leaguegamelog?" + urllib.parse.urlencode(parameters)
    raw = result_frame(feed.get("team_games", url, refresh))
    raw = raw[raw["GAME_ID"].astype(str).str.startswith("00224")].copy()
    table = raw.rename(columns={"GAME_ID": "game_id", "GAME_DATE": "game_date",
                               "TEAM_ID": "team_id", "MATCHUP": "matchup", "PTS": "team_points",
                               "WL": "win_loss"})
    table["game_id"] = table["game_id"].astype(str).str.zfill(10)
    table["game_date"] = pd.to_datetime(table["game_date"]).dt.strftime("%Y-%m-%d")
    table["season"] = SEASON
    table["season_type"] = "Regular Season"
    table["home_away"] = table["matchup"].map(lambda item: "Away" if "@" in item else "Home")
    table["opponent_abbreviation"] = table["matchup"].str.extract(r"(?:vs\.|@)\s+([A-Z]{2,3})")
    ids = teams.set_index("abbreviation")["team_id"].to_dict()
    table["opponent_team_id"] = table["opponent_abbreviation"].map(ids)
    table["opponent_points"] = (table["team_points"] - table["PLUS_MINUS"]).round().astype(int)
    columns = ["game_id", "game_date", "season", "season_type", "team_id", "opponent_team_id",
               "opponent_abbreviation", "matchup", "home_away", "team_points", "opponent_points", "win_loss"]
    table = table[columns].sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    if table.duplicated(["game_id", "team_id"]).any() or table["opponent_team_id"].isna().any():
        raise ValueError("The official game log contains invalid or duplicated team-game identities")
    counts = table.groupby("team_id").size()
    if len(counts) != 30 or not counts.eq(82).all() or table["game_id"].nunique() != 1230:
        raise ValueError("Expected all 30 teams, 82 regular-season games each, and 1,230 unique games")
    games = []
    for game_id, group in table.groupby("game_id", sort=True):
        if len(group) == 2 and set(group["home_away"]) != {"Home", "Away"}:
            # Neutral-site games can label both teams as away in NBA Stats.
            box = feed.get(f"boxscore/{game_id}", f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json")["game"]
            home_id = int(box["homeTeam"]["teamId"])
            away_id = int(box["awayTeam"]["teamId"])
            if {home_id, away_id} != set(group["team_id"]):
                raise ValueError(f"Neutral-site game {game_id} has inconsistent team identities")
            group = group.copy()
            group["home_away"] = group["team_id"].map(lambda team_id: "Home" if team_id == home_id else "Away")
            table.loc[group.index, "home_away"] = group["home_away"]
            LOGGER.info("Resolved neutral-site home/away designation from NBA box score: %s", game_id)
        if len(group) != 2 or set(group["home_away"]) != {"Home", "Away"}:
            raise ValueError(f"Game {game_id} does not contain both team perspectives")
        home = group[group["home_away"].eq("Home")].iloc[0]
        away = group[group["home_away"].eq("Away")].iloc[0]
        if home.team_points != away.opponent_points or away.team_points != home.opponent_points:
            raise ValueError(f"Game {game_id} has inconsistent final scores")
        games.append({"game_id": game_id, "game_date": home.game_date, "season": SEASON,
                      "season_type": "Regular Season", "home_team_id": int(home.team_id),
                      "away_team_id": int(away.team_id), "home_points": int(home.team_points),
                      "away_points": int(away.team_points), "source_id": 1})
    return table, pd.DataFrame(games).sort_values(["game_date", "game_id"]).reset_index(drop=True)


def iso_minutes(text):
    if not text:
        return 0.0
    if re.fullmatch(r"\d+:\d{2}(?:\.\d+)?", str(text)):
        minutes, seconds = str(text).split(":")
        return float(minutes) + float(seconds) / 60
    match = re.fullmatch(r"PT(?:(\d+)M)?([\d.]+)S", str(text))
    if not match:
        raise ValueError(f"Unsupported NBA playing time: {text}")
    return (float(match.group(1) or 0) * 60 + float(match.group(2))) / 60


class MinuteCorrectionRequired(ValueError):
    """The archived live box score needs official corrected playing times."""


def corrected_box_minutes(payload, corrected):
    result = deepcopy(payload)
    for side in ["homeTeam", "awayTeam"]:
        source = corrected["boxScoreTraditional"][side]
        target = result["game"][side]
        if int(source["teamId"]) != int(target["teamId"]):
            raise ValueError("Corrected box score has inconsistent team identities")
        minutes = {int(player["personId"]): player["statistics"].get("minutes", "")
                   for player in source["players"]}
        for player in target["players"]:
            player["statistics"]["minutes"] = minutes.get(int(player["personId"]), "")
    return result


def normalize_boxscore(payload, game, official=None):
    data = payload["game"]
    if str(data["gameId"]).zfill(10) != str(game.game_id) or data["gameStatus"] != 3:
        raise ValueError(f"Box score {game.game_id} is not the requested completed game")
    rows, players = [], []
    for side, team_id, points in [("homeTeam", game.home_team_id, game.home_points),
                                  ("awayTeam", game.away_team_id, game.away_points)]:
        team = data[side]
        if int(team["teamId"]) != int(team_id) or (official is None and int(team["score"]) != int(points)):
            raise ValueError(f"Box score {game.game_id} disagrees with the season game log")
        starters = 0
        for player in team["players"]:
            player_id = int(player["personId"])
            statistics = player.get("statistics", {})
            starter = str(player.get("starter", "0")) == "1"
            starters += int(starter)
            row = {"game_id": str(game.game_id), "team_id": int(team_id), "player_id": player_id,
                   "starter": starter, "position": player.get("position") or None,
                   "minutes": iso_minutes(statistics.get("minutes"))}
            row.update({column: statistics.get(key, 0) for column, key in STAT_KEYS.items()})
            if official is not None:
                canonical = official.get((int(team_id), player_id))
                if canonical is not None:
                    rounded_minutes = canonical.get("minutes_rounded")
                    if rounded_minutes is not None and abs(row["minutes"] - rounded_minutes) > 1.0:
                        raise MinuteCorrectionRequired(f"Playing-time correction required: {game.game_id}/{player_id}")
                    row.update({key: value for key, value in canonical.items() if key != "minutes_rounded"})
                elif row["minutes"] > 0:
                    raise ValueError(f"Player {player_id} played in {game.game_id} but is missing from the official player game log")
            rows.append(row)
            players.append({"player_id": player_id, "full_name": player["name"],
                            "first_name": player.get("firstName", ""),
                            "last_name": player.get("familyName", ""), "is_active": True})
        if starters != 5:
            raise ValueError(f"Box score {game.game_id}/{team_id} has {starters} starters")
        team_rows = [row for row in rows if row["team_id"] == int(team_id)]
        if "period" in data:
            expected_minutes = 5 * (48 + max(int(data["period"]) - 4, 0) * 5)
            if abs(sum(row["minutes"] for row in team_rows) - expected_minutes) > 0.2:
                raise MinuteCorrectionRequired(f"Team playing-time total requires correction: {game.game_id}/{team_id}")
        if sum(row["points"] for row in team_rows) != int(points):
            raise ValueError(f"Player box-score points do not sum to the final score in {game.game_id}/{team_id}")
    return rows, players


def validate_event_chronology(rows, game_id):
    previous_period, previous_elapsed = 0, -1.0
    for row in rows:
        if row["period"] < previous_period or row["seconds_elapsed_game"] < previous_elapsed:
            raise ValueError(f"NBA play-by-play clock/order correction is required: {game_id}")
        previous_period, previous_elapsed = row["period"], row["seconds_elapsed_game"]


def normalize_playbyplay(payload, game, verify_score=True):
    data = payload["game"]
    if str(data["gameId"]).zfill(10) != str(game.game_id):
        raise ValueError("Play-by-play game ID does not match the request")
    actions = sorted(data["actions"], key=lambda row: (row["orderNumber"], row["actionNumber"]))
    groups = {}
    for action in actions:
        if action["actionType"] == "substitution":
            key = (int(action["period"]), action["clock"], int(action["teamId"]))
            groups.setdefault(key, []).append(action)
    substitutions, period_starters = {}, []
    for (period, clock, team_id), group in groups.items():
        outgoing = [row for row in group if row["subType"] == "out"]
        incoming = [row for row in group if row["subType"] == "in"]
        opening_clock = "PT12M00.00S" if period <= 4 else "PT05M00.00S"
        if not outgoing and clock == opening_clock:
            opening = sorted({int(row["personId"]) for row in incoming})
            if len(opening) == 5:
                period_starters.extend({"game_id": str(game.game_id), "team_id": team_id,
                                        "period": period, "player_id": player_id} for player_id in opening)
            continue
        if len(outgoing) != len(incoming):
            raise ValueError(f"Unpaired substitutions in {game.game_id}/{team_id}, period {period}, {clock}")
        for old, new in zip(outgoing, incoming):
            substitutions[int(old["actionNumber"])] = int(new["personId"])
    rows = []
    for action_index, action in enumerate(actions, 1):
        kind = action["actionType"]
        if kind == "substitution" and action["subType"] == "in":
            continue
        if kind == "substitution" and int(action["actionNumber"]) not in substitutions:
            continue
        period = int(action["period"])
        remaining = iso_minutes(action["clock"]) * 60
        elapsed = min(period - 1, 4) * 720 + max(period - 5, 0) * 300 + (720 if period <= 4 else 300) - remaining
        clock_minutes = int(remaining // 60)
        clock_seconds = int(remaining % 60)
        if kind in {"2pt", "3pt"}:
            event_type = 1 if action.get("shotResult") == "Made" else 2
        elif kind == "period":
            event_type = 12 if action.get("subType") == "start" else 13
        else:
            event_type = EVENTS.get(kind, 0)
        team_id = int(action.get("teamId") or 0)
        description = action.get("description", "")
        rows.append({"game_id": str(game.game_id), "event_number": int(action["actionNumber"]),
                     "period": period, "clock": f"{clock_minutes}:{clock_seconds:02d}",
                     "seconds_elapsed_game": round(elapsed, 2), "event_type": event_type,
                     "shot_value": 3 if kind == "3pt" else 2 if kind == "2pt" else None,
                     "event_action_type": 0, "team_id": team_id or None,
                     "player1_id": int(action.get("personId") or 0) or None,
                     "player2_id": substitutions.get(int(action["actionNumber"])), "player3_id": None,
                     "home_description": description if team_id == int(game.home_team_id) else None,
                     "visitor_description": description if team_id == int(game.away_team_id) else None,
                     "neutral_description": description if not team_id else None,
                     "score": f"{action['scoreAway']} - {action['scoreHome']}",
                     "score_margin": int(action["scoreHome"]) - int(action["scoreAway"]),
                     "action_id": action_index})
    if not rows or (verify_score and rows[-1]["score"] != f"{game.away_points} - {game.home_points}"):
        raise ValueError(f"Play-by-play {game.game_id} final score disagrees with the game log")
    if verify_score:
        validate_event_chronology(rows, game.game_id)
    return rows, period_starters


def player_game_log(feed, refresh):
    parameters = {"Counter": 0, "DateFrom": "", "DateTo": "", "Direction": "ASC",
                  "LeagueID": "00", "PlayerOrTeam": "P", "Season": SEASON,
                  "SeasonType": "Regular Season", "Sorter": "DATE"}
    url = "https://stats.nba.com/stats/leaguegamelog?" + urllib.parse.urlencode(parameters)
    frame = result_frame(feed.get("player_games", url, refresh))
    mapping = {"points": "PTS", "field_goals_made": "FGM", "field_goals_attempted": "FGA",
               "three_pointers_made": "FG3M", "three_pointers_attempted": "FG3A",
               "free_throws_made": "FTM", "free_throws_attempted": "FTA", "offensive_rebounds": "OREB",
               "defensive_rebounds": "DREB", "assists": "AST", "steals": "STL", "blocks": "BLK",
               "turnovers": "TOV", "personal_fouls": "PF", "plus_minus": "PLUS_MINUS"}
    records = {}
    for row in frame.to_dict("records"):
        game_id = str(row["GAME_ID"]).zfill(10)
        records.setdefault(game_id, {})[(int(row["TEAM_ID"]), int(row["PLAYER_ID"]))] = {
            **{column: row[source] for column, source in mapping.items()},
            "minutes_rounded": float(row["MIN"])}
    return records


def season_positions(feed, teams, refresh):
    """Load season-specific roster positions, including players who never start."""
    rows = []
    for team in teams.sort_values("abbreviation").itertuples(index=False):
        parameters = {"LeagueID": "00", "Season": SEASON, "TeamID": int(team.team_id)}
        url = "https://stats.nba.com/stats/commonteamroster?" + urllib.parse.urlencode(parameters)
        was_cached = (feed.directory / f"roster/{team.abbreviation}.json.gz").is_file()
        frame = result_frame(feed.get(f"roster/{team.abbreviation}", url, refresh))
        for row in frame.to_dict("records"):
            rows.append({"team_id": int(team.team_id), "player_id": int(row["PLAYER_ID"]),
                         "position": str(row.get("POSITION") or "UNKNOWN")})
        LOGGER.info("Loaded official 2024–25 roster roles: %s", team.abbreviation)
        if refresh or not was_cached:
            time.sleep(1.0)
    return pd.DataFrame(rows).drop_duplicates(["team_id", "player_id"])


def complete_missing_positions(feed, boxscores, positions, refresh=False):
    """Resolve departed bench players absent from final season rosters."""
    missing = boxscores["position"].fillna("").astype(str).str.upper().isin(["", "UNKNOWN"])
    player_ids = sorted(boxscores.loc[missing & boxscores["minutes"].gt(0), "player_id"].unique())
    fallback = {}
    for player_id in player_ids:
        url = f"https://stats.nba.com/stats/commonplayerinfo?PlayerID={int(player_id)}&LeagueID=00"
        frame = result_frame(feed.get(f"player_info/{int(player_id)}", url, refresh))
        position = str(frame.iloc[0]["POSITION"] or "").strip()
        if not position or position.upper() == "UNKNOWN":
            raise ValueError(f"The NBA player record has no position for {player_id}")
        fallback[int(player_id)] = position
        LOGGER.info("Resolved departed player's official position: %s (%s)", int(player_id), position)
    boxscores = boxscores.copy()
    boxscores.loc[missing, "position"] = boxscores.loc[missing, "player_id"].map(fallback)
    additions = boxscores.loc[missing & boxscores["position"].notna(), ["team_id", "player_id", "position"]].drop_duplicates()
    positions = pd.concat([positions, additions], ignore_index=True).drop_duplicates(["team_id", "player_id"], keep="first")
    return boxscores, positions


def normalize_stats_playbyplay(payload, game, live, roster):
    """Use the corrected Stats play-by-play when the live archive is stale."""
    try:
        live_rows, _ = normalize_playbyplay(live, game, verify_score=False)
        incoming_lookup = {row["event_number"]: row["player2_id"] for row in live_rows if row["event_type"] == 8}
    except ValueError:
        incoming_lookup = {}
    def cleaned(name):
        value = unicodedata.normalize("NFKD", name)
        value = "".join(item for item in value if not unicodedata.combining(item))
        value = re.sub(r"\s+", " ", value.lower().replace(".", "").replace("'", "")).strip()
        return re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", value)
    result = []
    home_score, away_score = 0, 0
    for index, action in enumerate(sorted(payload["game"]["actions"], key=lambda item: item["actionId"]), 1):
        kind = action["actionType"].lower().replace(" ", "")
        description = action.get("description", "")
        team_id = int(action.get("teamId") or 0)
        incoming = None
        if kind == "substitution":
            match = re.search(r"SUB:\s*(.*?)\s+FOR\s+", description, flags=re.I)
            if not match:
                raise ValueError(f"Could not resolve corrected substitution in {game.game_id}")
            name = cleaned(match.group(1))
            parts = name.split()
            candidates = [int(player["personId"]) for player in roster[team_id]
                          if cleaned(player["name"]).endswith(name)
                          or (cleaned(player["name"]).split()[-1] == parts[-1]
                              and len(parts) > 1 and cleaned(player["name"]).startswith(parts[0]))]
            # Corrected Stats descriptions take precedence over stale paired
            # live substitutions, whose order can change after an NBA correction.
            if len(candidates) == 1:
                incoming = candidates[0]
            elif incoming_lookup.get(int(action["actionNumber"])) in candidates:
                incoming = incoming_lookup[int(action["actionNumber"])]
            else:
                raise ValueError(f"Ambiguous corrected substitution in {game.game_id}: {description}")
        event_type = {"madeshot": 1, "missedshot": 2}.get(kind, EVENTS.get(kind, 0))
        if kind == "period":
            event_type = 12 if action.get("subType") == "start" else 13
        if str(action.get("scoreHome", "")).isdigit() and str(action.get("scoreAway", "")).isdigit():
            home_score, away_score = int(action["scoreHome"]), int(action["scoreAway"])
        period = int(action["period"])
        remaining = iso_minutes(action["clock"]) * 60
        elapsed = min(period - 1, 4) * 720 + max(period - 5, 0) * 300 + (720 if period <= 4 else 300) - remaining
        result.append({"game_id": str(game.game_id), "event_number": int(action["actionNumber"]),
                       "period": period, "clock": f"{int(remaining // 60)}:{int(remaining % 60):02d}",
                       "seconds_elapsed_game": round(elapsed, 2), "event_type": event_type,
                       "shot_value": int(action.get("shotValue") or 0) or None,
                       "event_action_type": 0, "team_id": team_id or None,
                       "player1_id": int(action.get("personId") or 0) or None,
                       "player2_id": incoming, "player3_id": None,
                       "home_description": description if action.get("location") == "h" else None,
                       "visitor_description": description if action.get("location") == "v" else None,
                       "neutral_description": description if action.get("location") not in {"h", "v"} else None,
                       "score": f"{away_score} - {home_score}", "score_margin": home_score - away_score,
                       "action_id": index})
    if not result or (home_score, away_score) != (int(game.home_points), int(game.away_points)):
        raise ValueError(f"Corrected NBA Stats play-by-play does not match final score: {game.game_id}")
    validate_event_chronology(result, game.game_id)
    return result


def download_shots(feed, teams, refresh):
    frames = []
    for team in teams.sort_values("abbreviation").itertuples(index=False):
        parameters = dict(AheadBehind="", ClutchTime="", ContextFilter="", ContextMeasure="FGA",
                          DateFrom="", DateTo="", EndPeriod=0, EndRange=0, GameID="", GameSegment="",
                          LastNGames=0, LeagueID="00", Location="", Month=0, OpponentTeamID=0,
                          Outcome="", Period=0, PlayerID=0, PlayerPosition="", PointDiff="", Position="",
                          RangeType=0, RookieYear="", Season=SEASON, SeasonSegment="",
                          SeasonType="Regular Season", StartPeriod=0, StartRange=0,
                          TeamID=int(team.team_id), VsConference="", VsDivision="")
        url = "https://stats.nba.com/stats/shotchartdetail?" + urllib.parse.urlencode(parameters)
        LOGGER.info("Refreshing official shot chart: %s", team.abbreviation)
        was_cached = (feed.directory / f"shots/{team.abbreviation}.json.gz").is_file()
        frames.append(result_frame(feed.get(f"shots/{team.abbreviation}", url, refresh)))
        if refresh or not was_cached:
            time.sleep(1.0)
    raw = pd.concat(frames, ignore_index=True)
    mapping = {"GAME_ID": "game_id", "GAME_EVENT_ID": "event_number", "TEAM_ID": "team_id",
               "PLAYER_ID": "player_id", "PERIOD": "period", "MINUTES_REMAINING": "minutes_remaining",
               "SECONDS_REMAINING": "seconds_remaining", "ACTION_TYPE": "action_type",
               "SHOT_TYPE": "shot_type", "SHOT_ZONE_BASIC": "shot_zone_basic",
               "SHOT_ZONE_AREA": "shot_zone_area", "SHOT_ZONE_RANGE": "shot_zone_range",
               "SHOT_DISTANCE": "shot_distance", "LOC_X": "loc_x", "LOC_Y": "loc_y",
               "SHOT_MADE_FLAG": "shot_made"}
    raw = raw.rename(columns=mapping)
    raw["game_id"] = raw["game_id"].astype(str).str.zfill(10)
    raw["points_value"] = raw["shot_type"].str.extract(r"(2|3)").astype(int)
    return raw[[*mapping.values(), "points_value"]].sort_values(["game_id", "event_number"]).reset_index(drop=True)


def refresh_season(output, cache, workers=8, force=False, download_only=False, from_cache=False):
    feed = NBAFeed(cache)
    teams = pd.read_csv(ROOT / "data/raw/teams.csv")
    game_teams, games = game_catalog(feed, teams, refresh=not from_cache)
    LOGGER.info("Official catalog: %s games, %s team-game records, 30 teams", len(games), len(game_teams))
    fingerprint_path = Path(cache) / "catalog_fingerprints.json"
    previous = json.loads(fingerprint_path.read_text()) if fingerprint_path.is_file() else {}
    fingerprints = {}
    for game_id, group in game_teams.groupby("game_id"):
        fingerprints[game_id] = hashlib.sha256(group.sort_values("team_id").to_csv(index=False).encode()).hexdigest()
    def download(game):
        changed = force or previous.get(game.game_id, fingerprints[game.game_id]) != fingerprints[game.game_id]
        box = feed.get(f"boxscore/{game.game_id}", f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game.game_id}.json", changed)
        pbp = feed.get(f"playbyplay/{game.game_id}", f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{game.game_id}.json", changed)
        return game.game_id
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download, game) for game in games.itertuples(index=False)]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 25 == 0 or count == len(games):
                LOGGER.info("Cached %s/%s completed NBA games", count, len(games))
    fingerprint_path.write_text(json.dumps(fingerprints, sort_keys=True) + "\n")
    if download_only:
        return
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shots = download_shots(feed, teams, refresh=not from_cache)
    official_players = player_game_log(feed, refresh=not from_cache)
    positions = season_positions(feed, teams, refresh=not from_cache)
    shot_counts = shots.groupby(["game_id", "team_id"]).agg(attempts=("shot_made", "size"), makes=("shot_made", "sum"))
    shot_signatures = {str(game_id): {(int(row.event_number), int(row.team_id), int(row.player_id), int(row.shot_made), int(row.points_value))
                                    for row in frame.itertuples(index=False)}
                       for game_id, frame in shots.groupby("game_id")}
    def matching_shots(rows, game_id):
        actual = {(int(row["event_number"]), int(row["team_id"]), int(row["player1_id"]),
                   int(row["event_type"] == 1), int(row["shot_value"] or 0))
                  for row in rows if row["event_type"] in {1, 2}}
        return actual == shot_signatures[str(game_id)]
    boxes, events, opening_players, player_rows = [], [], [], []
    corrected_games, corrected_boxes = [], []
    for game in games.itertuples(index=False):
        box = feed.get(f"boxscore/{game.game_id}", "")
        pbp = feed.get(f"playbyplay/{game.game_id}", "")
        minute_correction = False
        try:
            rows, roster = normalize_boxscore(box, game, official_players.get(str(game.game_id)))
        except MinuteCorrectionRequired as error:
            LOGGER.info("Using corrected NBA Stats playing times for %s: %s", game.game_id, error)
            url = f"https://stats.nba.com/stats/boxscoretraditionalv3?GameID={game.game_id}&StartPeriod=0&EndPeriod=0&StartRange=0&EndRange=0&RangeType=0"
            corrected = feed.get(f"stats_box/{game.game_id}", url, force)
            box = corrected_box_minutes(box, corrected)
            rows, roster = normalize_boxscore(box, game, official_players.get(str(game.game_id)))
            corrected_boxes.append(str(game.game_id))
            minute_correction = True
        boxes.extend(rows)
        player_rows.extend(roster)
        try:
            if minute_correction:
                raise ValueError("Corrected playing times require the canonical substitution history")
            rows, starters = normalize_playbyplay(pbp, game)
            if not matching_shots(rows, game.game_id):
                raise ValueError("Live shot identities, results, or point values require the corrected Stats feed")
            for team_id in [int(game.home_team_id), int(game.away_team_id)]:
                actual = [row for row in rows if row["team_id"] == team_id and row["event_type"] in {1, 2}]
                expected = shot_counts.loc[(str(game.game_id), team_id)]
                if len(actual) != expected.attempts or sum(row["event_type"] == 1 for row in actual) != expected.makes:
                    raise ValueError("Live shot totals require the corrected Stats feed")
        except ValueError as error:
            LOGGER.info("Using the corrected NBA Stats feed for %s: %s", game.game_id, error)
            url = f"https://stats.nba.com/stats/playbyplayv3?GameID={game.game_id}&StartPeriod=0&EndPeriod=0"
            corrected = feed.get(f"stats_pbp/{game.game_id}", url, force)
            roster_by_team = {int(box["game"][side]["teamId"]): box["game"][side]["players"] for side in ["homeTeam", "awayTeam"]}
            rows = normalize_stats_playbyplay(corrected, game, pbp, roster_by_team)
            if not matching_shots(rows, game.game_id):
                raise ValueError(f"Corrected play-by-play shot events disagree with the official shot chart: {game.game_id}")
            starters = []
            corrected_games.append(str(game.game_id))
        events.extend(rows)
        opening_players.extend(starters)
    boxscores = pd.DataFrame(boxes)
    exact_positions = positions.set_index(["team_id", "player_id"])["position"].to_dict()
    general_positions = positions.groupby("player_id")["position"].first().to_dict()
    boxscores["position"] = [position if pd.notna(position) and str(position).strip()
                             else exact_positions.get((int(team_id), int(player_id)), general_positions.get(int(player_id)))
                             for team_id, player_id, position in zip(boxscores["team_id"], boxscores["player_id"], boxscores["position"])]
    boxscores, positions = complete_missing_positions(feed, boxscores, positions, refresh=force)
    players = pd.concat([pd.read_csv(ROOT / "data/raw/players.csv"), pd.DataFrame(player_rows)])
    players = players.drop_duplicates("player_id", keep="last").sort_values("player_id")
    if not shots["game_id"].isin(games["game_id"]).all() or shots.duplicated(["game_id", "event_number"]).any():
        raise ValueError("Shot charts contain out-of-season or duplicate observations")
    totals = shots.groupby(["game_id", "team_id"]).agg(attempts=("shot_made", "size"), makes=("shot_made", "sum"))
    official = boxscores.groupby(["game_id", "team_id"])[["field_goals_attempted", "field_goals_made"]].sum()
    joined = totals.join(official, how="outer")
    if joined.isna().any().any() or not (joined["attempts"].eq(joined["field_goals_attempted"]) & joined["makes"].eq(joined["field_goals_made"])).all():
        raise ValueError("Official shot-chart totals do not match box-score attempts and makes")
    tables = {"teams": teams, "players": players, "game_teams": game_teams, "games": games,
              "player_game_boxscores": boxscores, "play_by_play": pd.DataFrame(events),
              "period_starters": pd.DataFrame(opening_players, columns=["game_id", "team_id", "period", "player_id"]),
              "player_positions": positions, "shots": shots}
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
        LOGGER.info("Prepared %s: %s rows", name, len(frame))
    manifest = {"season": SEASON, "season_type": "Regular Season", "teams": 30,
                "games": 1230, "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": "Official NBA Stats team/player game logs and shot charts; NBA live-data box scores and play-by-play with corrected Stats feeds where needed",
                "corrected_stats_playbyplay_games": corrected_games,
                "corrected_stats_boxscore_games": corrected_boxes,
                "player_position_fallback": "Official NBA CommonPlayerInfo positions for departed bench players absent from final season rosters",
                "refresh_mode": "cached verified source responses" if from_cache else "fresh official reference feeds",
                "table_rows": {name: len(frame) for name, frame in tables.items()},
                "source_sha256": {str(path.relative_to(Path(cache))): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sorted(Path(cache).rglob("*.json.gz"))}}
    (output / "ingestion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    LOGGER.info("All 30 teams passed season, score, starter, and shot-total checks")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/staging/raw")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache/2024-25")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--force", action="store_true", help="Refetch final-game feeds to pick up historical corrections")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--from-cache", action="store_true", help="Rebuild verified raw tables from previously downloaded official responses")
    args = parser.parse_args()
    refresh_season(args.output, args.cache, args.workers, args.force, args.download_only, args.from_cache)


if __name__ == "__main__":
    main()
