"""Reconstruct five-player lineup stints from starters and substitution events.

The possession field is an estimate built from play-by-play events. It is suitable
for exploratory analysis but should be validated before publication-quality use.
"""
from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import RAW_DATA_DIR, TEAM_ABBREVIATIONS


def parse_score(value) -> tuple[int, int] | None:
    if pd.isna(value):
        return None
    match = re.match(r"\s*(\d+)\s*-\s*(\d+)\s*", str(value))
    if not match:
        return None
    # NBA play-by-play SCORE is visitor - home.
    return int(match.group(1)), int(match.group(2))


def score_at(events: pd.DataFrame, event_number: int) -> tuple[int, int]:
    prior = events[(events["event_number"] <= event_number) & events["score"].notna()]
    if prior.empty:
        return 0, 0
    parsed = parse_score(prior.iloc[-1]["score"])
    return parsed or (0, 0)


def estimate_team_possessions(events: pd.DataFrame, team_id: int) -> float:
    team_events = events[events["team_id"].fillna(0).astype(float).astype(int) == int(team_id)]
    fga = int(team_events["event_type"].isin([1, 2]).sum())
    fta = int((team_events["event_type"] == 3).sum())
    tov = int((team_events["event_type"] == 5).sum())

    # Offensive rebounds are detected by comparing the rebound team with the
    # team that took the immediately preceding missed shot.
    offensive_rebounds = 0
    ordered = events.sort_values("event_number")
    last_missed_team = None
    for row in ordered.itertuples(index=False):
        if row.event_type == 2:
            last_missed_team = int(row.team_id) if pd.notna(row.team_id) else None
        elif row.event_type == 4:
            rebound_team = int(row.team_id) if pd.notna(row.team_id) else None
            if rebound_team == int(team_id) and last_missed_team == int(team_id):
                offensive_rebounds += 1
            last_missed_team = None
        elif row.event_type not in (6, 8, 9, 10, 11, 12, 13, 18):
            if row.event_type != 3:
                last_missed_team = None

    return max(0.0, fga + 0.44 * fta - offensive_rebounds + tov)


def selected_team_ids(teams: pd.DataFrame) -> set[int]:
    return set(
        teams.loc[teams["abbreviation"].isin(TEAM_ABBREVIATIONS), "team_id"]
        .astype(int)
        .tolist()
    )


def main() -> None:
    games = pd.read_csv(RAW_DATA_DIR / "games.csv", dtype={"game_id": str})
    teams = pd.read_csv(RAW_DATA_DIR / "teams.csv")
    box = pd.read_csv(RAW_DATA_DIR / "player_game_boxscores.csv", dtype={"game_id": str})
    pbp = pd.read_csv(RAW_DATA_DIR / "play_by_play.csv", dtype={"game_id": str})

    game_ids = games["game_id"].str.zfill(10)
    games["game_id"] = game_ids
    box["game_id"] = box["game_id"].str.zfill(10)
    pbp["game_id"] = pbp["game_id"].str.zfill(10)
    selected_ids = selected_team_ids(teams)

    stint_rows: list[dict] = []
    player_rows: list[dict] = []
    next_stint_id = 1

    for game in games.itertuples(index=False):
        game_box = box[box["game_id"] == game.game_id]
        events = pbp[pbp["game_id"] == game.game_id].sort_values("event_number").copy()
        if events.empty:
            continue

        team_ids = [int(game.home_team_id), int(game.away_team_id)]
        lineups: dict[int, list[int]] = {}
        for team_id in team_ids:
            starters = (
                game_box[(game_box["team_id"].astype(int) == team_id) & (game_box["starter"].astype(str).isin(["True", "1", "true"]))]
                .sort_values("minutes", ascending=False)["player_id"]
                .astype(int)
                .tolist()
            )
            if len(starters) < 5:
                starters = (
                    game_box[game_box["team_id"].astype(int) == team_id]
                    .sort_values("minutes", ascending=False)["player_id"]
                    .astype(int)
                    .head(5)
                    .tolist()
                )
            lineups[team_id] = starters[:5]

        start_event = int(events.iloc[0]["event_number"])
        start_elapsed = int(events.iloc[0]["seconds_elapsed_game"])
        period = int(events.iloc[0]["period"])

        def close_stints(end_event: int, end_elapsed: int, current_period: int) -> None:
            nonlocal next_stint_id, start_event, start_elapsed
            segment = events[(events["event_number"] >= start_event) & (events["event_number"] <= end_event)]
            start_away, start_home = score_at(events, start_event - 1)
            end_away, end_home = score_at(events, end_event)

            for team_id in team_ids:
                if team_id not in selected_ids or len(lineups.get(team_id, [])) != 5:
                    continue
                opponent_id = team_ids[1] if team_id == team_ids[0] else team_ids[0]
                if team_id == int(game.home_team_id):
                    points_for = end_home - start_home
                    points_against = end_away - start_away
                else:
                    points_for = end_away - start_away
                    points_against = end_home - start_home

                team_poss = estimate_team_possessions(segment, team_id)
                opp_poss = estimate_team_possessions(segment, opponent_id)
                possessions = (team_poss + opp_poss) / 2.0
                seconds = max(0, end_elapsed - start_elapsed)
                off_rating = 100 * points_for / possessions if possessions else None
                def_rating = 100 * points_against / possessions if possessions else None

                stint_rows.append({
                    "stint_id": next_stint_id,
                    "game_id": game.game_id,
                    "team_id": team_id,
                    "opponent_team_id": opponent_id,
                    "period": current_period,
                    "start_event_number": start_event,
                    "end_event_number": end_event,
                    "start_seconds_elapsed": start_elapsed,
                    "end_seconds_elapsed": end_elapsed,
                    "seconds_played": seconds,
                    "points_for": points_for,
                    "points_against": points_against,
                    "estimated_possessions": round(possessions, 3),
                    "offensive_rating": round(off_rating, 3) if off_rating is not None else None,
                    "defensive_rating": round(def_rating, 3) if def_rating is not None else None,
                    "net_rating": round(off_rating - def_rating, 3) if off_rating is not None else None,
                    "expected_points_for": None,
                    "shot_quality_per_attempt": None,
                })
                for slot, player_id in enumerate(lineups[team_id], 1):
                    player_rows.append({
                        "stint_id": next_stint_id,
                        "team_id": team_id,
                        "player_id": player_id,
                        "lineup_slot": slot,
                    })
                next_stint_id += 1

        for row in events.itertuples(index=False):
            event_number = int(row.event_number)
            elapsed = int(row.seconds_elapsed_game)
            row_period = int(row.period)

            period_changed = row_period != period
            substitution = int(row.event_type) == 8
            if period_changed or substitution:
                close_stints(max(start_event, event_number - 1), elapsed, period)
                start_event = event_number
                start_elapsed = elapsed
                period = row_period

            if substitution and pd.notna(row.team_id):
                team_id = int(row.team_id)
                player_out = int(row.player1_id) if pd.notna(row.player1_id) else None
                player_in = int(row.player2_id) if pd.notna(row.player2_id) else None
                current = lineups.get(team_id, [])
                if player_out in current and player_in:
                    current[current.index(player_out)] = player_in
                elif player_in and player_in not in current and len(current) < 5:
                    current.append(player_in)
                lineups[team_id] = list(dict.fromkeys(current))[:5]

        final = events.iloc[-1]
        close_stints(int(final["event_number"]), int(final["seconds_elapsed_game"]), int(final["period"]))

    pd.DataFrame(stint_rows).to_csv(RAW_DATA_DIR / "lineup_stints.csv", index=False)
    pd.DataFrame(player_rows).to_csv(RAW_DATA_DIR / "lineup_stint_players.csv", index=False)
    print(f"Created {len(stint_rows)} lineup stints.")


if __name__ == "__main__":
    main()
