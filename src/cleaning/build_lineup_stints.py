"""Reconstruct five-player lineup stints from starters and substitutions.

NBA play-by-play event numbers are not always chronological because corrected
actions can be inserted later. This builder deduplicates and orders actions by
action_id, then preserves the original event numbers on the output stints.

Possessions are play-by-play estimates intended for exploratory analysis.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

import pandas as pd


SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import RAW_DATA_DIR, TEAM_ABBREVIATIONS


def parse_score(value) -> tuple[int, int] | None:
    if pd.isna(value):
        return None

    match = re.match(
        r"\s*(\d+)\s*-\s*(\d+)\s*",
        str(value),
    )

    if not match:
        return None

    # NBA play-by-play score is visitor - home.
    return int(match.group(1)), int(match.group(2))


def score_at_sequence(
    events: pd.DataFrame,
    sequence: int,
) -> tuple[int, int]:
    prior = events[
        (events["sequence_order"] <= sequence)
        & events["score"].notna()
    ]

    if prior.empty:
        return 0, 0

    parsed = parse_score(prior.iloc[-1]["score"])
    return parsed or (0, 0)


def estimate_team_possessions(
    events: pd.DataFrame,
    team_id: int,
) -> float:
    event_team_ids = pd.to_numeric(
        events["team_id"],
        errors="coerce",
    ).fillna(0).astype(int)

    team_events = events[event_team_ids == int(team_id)]

    field_goal_attempts = int(
        team_events["event_type"].isin([1, 2]).sum()
    )
    free_throw_attempts = int(
        (team_events["event_type"] == 3).sum()
    )
    turnovers = int(
        (team_events["event_type"] == 5).sum()
    )

    offensive_rebounds = 0
    last_missed_team = None

    ordered = events.sort_values("sequence_order")

    for row in ordered.itertuples(index=False):
        event_type = int(row.event_type)

        if event_type == 2:
            last_missed_team = (
                int(row.team_id)
                if pd.notna(row.team_id)
                else None
            )

        elif event_type == 4:
            rebound_team = (
                int(row.team_id)
                if pd.notna(row.team_id)
                else None
            )

            if (
                rebound_team == int(team_id)
                and last_missed_team == int(team_id)
            ):
                offensive_rebounds += 1

            last_missed_team = None

        elif event_type not in (
            6,
            8,
            9,
            10,
            11,
            12,
            13,
            18,
        ):
            if event_type != 3:
                last_missed_team = None

    possessions = (
        field_goal_attempts
        + 0.44 * free_throw_attempts
        - offensive_rebounds
        + turnovers
    )

    return max(0.0, possessions)


def selected_team_ids(teams: pd.DataFrame) -> set[int]:
    return set(
        teams.loc[
            teams["abbreviation"].isin(TEAM_ABBREVIATIONS),
            "team_id",
        ]
        .astype(int)
        .tolist()
    )


def prepare_events(
    play_by_play: pd.DataFrame,
    game_id: str,
) -> tuple[pd.DataFrame, int]:
    events = play_by_play[
        play_by_play["game_id"] == game_id
    ].copy()

    if events.empty:
        return events, 0

    if events["action_id"].isna().any():
        missing = int(events["action_id"].isna().sum())
        raise RuntimeError(
            f"Game {game_id} contains {missing} actions "
            "without action_id."
        )

    # Keep the earliest event-number occurrence when the API repeats an
    # action later in the response.
    events = events.sort_values(
        ["event_number", "action_id"]
    )

    duplicate_action = events.duplicated(
        subset=["action_id"],
        keep="first",
    )
    removed_actions = int(duplicate_action.sum())
    events = events[~duplicate_action].copy()

    # action_id is the reliable chronological ordering field.
    events = events.sort_values(
        ["action_id", "event_number"]
    ).reset_index(drop=True)

    events["sequence_order"] = range(1, len(events) + 1)

    elapsed_regression = (
        events["seconds_elapsed_game"]
        .diff()
        .fillna(0)
        < 0
    )
    period_regression = (
        events["period"]
        .diff()
        .fillna(0)
        < 0
    )

    if elapsed_regression.any() or period_regression.any():
        bad_rows = events[
            elapsed_regression | period_regression
        ][
            [
                "event_number",
                "action_id",
                "period",
                "clock",
                "seconds_elapsed_game",
            ]
        ]

        raise RuntimeError(
            "Chronology is invalid after action_id ordering in "
            f"game {game_id}:\n{bad_rows.to_string(index=False)}"
        )

    return events, removed_actions


def build_starting_lineup(
    game_box: pd.DataFrame,
    team_id: int,
) -> list[int]:
    team_box = game_box[
        game_box["team_id"].astype(int) == int(team_id)
    ].copy()

    starters = (
        team_box[
            team_box["starter"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        ]
        .sort_values("minutes", ascending=False)["player_id"]
        .astype(int)
        .tolist()
    )

    starters = list(dict.fromkeys(starters))

    if len(starters) < 5:
        candidates = (
            team_box.sort_values("minutes", ascending=False)[
                "player_id"
            ]
            .astype(int)
            .tolist()
        )

        for player_id in candidates:
            if player_id not in starters:
                starters.append(player_id)
            if len(starters) == 5:
                break

    if len(starters) != 5:
        raise RuntimeError(
            f"Could not create five-player starting lineup for "
            f"team {team_id}. Players: {starters}"
        )

    return starters


def validate_outputs(
    stints: pd.DataFrame,
    stint_players: pd.DataFrame,
    expected_scores: pd.DataFrame,
) -> None:
    if stints.empty:
        raise RuntimeError("No lineup stints were created.")

    if len(stint_players) != len(stints) * 5:
        raise RuntimeError(
            "Stint-player row count does not equal five rows per stint."
        )

    player_counts = (
        stint_players.groupby(["stint_id", "team_id"])[
            "player_id"
        ].nunique()
    )

    invalid_lineups = int((player_counts != 5).sum())

    if invalid_lineups > 0:
        raise RuntimeError(
            f"Found {invalid_lineups} stints without five unique players."
        )

    negative_durations = int(
        (stints["seconds_played"] < 0).sum()
    )
    empty_zero_durations = int(
        (
            (stints["seconds_played"] == 0)
            & (stints["estimated_possessions"] == 0)
            & (stints["points_for"] == 0)
            & (stints["points_against"] == 0)
        ).sum()
    )

    if negative_durations or empty_zero_durations:
        raise RuntimeError(
            "Invalid stint durations: "
            f"negative={negative_durations}, "
            f"empty_zero={empty_zero_durations}."
        )

    totals = (
        stints.groupby(["game_id", "team_id"])
        .agg(
            reconstructed_points_for=("points_for", "sum"),
            reconstructed_points_against=("points_against", "sum"),
        )
        .reset_index()
    )

    score_check = totals.merge(
        expected_scores,
        on=["game_id", "team_id"],
        how="outer",
        validate="one_to_one",
    )

    mismatch = score_check[
        (
            score_check["reconstructed_points_for"]
            != score_check["pbp_points_for"]
        )
        |
        (
            score_check["reconstructed_points_against"]
            != score_check["pbp_points_against"]
        )
    ]

    if not mismatch.empty:
        raise RuntimeError(
            "Stint totals do not match final play-by-play scores:\n"
            f"{mismatch.head(20).to_string(index=False)}"
        )


def main() -> None:
    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
    )
    teams = pd.read_csv(RAW_DATA_DIR / "teams.csv")
    box = pd.read_csv(
        RAW_DATA_DIR / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )
    play_by_play = pd.read_csv(
        RAW_DATA_DIR / "play_by_play.csv",
        dtype={"game_id": str},
    )

    for frame in (games, box, play_by_play):
        frame["game_id"] = (
            frame["game_id"].astype(str).str.zfill(10)
        )

    selected_ids = selected_team_ids(teams)

    stint_rows: list[dict] = []
    player_rows: list[dict] = []
    expected_score_rows: list[dict] = []
    next_stint_id = 1
    total_removed_actions = 0

    for game in games.itertuples(index=False):
        game_box = box[box["game_id"] == game.game_id]
        events, removed_actions = prepare_events(
            play_by_play,
            game.game_id,
        )
        total_removed_actions += removed_actions

        if events.empty:
            continue

        team_ids = [
            int(game.home_team_id),
            int(game.away_team_id),
        ]

        lineups = {
            team_id: build_starting_lineup(game_box, team_id)
            for team_id in team_ids
        }

        start_sequence = int(events.iloc[0]["sequence_order"])
        start_elapsed = int(
            events.iloc[0]["seconds_elapsed_game"]
        )
        period = int(events.iloc[0]["period"])
        previous_sequence = start_sequence

        def close_stints(
            end_sequence: int,
            end_elapsed: int,
            current_period: int,
        ) -> None:
            nonlocal next_stint_id
            nonlocal start_sequence
            nonlocal start_elapsed

            if end_sequence < start_sequence:
                return

            segment = events[
                (events["sequence_order"] >= start_sequence)
                & (events["sequence_order"] <= end_sequence)
            ]

            if segment.empty:
                return

            start_away, start_home = score_at_sequence(
                events,
                start_sequence - 1,
            )

            end_away, end_home = score_at_sequence(
                events,
                end_sequence,
            )

            start_event_number = int(
                segment.iloc[0]["event_number"]
            )
            end_event_number = int(
                segment.iloc[-1]["event_number"]
            )

            start_action_id = int(
                segment.iloc[0]["action_id"]
            )
            end_action_id = int(
                segment.iloc[-1]["action_id"]
            )


            for team_id in team_ids:
                if team_id not in selected_ids:
                    continue

                current_lineup = lineups.get(team_id, [])

                if len(current_lineup) != 5:
                    raise RuntimeError(
                        "Invalid lineup while closing stint: "
                        f"game={game.game_id}, team={team_id}, "
                        f"sequence={start_sequence}-{end_sequence}, "
                        f"players={current_lineup}"
                    )

                opponent_id = (
                    team_ids[1]
                    if team_id == team_ids[0]
                    else team_ids[0]
                )

                if team_id == int(game.home_team_id):
                    points_for = end_home - start_home
                    points_against = end_away - start_away
                else:
                    points_for = end_away - start_away
                    points_against = end_home - start_home

                team_possessions = estimate_team_possessions(
                    segment,
                    team_id,
                )
                opponent_possessions = estimate_team_possessions(
                    segment,
                    opponent_id,
                )
                possessions = (
                    team_possessions + opponent_possessions
                ) / 2.0

                seconds = max(0, end_elapsed - start_elapsed)

                # Discard only empty same-clock substitution artifacts.
                # Retain same-clock segments containing a free throw,
                # possession, or score change so plus-minus remains complete.
                if (
                    seconds == 0
                    and possessions == 0
                    and points_for == 0
                    and points_against == 0
                ):
                    continue

                offensive_rating = (
                    100 * points_for / possessions
                    if possessions > 0
                    else None
                )
                defensive_rating = (
                    100 * points_against / possessions
                    if possessions > 0
                    else None
                )

                stint_rows.append(
                    {
                        "stint_id": next_stint_id,
                        "game_id": game.game_id,
                        "team_id": team_id,
                        "opponent_team_id": opponent_id,
                        "period": current_period,
                       "start_event_number": start_event_number,
                            "end_event_number": end_event_number,
                            "start_action_id": start_action_id,
                            "end_action_id": end_action_id,
                            "start_seconds_elapsed": start_elapsed,
                            "end_seconds_elapsed": end_elapsed,
                        "seconds_played": seconds,
                        "points_for": points_for,
                        "points_against": points_against,
                        "estimated_possessions": round(
                            possessions,
                            3,
                        ),
                        "offensive_rating": (
                            round(offensive_rating, 3)
                            if offensive_rating is not None
                            else None
                        ),
                        "defensive_rating": (
                            round(defensive_rating, 3)
                            if defensive_rating is not None
                            else None
                        ),
                        "net_rating": (
                            round(
                                offensive_rating - defensive_rating,
                                3,
                            )
                            if offensive_rating is not None
                            else None
                        ),
                        "expected_points_for": None,
                        "shot_quality_per_attempt": None,
                    }
                )

                for slot, player_id in enumerate(
                    current_lineup,
                    1,
                ):
                    player_rows.append(
                        {
                            "stint_id": next_stint_id,
                            "team_id": team_id,
                            "player_id": player_id,
                            "lineup_slot": slot,
                        }
                    )

                next_stint_id += 1

        for row in events.itertuples(index=False):
            sequence = int(row.sequence_order)
            elapsed = int(row.seconds_elapsed_game)
            row_period = int(row.period)
            period_changed = row_period != period
            substitution = int(row.event_type) == 8

            if period_changed:
                close_stints(
                    end_sequence=previous_sequence,
                    end_elapsed=elapsed,
                    current_period=period,
                )
                start_sequence = sequence
                start_elapsed = elapsed
                period = row_period

            elif substitution and elapsed > start_elapsed:
                close_stints(
                    end_sequence=previous_sequence,
                    end_elapsed=elapsed,
                    current_period=period,
                )
                start_sequence = sequence
                start_elapsed = elapsed

            if substitution and pd.notna(row.team_id):
                team_id = int(row.team_id)
                player_out = (
                    int(row.player1_id)
                    if pd.notna(row.player1_id)
                    else None
                )
                player_in = (
                    int(row.player2_id)
                    if pd.notna(row.player2_id)
                    else None
                )
                current = lineups.get(team_id, []).copy()

                if (
                    player_out is not None
                    and player_in is not None
                    and player_out in current
                    and player_in not in current
                ):
                    current[current.index(player_out)] = player_in

                elif (
                    player_in is not None
                    and player_in not in current
                    and len(current) < 5
                ):
                    current.append(player_in)

                if len(current) == 5:
                    lineups[team_id] = current

            previous_sequence = sequence

        final = events.iloc[-1]
        close_stints(
            end_sequence=int(final["sequence_order"]),
            end_elapsed=int(final["seconds_elapsed_game"]),
            current_period=int(final["period"]),
        )

        final_away, final_home = score_at_sequence(
            events,
            int(final["sequence_order"]),
        )

        for team_id in team_ids:
            if team_id not in selected_ids:
                continue

            if team_id == int(game.home_team_id):
                points_for = final_home
                points_against = final_away
            else:
                points_for = final_away
                points_against = final_home

            expected_score_rows.append(
                {
                    "game_id": game.game_id,
                    "team_id": team_id,
                    "pbp_points_for": points_for,
                    "pbp_points_against": points_against,
                }
            )

    stints = pd.DataFrame(stint_rows)
    stint_players = pd.DataFrame(player_rows)
    expected_scores = pd.DataFrame(expected_score_rows)

    validate_outputs(
        stints,
        stint_players,
        expected_scores,
    )

    stints_path = RAW_DATA_DIR / "lineup_stints.csv"
    players_path = RAW_DATA_DIR / "lineup_stint_players.csv"
    temporary_stints_path = RAW_DATA_DIR / "lineup_stints.tmp"
    temporary_players_path = RAW_DATA_DIR / "lineup_stint_players.tmp"

    stints.to_csv(temporary_stints_path, index=False)
    stint_players.to_csv(temporary_players_path, index=False)
    temporary_stints_path.replace(stints_path)
    temporary_players_path.replace(players_path)

    print("Lineup reconstruction complete.")
    print(f"Removed duplicate actions: {total_removed_actions}")
    print(f"Created lineup stints: {len(stints)}")
    print(f"Created stint-player rows: {len(stint_players)}")
    print("Stints without five players: 0")
    meaningful_zero_stints = int(
        (stints["seconds_played"] == 0).sum()
    )
    print(
        "Meaningful zero-duration stints: "
        f"{meaningful_zero_stints}"
    )
    print("Empty zero-duration stints: 0")
    print("Play-by-play score mismatches: 0")


if __name__ == "__main__":
    main()