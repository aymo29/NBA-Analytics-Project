"""Reconstruct five-player lineup stints from play-by-play data.

The script:

1. Orders play-by-play actions chronologically by action_id.
2. Infers the five players who begin every period.
3. Applies substitutions to update each lineup.
4. Creates a new stint whenever a lineup changes.
5. Calculates scoring, possessions, and ratings.
6. Validates every generated lineup and game score.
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
    """Parse a visitor-home play-by-play score."""

    if pd.isna(value):
        return None

    match = re.match(
        r"\s*(\d+)\s*-\s*(\d+)\s*",
        str(value),
    )

    if not match:
        return None

    return int(match.group(1)), int(match.group(2))


def score_at_sequence(
    events: pd.DataFrame,
    sequence: int,
) -> tuple[int, int]:
    """Return the latest score at or before a sequence."""

    prior_scores = events[
        (events["sequence_order"] <= sequence)
        & events["score"].notna()
    ]

    if prior_scores.empty:
        return 0, 0

    parsed_score = parse_score(
        prior_scores.iloc[-1]["score"]
    )

    return parsed_score or (0, 0)


def estimate_team_possessions(
    events: pd.DataFrame,
    team_id: int,
) -> float:
    """Estimate possessions for one team within a stint."""

    event_team_ids = pd.to_numeric(
        events["team_id"],
        errors="coerce",
    ).fillna(0).astype(int)

    team_events = events[
        event_team_ids == int(team_id)
    ]

    field_goal_attempts = int(
        team_events["event_type"]
        .isin([1, 2])
        .sum()
    )

    free_throw_attempts = int(
        (team_events["event_type"] == 3).sum()
    )

    turnovers = int(
        (team_events["event_type"] == 5).sum()
    )

    offensive_rebounds = 0
    last_missed_team = None

    ordered_events = events.sort_values(
        "sequence_order"
    )

    for row in ordered_events.itertuples(
        index=False
    ):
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
            3,
            6,
            8,
            9,
            10,
            11,
            12,
            13,
            18,
        ):
            last_missed_team = None

    possessions = (
        field_goal_attempts
        + 0.44 * free_throw_attempts
        - offensive_rebounds
        + turnovers
    )

    return max(0.0, possessions)


def selected_team_ids(
    teams: pd.DataFrame,
) -> set[int]:
    """Return the team IDs selected in config.py."""

    return set(
        teams.loc[
            teams["abbreviation"].isin(
                TEAM_ABBREVIATIONS
            ),
            "team_id",
        ]
        .astype(int)
        .tolist()
    )


def prepare_events(
    play_by_play: pd.DataFrame,
    game_id: str,
) -> tuple[pd.DataFrame, int]:
    """Prepare one game's chronological actions."""

    events = play_by_play[
        play_by_play["game_id"] == game_id
    ].copy()

    if events.empty:
        return events, 0

    if events["action_id"].isna().any():
        missing_action_ids = int(
            events["action_id"].isna().sum()
        )

        raise RuntimeError(
            f"Game {game_id} contains "
            f"{missing_action_ids} actions "
            "without action_id."
        )

    events = events.sort_values(
        ["event_number", "action_id"]
    )

    duplicate_actions = events.duplicated(
        subset=["action_id"],
        keep="first",
    )

    removed_actions = int(
        duplicate_actions.sum()
    )

    events = events[
        ~duplicate_actions
    ].copy()

    events = events.sort_values(
        ["action_id", "event_number"]
    ).reset_index(drop=True)

    events["sequence_order"] = range(
        1,
        len(events) + 1,
    )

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

    if (
        elapsed_regression.any()
        or period_regression.any()
    ):
        invalid_rows = events[
            elapsed_regression
            | period_regression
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
            "Chronology is invalid after action-ID "
            f"ordering in game {game_id}:\n"
            f"{invalid_rows.to_string(index=False)}"
        )

    return events, removed_actions


def valid_player_id(value) -> int | None:
    """Convert a player ID to an integer."""

    if pd.isna(value):
        return None

    player_id = int(value)

    if player_id == 0:
        return None

    return player_id


def infer_period_opening_lineup(
    events: pd.DataFrame,
    game_box: pd.DataFrame,
    team_id: int,
    period: int,
    previous_lineup: list[int] | None = None,
) -> list[int]:
    """Infer the five players who began a period."""

    team_box = game_box[
        (
            game_box["team_id"].astype(int)
            == int(team_id)
        )
        & game_box["minutes"].notna()
        & (game_box["minutes"] > 0)
    ].copy()

    roster_ids = set(
        team_box["player_id"].astype(int)
    )

    minute_lookup = dict(
        zip(
            team_box["player_id"].astype(int),
            team_box["minutes"].astype(float),
        )
    )

    official_starters = (
        team_box[
            team_box["starter"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        ]["player_id"]
        .astype(int)
        .drop_duplicates()
        .tolist()
    )

    # Period 1 uses official starters.
    if (
        period == 1
        and len(official_starters) == 5
    ):
        return official_starters

    period_events = events[
        events["period"].astype(int)
        == int(period)
    ].copy()

    team_substitutions = period_events[
        (period_events["event_type"] == 8)
        & (
            period_events["team_id"]
            == int(team_id)
        )
    ].copy()

    first_substitution_status = {}
    first_entry_action = {}

    for row in team_substitutions.itertuples(
        index=False
    ):
        action_id = int(row.action_id)

        player_out = valid_player_id(
            row.player1_id
        )

        player_in = valid_player_id(
            row.player2_id
        )

        if player_out is not None:
            first_substitution_status.setdefault(
                player_out,
                "OUT",
            )

        if player_in is not None:
            first_substitution_status.setdefault(
                player_in,
                "IN",
            )

            first_entry_action.setdefault(
                player_in,
                action_id,
            )

    first_out_players = {
        player_id
        for player_id, status
        in first_substitution_status.items()
        if status == "OUT"
    }

    first_in_players = {
        player_id
        for player_id, status
        in first_substitution_status.items()
        if status == "IN"
    }

    activity_before_entry = set()
    first_activity_action = {}

    non_substitution_events = period_events[
        period_events["event_type"] != 8
    ]

    for row in non_substitution_events.itertuples(
        index=False
    ):
        action_id = int(row.action_id)

        event_players = [
            valid_player_id(row.player1_id),
            valid_player_id(row.player2_id),
            valid_player_id(row.player3_id),
        ]

        for player_id in event_players:
            if (
                player_id is None
                or player_id not in roster_ids
            ):
                continue

            entry_action = first_entry_action.get(
                player_id
            )

            if (
                entry_action is None
                or action_id < entry_action
            ):
                activity_before_entry.add(
                    player_id
                )

                first_activity_action.setdefault(
                    player_id,
                    action_id,
                )

    opening_evidence = (
        first_out_players
        | activity_before_entry
    )

    def priority(player_id: int):
        """Rank opening-lineup evidence."""

        return (
            (
                0
                if player_id in first_out_players
                else 1
            ),
            first_activity_action.get(
                player_id,
                float("inf"),
            ),
            -minute_lookup.get(
                player_id,
                0,
            ),
            player_id,
        )

    if len(opening_evidence) == 5:
        return sorted(
            opening_evidence,
            key=priority,
        )

    if len(opening_evidence) > 5:
        return sorted(
            opening_evidence,
            key=priority,
        )[:5]

    inferred_lineup = sorted(
        opening_evidence,
        key=priority,
    )

    # Use the previous period's closing lineup when
    # period-opening evidence identifies fewer than five.
    if previous_lineup is not None:
        previous_candidates = sorted(
            [
                player_id
                for player_id in previous_lineup
                if (
                    player_id in roster_ids
                    and player_id
                    not in inferred_lineup
                    and player_id
                    not in first_in_players
                )
            ],
            key=lambda player_id: (
                -minute_lookup.get(
                    player_id,
                    0,
                ),
                player_id,
            ),
        )

        for player_id in previous_candidates:
            inferred_lineup.append(player_id)

            if len(inferred_lineup) >= 5:
                return inferred_lineup[:5]

    # Use official minutes to resolve remaining spaces.
    remaining_candidates = sorted(
        [
            player_id
            for player_id in roster_ids
            if (
                player_id not in inferred_lineup
                and player_id
                not in first_in_players
            )
        ],
        key=lambda player_id: (
            -minute_lookup.get(
                player_id,
                0,
            ),
            player_id,
        ),
    )

    for player_id in remaining_candidates:
        inferred_lineup.append(player_id)

        if len(inferred_lineup) >= 5:
            return inferred_lineup[:5]

    # Final fallback when substitution data are incomplete.
    final_candidates = sorted(
        [
            player_id
            for player_id in roster_ids
            if player_id not in inferred_lineup
        ],
        key=lambda player_id: (
            -minute_lookup.get(
                player_id,
                0,
            ),
            player_id,
        ),
    )

    for player_id in final_candidates:
        inferred_lineup.append(player_id)

        if len(inferred_lineup) >= 5:
            return inferred_lineup[:5]

    raise RuntimeError(
        "Could not infer period-opening lineup: "
        f"team={team_id}, "
        f"period={period}, "
        f"players={inferred_lineup}"
    )


def validate_outputs(
    stints: pd.DataFrame,
    stint_players: pd.DataFrame,
    expected_scores: pd.DataFrame,
) -> None:
    """Validate generated lineup-stint outputs."""

    if stints.empty:
        raise RuntimeError(
            "No lineup stints were created."
        )

    if (
        len(stint_players)
        != len(stints) * 5
    ):
        raise RuntimeError(
            "Stint-player row count does not "
            "equal five rows per stint."
        )

    player_counts = (
        stint_players
        .groupby(
            ["stint_id", "team_id"]
        )["player_id"]
        .nunique()
    )

    invalid_lineups = int(
        (player_counts != 5).sum()
    )

    if invalid_lineups > 0:
        raise RuntimeError(
            f"Found {invalid_lineups} stints "
            "without five unique players."
        )

    negative_durations = int(
        (
            stints["seconds_played"] < 0
        ).sum()
    )

    empty_zero_durations = int(
        (
            (stints["seconds_played"] == 0)
            & (
                stints["estimated_possessions"]
                == 0
            )
            & (stints["points_for"] == 0)
            & (stints["points_against"] == 0)
        ).sum()
    )

    if (
        negative_durations > 0
        or empty_zero_durations > 0
    ):
        raise RuntimeError(
            "Invalid stint durations: "
            f"negative={negative_durations}, "
            f"empty_zero={empty_zero_durations}."
        )

    totals = (
        stints
        .groupby(
            ["game_id", "team_id"]
        )
        .agg(
            reconstructed_points_for=(
                "points_for",
                "sum",
            ),
            reconstructed_points_against=(
                "points_against",
                "sum",
            ),
        )
        .reset_index()
    )

    score_check = totals.merge(
        expected_scores,
        on=["game_id", "team_id"],
        how="outer",
        validate="one_to_one",
    )

    mismatches = score_check[
        (
            score_check[
                "reconstructed_points_for"
            ]
            != score_check[
                "pbp_points_for"
            ]
        )
        |
        (
            score_check[
                "reconstructed_points_against"
            ]
            != score_check[
                "pbp_points_against"
            ]
        )
    ]

    if not mismatches.empty:
        raise RuntimeError(
            "Stint totals do not match final "
            "play-by-play scores:\n"
            f"{mismatches.head(20).to_string(index=False)}"
        )


def main() -> None:
    """Build and validate lineup stints."""

    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
    )

    teams = pd.read_csv(
        RAW_DATA_DIR / "teams.csv"
    )

    boxscores = pd.read_csv(
        RAW_DATA_DIR
        / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )

    play_by_play = pd.read_csv(
        RAW_DATA_DIR / "play_by_play.csv",
        dtype={"game_id": str},
        low_memory=False,
    )

    for frame in (
        games,
        boxscores,
        play_by_play,
    ):
        frame["game_id"] = (
            frame["game_id"]
            .astype(str)
            .str.zfill(10)
        )

    selected_ids = selected_team_ids(teams)

    stint_rows = []
    player_rows = []
    expected_score_rows = []

    next_stint_id = 1
    total_removed_actions = 0

    for game in games.itertuples(
        index=False
    ):
        game_box = boxscores[
            boxscores["game_id"]
            == game.game_id
        ]

        events, removed_actions = prepare_events(
            play_by_play,
            game.game_id,
        )

        total_removed_actions += (
            removed_actions
        )

        if events.empty:
            continue

        team_ids = [
            int(game.home_team_id),
            int(game.away_team_id),
        ]

        first_period = int(
            events.iloc[0]["period"]
        )

        lineups = {
            team_id: infer_period_opening_lineup(
                events=events,
                game_box=game_box,
                team_id=team_id,
                period=first_period,
                previous_lineup=None,
            )
            for team_id in team_ids
        }

        start_sequence = int(
            events.iloc[0]["sequence_order"]
        )

        start_elapsed = int(
            events.iloc[0][
                "seconds_elapsed_game"
            ]
        )

        period = first_period
        previous_sequence = start_sequence

        def close_stints(
            end_sequence: int,
            end_elapsed: int,
            current_period: int,
        ) -> None:
            """Close the current stint for selected teams."""

            nonlocal next_stint_id
            nonlocal start_sequence
            nonlocal start_elapsed

            if end_sequence < start_sequence:
                return

            segment = events[
                (
                    events["sequence_order"]
                    >= start_sequence
                )
                & (
                    events["sequence_order"]
                    <= end_sequence
                )
            ]

            if segment.empty:
                return

            start_away, start_home = (
                score_at_sequence(
                    events,
                    start_sequence - 1,
                )
            )

            end_away, end_home = (
                score_at_sequence(
                    events,
                    end_sequence,
                )
            )

            start_event_number = int(
                segment.iloc[0][
                    "event_number"
                ]
            )

            end_event_number = int(
                segment.iloc[-1][
                    "event_number"
                ]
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

                current_lineup = lineups.get(
                    team_id,
                    [],
                )

                if len(current_lineup) != 5:
                    raise RuntimeError(
                        "Invalid lineup while "
                        "closing stint: "
                        f"game={game.game_id}, "
                        f"team={team_id}, "
                        f"sequence="
                        f"{start_sequence}-"
                        f"{end_sequence}, "
                        f"players={current_lineup}"
                    )

                opponent_id = (
                    team_ids[1]
                    if team_id == team_ids[0]
                    else team_ids[0]
                )

                if (
                    team_id
                    == int(game.home_team_id)
                ):
                    points_for = (
                        end_home - start_home
                    )

                    points_against = (
                        end_away - start_away
                    )

                else:
                    points_for = (
                        end_away - start_away
                    )

                    points_against = (
                        end_home - start_home
                    )

                team_possessions = (
                    estimate_team_possessions(
                        segment,
                        team_id,
                    )
                )

                opponent_possessions = (
                    estimate_team_possessions(
                        segment,
                        opponent_id,
                    )
                )

                possessions = (
                    team_possessions
                    + opponent_possessions
                ) / 2.0

                seconds_played = max(
                    0,
                    end_elapsed - start_elapsed,
                )

                # Remove only empty same-clock
                # substitution artifacts.
                if (
                    seconds_played == 0
                    and possessions == 0
                    and points_for == 0
                    and points_against == 0
                ):
                    continue

                offensive_rating = (
                    100
                    * points_for
                    / possessions
                    if possessions > 0
                    else None
                )

                defensive_rating = (
                    100
                    * points_against
                    / possessions
                    if possessions > 0
                    else None
                )

                net_rating = (
                    offensive_rating
                    - defensive_rating
                    if possessions > 0
                    else None
                )

                stint_rows.append(
                    {
                        "stint_id": next_stint_id,
                        "game_id": game.game_id,
                        "team_id": team_id,
                        "opponent_team_id": (
                            opponent_id
                        ),
                        "period": current_period,
                        "start_event_number": (
                            start_event_number
                        ),
                        "end_event_number": (
                            end_event_number
                        ),
                        "start_action_id": (
                            start_action_id
                        ),
                        "end_action_id": (
                            end_action_id
                        ),
                        "start_seconds_elapsed": (
                            start_elapsed
                        ),
                        "end_seconds_elapsed": (
                            end_elapsed
                        ),
                        "seconds_played": (
                            seconds_played
                        ),
                        "points_for": points_for,
                        "points_against": (
                            points_against
                        ),
                        "estimated_possessions": round(
                            possessions,
                            3,
                        ),
                        "offensive_rating": (
                            round(
                                offensive_rating,
                                3,
                            )
                            if offensive_rating
                            is not None
                            else None
                        ),
                        "defensive_rating": (
                            round(
                                defensive_rating,
                                3,
                            )
                            if defensive_rating
                            is not None
                            else None
                        ),
                        "net_rating": (
                            round(
                                net_rating,
                                3,
                            )
                            if net_rating
                            is not None
                            else None
                        ),
                        "expected_points_for": None,
                        "shot_quality_per_attempt": (
                            None
                        ),
                    }
                )

                for (
                    lineup_slot,
                    player_id,
                ) in enumerate(
                    current_lineup,
                    start=1,
                ):
                    player_rows.append(
                        {
                            "stint_id": (
                                next_stint_id
                            ),
                            "team_id": team_id,
                            "player_id": player_id,
                            "lineup_slot": (
                                lineup_slot
                            ),
                        }
                    )

                next_stint_id += 1

        for row in events.itertuples(
            index=False
        ):
            sequence = int(
                row.sequence_order
            )

            elapsed = int(
                row.seconds_elapsed_game
            )

            row_period = int(row.period)

            period_changed = (
                row_period != period
            )

            substitution = (
                int(row.event_type) == 8
            )

            if period_changed:
                close_stints(
                    end_sequence=(
                        previous_sequence
                    ),
                    end_elapsed=elapsed,
                    current_period=period,
                )

                previous_lineups = {
                    team_id: (
                        lineups[team_id].copy()
                    )
                    for team_id in team_ids
                }

                period = row_period

                lineups = {
                    team_id: (
                        infer_period_opening_lineup(
                            events=events,
                            game_box=game_box,
                            team_id=team_id,
                            period=period,
                            previous_lineup=(
                                previous_lineups.get(
                                    team_id
                                )
                            ),
                        )
                    )
                    for team_id in team_ids
                }

                start_sequence = sequence
                start_elapsed = elapsed

            elif (
                substitution
                and elapsed > start_elapsed
            ):
                close_stints(
                    end_sequence=(
                        previous_sequence
                    ),
                    end_elapsed=elapsed,
                    current_period=period,
                )

                start_sequence = sequence
                start_elapsed = elapsed

            if (
                substitution
                and pd.notna(row.team_id)
            ):
                team_id = int(row.team_id)

                player_out = valid_player_id(
                    row.player1_id
                )

                player_in = valid_player_id(
                    row.player2_id
                )

                current_lineup = lineups.get(
                    team_id,
                    [],
                ).copy()

                if (
                    player_out is not None
                    and player_in is not None
                    and player_out
                    in current_lineup
                    and player_in
                    not in current_lineup
                ):
                    player_index = (
                        current_lineup.index(
                            player_out
                        )
                    )

                    current_lineup[
                        player_index
                    ] = player_in

                elif (
                    player_in is not None
                    and player_in
                    not in current_lineup
                    and len(current_lineup) < 5
                ):
                    current_lineup.append(
                        player_in
                    )

                if len(current_lineup) == 5:
                    lineups[
                        team_id
                    ] = current_lineup

            previous_sequence = sequence

        final_event = events.iloc[-1]

        close_stints(
            end_sequence=int(
                final_event["sequence_order"]
            ),
            end_elapsed=int(
                final_event[
                    "seconds_elapsed_game"
                ]
            ),
            current_period=int(
                final_event["period"]
            ),
        )

        final_away, final_home = (
            score_at_sequence(
                events,
                int(
                    final_event[
                        "sequence_order"
                    ]
                ),
            )
        )

        for team_id in team_ids:
            if team_id not in selected_ids:
                continue

            if (
                team_id
                == int(game.home_team_id)
            ):
                points_for = final_home
                points_against = final_away

            else:
                points_for = final_away
                points_against = final_home

            expected_score_rows.append(
                {
                    "game_id": game.game_id,
                    "team_id": team_id,
                    "pbp_points_for": (
                        points_for
                    ),
                    "pbp_points_against": (
                        points_against
                    ),
                }
            )

    stints = pd.DataFrame(stint_rows)

    stint_players = pd.DataFrame(
        player_rows
    )

    expected_scores = pd.DataFrame(
        expected_score_rows
    )

    validate_outputs(
        stints,
        stint_players,
        expected_scores,
    )

    stints_path = (
        RAW_DATA_DIR / "lineup_stints.csv"
    )

    players_path = (
        RAW_DATA_DIR
        / "lineup_stint_players.csv"
    )

    temporary_stints_path = (
        RAW_DATA_DIR / "lineup_stints.tmp"
    )

    temporary_players_path = (
        RAW_DATA_DIR
        / "lineup_stint_players.tmp"
    )

    stints.to_csv(
        temporary_stints_path,
        index=False,
    )

    stint_players.to_csv(
        temporary_players_path,
        index=False,
    )

    temporary_stints_path.replace(
        stints_path
    )

    temporary_players_path.replace(
        players_path
    )

    meaningful_zero_stints = int(
        (
            stints["seconds_played"] == 0
        ).sum()
    )

    print("Lineup reconstruction complete.")
    print(
        "Removed duplicate actions: "
        f"{total_removed_actions:,}"
    )
    print(
        "Created lineup stints: "
        f"{len(stints):,}"
    )
    print(
        "Created stint-player rows: "
        f"{len(stint_players):,}"
    )
    print("Stints without five players: 0")
    print(
        "Meaningful zero-duration stints: "
        f"{meaningful_zero_stints:,}"
    )
    print("Empty zero-duration stints: 0")
    print("Play-by-play score mismatches: 0")


if __name__ == "__main__":
    main()