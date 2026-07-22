"""Validate period-opening lineup inference across all project games."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def valid_player_id(value):
    """Convert a player ID to an integer when possible."""

    if pd.isna(value):
        return None

    player_id = int(value)

    if player_id == 0:
        return None

    return player_id


def infer_opening_evidence(
    period_events,
    roster_ids,
    team_id,
):
    """Identify players who have evidence of starting a period."""

    team_substitutions = period_events[
        (period_events["event_type"] == 8)
        & (period_events["team_id"] == team_id)
    ].copy()

    first_substitution_status = {}
    first_entry_action = {}
    unresolved_incoming_substitutions = 0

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

        else:
            unresolved_incoming_substitutions += 1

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

    opening_evidence = (
        first_out_players
        | activity_before_entry
    )

    unresolved_players = (
        roster_ids
        - opening_evidence
        - first_in_players
    )

    return {
        "opening_evidence": opening_evidence,
        "first_out_players": first_out_players,
        "first_in_players": first_in_players,
        "activity_before_entry": activity_before_entry,
        "unresolved_players": unresolved_players,
        "unresolved_incoming_substitutions": (
            unresolved_incoming_substitutions
        ),
    }


def main():
    play_by_play = pd.read_csv(
        RAW_DATA_DIR / "play_by_play.csv",
        dtype={"game_id": str},
        low_memory=False,
    )

    boxscores = pd.read_csv(
        RAW_DATA_DIR / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )

    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
    )

    players = pd.read_csv(
        RAW_DATA_DIR / "players.csv"
    )

    for frame in (
        play_by_play,
        boxscores,
        games,
    ):
        frame["game_id"] = (
            frame["game_id"]
            .astype(str)
            .str.zfill(10)
        )

    name_lookup = dict(
        zip(
            players["player_id"].astype(int),
            players["full_name"],
        )
    )

    play_by_play = play_by_play[
        play_by_play["action_id"].notna()
    ].copy()

    play_by_play = play_by_play.sort_values(
        [
            "game_id",
            "action_id",
            "event_number",
        ]
    )

    play_by_play = play_by_play.drop_duplicates(
        subset=["game_id", "action_id"],
        keep="first",
    )

    validation_rows = []

    for game in games.itertuples(index=False):
        game_id = str(game.game_id).zfill(10)

        game_events = play_by_play[
            play_by_play["game_id"] == game_id
        ]

        game_box = boxscores[
            boxscores["game_id"] == game_id
        ]

        if game_events.empty:
            continue

        team_ids = [
            int(game.home_team_id),
            int(game.away_team_id),
        ]

        periods = sorted(
            game_events["period"]
            .dropna()
            .astype(int)
            .unique()
        )

        for team_id in team_ids:
            team_box = game_box[
                (game_box["team_id"] == team_id)
                & (game_box["minutes"].notna())
                & (game_box["minutes"] > 0)
            ]

            roster_ids = set(
                team_box["player_id"].astype(int)
            )

            official_starters = set(
                team_box.loc[
                    team_box["starter"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1"]),
                    "player_id",
                ].astype(int)
            )

            for period in periods:
                period_events = game_events[
                    game_events["period"] == period
                ]

                result = infer_opening_evidence(
                    period_events,
                    roster_ids,
                    team_id,
                )

                opening_evidence = result[
                    "opening_evidence"
                ]

                if len(opening_evidence) == 5:
                    status = "EXACT"
                elif len(opening_evidence) < 5:
                    status = "TOO_FEW"
                else:
                    status = "TOO_MANY"

                period_one_starter_match = None

                if period == 1:
                    period_one_starter_match = (
                        opening_evidence
                        == official_starters
                    )

                opening_names = sorted(
                    name_lookup.get(
                        player_id,
                        str(player_id),
                    )
                    for player_id in opening_evidence
                )

                unresolved_names = sorted(
                    name_lookup.get(
                        player_id,
                        str(player_id),
                    )
                    for player_id in result[
                        "unresolved_players"
                    ]
                )

                validation_rows.append(
                    {
                        "game_id": game_id,
                        "team_id": team_id,
                        "period": period,
                        "opening_player_count": len(
                            opening_evidence
                        ),
                        "status": status,
                        "period_one_starter_match": (
                            period_one_starter_match
                        ),
                        "first_out_count": len(
                            result["first_out_players"]
                        ),
                        "activity_count": len(
                            result[
                                "activity_before_entry"
                            ]
                        ),
                        "first_in_count": len(
                            result["first_in_players"]
                        ),
                        "unresolved_roster_count": len(
                            result["unresolved_players"]
                        ),
                        "unresolved_incoming_substitutions": (
                            result[
                                "unresolved_incoming_substitutions"
                            ]
                        ),
                        "opening_players": " | ".join(
                            opening_names
                        ),
                        "unresolved_players": " | ".join(
                            unresolved_names
                        ),
                    }
                )

    results = pd.DataFrame(validation_rows)

    total_periods = len(results)
    exact_periods = int(
        (results["status"] == "EXACT").sum()
    )
    too_few_periods = int(
        (results["status"] == "TOO_FEW").sum()
    )
    too_many_periods = int(
        (results["status"] == "TOO_MANY").sum()
    )

    period_one_rows = results[
        results["period"] == 1
    ]

    period_one_matches = int(
        (
            period_one_rows[
                "period_one_starter_match"
            ]
            == True
        ).sum()
    )

    unresolved_substitutions = int(
        results[
            "unresolved_incoming_substitutions"
        ].sum()
    )

    print("=" * 75)
    print("FULL-SEASON PERIOD LINEUP INFERENCE")
    print("=" * 75)

    print(f"Games evaluated: {results['game_id'].nunique():,}")
    print(f"Team-periods evaluated: {total_periods:,}")
    print(f"Exactly five players: {exact_periods:,}")
    print(f"Fewer than five players: {too_few_periods:,}")
    print(f"More than five players: {too_many_periods:,}")

    if total_periods > 0:
        exact_percentage = (
            100 * exact_periods / total_periods
        )

        print(
            "Exact inference rate: "
            f"{exact_percentage:.2f}%"
        )

    print(
        "Period-one starter matches: "
        f"{period_one_matches:,} / "
        f"{len(period_one_rows):,}"
    )

    print(
        "Unresolved incoming substitutions: "
        f"{unresolved_substitutions:,}"
    )

    count_distribution = (
        results["opening_player_count"]
        .value_counts()
        .sort_index()
    )

    print("\nOpening-player count distribution:")
    print(count_distribution.to_string())

    exceptions = results[
        results["status"] != "EXACT"
    ]

    print("\nExample periods requiring fallback:")

    if exceptions.empty:
        print("None")
    else:
        print(
            exceptions[
                [
                    "game_id",
                    "team_id",
                    "period",
                    "opening_player_count",
                    "status",
                    "first_out_count",
                    "activity_count",
                    "first_in_count",
                    "unresolved_roster_count",
                    "unresolved_incoming_substitutions",
                    "opening_players",
                    "unresolved_players",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

    output_path = (
        RAW_DATA_DIR.parent
        / "processed"
        / "period_lineup_inference_validation.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved validation details: {output_path}")


if __name__ == "__main__":
    main()