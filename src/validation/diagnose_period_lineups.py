"""Diagnose period-opening lineups from substitution sequences."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TEST_GAME_ID = "0022400503"
TEST_TEAM_ID = 1610612745


def player_name(player_id, name_lookup):
    """Return a readable player name."""

    if player_id is None:
        return "Unknown"

    return name_lookup.get(
        int(player_id),
        f"Player {int(player_id)}",
    )


def valid_player_id(value):
    """Convert a player ID to integer when possible."""

    if pd.isna(value):
        return None

    player_id = int(value)

    if player_id == 0:
        return None

    return player_id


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

    players = pd.read_csv(
        RAW_DATA_DIR / "players.csv"
    )

    play_by_play["game_id"] = (
        play_by_play["game_id"]
        .astype(str)
        .str.zfill(10)
    )

    boxscores["game_id"] = (
        boxscores["game_id"]
        .astype(str)
        .str.zfill(10)
    )

    name_lookup = dict(
        zip(
            players["player_id"].astype(int),
            players["full_name"],
        )
    )

    game_events = play_by_play[
        play_by_play["game_id"] == TEST_GAME_ID
    ].copy()

    game_events = game_events.sort_values(
        ["action_id", "event_number"]
    )

    team_box = boxscores[
        (boxscores["game_id"] == TEST_GAME_ID)
        & (boxscores["team_id"] == TEST_TEAM_ID)
        & (boxscores["minutes"].notna())
        & (boxscores["minutes"] > 0)
    ].copy()

    roster_ids = set(
        team_box["player_id"].astype(int)
    )

    print("=" * 75)
    print("PERIOD-OPENING LINEUP DIAGNOSTIC")
    print("=" * 75)
    print(f"Game: {TEST_GAME_ID}")
    print(f"Team: {TEST_TEAM_ID}")

    print("\nOfficial player minutes:")

    official_minutes = team_box[
        ["player_id", "minutes", "starter"]
    ].copy()

    official_minutes["full_name"] = (
        official_minutes["player_id"]
        .astype(int)
        .map(name_lookup)
    )

    official_minutes = official_minutes.sort_values(
        "minutes",
        ascending=False,
    )

    print(
        official_minutes[
            ["full_name", "starter", "minutes"]
        ].to_string(index=False)
    )

    periods = sorted(
        game_events["period"]
        .dropna()
        .astype(int)
        .unique()
    )

    for period in periods:
        period_events = game_events[
            game_events["period"] == period
        ].copy()

        team_substitutions = period_events[
            (period_events["event_type"] == 8)
            & (period_events["team_id"] == TEST_TEAM_ID)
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

        print("\n" + "-" * 75)
        print(f"PERIOD {period}")
        print("-" * 75)

        print("\nFirst substitution status:")

        if first_substitution_status:
            for player_id, status in sorted(
                first_substitution_status.items(),
                key=lambda item: (
                    item[1],
                    player_name(item[0], name_lookup),
                ),
            ):
                print(
                    f"{status:>3}  "
                    f"{player_name(player_id, name_lookup)}"
                )
        else:
            print("No substitutions recorded.")

        print("\nPlayers with opening-lineup evidence:")

        for player_id in sorted(
            opening_evidence,
            key=lambda value: player_name(
                value,
                name_lookup,
            ),
        ):
            evidence = []

            if player_id in first_out_players:
                evidence.append("first substitution is OUT")

            if player_id in activity_before_entry:
                evidence.append("activity before entry")

            print(
                f"- {player_name(player_id, name_lookup)}: "
                f"{', '.join(evidence)}"
            )

        print(
            "\nOpening players identified: "
            f"{len(opening_evidence)}"
        )

        print("\nPlayers first observed entering:")

        if first_in_players:
            for player_id in sorted(
                first_in_players,
                key=lambda value: player_name(
                    value,
                    name_lookup,
                ),
            ):
                print(
                    f"- {player_name(player_id, name_lookup)}"
                )
        else:
            print("None")

        print("\nUnresolved roster players:")

        if unresolved_players:
            for player_id in sorted(
                unresolved_players,
                key=lambda value: player_name(
                    value,
                    name_lookup,
                ),
            ):
                print(
                    f"- {player_name(player_id, name_lookup)}"
                )
        else:
            print("None")


if __name__ == "__main__":
    main()