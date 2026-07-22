from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_datasets():
    """Load the datasets required for player-impact validation."""

    lineup_stints = pd.read_csv(
        RAW_DATA_DIR / "lineup_stints.csv",
        dtype={"game_id": str},
    )

    lineup_stint_players = pd.read_csv(
        RAW_DATA_DIR / "lineup_stint_players.csv"
    )

    players = pd.read_csv(
        RAW_DATA_DIR / "players.csv"
    )

    player_game_boxscores = pd.read_csv(
        RAW_DATA_DIR / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )

    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
        dtype={"game_id": str},
    )

    teams = pd.read_csv(
        RAW_DATA_DIR / "teams.csv"
    )

    return {
        "lineup_stints": lineup_stints,
        "lineup_stint_players": lineup_stint_players,
        "players": players,
        "player_game_boxscores": player_game_boxscores,
        "games": games,
        "teams": teams,
    }

def validate_stint_structure(lineup_stints, lineup_stint_players):
    """Validate five-player membership and stint duration."""

    print("\n1. LINEUP STINT STRUCTURE")

    player_counts = (
        lineup_stint_players
        .groupby("stint_id")["player_id"]
        .nunique()
    )

    stints_with_five = int((player_counts == 5).sum())
    invalid_player_counts = player_counts[player_counts != 5]

    missing_player_records = lineup_stints[
        ~lineup_stints["stint_id"].isin(player_counts.index)
    ]

    duplicate_players = lineup_stint_players.duplicated(
        subset=["stint_id", "team_id", "player_id"]
    ).sum()

    negative_stints = (
        lineup_stints["seconds_played"] < 0
    ).sum()

    zero_stints = lineup_stints[
        lineup_stints["seconds_played"] == 0
    ]

    empty_zero_stints = zero_stints[
        (zero_stints["points_for"] == 0)
        & (zero_stints["points_against"] == 0)
        & (zero_stints["estimated_possessions"] == 0)
    ]

    meaningful_zero_stints = len(zero_stints) - len(
        empty_zero_stints
    )

    print(f"Lineup stints: {len(lineup_stints):,}")
    print(
        "Stint-player rows: "
        f"{len(lineup_stint_players):,}"
    )
    print(
        "Expected stint-player rows: "
        f"{len(lineup_stints) * 5:,}"
    )
    print(
        "Stints with exactly five players: "
        f"{stints_with_five:,}"
    )
    print(
        "Stints with invalid player counts: "
        f"{len(invalid_player_counts):,}"
    )
    print(
        "Stints missing player records: "
        f"{len(missing_player_records):,}"
    )
    print(
        "Duplicate stint-player records: "
        f"{duplicate_players:,}"
    )
    print(f"Negative-duration stints: {negative_stints:,}")
    print(f"Zero-duration stints: {len(zero_stints):,}")
    print(
        "Meaningful zero-duration stints: "
        f"{meaningful_zero_stints:,}"
    )
    print(
        "Empty zero-duration stints: "
        f"{len(empty_zero_stints):,}"
    )

    passed = (
        len(invalid_player_counts) == 0
        and len(missing_player_records) == 0
        and duplicate_players == 0
        and negative_stints == 0
        and len(empty_zero_stints) == 0
        and len(lineup_stint_players)
        == len(lineup_stints) * 5
    )

    print(
        "Structure validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed

def validate_stint_metrics(lineup_stints):
    """Validate scoring, possessions, and rating calculations."""

    print("\n2. STINT SCORING AND POSSESSIONS")

    missing_points_for = (
        lineup_stints["points_for"].isna().sum()
    )

    missing_points_against = (
        lineup_stints["points_against"].isna().sum()
    )

    negative_points_for = (
        lineup_stints["points_for"] < 0
    ).sum()

    negative_points_against = (
        lineup_stints["points_against"] < 0
    ).sum()

    missing_possessions = (
        lineup_stints["estimated_possessions"].isna().sum()
    )

    negative_possessions = (
        lineup_stints["estimated_possessions"] < 0
    ).sum()

    positive_possessions = lineup_stints[
        lineup_stints["estimated_possessions"] > 0
    ].copy()

    rating_columns = [
        "offensive_rating",
        "defensive_rating",
        "net_rating",
    ]

    missing_ratings = (
        positive_possessions[rating_columns]
        .isna()
        .any(axis=1)
        .sum()
    )

    expected_offensive_rating = (
        100
        * positive_possessions["points_for"]
        / positive_possessions["estimated_possessions"]
    )

    expected_defensive_rating = (
        100
        * positive_possessions["points_against"]
        / positive_possessions["estimated_possessions"]
    )

    expected_net_rating = (
        expected_offensive_rating
        - expected_defensive_rating
    )

    offensive_difference = (
        positive_possessions["offensive_rating"]
        - expected_offensive_rating
    ).abs()

    defensive_difference = (
        positive_possessions["defensive_rating"]
        - expected_defensive_rating
    ).abs()

    net_difference = (
        positive_possessions["net_rating"]
        - expected_net_rating
    ).abs()

    rating_tolerance = 0.01

    incorrect_offensive_ratings = (
        offensive_difference > rating_tolerance
    ).sum()

    incorrect_defensive_ratings = (
        defensive_difference > rating_tolerance
    ).sum()

    incorrect_net_ratings = (
        net_difference > rating_tolerance
    ).sum()

    print(f"Missing points for: {missing_points_for:,}")
    print(
        "Missing points against: "
        f"{missing_points_against:,}"
    )
    print(f"Negative points for: {negative_points_for:,}")
    print(
        "Negative points against: "
        f"{negative_points_against:,}"
    )
    print(
        "Missing possession values: "
        f"{missing_possessions:,}"
    )
    print(
        "Negative possession values: "
        f"{negative_possessions:,}"
    )
    print(
        "Stints with positive possessions: "
        f"{len(positive_possessions):,}"
    )
    print(
        "Positive-possession stints missing ratings: "
        f"{missing_ratings:,}"
    )
    print(
        "Incorrect offensive ratings: "
        f"{incorrect_offensive_ratings:,}"
    )
    print(
        "Incorrect defensive ratings: "
        f"{incorrect_defensive_ratings:,}"
    )
    print(
        "Incorrect net ratings: "
        f"{incorrect_net_ratings:,}"
    )

    passed = (
        missing_points_for == 0
        and missing_points_against == 0
        and negative_points_for == 0
        and negative_points_against == 0
        and missing_possessions == 0
        and negative_possessions == 0
        and missing_ratings == 0
        and incorrect_offensive_ratings == 0
        and incorrect_defensive_ratings == 0
        and incorrect_net_ratings == 0
    )

    print(
        "Metric validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed

def validate_id_mappings(
    lineup_stints,
    lineup_stint_players,
    players,
    player_game_boxscores,
    games,
    teams,
):
    """Verify that player, team, and game IDs map correctly."""

    print("\n3. PLAYER, TEAM, AND GAME MAPPINGS")

    valid_player_ids = set(
        players.loc[
            players["full_name"].notna(),
            "player_id",
        ]
    )

    stint_player_ids = set(
        lineup_stint_players["player_id"]
    )

    boxscore_player_ids = set(
        player_game_boxscores["player_id"]
    )

    missing_stint_players = (
        stint_player_ids - valid_player_ids
    )

    missing_boxscore_players = (
        boxscore_player_ids - valid_player_ids
    )

    valid_team_ids = set(teams["team_id"])

    stint_team_ids = set(
        lineup_stints["team_id"]
    )

    opponent_team_ids = set(
        lineup_stints["opponent_team_id"]
    )

    stint_player_team_ids = set(
        lineup_stint_players["team_id"]
    )

    missing_stint_teams = (
        stint_team_ids - valid_team_ids
    )

    missing_opponent_teams = (
        opponent_team_ids - valid_team_ids
    )

    missing_stint_player_teams = (
        stint_player_team_ids - valid_team_ids
    )

    valid_game_ids = set(games["game_id"])

    stint_game_ids = set(lineup_stints["game_id"])

    boxscore_game_ids = set(
        player_game_boxscores["game_id"]
    )

    missing_stint_games = (
        stint_game_ids - valid_game_ids
    )

    missing_boxscore_games = (
        boxscore_game_ids - valid_game_ids
    )

    print(
        "Unique players in lineup stints: "
        f"{len(stint_player_ids):,}"
    )
    print(
        "Stint players missing names: "
        f"{len(missing_stint_players):,}"
    )
    print(
        "Box-score players missing names: "
        f"{len(missing_boxscore_players):,}"
    )
    print(
        "Stint team IDs missing from teams: "
        f"{len(missing_stint_teams):,}"
    )
    print(
        "Opponent IDs missing from teams: "
        f"{len(missing_opponent_teams):,}"
    )
    print(
        "Stint-player team IDs missing from teams: "
        f"{len(missing_stint_player_teams):,}"
    )
    print(
        "Stint game IDs missing from games: "
        f"{len(missing_stint_games):,}"
    )
    print(
        "Box-score game IDs missing from games: "
        f"{len(missing_boxscore_games):,}"
    )

    passed = (
        len(missing_stint_players) == 0
        and len(missing_boxscore_players) == 0
        and len(missing_stint_teams) == 0
        and len(missing_opponent_teams) == 0
        and len(missing_stint_player_teams) == 0
        and len(missing_stint_games) == 0
        and len(missing_boxscore_games) == 0
    )

    print(
        "ID mapping validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed

def validate_against_boxscores(
    lineup_stints,
    lineup_stint_players,
    player_game_boxscores,
    players,
):
    """Compare reconstructed player minutes and plus-minus to box scores."""

    print("\n4. RECONSTRUCTED RESULTS VS. BOX SCORES")

    stint_player_metrics = (
        lineup_stint_players
        .merge(
            lineup_stints[
                [
                    "stint_id",
                    "game_id",
                    "team_id",
                    "seconds_played",
                    "points_for",
                    "points_against",
                    "estimated_possessions",
                ]
            ],
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
    )

    reconstructed = (
        stint_player_metrics
        .assign(
            reconstructed_plus_minus=(
                stint_player_metrics["points_for"]
                - stint_player_metrics["points_against"]
            )
        )
        .groupby(
            ["game_id", "team_id", "player_id"],
            as_index=False,
        )
        .agg(
            reconstructed_seconds=(
                "seconds_played",
                "sum",
            ),
            reconstructed_plus_minus=(
                "reconstructed_plus_minus",
                "sum",
            ),
            reconstructed_possessions=(
                "estimated_possessions",
                "sum",
            ),
        )
    )

    reconstructed["reconstructed_minutes"] = (
        reconstructed["reconstructed_seconds"] / 60
    )

    selected_team_games = (
        lineup_stints[
            ["game_id", "team_id"]
        ]
        .drop_duplicates()
    )

    official = (
        player_game_boxscores
        .merge(
            selected_team_games,
            on=["game_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
        [
            [
                "game_id",
                "team_id",
                "player_id",
                "minutes",
                "plus_minus",
            ]
        ]
        .copy()
    )

    official["minutes"] = pd.to_numeric(
        official["minutes"],
        errors="coerce",
    )

    official["plus_minus"] = pd.to_numeric(
        official["plus_minus"],
        errors="coerce",
    )

    official = official[
        (official["minutes"] > 0)
        & official["plus_minus"].notna()
    ]

    comparison = reconstructed.merge(
        official,
        on=["game_id", "team_id", "player_id"],
        how="outer",
        indicator=True,
    )

    reconstructed_only = comparison[
        comparison["_merge"] == "left_only"
    ]

    boxscore_only = comparison[
        comparison["_merge"] == "right_only"
    ]

    matched = comparison[
        comparison["_merge"] == "both"
    ].copy()

    matched["minute_difference"] = (
        matched["reconstructed_minutes"]
        - matched["minutes"]
    ).abs()

    matched["plus_minus_difference"] = (
        matched["reconstructed_plus_minus"]
        - matched["plus_minus"]
    ).abs()

    minute_tolerance = 1.0
    plus_minus_tolerance = 0.01

    minute_matches = (
        matched["minute_difference"]
        <= minute_tolerance
    )

    plus_minus_matches = (
        matched["plus_minus_difference"]
        <= plus_minus_tolerance
    )

    player_names = players[
        ["player_id", "full_name"]
    ].drop_duplicates("player_id")

    worst_differences = (
        matched
        .merge(
            player_names,
            on="player_id",
            how="left",
        )
        .sort_values(
            "plus_minus_difference",
            ascending=False,
        )
        [
            [
                "game_id",
                "team_id",
                "full_name",
                "reconstructed_minutes",
                "minutes",
                "minute_difference",
                "reconstructed_plus_minus",
                "plus_minus",
                "plus_minus_difference",
            ]
        ]
        .head(10)
    )

    print(
        "Reconstructed player-game records: "
        f"{len(reconstructed):,}"
    )
    print(
        "Official player-game records: "
        f"{len(official):,}"
    )
    print(f"Matched records: {len(matched):,}")
    print(
        "Reconstructed records without box scores: "
        f"{len(reconstructed_only):,}"
    )
    print(
        "Box-score records without reconstructed minutes: "
        f"{len(boxscore_only):,}"
    )
    print(
        "Minutes matching within one minute: "
        f"{minute_matches.sum():,} / {len(matched):,}"
    )
    print(
        "Plus-minus exact matches: "
        f"{plus_minus_matches.sum():,} / {len(matched):,}"
    )
    print(
        "Mean absolute minute difference: "
        f"{matched['minute_difference'].mean():.2f}"
    )
    print(
        "Mean absolute plus-minus difference: "
        f"{matched['plus_minus_difference'].mean():.2f}"
    )
    print(
        "Maximum plus-minus difference: "
        f"{matched['plus_minus_difference'].max():.2f}"
    )

    print("\nLargest plus-minus differences:")
    print(
        worst_differences.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    passed = (
        len(reconstructed_only) == 0
        and len(boxscore_only) == 0
        and minute_matches.all()
        and plus_minus_matches.all()
    )

    print(
        "\nBox-score comparison: "
        f"{'PASS' if passed else 'REVIEW REQUIRED'}"
    )

    return passed


def main():
    """Run all player-impact input validation checks."""

    print("=" * 70)
    print("PLAYER-IMPACT INPUT VALIDATION")
    print("=" * 70)

    datasets = load_datasets()

    structure_passed = validate_stint_structure(
        datasets["lineup_stints"],
        datasets["lineup_stint_players"],
    )

    metrics_passed = validate_stint_metrics(
        datasets["lineup_stints"],
    )

    mappings_passed = validate_id_mappings(
        datasets["lineup_stints"],
        datasets["lineup_stint_players"],
        datasets["players"],
        datasets["player_game_boxscores"],
        datasets["games"],
        datasets["teams"],
    )

    boxscore_comparison_passed = validate_against_boxscores(
        datasets["lineup_stints"],
        datasets["lineup_stint_players"],
        datasets["player_game_boxscores"],
        datasets["players"],
    )

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    results = {
        "Stint structure": structure_passed,
        "Scoring and possessions": metrics_passed,
        "ID mappings": mappings_passed,
        "Box-score comparison": boxscore_comparison_passed,
    }

    for check_name, passed in results.items():
        status = "PASS" if passed else "REVIEW REQUIRED"
        print(f"{check_name}: {status}")

    structural_checks_passed = (
        structure_passed
        and metrics_passed
        and mappings_passed
    )

    if structural_checks_passed:
        print(
            "\nThe stint dataset passed its structural checks."
        )
    else:
        print(
            "\nThe stint dataset failed one or more "
            "structural checks."
        )

    if not boxscore_comparison_passed:
        print(
            "Player-level lineup assignments require review "
            "before on/off and ridge modeling."
        )
    else:
        print(
            "Player-level lineup assignments match the "
            "official box scores."
        )


if __name__ == "__main__":
    main()