"""Build raw player-impact metrics and visualization.

Official box-score plus-minus is used as the authoritative raw
plus-minus metric. Reconstructed lineup stints provide possessions,
points for, points against, and efficiency ratings.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR


MINIMUM_POSSESSIONS = 200

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}


def load_data() -> dict[str, pd.DataFrame]:
    """Load the datasets required for player impact."""

    lineup_stints = pd.read_csv(
        RAW_DATA_DIR / "lineup_stints.csv",
        dtype={"game_id": str},
    )

    lineup_stint_players = pd.read_csv(
        RAW_DATA_DIR
        / "lineup_stint_players.csv"
    )

    boxscores = pd.read_csv(
        RAW_DATA_DIR
        / "player_game_boxscores.csv",
        dtype={"game_id": str},
    )

    game_teams = pd.read_csv(
        RAW_DATA_DIR / "game_teams.csv",
        dtype={"game_id": str},
    )

    players = pd.read_csv(
        RAW_DATA_DIR / "players.csv"
    )

    teams = pd.read_csv(
        RAW_DATA_DIR / "teams.csv"
    )

    for frame in (
        lineup_stints,
        boxscores,
        game_teams,
    ):
        frame["game_id"] = (
            frame["game_id"]
            .astype(str)
            .str.zfill(10)
        )

    return {
        "lineup_stints": lineup_stints,
        "lineup_stint_players": (
            lineup_stint_players
        ),
        "boxscores": boxscores,
        "game_teams": game_teams,
        "players": players,
        "teams": teams,
    }


def build_official_plus_minus(
    boxscores: pd.DataFrame,
    game_teams: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate official player plus-minus by team."""

    selected_team_games = (
        game_teams[
            ["game_id", "team_id"]
        ]
        .drop_duplicates()
    )

    selected_boxscores = boxscores.merge(
        selected_team_games,
        on=["game_id", "team_id"],
        how="inner",
        validate="many_to_one",
    )

    selected_boxscores["minutes"] = (
        pd.to_numeric(
            selected_boxscores["minutes"],
            errors="coerce",
        )
    )

    selected_boxscores["plus_minus"] = (
        pd.to_numeric(
            selected_boxscores["plus_minus"],
            errors="coerce",
        )
    )

    selected_boxscores = selected_boxscores[
        (selected_boxscores["minutes"] > 0)
        & selected_boxscores[
            "plus_minus"
        ].notna()
    ].copy()

    official_metrics = (
        selected_boxscores
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            games=(
                "game_id",
                "nunique",
            ),
            minutes=(
                "minutes",
                "sum",
            ),
            raw_plus_minus=(
                "plus_minus",
                "sum",
            ),
        )
    )

    official_metrics[
        "plus_minus_per_game"
    ] = (
        official_metrics["raw_plus_minus"]
        / official_metrics["games"]
    )

    return official_metrics


def build_stint_metrics(
    lineup_stints: pd.DataFrame,
    lineup_stint_players: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate stint performance for every player."""

    player_stints = (
        lineup_stint_players
        .merge(
            lineup_stints[
                [
                    "stint_id",
                    "game_id",
                    "team_id",
                    "seconds_played",
                    "estimated_possessions",
                    "points_for",
                    "points_against",
                ]
            ],
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
    )

    stint_metrics = (
        player_stints
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            stints=(
                "stint_id",
                "nunique",
            ),
            stint_minutes=(
                "seconds_played",
                lambda values: values.sum() / 60,
            ),
            possessions=(
                "estimated_possessions",
                "sum",
            ),
            points_for=(
                "points_for",
                "sum",
            ),
            points_against=(
                "points_against",
                "sum",
            ),
        )
    )

    stint_metrics["stint_plus_minus"] = (
        stint_metrics["points_for"]
        - stint_metrics["points_against"]
    )

    positive_possessions = (
        stint_metrics["possessions"] > 0
    )

    stint_metrics["offensive_rating"] = (
        100
        * stint_metrics["points_for"]
        / stint_metrics["possessions"]
    ).where(positive_possessions)

    stint_metrics["defensive_rating"] = (
        100
        * stint_metrics["points_against"]
        / stint_metrics["possessions"]
    ).where(positive_possessions)

    stint_metrics["net_rating"] = (
        stint_metrics["offensive_rating"]
        - stint_metrics["defensive_rating"]
    )

    stint_metrics[
        "plus_minus_per_100_possessions"
    ] = (
        100
        * stint_metrics["stint_plus_minus"]
        / stint_metrics["possessions"]
    ).where(positive_possessions)

    return stint_metrics


def build_player_impact_metrics(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Combine official and stint-derived metrics."""

    official_metrics = (
        build_official_plus_minus(
            datasets["boxscores"],
            datasets["game_teams"],
        )
    )

    stint_metrics = build_stint_metrics(
        datasets["lineup_stints"],
        datasets["lineup_stint_players"],
    )

    player_impact = official_metrics.merge(
        stint_metrics,
        on=["team_id", "player_id"],
        how="outer",
        validate="one_to_one",
    )

    player_names = (
        datasets["players"][
            ["player_id", "full_name"]
        ]
        .drop_duplicates("player_id")
    )

    team_names = (
        datasets["teams"][
            ["team_id", "abbreviation"]
        ]
        .drop_duplicates("team_id")
        .rename(
            columns={
                "abbreviation": (
                    "team_abbreviation"
                )
            }
        )
    )

    player_impact = (
        player_impact
        .merge(
            player_names,
            on="player_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            team_names,
            on="team_id",
            how="left",
            validate="many_to_one",
        )
    )

    player_impact[
        "minute_difference"
    ] = (
        player_impact["stint_minutes"]
        - player_impact["minutes"]
    )

    player_impact[
        "plus_minus_difference"
    ] = (
        player_impact["stint_plus_minus"]
        - player_impact["raw_plus_minus"]
    )

    numeric_columns = [
        "minutes",
        "raw_plus_minus",
        "plus_minus_per_game",
        "stint_minutes",
        "possessions",
        "points_for",
        "points_against",
        "stint_plus_minus",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "plus_minus_per_100_possessions",
        "minute_difference",
        "plus_minus_difference",
    ]

    player_impact[numeric_columns] = (
        player_impact[numeric_columns]
        .round(2)
    )

    output_columns = [
        "team_id",
        "team_abbreviation",
        "player_id",
        "full_name",
        "games",
        "stints",
        "minutes",
        "stint_minutes",
        "possessions",
        "points_for",
        "points_against",
        "raw_plus_minus",
        "stint_plus_minus",
        "plus_minus_difference",
        "plus_minus_per_game",
        "plus_minus_per_100_possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "minute_difference",
    ]

    player_impact = player_impact[
        output_columns
    ].sort_values(
        [
            "raw_plus_minus",
            "possessions",
        ],
        ascending=[False, False],
    ).reset_index(drop=True)

    return player_impact


def validate_player_impact(
    player_impact: pd.DataFrame,
) -> None:
    """Validate the combined player-impact table."""

    missing_names = int(
        player_impact["full_name"]
        .isna()
        .sum()
    )

    missing_teams = int(
        player_impact["team_abbreviation"]
        .isna()
        .sum()
    )

    duplicate_players = int(
        player_impact.duplicated(
            subset=["team_id", "player_id"]
        ).sum()
    )

    missing_official_metrics = int(
        player_impact[
            [
                "games",
                "minutes",
                "raw_plus_minus",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    missing_stint_metrics = int(
        player_impact[
            [
                "stints",
                "stint_minutes",
                "possessions",
                "points_for",
                "points_against",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    maximum_minute_difference = (
        player_impact[
            "minute_difference"
        ]
        .abs()
        .max()
    )

    print("\nPlayer-impact validation")
    print(f"Players: {len(player_impact):,}")
    print(f"Missing player names: {missing_names:,}")
    print(f"Missing teams: {missing_teams:,}")
    print(
        "Duplicate team-player records: "
        f"{duplicate_players:,}"
    )
    print(
        "Players missing official metrics: "
        f"{missing_official_metrics:,}"
    )
    print(
        "Players missing stint metrics: "
        f"{missing_stint_metrics:,}"
    )
    print(
        "Maximum season minute difference: "
        f"{maximum_minute_difference:.2f}"
    )

    if (
        missing_names > 0
        or missing_teams > 0
        or duplicate_players > 0
        or missing_official_metrics > 0
        or missing_stint_metrics > 0
        or maximum_minute_difference > 1
    ):
        raise RuntimeError(
            "Player-impact validation failed."
        )

    print("Player-impact validation: PASS")


def create_raw_plus_minus_plot(
    player_impact: pd.DataFrame,
) -> Path:
    """Create the raw player plus-minus visualization."""

    qualified = player_impact[
        player_impact["possessions"]
        >= MINIMUM_POSSESSIONS
    ].copy()

    qualified = qualified.sort_values(
        "raw_plus_minus",
        ascending=True,
    )

    labels = (
        qualified["full_name"]
        + " ("
        + qualified["team_abbreviation"]
        + ")"
    )

    colors = qualified[
        "team_abbreviation"
    ].map(TEAM_COLORS).fillna("#777777")

    figure_height = max(
        8,
        len(qualified) * 0.38,
    )

    fig, ax = plt.subplots(
        figsize=(12, figure_height)
    )

    bars = ax.barh(
        labels,
        qualified["raw_plus_minus"],
        color=colors,
        edgecolor="white",
        linewidth=0.6,
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.set_title(
        "Raw Player Plus-Minus\n"
        f"Minimum {MINIMUM_POSSESSIONS} "
        "Estimated Possessions",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Official cumulative plus-minus",
        fontsize=11,
    )

    ax.set_ylabel("")

    ax.grid(
        axis="x",
        alpha=0.25,
        linestyle="--",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    maximum_absolute_value = max(
        qualified["raw_plus_minus"]
        .abs()
        .max(),
        1,
    )

    label_offset = (
        maximum_absolute_value * 0.015
    )

    for bar, value in zip(
        bars,
        qualified["raw_plus_minus"],
    ):
        horizontal_position = (
            value + label_offset
            if value >= 0
            else value - label_offset
        )

        alignment = (
            "left"
            if value >= 0
            else "right"
        )

        ax.text(
            horizontal_position,
            bar.get_y()
            + bar.get_height() / 2,
            f"{value:+.0f}",
            va="center",
            ha=alignment,
            fontsize=9,
        )

    fig.text(
        0.5,
        0.01,
        "Raw plus-minus is unadjusted for "
        "teammates, opponents, and game context.",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.03, 1, 1]
    )

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "player_raw_plus_minus.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def print_leaders(
    player_impact: pd.DataFrame,
) -> None:
    """Print the leading qualified players."""

    qualified = player_impact[
        player_impact["possessions"]
        >= MINIMUM_POSSESSIONS
    ]

    leaders = qualified[
        [
            "team_abbreviation",
            "full_name",
            "games",
            "minutes",
            "possessions",
            "raw_plus_minus",
            "plus_minus_per_game",
            "plus_minus_per_100_possessions",
            "net_rating",
        ]
    ].head(15)

    print(
        "\nRaw plus-minus leaders "
        f"({MINIMUM_POSSESSIONS}+ possessions)"
    )

    print(
        leaders.to_string(
            index=False,
        )
    )


def main() -> None:
    """Build raw player-impact metrics and plot."""

    print("Loading player-impact datasets...")

    datasets = load_data()

    print("Calculating raw player-impact metrics...")

    player_impact = (
        build_player_impact_metrics(
            datasets
        )
    )

    validate_player_impact(
        player_impact
    )

    print_leaders(
        player_impact
    )

    output_path = (
        create_raw_plus_minus_plot(
            player_impact
        )
    )

    print(
        "\nRaw plus-minus analysis complete."
    )
    print(f"Saved plot: {output_path}")


if __name__ == "__main__":
    main()