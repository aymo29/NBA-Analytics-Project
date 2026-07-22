"""Calculate and visualize player on/off impact.

On-court performance includes lineup stints containing the player.
Off-court performance includes team stints from games the player
appeared in that did not contain the player.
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
    """Load datasets required for on/off analysis."""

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


def build_selected_roster(
    boxscores: pd.DataFrame,
    game_teams: pd.DataFrame,
) -> pd.DataFrame:
    """Build one row per player and selected team-game."""

    selected_team_games = (
        game_teams[
            ["game_id", "team_id"]
        ]
        .drop_duplicates()
    )

    roster = boxscores.merge(
        selected_team_games,
        on=["game_id", "team_id"],
        how="inner",
        validate="many_to_one",
    )

    roster["minutes"] = pd.to_numeric(
        roster["minutes"],
        errors="coerce",
    )

    roster = roster[
        roster["minutes"] > 0
    ][
        [
            "game_id",
            "team_id",
            "player_id",
            "minutes",
        ]
    ].copy()

    roster = roster.drop_duplicates(
        subset=[
            "game_id",
            "team_id",
            "player_id",
        ]
    )

    return roster


def calculate_state_metrics(
    player_stints: pd.DataFrame,
    on_court: bool,
    prefix: str,
) -> pd.DataFrame:
    """Aggregate either on-court or off-court stints."""

    state_stints = player_stints[
        player_stints["on_court"] == on_court
    ]

    metrics = (
        state_stints
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            games=(
                "game_id",
                "nunique",
            ),
            stints=(
                "stint_id",
                "nunique",
            ),
            seconds=(
                "seconds_played",
                "sum",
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

    metrics["minutes"] = (
        metrics["seconds"] / 60
    )

    positive_possessions = (
        metrics["possessions"] > 0
    )

    metrics["offensive_rating"] = (
        100
        * metrics["points_for"]
        / metrics["possessions"]
    ).where(positive_possessions)

    metrics["defensive_rating"] = (
        100
        * metrics["points_against"]
        / metrics["possessions"]
    ).where(positive_possessions)

    metrics["net_rating"] = (
        metrics["offensive_rating"]
        - metrics["defensive_rating"]
    )

    rename_columns = {
        column: f"{prefix}_{column}"
        for column in metrics.columns
        if column not in [
            "team_id",
            "player_id",
        ]
    }

    metrics = metrics.rename(
        columns=rename_columns
    )

    return metrics


def build_on_off_metrics(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Calculate on-court and off-court player metrics."""

    roster = build_selected_roster(
        datasets["boxscores"],
        datasets["game_teams"],
    )

    lineup_stints = datasets[
        "lineup_stints"
    ]

    lineup_stint_players = datasets[
        "lineup_stint_players"
    ][
        [
            "stint_id",
            "team_id",
            "player_id",
            "lineup_slot",
        ]
    ]

    # Join every player to every team stint from games
    # in which that player appeared.
    player_stints = roster.merge(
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
        on=["game_id", "team_id"],
        how="inner",
        validate="many_to_many",
    )

    player_stints = player_stints.merge(
        lineup_stint_players,
        on=[
            "stint_id",
            "team_id",
            "player_id",
        ],
        how="left",
        validate="many_to_one",
    )

    player_stints["on_court"] = (
        player_stints["lineup_slot"].notna()
    )

    on_metrics = calculate_state_metrics(
        player_stints,
        on_court=True,
        prefix="on",
    )

    off_metrics = calculate_state_metrics(
        player_stints,
        on_court=False,
        prefix="off",
    )

    official_minutes = (
        roster
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            official_games=(
                "game_id",
                "nunique",
            ),
            official_minutes=(
                "minutes",
                "sum",
            ),
        )
    )

    on_off = (
        official_minutes
        .merge(
            on_metrics,
            on=["team_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            off_metrics,
            on=["team_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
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

    on_off = (
        on_off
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

    on_off["on_off_net_rating_swing"] = (
        on_off["on_net_rating"]
        - on_off["off_net_rating"]
    )

    on_off["on_offensive_rating_swing"] = (
        on_off["on_offensive_rating"]
        - on_off["off_offensive_rating"]
    )

    # A positive defensive swing means the team allowed
    # fewer points per 100 possessions with the player on.
    on_off["on_defensive_rating_swing"] = (
        on_off["off_defensive_rating"]
        - on_off["on_defensive_rating"]
    )

    on_off["minute_difference"] = (
        on_off["on_minutes"]
        - on_off["official_minutes"]
    )

    numeric_columns = [
        column
        for column in on_off.columns
        if column.startswith("on_")
        or column.startswith("off_")
        or column
        in [
            "official_minutes",
            "minute_difference",
        ]
    ]

    on_off[numeric_columns] = (
        on_off[numeric_columns]
        .round(2)
    )

    output_columns = [
        "team_id",
        "team_abbreviation",
        "player_id",
        "full_name",
        "official_games",
        "official_minutes",
        "on_games",
        "on_stints",
        "on_minutes",
        "on_possessions",
        "on_points_for",
        "on_points_against",
        "on_offensive_rating",
        "on_defensive_rating",
        "on_net_rating",
        "off_games",
        "off_stints",
        "off_minutes",
        "off_possessions",
        "off_points_for",
        "off_points_against",
        "off_offensive_rating",
        "off_defensive_rating",
        "off_net_rating",
        "on_offensive_rating_swing",
        "on_defensive_rating_swing",
        "on_off_net_rating_swing",
        "minute_difference",
    ]

    on_off = on_off[
        output_columns
    ].sort_values(
        "on_off_net_rating_swing",
        ascending=False,
    ).reset_index(drop=True)

    return on_off


def validate_on_off(
    on_off: pd.DataFrame,
) -> None:
    """Validate the calculated on/off metrics."""

    missing_names = int(
        on_off["full_name"].isna().sum()
    )

    missing_teams = int(
        on_off[
            "team_abbreviation"
        ].isna().sum()
    )

    duplicate_players = int(
        on_off.duplicated(
            subset=["team_id", "player_id"]
        ).sum()
    )

    missing_on_metrics = int(
        on_off[
            [
                "on_minutes",
                "on_possessions",
                "on_offensive_rating",
                "on_defensive_rating",
                "on_net_rating",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    missing_off_metrics = int(
        on_off[
            [
                "off_minutes",
                "off_possessions",
                "off_offensive_rating",
                "off_defensive_rating",
                "off_net_rating",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    maximum_minute_difference = (
        on_off["minute_difference"]
        .abs()
        .max()
    )

    invalid_on_possessions = int(
        (on_off["on_possessions"] <= 0).sum()
    )

    invalid_off_possessions = int(
        (on_off["off_possessions"] <= 0).sum()
    )

    print("\nOn/off validation")
    print(f"Players: {len(on_off):,}")
    print(f"Missing player names: {missing_names:,}")
    print(f"Missing teams: {missing_teams:,}")
    print(
        "Duplicate team-player records: "
        f"{duplicate_players:,}"
    )
    print(
        "Players missing on-court metrics: "
        f"{missing_on_metrics:,}"
    )
    print(
        "Players missing off-court metrics: "
        f"{missing_off_metrics:,}"
    )
    print(
        "Players without on-court possessions: "
        f"{invalid_on_possessions:,}"
    )
    print(
        "Players without off-court possessions: "
        f"{invalid_off_possessions:,}"
    )
    print(
        "Maximum season minute difference: "
        f"{maximum_minute_difference:.2f}"
    )

    if (
        missing_names > 0
        or missing_teams > 0
        or duplicate_players > 0
        or missing_on_metrics > 0
        or missing_off_metrics > 0
        or invalid_on_possessions > 0
        or invalid_off_possessions > 0
        or maximum_minute_difference > 1
    ):
        raise RuntimeError(
            "On/off validation failed."
        )

    print("On/off validation: PASS")


def print_on_off_leaders(
    on_off: pd.DataFrame,
) -> None:
    """Print players meeting the possession threshold."""

    qualified = on_off[
        (
            on_off["on_possessions"]
            >= MINIMUM_POSSESSIONS
        )
        & (
            on_off["off_possessions"]
            >= MINIMUM_POSSESSIONS
        )
    ]

    columns = [
        "team_abbreviation",
        "full_name",
        "on_minutes",
        "on_possessions",
        "on_offensive_rating",
        "on_defensive_rating",
        "on_net_rating",
        "off_net_rating",
        "on_off_net_rating_swing",
    ]

    print(
        "\nOn/off leaders "
        f"({MINIMUM_POSSESSIONS}+ on and "
        "off possessions)"
    )

    print(
        qualified[columns]
        .head(15)
        .to_string(index=False)
    )


def create_on_off_plot(
    on_off: pd.DataFrame,
) -> Path:
    """Create the on/off net-rating visualization."""

    qualified = on_off[
        (
            on_off["on_possessions"]
            >= MINIMUM_POSSESSIONS
        )
        & (
            on_off["off_possessions"]
            >= MINIMUM_POSSESSIONS
        )
    ].copy()

    qualified = qualified.sort_values(
        "on_off_net_rating_swing",
        ascending=True,
    )

    if qualified.empty:
        raise RuntimeError(
            "No players meet the on/off "
            "possession threshold."
        )

    labels = (
        qualified["full_name"]
        + " ("
        + qualified["team_abbreviation"]
        + ")"
    )

    colors = (
        qualified["team_abbreviation"]
        .map(TEAM_COLORS)
        .fillna("#777777")
    )

    figure_height = max(
        8,
        len(qualified) * 0.4,
    )

    fig, ax = plt.subplots(
        figsize=(12, figure_height)
    )

    bars = ax.barh(
        labels,
        qualified[
            "on_off_net_rating_swing"
        ],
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
        "Player On/Off Net-Rating Swing\n"
        f"Minimum {MINIMUM_POSSESSIONS} "
        "On-Court and Off-Court Possessions",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "On-court net rating minus "
        "off-court net rating",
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
        qualified[
            "on_off_net_rating_swing"
        ].abs().max(),
        1,
    )

    label_offset = (
        maximum_absolute_value * 0.015
    )

    for bar, value in zip(
        bars,
        qualified[
            "on_off_net_rating_swing"
        ],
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
            f"{value:+.2f}",
            va="center",
            ha=alignment,
            fontsize=9,
        )

    fig.text(
        0.5,
        0.01,
        "On/off results remain influenced by "
        "teammates, opponents, role, and lineup usage.",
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
        / "player_on_off_impact.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main() -> None:
    """Build and visualize player on/off impact."""

    print("Loading on/off datasets...")

    datasets = load_data()

    print("Calculating player on/off metrics...")

    on_off = build_on_off_metrics(
        datasets
    )

    validate_on_off(
        on_off
    )

    print_on_off_leaders(
        on_off
    )

    output_path = create_on_off_plot(
        on_off
    )

    print("\nOn/off analysis complete.")
    print(f"Saved plot: {output_path}")


if __name__ == "__main__":
    main()