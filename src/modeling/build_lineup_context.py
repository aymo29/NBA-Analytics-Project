"""Analyze five-player lineups and teammate-pair context."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR


LINEUP_MINIMUM_POSSESSIONS = 50
PAIR_MINIMUM_POSSESSIONS = 100

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}


def short_player_name(full_name: str) -> str:
    """Create a compact player name for plot labels."""

    name_parts = str(full_name).split()

    if len(name_parts) <= 1:
        return str(full_name)

    return (
        f"{name_parts[0][0]}. "
        + " ".join(name_parts[1:])
    )


def load_data() -> dict[str, pd.DataFrame]:
    """Load lineup-context datasets."""

    lineup_stints = pd.read_csv(
        RAW_DATA_DIR / "lineup_stints.csv",
        dtype={"game_id": str},
    )

    lineup_stint_players = pd.read_csv(
        RAW_DATA_DIR
        / "lineup_stint_players.csv"
    )

    players = pd.read_csv(
        RAW_DATA_DIR / "players.csv"
    )

    teams = pd.read_csv(
        RAW_DATA_DIR / "teams.csv"
    )

    lineup_stints["game_id"] = (
        lineup_stints["game_id"]
        .astype(str)
        .str.zfill(10)
    )

    return {
        "lineup_stints": lineup_stints,
        "lineup_stint_players": (
            lineup_stint_players
        ),
        "players": players,
        "teams": teams,
    }


def add_team_names(
    frame: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """Add team abbreviations to an output table."""

    team_names = (
        teams[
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

    return frame.merge(
        team_names,
        on="team_id",
        how="left",
        validate="many_to_one",
    )


def calculate_ratings(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate offensive, defensive, and net ratings."""

    positive_possessions = (
        frame["possessions"] > 0
    )

    frame["offensive_rating"] = (
        100
        * frame["points_for"]
        / frame["possessions"]
    ).where(positive_possessions)

    frame["defensive_rating"] = (
        100
        * frame["points_against"]
        / frame["possessions"]
    ).where(positive_possessions)

    frame["net_rating"] = (
        frame["offensive_rating"]
        - frame["defensive_rating"]
    )

    return frame


def build_lineup_identities(
    lineup_stint_players: pd.DataFrame,
    players: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create stable player-sorted identities for every stint."""

    player_names = (
        players[
            ["player_id", "full_name"]
        ]
        .drop_duplicates("player_id")
    )

    membership = (
        lineup_stint_players
        .merge(
            player_names,
            on="player_id",
            how="left",
            validate="many_to_one",
        )
    )

    missing_names = int(
        membership["full_name"]
        .isna()
        .sum()
    )

    if missing_names > 0:
        raise RuntimeError(
            f"{missing_names} lineup players "
            "are missing names."
        )

    membership["short_name"] = (
        membership["full_name"]
        .map(short_player_name)
    )

    membership = membership.sort_values(
        [
            "stint_id",
            "team_id",
            "player_id",
        ]
    )

    identities = (
        membership
        .groupby(
            ["stint_id", "team_id"],
            as_index=False,
        )
        .agg(
            player_count=(
                "player_id",
                "nunique",
            ),
            lineup_key=(
                "player_id",
                lambda values: "-".join(
                    str(int(value))
                    for value in values
                ),
            ),
            lineup_players=(
                "short_name",
                " | ".join,
            ),
        )
    )

    invalid_identities = identities[
        identities["player_count"] != 5
    ]

    if not invalid_identities.empty:
        raise RuntimeError(
            f"{len(invalid_identities)} stints "
            "do not have five-player identities."
        )

    return identities, membership


def build_lineup_metrics(
    lineup_stints: pd.DataFrame,
    identities: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate historical five-player lineup performance."""

    stint_lineups = lineup_stints.merge(
        identities[
            [
                "stint_id",
                "team_id",
                "lineup_key",
                "lineup_players",
            ]
        ],
        on=["stint_id", "team_id"],
        how="inner",
        validate="one_to_one",
    )

    lineup_metrics = (
        stint_lineups
        .groupby(
            [
                "team_id",
                "lineup_key",
                "lineup_players",
            ],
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

    lineup_metrics["minutes"] = (
        lineup_metrics["seconds"] / 60
    )

    lineup_metrics = calculate_ratings(
        lineup_metrics
    )

    lineup_metrics = add_team_names(
        lineup_metrics,
        teams,
    )

    numeric_columns = [
        "minutes",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
    ]

    lineup_metrics[numeric_columns] = (
        lineup_metrics[numeric_columns]
        .round(2)
    )

    return lineup_metrics.sort_values(
        "net_rating",
        ascending=False,
    ).reset_index(drop=True)


def build_teammate_pair_metrics(
    lineup_stints: pd.DataFrame,
    membership: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate performance for every teammate pair."""

    pair_membership = membership[
        [
            "stint_id",
            "team_id",
            "player_id",
        ]
    ]

    pairs = pair_membership.merge(
        pair_membership,
        on=["stint_id", "team_id"],
        how="inner",
        suffixes=("_a", "_b"),
        validate="many_to_many",
    )

    pairs = pairs[
        pairs["player_id_a"]
        < pairs["player_id_b"]
    ].copy()

    pairs = pairs.merge(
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

    player_names = (
        players[
            ["player_id", "full_name"]
        ]
        .drop_duplicates("player_id")
    )

    pairs = (
        pairs
        .merge(
            player_names.rename(
                columns={
                    "player_id": "player_id_a",
                    "full_name": "player_a",
                }
            ),
            on="player_id_a",
            how="left",
            validate="many_to_one",
        )
        .merge(
            player_names.rename(
                columns={
                    "player_id": "player_id_b",
                    "full_name": "player_b",
                }
            ),
            on="player_id_b",
            how="left",
            validate="many_to_one",
        )
    )

    pair_metrics = (
        pairs
        .groupby(
            [
                "team_id",
                "player_id_a",
                "player_id_b",
                "player_a",
                "player_b",
            ],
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

    pair_metrics["minutes_together"] = (
        pair_metrics["seconds"] / 60
    )

    pair_metrics = calculate_ratings(
        pair_metrics
    )

    pair_metrics = add_team_names(
        pair_metrics,
        teams,
    )

    pair_metrics["pair_label"] = (
        pair_metrics["player_a"]
        .map(short_player_name)
        + " + "
        + pair_metrics["player_b"]
        .map(short_player_name)
    )

    numeric_columns = [
        "minutes_together",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
    ]

    pair_metrics[numeric_columns] = (
        pair_metrics[numeric_columns]
        .round(2)
    )

    return pair_metrics.sort_values(
        "net_rating",
        ascending=False,
    ).reset_index(drop=True)


def build_player_lineup_context(
    lineup_stints: pd.DataFrame,
    membership: pd.DataFrame,
    identities: pd.DataFrame,
    teams: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize the lineup context experienced by each player."""

    player_lineups = (
        membership[
            [
                "stint_id",
                "team_id",
                "player_id",
                "full_name",
            ]
        ]
        .merge(
            identities[
                [
                    "stint_id",
                    "team_id",
                    "lineup_key",
                ]
            ],
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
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

    player_context = (
        player_lineups
        .groupby(
            [
                "team_id",
                "player_id",
                "full_name",
            ],
            as_index=False,
        )
        .agg(
            games=(
                "game_id",
                "nunique",
            ),
            distinct_lineups=(
                "lineup_key",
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

    player_context["minutes"] = (
        player_context["seconds"] / 60
    )

    player_context = calculate_ratings(
        player_context
    )

    player_context = add_team_names(
        player_context,
        teams,
    )

    numeric_columns = [
        "minutes",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
    ]

    player_context[numeric_columns] = (
        player_context[numeric_columns]
        .round(2)
    )

    return player_context.sort_values(
        "net_rating",
        ascending=False,
    ).reset_index(drop=True)


def validate_context(
    lineup_stints: pd.DataFrame,
    identities: pd.DataFrame,
    lineup_metrics: pd.DataFrame,
    pair_metrics: pd.DataFrame,
) -> None:
    """Validate lineup and teammate-pair outputs."""

    missing_identities = (
        set(lineup_stints["stint_id"])
        - set(identities["stint_id"])
    )

    duplicate_identities = int(
        identities.duplicated(
            subset=["stint_id", "team_id"]
        ).sum()
    )

    invalid_lineups = int(
        (identities["player_count"] != 5)
        .sum()
    )

    missing_lineup_ratings = int(
        lineup_metrics[
            lineup_metrics["possessions"] > 0
        ][
            [
                "offensive_rating",
                "defensive_rating",
                "net_rating",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    missing_pair_ratings = int(
        pair_metrics[
            pair_metrics["possessions"] > 0
        ][
            [
                "offensive_rating",
                "defensive_rating",
                "net_rating",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    print("\nLineup-context validation")
    print(
        f"Stints: {len(lineup_stints):,}"
    )
    print(
        "Lineup identities: "
        f"{len(identities):,}"
    )
    print(
        "Missing stint identities: "
        f"{len(missing_identities):,}"
    )
    print(
        "Duplicate stint identities: "
        f"{duplicate_identities:,}"
    )
    print(
        "Invalid five-player identities: "
        f"{invalid_lineups:,}"
    )
    print(
        "Historical five-player lineups: "
        f"{len(lineup_metrics):,}"
    )
    print(
        "Historical teammate pairs: "
        f"{len(pair_metrics):,}"
    )
    print(
        "Lineups missing ratings: "
        f"{missing_lineup_ratings:,}"
    )
    print(
        "Pairs missing ratings: "
        f"{missing_pair_ratings:,}"
    )

    if (
        len(missing_identities) > 0
        or duplicate_identities > 0
        or invalid_lineups > 0
        or missing_lineup_ratings > 0
        or missing_pair_ratings > 0
    ):
        raise RuntimeError(
            "Lineup-context validation failed."
        )

    print("Lineup-context validation: PASS")


def print_context_summary(
    lineup_metrics: pd.DataFrame,
    pair_metrics: pd.DataFrame,
    player_context: pd.DataFrame,
) -> None:
    """Print sample-size and lineup-context summaries."""

    qualifying_lineups = lineup_metrics[
        lineup_metrics["possessions"]
        >= LINEUP_MINIMUM_POSSESSIONS
    ]

    qualifying_pairs = pair_metrics[
        pair_metrics["possessions"]
        >= PAIR_MINIMUM_POSSESSIONS
    ]

    print("\nSample-size summary")
    print(
        "Five-player lineups with "
        f"{LINEUP_MINIMUM_POSSESSIONS}+ "
        "possessions: "
        f"{len(qualifying_lineups):,}"
    )
    print(
        "Teammate pairs with "
        f"{PAIR_MINIMUM_POSSESSIONS}+ "
        "possessions: "
        f"{len(qualifying_pairs):,}"
    )

    print(
        "\nMost-used five-player lineups"
    )

    print(
        lineup_metrics[
            [
                "team_abbreviation",
                "lineup_players",
                "games",
                "stints",
                "minutes",
                "possessions",
                "net_rating",
            ]
        ]
        .sort_values(
            "possessions",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )

    print(
        "\nPlayers with the most distinct "
        "five-player lineups"
    )

    print(
        player_context[
            [
                "team_abbreviation",
                "full_name",
                "games",
                "distinct_lineups",
                "minutes",
                "possessions",
                "net_rating",
            ]
        ]
        .sort_values(
            "distinct_lineups",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )


def add_bar_labels(
    ax,
    bars,
    values,
) -> None:
    """Add signed values to a horizontal bar chart."""

    maximum_absolute_value = max(
        values.abs().max(),
        1,
    )

    offset = maximum_absolute_value * 0.02

    for bar, value in zip(
        bars,
        values,
    ):
        position = (
            value + offset
            if value >= 0
            else value - offset
        )

        alignment = (
            "left"
            if value >= 0
            else "right"
        )

        ax.text(
            position,
            bar.get_y()
            + bar.get_height() / 2,
            f"{value:+.2f}",
            va="center",
            ha=alignment,
            fontsize=9,
        )


def create_lineup_plot(
    lineup_metrics: pd.DataFrame,
) -> Path:
    """Plot qualifying five-player lineup ratings."""

    qualified = lineup_metrics[
        lineup_metrics["possessions"]
        >= LINEUP_MINIMUM_POSSESSIONS
    ].copy()

    if qualified.empty:
        raise RuntimeError(
            "No five-player lineups meet the "
            "possession threshold."
        )

    qualified = (
        qualified
        .sort_values(
            "net_rating",
            ascending=False,
        )
        .head(16)
        .sort_values(
            "net_rating",
            ascending=True,
        )
    )

    labels = (
        qualified["lineup_players"]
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
        len(qualified) * 0.55,
    )

    fig, ax = plt.subplots(
        figsize=(15, figure_height)
    )

    bars = ax.barh(
        labels,
        qualified["net_rating"],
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
        "Top Five-Player Lineup Net Ratings\n"
        f"Minimum {LINEUP_MINIMUM_POSSESSIONS} "
        "Estimated Possessions",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Net rating per 100 possessions"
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

    add_bar_labels(
        ax,
        bars,
        qualified["net_rating"],
    )

    fig.tight_layout()

    output_path = (
        PROCESSED_DATA_DIR
        / "top_lineup_net_ratings.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def create_pair_plot(
    pair_metrics: pd.DataFrame,
) -> Path:
    """Plot the best and worst qualifying teammate pairs."""

    qualified = pair_metrics[
        pair_metrics["possessions"]
        >= PAIR_MINIMUM_POSSESSIONS
    ].copy()

    if qualified.empty:
        raise RuntimeError(
            "No teammate pairs meet the "
            "possession threshold."
        )

    qualified = qualified.sort_values(
        "net_rating",
        ascending=True,
    )

    if len(qualified) > 16:
        displayed = pd.concat(
            [
                qualified.head(8),
                qualified.tail(8),
            ],
            ignore_index=True,
        ).drop_duplicates(
            subset=[
                "team_id",
                "player_id_a",
                "player_id_b",
            ]
        )
    else:
        displayed = qualified

    displayed = displayed.sort_values(
        "net_rating",
        ascending=True,
    )

    labels = (
        displayed["pair_label"]
        + " ("
        + displayed["team_abbreviation"]
        + ")"
    )

    colors = (
        displayed["team_abbreviation"]
        .map(TEAM_COLORS)
        .fillna("#777777")
    )

    figure_height = max(
        8,
        len(displayed) * 0.5,
    )

    fig, ax = plt.subplots(
        figsize=(13, figure_height)
    )

    bars = ax.barh(
        labels,
        displayed["net_rating"],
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
        "Best and Worst Teammate-Pair Net Ratings\n"
        f"Minimum {PAIR_MINIMUM_POSSESSIONS} "
        "Estimated Possessions Together",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Net rating per 100 possessions"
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

    add_bar_labels(
        ax,
        bars,
        displayed["net_rating"],
    )

    fig.tight_layout()

    output_path = (
        PROCESSED_DATA_DIR
        / "teammate_pair_impact.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main() -> None:
    """Build lineup and teammate context analysis."""

    print("Loading lineup-context datasets...")

    datasets = load_data()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Building stable lineup identities...")

    identities, membership = (
        build_lineup_identities(
            datasets[
                "lineup_stint_players"
            ],
            datasets["players"],
        )
    )

    print(
        "Calculating five-player "
        "lineup performance..."
    )

    lineup_metrics = build_lineup_metrics(
        datasets["lineup_stints"],
        identities,
        datasets["teams"],
    )

    print(
        "Calculating teammate-pair "
        "performance..."
    )

    pair_metrics = (
        build_teammate_pair_metrics(
            datasets["lineup_stints"],
            membership,
            datasets["players"],
            datasets["teams"],
        )
    )
    pair_metrics_output_path = (
    PROCESSED_DATA_DIR
    / "teammate_pair_metrics.csv"
)

    pair_metrics.to_csv(
        pair_metrics_output_path,
        index=False,
    )

    print(
        "Calculating player lineup context..."
    )

    player_context = (
        build_player_lineup_context(
            datasets["lineup_stints"],
            membership,
            identities,
            datasets["teams"],
        )
    )

    validate_context(
        datasets["lineup_stints"],
        identities,
        lineup_metrics,
        pair_metrics,
    )

    print_context_summary(
        lineup_metrics,
        pair_metrics,
        player_context,
    )

    lineup_plot_path = create_lineup_plot(
        lineup_metrics
    )

    pair_plot_path = create_pair_plot(
        pair_metrics
    )

    print("\nLineup-context analysis complete.")
    print(
        f"Saved lineup plot: {lineup_plot_path}"
    )
    print(
        f"Saved pair plot: {pair_plot_path}"
    )
    print(
        "Regression-ready stints: "
        f"{len(identities):,}"
    )
    print(
    f"Saved teammate-pair metrics: "
    f"{pair_metrics_output_path}"
)


if __name__ == "__main__":
    main()