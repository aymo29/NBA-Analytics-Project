"""Compare raw, on/off, and ridge-adjusted player impact."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


MODELING_DIR = Path(__file__).resolve().parent
SRC_DIR = MODELING_DIR.parent

if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR
from build_player_impact import (
    build_player_impact_metrics,
    load_data as load_raw_impact_data,
)
from build_player_on_off import (
    build_on_off_metrics,
    load_data as load_on_off_data,
)


MINIMUM_POSSESSIONS = 200

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}


def load_metric_tables() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load or calculate the three impact metric groups."""

    print("Calculating raw impact metrics...")

    raw_impact = build_player_impact_metrics(
        load_raw_impact_data()
    )

    print("Calculating on/off metrics...")

    on_off = build_on_off_metrics(
        load_on_off_data()
    )

    ridge_path = (
        PROCESSED_DATA_DIR
        / "ridge_adjusted_plus_minus.csv"
    )

    if not ridge_path.exists():
        raise FileNotFoundError(
            "Ridge APM results are missing. Run "
            "build_ridge_adjusted_plus_minus.py first."
        )

    print("Loading ridge APM metrics...")

    ridge = pd.read_csv(ridge_path)

    return raw_impact, on_off, ridge


def combine_metrics(
    raw_impact: pd.DataFrame,
    on_off: pd.DataFrame,
    ridge: pd.DataFrame,
) -> pd.DataFrame:
    """Create one final player-impact table."""

    raw_columns = raw_impact[
        [
            "team_id",
            "team_abbreviation",
            "player_id",
            "full_name",
            "games",
            "minutes",
            "stints",
            "possessions",
            "points_for",
            "points_against",
            "raw_plus_minus",
            "stint_plus_minus",
            "plus_minus_per_game",
            "plus_minus_per_100_possessions",
            "offensive_rating",
            "defensive_rating",
            "net_rating",
        ]
    ].rename(
        columns={
            "offensive_rating": (
                "raw_offensive_rating"
            ),
            "defensive_rating": (
                "raw_defensive_rating"
            ),
            "net_rating": "raw_net_rating",
        }
    )

    on_off_columns = on_off[
        [
            "team_id",
            "player_id",
            "on_minutes",
            "on_possessions",
            "on_offensive_rating",
            "on_defensive_rating",
            "on_net_rating",
            "off_minutes",
            "off_possessions",
            "off_offensive_rating",
            "off_defensive_rating",
            "off_net_rating",
            "on_offensive_rating_swing",
            "on_defensive_rating_swing",
            "on_off_net_rating_swing",
        ]
    ]

    ridge_columns = ridge[
        [
            "team_id",
            "player_id",
            "ridge_apm",
            "fold_coefficient_mean",
            "coefficient_stability_std",
            "sign_consistency",
            "meets_threshold",
            "ridge_alpha",
        ]
    ]

    comparison = (
        raw_columns
        .merge(
            on_off_columns,
            on=["team_id", "player_id"],
            how="outer",
            validate="one_to_one",
        )
        .merge(
            ridge_columns,
            on=["team_id", "player_id"],
            how="outer",
            validate="one_to_one",
        )
    )

    comparison["meets_threshold"] = (
        comparison["meets_threshold"]
        .fillna(False)
        .astype(bool)
        & (
            comparison["possessions"]
            >= MINIMUM_POSSESSIONS
        )
        & (
            comparison["on_possessions"]
            >= MINIMUM_POSSESSIONS
        )
        & (
            comparison["off_possessions"]
            >= MINIMUM_POSSESSIONS
        )
    )

    comparison["raw_rank"] = (
        comparison["raw_net_rating"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    comparison["on_off_rank"] = (
        comparison[
            "on_off_net_rating_swing"
        ]
        .rank(
            ascending=False,
            method="min",
        )
    )

    comparison["ridge_rank"] = (
        comparison["ridge_apm"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    comparison["raw_percentile"] = (
        comparison["raw_net_rating"]
        .rank(
            ascending=True,
            pct=True,
        )
    )

    comparison["on_off_percentile"] = (
        comparison[
            "on_off_net_rating_swing"
        ]
        .rank(
            ascending=True,
            pct=True,
        )
    )

    comparison["ridge_percentile"] = (
        comparison["ridge_apm"]
        .rank(
            ascending=True,
            pct=True,
        )
    )

    comparison["consensus_score"] = (
        comparison[
            [
                "raw_percentile",
                "on_off_percentile",
                "ridge_percentile",
            ]
        ]
        .mean(axis=1)
    )

    comparison["consensus_rank"] = (
        comparison["consensus_score"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    comparison["raw_ridge_gap"] = (
        comparison["raw_net_rating"]
        - comparison["ridge_apm"]
    )

    comparison["on_off_ridge_gap"] = (
        comparison[
            "on_off_net_rating_swing"
        ]
        - comparison["ridge_apm"]
    )

    qualified = comparison[
        comparison["meets_threshold"]
    ]

    lower_context_gap = qualified[
        "raw_ridge_gap"
    ].quantile(0.25)

    upper_context_gap = qualified[
        "raw_ridge_gap"
    ].quantile(0.75)

    comparison["lineup_context_flag"] = (
        "insufficient_sample"
    )

    qualified_mask = comparison[
        "meets_threshold"
    ]

    comparison.loc[
        qualified_mask,
        "lineup_context_flag",
    ] = "neutral_context"

    comparison.loc[
        qualified_mask
        & (
            comparison["raw_ridge_gap"]
            >= upper_context_gap
        ),
        "lineup_context_flag",
    ] = "possibly_helped_by_context"

    comparison.loc[
        qualified_mask
        & (
            comparison["raw_ridge_gap"]
            <= lower_context_gap
        ),
        "lineup_context_flag",
    ] = "possibly_hurt_by_context"

    comparison["stability_flag"] = np.where(
        (
            comparison[
                "coefficient_stability_std"
            ]
            > 2
        )
        |
        (
            comparison["sign_consistency"]
            < 0.8
        ),
        "unstable",
        "stable",
    )

    top_quartile_cutoff = 0.75

    comparison["high_across_metrics"] = (
        comparison["meets_threshold"]
        & (
            comparison["raw_percentile"]
            >= top_quartile_cutoff
        )
        & (
            comparison[
                "on_off_percentile"
            ]
            >= top_quartile_cutoff
        )
        & (
            comparison["ridge_percentile"]
            >= top_quartile_cutoff
        )
    )

    numeric_columns = (
        comparison
        .select_dtypes(
            include=["number"]
        )
        .columns
    )

    comparison[numeric_columns] = (
        comparison[numeric_columns]
        .round(4)
    )

    output_columns = [
        "team_id",
        "team_abbreviation",
        "player_id",
        "full_name",
        "games",
        "minutes",
        "stints",
        "possessions",
        "points_for",
        "points_against",
        "raw_plus_minus",
        "stint_plus_minus",
        "plus_minus_per_game",
        "plus_minus_per_100_possessions",
        "raw_offensive_rating",
        "raw_defensive_rating",
        "raw_net_rating",
        "on_minutes",
        "on_possessions",
        "on_offensive_rating",
        "on_defensive_rating",
        "on_net_rating",
        "off_minutes",
        "off_possessions",
        "off_offensive_rating",
        "off_defensive_rating",
        "off_net_rating",
        "on_offensive_rating_swing",
        "on_defensive_rating_swing",
        "on_off_net_rating_swing",
        "ridge_apm",
        "fold_coefficient_mean",
        "coefficient_stability_std",
        "sign_consistency",
        "ridge_alpha",
        "raw_rank",
        "on_off_rank",
        "ridge_rank",
        "consensus_score",
        "consensus_rank",
        "raw_ridge_gap",
        "on_off_ridge_gap",
        "lineup_context_flag",
        "stability_flag",
        "high_across_metrics",
        "meets_threshold",
    ]

    comparison = comparison[
        output_columns
    ].sort_values(
        [
            "meets_threshold",
            "consensus_rank",
        ],
        ascending=[False, True],
    ).reset_index(drop=True)

    return comparison


def validate_comparison(
    comparison: pd.DataFrame,
) -> None:
    """Validate the final player-impact table."""

    duplicate_players = int(
        comparison.duplicated(
            subset=["team_id", "player_id"]
        ).sum()
    )

    missing_names = int(
        comparison["full_name"].isna().sum()
    )

    required_metrics = [
        "raw_plus_minus",
        "raw_net_rating",
        "on_off_net_rating_swing",
        "ridge_apm",
    ]

    missing_metrics = int(
        comparison[required_metrics]
        .isna()
        .any(axis=1)
        .sum()
    )

    qualified_players = int(
        comparison["meets_threshold"].sum()
    )

    print("\nPlayer-impact comparison validation")
    print(f"Players: {len(comparison):,}")
    print(
        f"Qualified players: "
        f"{qualified_players:,}"
    )
    print(
        "Duplicate player records: "
        f"{duplicate_players:,}"
    )
    print(
        f"Missing player names: "
        f"{missing_names:,}"
    )
    print(
        "Players missing impact metrics: "
        f"{missing_metrics:,}"
    )

    if (
        duplicate_players > 0
        or missing_names > 0
        or missing_metrics > 0
    ):
        raise RuntimeError(
            "Player-impact comparison "
            "validation failed."
        )

    print(
        "Player-impact comparison "
        "validation: PASS"
    )


def print_comparison_summary(
    comparison: pd.DataFrame,
) -> None:
    """Print final rankings and context flags."""

    qualified = comparison[
        comparison["meets_threshold"]
    ]

    summary_columns = [
        "team_abbreviation",
        "full_name",
        "possessions",
        "raw_net_rating",
        "on_off_net_rating_swing",
        "ridge_apm",
        "coefficient_stability_std",
        "consensus_rank",
        "lineup_context_flag",
        "stability_flag",
    ]

    print("\nFinal player-impact leaders")

    print(
        qualified[summary_columns]
        .head(15)
        .to_string(index=False)
    )

    high_across_metrics = comparison[
        comparison["high_across_metrics"]
    ]

    print("\nPlayers ranking highly in all metrics")

    if high_across_metrics.empty:
        print("None")
    else:
        print(
            high_across_metrics[
                [
                    "team_abbreviation",
                    "full_name",
                    "raw_net_rating",
                    "on_off_net_rating_swing",
                    "ridge_apm",
                    "consensus_rank",
                ]
            ].to_string(index=False)
        )

    unstable = qualified[
        qualified["stability_flag"]
        == "unstable"
    ]

    print("\nUnstable qualifying estimates")

    if unstable.empty:
        print("None")
    else:
        print(
            unstable[
                [
                    "team_abbreviation",
                    "full_name",
                    "ridge_apm",
                    "coefficient_stability_std",
                    "sign_consistency",
                ]
            ].to_string(index=False)
        )


def create_comparison_plot(
    comparison: pd.DataFrame,
) -> Path:
    """Create the final three-metric comparison plot."""

    qualified = comparison[
        comparison["meets_threshold"]
    ].copy()

    qualified = qualified.sort_values(
        "consensus_score",
        ascending=True,
    )

    if qualified.empty:
        raise RuntimeError(
            "No players meet the final "
            "comparison threshold."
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

    y_positions = np.arange(
        len(qualified)
    )

    figure_height = max(
        10,
        len(qualified) * 0.42,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, figure_height),
        sharey=True,
    )

    metrics = [
        (
            "raw_net_rating",
            "Raw Net Rating",
        ),
        (
            "on_off_net_rating_swing",
            "On/Off Net Swing",
        ),
        (
            "ridge_apm",
            "Ridge APM",
        ),
    ]

    for axis, (column, title) in zip(
        axes,
        metrics,
    ):
        axis.scatter(
            qualified[column],
            y_positions,
            c=colors,
            s=65,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )

        axis.axvline(
            0,
            color="black",
            linewidth=1,
        )

        axis.set_title(
            title,
            fontsize=14,
            fontweight="bold",
        )

        axis.set_xlabel(
            "Points per 100 possessions"
        )

        axis.grid(
            axis="x",
            alpha=0.25,
            linestyle="--",
        )

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)

    axes[0].set_yticks(
        y_positions
    )

    axes[0].set_yticklabels(
        labels,
        fontsize=9,
    )

    ridge_axis = axes[2]

    ridge_axis.errorbar(
        qualified["ridge_apm"],
        y_positions,
        xerr=qualified[
            "coefficient_stability_std"
        ],
        fmt="none",
        ecolor="#444444",
        capsize=3,
        linewidth=1,
        zorder=2,
    )

    legend_handles = [
        Patch(
            facecolor=TEAM_COLORS["HOU"],
            label="Houston Rockets",
        ),
        Patch(
            facecolor=TEAM_COLORS["OKC"],
            label="Oklahoma City Thunder",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )

    fig.suptitle(
        "Player Impact Metric Comparison\n"
        f"Minimum {MINIMUM_POSSESSIONS} "
        "On-Court and Off-Court Possessions",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )

    fig.text(
        0.5,
        0.01,
        "Raw and on/off metrics remain context-dependent. "
        "Ridge APM applies teammate and contextual adjustment; "
        "error bars show chronological coefficient variation.",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.03, 1, 0.94]
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "player_impact_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main() -> None:
    """Create the final player-impact comparison."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_impact, on_off, ridge = (
        load_metric_tables()
    )

    print("Combining player-impact metrics...")

    comparison = combine_metrics(
        raw_impact,
        on_off,
        ridge,
    )

    validate_comparison(
        comparison
    )

    print_comparison_summary(
        comparison
    )

    output_csv = (
        PROCESSED_DATA_DIR
        / "player_impact_metrics.csv"
    )

    comparison.to_csv(
        output_csv,
        index=False,
    )

    output_plot = create_comparison_plot(
        comparison
    )

    print(
        "\nPlayer-impact comparison complete."
    )
    print(f"Saved metrics: {output_csv}")
    print(f"Saved plot: {output_plot}")


if __name__ == "__main__":
    main()