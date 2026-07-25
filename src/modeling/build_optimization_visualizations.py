"""Create the Phase 5 lineup-optimization visualizations.

The charts focus on the production recommendations and the frozen,
chronologically learned evidence blend. The final validation block is used
only for reporting; the weights shown here were learned before that block.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_RECOMMENDATIONS_PATH = (
    PROCESSED_DIR / "lineup_recommendations.csv"
)
DEFAULT_WEIGHTS_PATH = (
    PROCESSED_DIR / "lineup_blend_learned_weights.csv"
)
DEFAULT_VALIDATION_METRICS_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_validation_metrics.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROCESSED_DIR / "optimization_visualizations"
)

SCENARIO_ORDER = (
    "balanced",
    "offensive",
    "defensive",
    "closing",
    "small_ball",
)
SCENARIO_LABELS = {
    "balanced": "Balanced",
    "offensive": "Offensive",
    "defensive": "Defensive",
    "closing": "Closing",
    "small_ball": "Small ball",
}
COMPONENT_COLUMNS = (
    "projected_offense_score",
    "projected_defense_score",
    "spacing_score",
    "turnover_risk_score",
)
COMPONENT_LABELS = (
    "Projected\noffense",
    "Projected\ndefense",
    "Spacing",
    "Turnover\nrisk score",
)
WEIGHT_ORDER = (
    "base_weight",
    "history_weight",
    "pair_weight",
)
WEIGHT_LABELS = {
    "base_weight": "Base scenario score",
    "history_weight": "Historical lineup evidence",
    "pair_weight": "Teammate-pair chemistry",
}
METHOD_ORDER = (
    "base_scenario_score",
    "evidence_adjusted_score",
)
METHOD_LABELS = {
    "base_scenario_score": "Base scenario score",
    "evidence_adjusted_score": "Learned evidence blend",
}
VALIDATION_SCOPE = "future_25_plus"

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}
FALLBACK_COLOR = "#59636E"
BASE_COLOR = "#8A8F98"
LEARNED_COLOR = "#2B7A78"
GRID_COLOR = "#D8DCE2"

RECOMMENDATION_COLUMNS = {
    "team_abbreviation",
    "scenario",
    "scenario_rank",
    "lineup_key",
    "player_names",
    "lineup_size",
    "lineup_score",
    *COMPONENT_COLUMNS,
}
WEIGHT_COLUMNS = {
    "weight_name",
    "learned_weight",
    "bootstrap_ci_lower",
    "bootstrap_ci_upper",
    "bootstrap_samples",
}
VALIDATION_COLUMNS = {
    "team_abbreviation",
    "scenario",
    "method",
    "evaluation_scope",
    "lineups",
    "coverage",
    "weighted_correlation",
    "ranking_stability",
}

OUTPUT_FILENAMES = (
    "top_lineup_scenario_composition.png",
    "top_lineup_component_profiles.png",
    "lineup_blend_validation_comparison.png",
    "lineup_blend_learned_weights.png",
)


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    source_name: str,
) -> None:
    """Raise a readable error when a dataframe is missing required fields."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            f"{', '.join(missing)}"
        )


def parse_players(player_names: str) -> tuple[str, ...]:
    """Parse a recommendation's comma-separated player names."""
    return tuple(
        name.strip()
        for name in str(player_names).split(",")
        if name.strip()
    )


def short_player_name(full_name: str) -> str:
    """Return a compact surname label while retaining suffixes."""
    parts = str(full_name).strip().split()
    if not parts:
        return "Unknown"

    suffixes = {"Jr.", "Sr.", "II", "III", "IV", "V"}
    if len(parts) >= 2 and parts[-1] in suffixes:
        return f"{parts[-2]} {parts[-1]}"
    return parts[-1]


def team_color(team: str) -> str:
    """Return a stable team color with a neutral fallback."""
    return TEAM_COLORS.get(str(team), FALLBACK_COLOR)


def style_axis(
    ax: plt.Axes,
    grid_axis: str = "both",
) -> None:
    """Apply the shared editorial chart style."""
    ax.grid(
        axis=grid_axis,
        color=GRID_COLOR,
        linewidth=0.8,
        alpha=0.75,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(
    figure: plt.Figure,
    output_path: Path,
    dpi: int,
) -> Path:
    """Save and close a chart."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    return output_path


def validate_recommendations(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and normalize production recommendation rows."""
    source_name = "lineup_recommendations.csv"
    if frame.empty:
        raise ValueError(f"{source_name} is empty.")

    require_columns(
        frame,
        RECOMMENDATION_COLUMNS,
        source_name,
    )
    result = frame.copy()

    numeric_columns = [
        "scenario_rank",
        "lineup_size",
        "lineup_score",
        *COMPONENT_COLUMNS,
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    if result[numeric_columns].isna().any().any():
        raise ValueError(
            f"{source_name} contains missing or nonnumeric "
            "visualization values."
        )

    if not np.allclose(
        result["scenario_rank"],
        np.round(result["scenario_rank"]),
    ):
        raise ValueError(
            "Recommendation scenario ranks must be integers."
        )
    result["scenario_rank"] = (
        result["scenario_rank"].astype(int)
    )

    if result["scenario_rank"].lt(1).any():
        raise ValueError(
            "Recommendation scenario ranks must be positive."
        )
    if not result["lineup_size"].eq(5).all():
        raise ValueError(
            "Every optimization recommendation must contain "
            "exactly five players."
        )

    player_lists = result["player_names"].map(
        parse_players
    )
    invalid_players = player_lists.map(
        lambda players: (
            len(players) != 5
            or len(set(players)) != 5
        )
    )
    if invalid_players.any():
        raise ValueError(
            "Every recommendation player_names value must "
            "contain five unique players."
        )

    if result.duplicated(
        [
            "team_abbreviation",
            "scenario",
            "scenario_rank",
        ]
    ).any():
        raise ValueError(
            "Recommendation team-scenario ranks contain "
            "duplicates."
        )

    valid_scenarios = set(SCENARIO_ORDER)
    unknown_scenarios = (
        set(result["scenario"]) - valid_scenarios
    )
    if unknown_scenarios:
        raise ValueError(
            "Recommendations contain unknown scenarios: "
            f"{sorted(unknown_scenarios)}"
        )

    for team, group in result.groupby(
        "team_abbreviation",
        sort=True,
    ):
        team_scenarios = set(group["scenario"])
        if team_scenarios != valid_scenarios:
            raise ValueError(
                f"{team} does not contain all five scenarios."
            )
        top_counts = (
            group.loc[group["scenario_rank"].eq(1)]
            .groupby("scenario")
            .size()
        )
        if not top_counts.reindex(
            SCENARIO_ORDER,
            fill_value=0,
        ).eq(1).all():
            raise ValueError(
                f"{team} must have exactly one rank-1 "
                "recommendation per scenario."
            )

    bounded_columns = [
        "lineup_score",
        *COMPONENT_COLUMNS,
    ]
    for column in bounded_columns:
        if not result[column].between(
            0.0,
            100.0,
        ).all():
            raise ValueError(
                f"{column} must be between 0 and 100."
            )

    return result


def validate_weights(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the frozen learned blend and bootstrap intervals."""
    source_name = "lineup_blend_learned_weights.csv"
    if frame.empty:
        raise ValueError(f"{source_name} is empty.")

    require_columns(
        frame,
        WEIGHT_COLUMNS,
        source_name,
    )
    result = frame.copy()

    numeric_columns = [
        "learned_weight",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "bootstrap_samples",
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )
    if result[numeric_columns].isna().any().any():
        raise ValueError(
            f"{source_name} contains missing or nonnumeric "
            "weight values."
        )

    if result["weight_name"].duplicated().any():
        raise ValueError(
            "Learned weight names contain duplicates."
        )
    if set(result["weight_name"]) != set(WEIGHT_ORDER):
        raise ValueError(
            "Learned weights must contain base_weight, "
            "history_weight, and pair_weight."
        )

    bounded = result[
        [
            "learned_weight",
            "bootstrap_ci_lower",
            "bootstrap_ci_upper",
        ]
    ]
    if not bounded.apply(
        lambda column: column.between(0.0, 1.0)
    ).all().all():
        raise ValueError(
            "Learned weights and intervals must be between "
            "zero and one."
        )
    if (
        result["bootstrap_ci_lower"]
        > result["bootstrap_ci_upper"]
    ).any():
        raise ValueError(
            "A learned-weight interval has its lower bound "
            "above its upper bound."
        )
    if (
        result["learned_weight"]
        < result["bootstrap_ci_lower"]
    ).any() or (
        result["learned_weight"]
        > result["bootstrap_ci_upper"]
    ).any():
        raise ValueError(
            "A learned weight falls outside its bootstrap "
            "interval."
        )
    if not np.isclose(
        result["learned_weight"].sum(),
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            "Learned weights must sum to one."
        )
    if result["bootstrap_samples"].le(0).any():
        raise ValueError(
            "Bootstrap sample counts must be positive."
        )

    order = {
        weight: index
        for index, weight in enumerate(WEIGHT_ORDER)
    }
    return (
        result.assign(
            _order=result["weight_name"].map(order)
        )
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def validate_validation_metrics(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate chronological validation metrics used by the charts."""
    source_name = (
        "lineup_optimization_validation_metrics.csv"
    )
    if frame.empty:
        raise ValueError(f"{source_name} is empty.")

    require_columns(
        frame,
        VALIDATION_COLUMNS,
        source_name,
    )
    result = frame.copy()

    numeric_columns = [
        "lineups",
        "coverage",
        "weighted_correlation",
        "ranking_stability",
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    if result.duplicated(
        [
            "team_abbreviation",
            "scenario",
            "method",
            "evaluation_scope",
        ]
    ).any():
        raise ValueError(
            "Validation metric keys contain duplicates."
        )

    nonmissing_coverage = result["coverage"].dropna()
    if not nonmissing_coverage.between(
        0.0,
        1.0,
    ).all():
        raise ValueError(
            "Validation coverage must be between zero and one."
        )

    for column in [
        "weighted_correlation",
        "ranking_stability",
    ]:
        nonmissing = result[column].dropna()
        if not nonmissing.between(
            -1.0,
            1.0,
        ).all():
            raise ValueError(
                f"{column} must be between -1 and 1."
            )

    return result


def load_inputs(
    recommendations_path: Path = (
        DEFAULT_RECOMMENDATIONS_PATH
    ),
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    validation_metrics_path: Path = (
        DEFAULT_VALIDATION_METRICS_PATH
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read and validate all Phase 5 visualization inputs."""
    recommendations = validate_recommendations(
        pd.read_csv(
            recommendations_path,
            dtype={"lineup_key": str},
        )
    )
    weights = validate_weights(
        pd.read_csv(weights_path)
    )
    validation_metrics = (
        validate_validation_metrics(
            pd.read_csv(validation_metrics_path)
        )
    )
    return (
        recommendations,
        weights,
        validation_metrics,
    )


def top_recommendations(
    recommendations: pd.DataFrame,
) -> pd.DataFrame:
    """Return one rank-1 recommendation per team and scenario."""
    validated = validate_recommendations(
        recommendations
    )
    scenario_order = {
        scenario: index
        for index, scenario in enumerate(
            SCENARIO_ORDER
        )
    }
    return (
        validated.loc[
            validated["scenario_rank"].eq(1)
        ]
        .assign(
            _scenario_order=lambda frame: (
                frame["scenario"].map(
                    scenario_order
                )
            )
        )
        .sort_values(
            [
                "team_abbreviation",
                "_scenario_order",
                "lineup_key",
            ]
        )
        .drop(columns="_scenario_order")
        .reset_index(drop=True)
    )


def production_validation_rows(
    validation_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Return the complete final-test method comparison."""
    validated = validate_validation_metrics(
        validation_metrics
    )
    required_scenarios = {
        "ALL",
        *SCENARIO_ORDER,
    }

    selected = validated.loc[
        validated["team_abbreviation"].eq(
            "ALL"
        )
        & validated["evaluation_scope"].eq(
            VALIDATION_SCOPE
        )
        & validated["scenario"].isin(
            required_scenarios
        )
        & validated["method"].isin(
            METHOD_ORDER
        )
    ].copy()

    expected_keys = {
        (scenario, method)
        for scenario in required_scenarios
        for method in METHOD_ORDER
    }
    actual_keys = set(
        selected[
            ["scenario", "method"]
        ].itertuples(
            index=False,
            name=None,
        )
    )
    if actual_keys != expected_keys:
        raise ValueError(
            "Final validation metrics must contain both "
            "production methods for overall and every "
            "scenario."
        )

    required_numeric = [
        "lineups",
        "coverage",
        "weighted_correlation",
        "ranking_stability",
    ]
    if selected[required_numeric].isna().any().any():
        raise ValueError(
            "Final validation comparison contains missing "
            "values."
        )

    scenario_order = {
        "ALL": 0,
        **{
            scenario: index + 1
            for index, scenario in enumerate(
                SCENARIO_ORDER
            )
        },
    }
    method_order = {
        method: index
        for index, method in enumerate(
            METHOD_ORDER
        )
    }
    return (
        selected.assign(
            _scenario_order=selected[
                "scenario"
            ].map(scenario_order),
            _method_order=selected[
                "method"
            ].map(method_order),
        )
        .sort_values(
            [
                "_scenario_order",
                "_method_order",
            ]
        )
        .drop(
            columns=[
                "_scenario_order",
                "_method_order",
            ]
        )
        .reset_index(drop=True)
    )


def plot_top_lineup_composition(
    recommendations: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Show which players appear in each rank-1 scenario lineup."""
    top = top_recommendations(recommendations)
    teams = sorted(
        top["team_abbreviation"].unique()
    )

    figure, axes = plt.subplots(
        1,
        len(teams),
        figsize=(8.0 * len(teams), 7.2),
        squeeze=False,
    )
    flat_axes = axes[0]

    for ax, team in zip(flat_axes, teams):
        team_top = (
            top.loc[
                top["team_abbreviation"].eq(
                    team
                )
            ]
            .set_index("scenario")
            .reindex(SCENARIO_ORDER)
        )
        scenario_players = [
            parse_players(names)
            for names in team_top["player_names"]
        ]
        appearances: dict[str, int] = {}
        for players in scenario_players:
            for player in players:
                appearances[player] = (
                    appearances.get(player, 0) + 1
                )
        players = sorted(
            appearances,
            key=lambda player: (
                -appearances[player],
                short_player_name(player),
                player,
            ),
        )

        matrix = np.array(
            [
                [
                    int(player in scenario)
                    for scenario in scenario_players
                ]
                for player in players
            ],
            dtype=int,
        )
        color_map = ListedColormap(
            ["#F2F4F6", team_color(team)]
        )
        ax.imshow(
            matrix,
            cmap=color_map,
            vmin=0,
            vmax=1,
            aspect="auto",
        )

        ax.set_xticks(
            range(len(SCENARIO_ORDER)),
            [
                SCENARIO_LABELS[scenario]
                for scenario in SCENARIO_ORDER
            ],
            rotation=25,
            ha="right",
        )
        ax.set_yticks(
            range(len(players)),
            players,
        )
        ax.set_xticks(
            np.arange(-0.5, len(SCENARIO_ORDER), 1),
            minor=True,
        )
        ax.set_yticks(
            np.arange(-0.5, len(players), 1),
            minor=True,
        )
        ax.grid(
            which="minor",
            color="white",
            linewidth=2.0,
        )
        ax.tick_params(
            which="minor",
            bottom=False,
            left=False,
        )
        for row_index in range(len(players)):
            for column_index in range(
                len(SCENARIO_ORDER)
            ):
                if matrix[
                    row_index,
                    column_index,
                ]:
                    ax.text(
                        column_index,
                        row_index,
                        "✓",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=13,
                        weight="bold",
                    )

        ax.set_title(
            f"{team} rank-1 lineups",
            loc="left",
            weight="bold",
            color=team_color(team),
        )
        ax.set_xlabel("Scenario")
        for spine in ax.spines.values():
            spine.set_visible(False)

    figure.suptitle(
        "Who appears in each top lineup?",
        x=0.01,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.text(
        0.01,
        0.945,
        "Filled cells mark membership in the production "
        "rank-1 recommendation.",
        fontsize=10,
        color="#555D66",
    )
    figure.tight_layout(
        rect=[0, 0, 1, 0.92]
    )
    return save_figure(
        figure,
        output_path,
        dpi,
    )


def plot_top_lineup_profiles(
    recommendations: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Compare component profiles for every rank-1 recommendation."""
    top = top_recommendations(recommendations)
    teams = sorted(
        top["team_abbreviation"].unique()
    )

    figure, axes = plt.subplots(
        1,
        len(teams),
        figsize=(7.2 * len(teams), 6.2),
        squeeze=False,
    )
    flat_axes = axes[0]
    color_map = LinearSegmentedColormap.from_list(
        "optimization_profile",
        ["#F7F9FA", "#BEDDE8", "#176B87"],
    )
    image = None

    for ax, team in zip(flat_axes, teams):
        team_top = (
            top.loc[
                top["team_abbreviation"].eq(
                    team
                )
            ]
            .set_index("scenario")
            .reindex(SCENARIO_ORDER)
        )
        values = team_top[
            list(COMPONENT_COLUMNS)
        ].to_numpy(dtype=float)
        image = ax.imshow(
            values,
            cmap=color_map,
            vmin=0,
            vmax=100,
            aspect="auto",
        )

        ax.set_xticks(
            range(len(COMPONENT_LABELS)),
            COMPONENT_LABELS,
        )
        ax.set_yticks(
            range(len(SCENARIO_ORDER)),
            [
                SCENARIO_LABELS[scenario]
                for scenario in SCENARIO_ORDER
            ],
        )
        ax.set_xticks(
            np.arange(
                -0.5,
                len(COMPONENT_COLUMNS),
                1,
            ),
            minor=True,
        )
        ax.set_yticks(
            np.arange(
                -0.5,
                len(SCENARIO_ORDER),
                1,
            ),
            minor=True,
        )
        ax.grid(
            which="minor",
            color="white",
            linewidth=2.0,
        )
        ax.tick_params(
            which="minor",
            bottom=False,
            left=False,
        )
        for row_index in range(
            len(SCENARIO_ORDER)
        ):
            for column_index in range(
                len(COMPONENT_COLUMNS)
            ):
                value = values[
                    row_index,
                    column_index,
                ]
                text_color = (
                    "white"
                    if value >= 62.0
                    else "#24313A"
                )
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    weight="bold",
                )

        ax.set_title(
            f"{team} component scores",
            loc="left",
            weight="bold",
            color=team_color(team),
        )
        for spine in ax.spines.values():
            spine.set_visible(False)

    if image is not None:
        color_axis = figure.add_axes(
            [0.945, 0.16, 0.015, 0.66]
        )
        color_bar = figure.colorbar(
            image,
            cax=color_axis,
        )
        color_bar.set_label(
            "Feature score (0–100)"
        )

    figure.suptitle(
        "Top recommendation component profiles",
        x=0.01,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.text(
        0.01,
        0.94,
        "Rank-1 lineup by scenario; values retain the "
        "optimization feature scale.",
        fontsize=10,
        color="#555D66",
    )
    figure.subplots_adjust(
        left=0.09,
        right=0.91,
        bottom=0.1,
        top=0.84,
        wspace=0.3,
    )
    return save_figure(
        figure,
        output_path,
        dpi,
    )


def add_bar_labels(
    ax: plt.Axes,
    bars: plt.Container,
) -> None:
    """Label positive and negative validation bars."""
    for bar in bars:
        value = float(bar.get_height())
        offset = 3 if value >= 0 else -11
        vertical_alignment = (
            "bottom" if value >= 0 else "top"
        )
        ax.annotate(
            f"{value:.2f}",
            (
                bar.get_x()
                + bar.get_width() / 2,
                value,
            ),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=8,
            color="#343B42",
        )


def plot_validation_comparison(
    validation_metrics: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Compare the base score with the learned blend on final data."""
    metrics = production_validation_rows(
        validation_metrics
    )
    scenarios = (
        "ALL",
        *SCENARIO_ORDER,
    )
    labels = [
        "Overall",
        *[
            SCENARIO_LABELS[scenario]
            for scenario in SCENARIO_ORDER
        ],
    ]
    x_positions = np.arange(len(scenarios))
    width = 0.36

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(13.5, 9.0),
        sharex=True,
    )
    panels = (
        (
            "weighted_correlation",
            "Possession-weighted correlation",
        ),
        (
            "ranking_stability",
            "Rank correlation",
        ),
    )

    for ax, (column, title) in zip(
        axes,
        panels,
    ):
        for method_index, method in enumerate(
            METHOD_ORDER
        ):
            method_rows = (
                metrics.loc[
                    metrics["method"].eq(method)
                ]
                .set_index("scenario")
                .reindex(scenarios)
            )
            offset = (
                -width / 2
                if method_index == 0
                else width / 2
            )
            bars = ax.bar(
                x_positions + offset,
                method_rows[column],
                width,
                label=METHOD_LABELS[method],
                color=(
                    BASE_COLOR
                    if method_index == 0
                    else LEARNED_COLOR
                ),
                alpha=0.92,
            )
            add_bar_labels(ax, bars)

        ax.axhline(
            0,
            color="#343B42",
            linewidth=1.0,
        )
        ax.set_ylim(-1.0, 1.0)
        ax.set_ylabel("Correlation")
        ax.set_title(
            title,
            loc="left",
            weight="bold",
        )
        style_axis(ax, "y")

    axes[0].legend(
        loc="upper left",
        frameon=False,
        ncol=2,
    )
    axes[-1].set_xticks(
        x_positions,
        labels,
        rotation=20,
        ha="right",
    )
    axes[-1].set_xlabel(
        "Final untouched-test evaluation"
    )

    figure.suptitle(
        "Learned evidence improves chronological validation",
        x=0.01,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.text(
        0.01,
        0.94,
        "Future lineups with 25+ possessions; the final "
        "block was not used to learn the blend weights.",
        fontsize=10,
        color="#555D66",
    )
    figure.tight_layout(
        rect=[0, 0, 1, 0.91]
    )
    return save_figure(
        figure,
        output_path,
        dpi,
    )


def plot_learned_weights(
    weights: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Plot learned blend weights with bootstrap intervals."""
    weights = validate_weights(weights)
    display = weights.iloc[::-1].reset_index(
        drop=True
    )
    positions = np.arange(len(display))
    values = display[
        "learned_weight"
    ].to_numpy(dtype=float)
    lower = (
        values
        - display[
            "bootstrap_ci_lower"
        ].to_numpy(dtype=float)
    )
    upper = (
        display[
            "bootstrap_ci_upper"
        ].to_numpy(dtype=float)
        - values
    )

    figure, ax = plt.subplots(
        figsize=(10.5, 5.8)
    )
    bars = ax.barh(
        positions,
        values,
        color=LEARNED_COLOR,
        alpha=0.92,
        height=0.55,
    )
    ax.errorbar(
        values,
        positions,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="#263238",
        elinewidth=1.8,
        capsize=4,
        label="95% bootstrap interval",
    )
    for bar, value in zip(bars, values):
        inside_bar = value >= 0.08
        ax.text(
            (
                value - 0.015
                if inside_bar
                else value + 0.015
            ),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            ha=(
                "right"
                if inside_bar
                else "left"
            ),
            fontsize=10,
            weight="bold",
            color=(
                "white"
                if inside_bar
                else "#263238"
            ),
        )

    ax.set_yticks(
        positions,
        [
            WEIGHT_LABELS[weight_name]
            for weight_name in display[
                "weight_name"
            ]
        ],
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "Normalized production weight"
    )
    figure.suptitle(
        "Frozen positive-Ridge blend weights",
        x=0.01,
        y=0.98,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    figure.text(
        0.01,
        0.92,
        "Whiskers are bootstrap intervals; their width "
        "shows the uncertainty from limited lineup history.",
        fontsize=10,
        color="#555D66",
    )
    style_axis(ax, "x")
    ax.legend(
        loc="lower right",
        frameon=False,
    )
    figure.tight_layout(
        rect=[0, 0, 1, 0.88]
    )
    return save_figure(
        figure,
        output_path,
        dpi,
    )


def build_visualizations(
    recommendations: pd.DataFrame,
    weights: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dpi: int = 200,
) -> list[Path]:
    """Build all four Phase 5 production visualizations."""
    if dpi <= 0:
        raise ValueError(
            "dpi must be greater than zero."
        )

    recommendations = validate_recommendations(
        recommendations
    )
    weights = validate_weights(weights)
    validation_metrics = (
        validate_validation_metrics(
            validation_metrics
        )
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return [
        plot_top_lineup_composition(
            recommendations,
            output_dir / OUTPUT_FILENAMES[0],
            dpi,
        ),
        plot_top_lineup_profiles(
            recommendations,
            output_dir / OUTPUT_FILENAMES[1],
            dpi,
        ),
        plot_validation_comparison(
            validation_metrics,
            output_dir / OUTPUT_FILENAMES[2],
            dpi,
        ),
        plot_learned_weights(
            weights,
            output_dir / OUTPUT_FILENAMES[3],
            dpi,
        ),
    ]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the Phase 5 lineup-optimization "
            "visualizations."
        )
    )
    parser.add_argument(
        "--recommendations",
        type=Path,
        default=DEFAULT_RECOMMENDATIONS_PATH,
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
    )
    parser.add_argument(
        "--validation-metrics",
        type=Path,
        default=DEFAULT_VALIDATION_METRICS_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )
    return parser.parse_args()


def main() -> None:
    """Build and report the Phase 5 chart files."""
    args = parse_args()
    (
        recommendations,
        weights,
        validation_metrics,
    ) = load_inputs(
        args.recommendations,
        args.weights,
        args.validation_metrics,
    )
    paths = build_visualizations(
        recommendations,
        weights,
        validation_metrics,
        args.output_dir,
        args.dpi,
    )

    top = top_recommendations(
        recommendations
    )
    final_metrics = production_validation_rows(
        validation_metrics
    )
    overall = final_metrics.loc[
        final_metrics["scenario"].eq("ALL")
    ]

    print(
        "\nPhase 5 optimization visualizations"
    )
    print(
        "Recommendation rows: "
        f"{len(recommendations):,}"
    )
    print(
        "Rank-1 team-scenario lineups: "
        f"{len(top):,}"
    )
    print(
        "Learned weights: "
        + ", ".join(
            (
                f"{row.weight_name}="
                f"{row.learned_weight:.4f}"
            )
            for row in weights.itertuples(
                index=False
            )
        )
    )

    print(
        "\nFinal untouched-test comparison"
    )
    print(
        overall[
            [
                "method",
                "lineups",
                "coverage",
                "weighted_correlation",
                "ranking_stability",
            ]
        ].to_string(index=False)
    )

    print("\nSaved charts")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
