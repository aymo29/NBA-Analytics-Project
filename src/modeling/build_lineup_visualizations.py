"""Create the Phase 4 production lineup-analysis visualizations.

The production ranking uses the team-shrunk net rating selected by
chronological validation. Player-impact and raw ratings remain comparison
signals; they do not replace the validated production method in these charts.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "lineup_analysis.csv"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "lineup_visualizations"
)

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}
FALLBACK_COLOR = "#59636E"
RAW_COLOR = "#8A8F98"
GRID_COLOR = "#D8DCE2"
MIN_DIAGNOSTIC_POSSESSIONS = 25.0
MIN_RANKING_POSSESSIONS = 100.0

REQUIRED_COLUMNS = {
    "team",
    "lineup_key",
    "player_names",
    "possessions",
    "net_rating",
    "shrunk_net_rating",
    "shrunk_net_rating_ci_lower",
    "shrunk_net_rating_ci_upper",
    "player_impact_projected_net_rating",
    "production_rating_method",
    "production_rating",
    "production_ranking_eligible",
    "production_rank_team",
}

OUTPUT_FILENAMES = (
    "lineup_raw_vs_shrunk_net_rating.png",
    "lineup_possessions_vs_net_rating.png",
    "lineup_confidence_interval_rankings.png",
    "lineup_history_vs_player_impact_projection.png",
    "hou_best_qualifying_lineups.png",
    "okc_best_qualifying_lineups.png",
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
            f"{source_name} is missing required columns: {', '.join(missing)}"
        )


def parse_boolean_series(series: pd.Series, column: str) -> pd.Series:
    """Normalize CSV booleans without treating nonempty strings as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }
    invalid = ~normalized.isin(mapping)
    if invalid.any():
        bad_values = sorted(normalized.loc[invalid].unique().tolist())
        raise ValueError(
            f"{column} contains invalid boolean values: {bad_values}"
        )
    return normalized.map(mapping).astype(bool)


def validate_lineup_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the production dataset used by the charts."""
    if frame.empty:
        raise ValueError("lineup_analysis.csv is empty.")
    require_columns(frame, REQUIRED_COLUMNS, "lineup_analysis.csv")

    result = frame.copy()
    result["production_ranking_eligible"] = parse_boolean_series(
        result["production_ranking_eligible"],
        "production_ranking_eligible",
    )

    numeric_columns = [
        "possessions",
        "net_rating",
        "shrunk_net_rating",
        "shrunk_net_rating_ci_lower",
        "shrunk_net_rating_ci_upper",
        "player_impact_projected_net_rating",
        "production_rating",
        "production_rank_team",
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    if result[["possessions", "production_rating"]].isna().any().any():
        raise ValueError(
            "lineup_analysis.csv contains missing or nonnumeric possessions "
            "or production ratings."
        )

    eligible = result["production_ranking_eligible"]
    if not eligible.any():
        raise ValueError("No lineups are eligible for the production ranking.")
    if (result.loc[eligible, "possessions"] < MIN_RANKING_POSSESSIONS).any():
        raise ValueError(
            "A production-ranked lineup has fewer than 100 possessions."
        )
    if result.loc[eligible, "production_rank_team"].isna().any():
        raise ValueError("A production-ranked lineup is missing its team rank.")
    if result.loc[eligible, [
        "shrunk_net_rating_ci_lower",
        "shrunk_net_rating_ci_upper",
    ]].isna().any().any():
        raise ValueError(
            "A production-ranked lineup is missing its bootstrap interval."
        )
    if (
        result.loc[eligible, "shrunk_net_rating_ci_lower"]
        > result.loc[eligible, "shrunk_net_rating_ci_upper"]
    ).any():
        raise ValueError(
            "A shrunk bootstrap interval has its lower bound above its upper "
            "bound."
        )

    methods = set(result["production_rating_method"].dropna().unique())
    if methods != {"team_shrunk_net_rating"}:
        raise ValueError(
            "Visualizations require the validated team_shrunk_net_rating "
            "production method."
        )

    duplicate_ranks = result.loc[eligible].duplicated(
        ["team", "production_rank_team"]
    )
    if duplicate_ranks.any():
        raise ValueError("Production team ranks contain duplicates.")

    return result


def load_lineup_analysis(path: Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Read the production lineup-analysis CSV."""
    return validate_lineup_analysis(pd.read_csv(path))


def short_player_name(full_name: str) -> str:
    """Return a compact surname label while retaining generational suffixes."""
    parts = str(full_name).strip().split()
    if not parts:
        return "Unknown"
    suffixes = {"Jr.", "Sr.", "II", "III", "IV", "V"}
    if len(parts) >= 2 and parts[-1] in suffixes:
        return f"{parts[-2]} {parts[-1]}"
    return parts[-1]


def format_lineup_label(player_names: str) -> str:
    """Convert comma-separated full names into a compact five-name label."""
    names = [name.strip() for name in str(player_names).split(",") if name.strip()]
    return " / ".join(short_player_name(name) for name in names)


def team_color(team: str) -> str:
    """Return a stable team color with a neutral fallback."""
    return TEAM_COLORS.get(str(team), FALLBACK_COLOR)


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply the shared calm editorial chart style."""
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_team_legend(ax: plt.Axes, location: str = "best") -> None:
    """Add a team-color legend containing only teams in the project."""
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=8,
            label=team,
        )
        for team, color in TEAM_COLORS.items()
    ]
    ax.legend(handles=handles, loc=location, frameon=False)


def point_sizes(possessions: pd.Series) -> np.ndarray:
    """Scale possessions into legible scatter-marker areas."""
    values = np.maximum(pd.to_numeric(possessions).to_numpy(float), 1.0)
    return 20.0 + 18.0 * np.log10(values)


def diagonal_limits(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Return padded shared limits for comparison plots."""
    values = pd.concat([x, y]).dropna()
    lower = float(values.min())
    upper = float(values.max())
    span = max(upper - lower, 1.0)
    return lower - 0.06 * span, upper + 0.06 * span


def ranked_lineups(frame: pd.DataFrame, team: str | None = None) -> pd.DataFrame:
    """Return eligible lineups in deterministic production-rank order."""
    ranked = frame.loc[frame["production_ranking_eligible"]].copy()
    if team is not None:
        ranked = ranked.loc[ranked["team"] == team]
    return ranked.sort_values(
        ["team", "production_rank_team", "lineup_key"]
    ).reset_index(drop=True)


def save_figure(fig: plt.Figure, output_path: Path, dpi: int) -> Path:
    """Save and close a chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_raw_vs_shrunk(
    frame: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Plot raw historical net rating against its team-shrunk estimate."""
    plot_frame = frame.loc[
        (frame["possessions"] >= MIN_DIAGNOSTIC_POSSESSIONS)
        & frame["net_rating"].notna()
        & frame["production_rating"].notna()
    ].copy()
    if plot_frame.empty:
        raise ValueError("No 25-possession lineups are available for plotting.")

    fig, ax = plt.subplots(figsize=(9.5, 7.0))
    for team, group in plot_frame.groupby("team", sort=True):
        ax.scatter(
            group["net_rating"],
            group["production_rating"],
            s=point_sizes(group["possessions"]),
            c=team_color(team),
            alpha=0.67,
            edgecolors="white",
            linewidths=0.6,
            label=team,
        )

    lower, upper = diagonal_limits(
        plot_frame["net_rating"], plot_frame["production_rating"]
    )
    ax.plot([lower, upper], [lower, upper], color="#3E4650", linestyle="--")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Raw lineup net rating")
    ax.set_ylabel("Team-shrunk production rating")
    ax.set_title("Raw versus shrunk lineup net rating", loc="left", weight="bold")
    ax.text(
        0,
        1.015,
        "Lineups with 25+ possessions; bubble size increases with possessions",
        transform=ax.transAxes,
        fontsize=10,
        color="#555D66",
    )
    style_axis(ax)
    ax.legend(frameon=False)
    return save_figure(fig, output_path, dpi)


def plot_possessions_vs_net_rating(
    frame: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Show raw volatility and shrunk estimates across lineup sample sizes."""
    plot_frame = frame.loc[
        (frame["possessions"] > 0)
        & frame["net_rating"].notna()
        & frame["production_rating"].notna()
    ].copy()
    if plot_frame.empty:
        raise ValueError("No positive-possession lineups are available for plotting.")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2), sharex=True, sharey=True)
    panels = [
        ("net_rating", "Raw net rating", RAW_COLOR),
        ("production_rating", "Team-shrunk production rating", None),
    ]
    for ax, (column, title, fixed_color) in zip(axes, panels):
        if fixed_color is not None:
            ax.scatter(
                plot_frame["possessions"],
                plot_frame[column],
                s=22,
                c=fixed_color,
                alpha=0.35,
                edgecolors="none",
            )
        else:
            for team, group in plot_frame.groupby("team", sort=True):
                ax.scatter(
                    group["possessions"],
                    group[column],
                    s=24,
                    c=team_color(team),
                    alpha=0.55,
                    edgecolors="none",
                )
        ax.axvline(25, color="#B78103", linestyle=":", linewidth=1.2)
        ax.axvline(100, color="#2B6F9F", linestyle="--", linewidth=1.2)
        ax.axhline(0, color="#3E4650", linewidth=0.9)
        ax.set_xscale("log")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Estimated possessions (log scale)")
        style_axis(ax)

    axes[0].set_ylabel("Points per 100 possessions")
    add_team_legend(axes[1], "lower right")
    fig.suptitle(
        "Possessions versus lineup net rating",
        x=0.08,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Dotted line: 25-possession diagnostic threshold. "
        "Dashed line: 100-possession production-ranking threshold.",
        ha="center",
        fontsize=9,
        color="#555D66",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return save_figure(fig, output_path, dpi)


def draw_ranked_interval_axis(
    ax: plt.Axes,
    ranked: pd.DataFrame,
    title: str,
    show_raw_legend: bool,
) -> None:
    """Draw ranked raw points, production points, and bootstrap intervals."""
    display = ranked.iloc[::-1].reset_index(drop=True)
    positions = np.arange(len(display))
    labels = [
        f"{format_lineup_label(row.player_names)}  ({row.possessions:.0f} poss)"
        for row in display.itertuples()
    ]

    lower_error = (
        display["production_rating"] - display["shrunk_net_rating_ci_lower"]
    ).clip(lower=0)
    upper_error = (
        display["shrunk_net_rating_ci_upper"] - display["production_rating"]
    ).clip(lower=0)
    colors = [team_color(team) for team in display["team"]]
    interval_color = team_color(display.iloc[0]["team"])

    ax.errorbar(
        display["production_rating"],
        positions,
        xerr=np.vstack([lower_error, upper_error]),
        fmt="none",
        ecolor=interval_color,
        elinewidth=2.0,
        capsize=3,
        alpha=0.72,
        zorder=1,
    )
    ax.scatter(
        display["net_rating"],
        positions,
        marker="x",
        s=40,
        c=RAW_COLOR,
        linewidths=1.4,
        label="Raw net rating",
        zorder=2,
    )
    ax.scatter(
        display["production_rating"],
        positions,
        s=48,
        c=colors,
        edgecolors="white",
        linewidths=0.7,
        label="Shrunk production rating",
        zorder=3,
    )
    ax.axvline(0, color="#3E4650", linewidth=0.9)
    ax.set_yticks(positions, labels)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel("Net points per 100 possessions")
    style_axis(ax, "x")
    if show_raw_legend:
        ax.legend(loc="lower right", frameon=False)


def plot_confidence_interval_rankings(
    frame: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Create the primary production ranking with raw and interval context."""
    ranked = ranked_lineups(frame)
    teams = ranked["team"].drop_duplicates().tolist()
    fig, axes = plt.subplots(
        len(teams),
        1,
        figsize=(15.5, max(8.0, 0.58 * len(ranked) + 3.5)),
        squeeze=False,
    )
    flat_axes = axes[:, 0]
    for index, (ax, team) in enumerate(zip(flat_axes, teams)):
        team_ranked = ranked.loc[ranked["team"] == team]
        draw_ranked_interval_axis(
            ax,
            team_ranked,
            f"{team} qualifying lineups",
            show_raw_legend=index == 0,
        )

    fig.suptitle(
        "Production lineup ranking with 95% game-bootstrap intervals",
        x=0.01,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.006,
        "Only lineups with 100+ estimated possessions are ranked. "
        "Production rating is the chronologically validated team-shrunk method.",
        ha="center",
        fontsize=9,
        color="#555D66",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.96])
    return save_figure(fig, output_path, dpi)


def plot_history_vs_player_impact(
    frame: pd.DataFrame,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Compare shrunk lineup history with the Phase 3 player-impact signal."""
    plot_frame = frame.loc[
        (frame["possessions"] >= MIN_DIAGNOSTIC_POSSESSIONS)
        & frame["production_rating"].notna()
        & frame["player_impact_projected_net_rating"].notna()
    ].copy()
    if plot_frame.empty:
        raise ValueError("No 25-possession player-impact comparisons are available.")

    fig, ax = plt.subplots(figsize=(9.5, 7.0))
    for team, group in plot_frame.groupby("team", sort=True):
        ax.scatter(
            group["production_rating"],
            group["player_impact_projected_net_rating"],
            s=point_sizes(group["possessions"]),
            c=team_color(team),
            alpha=0.67,
            edgecolors="white",
            linewidths=0.6,
            label=team,
        )

    lower, upper = diagonal_limits(
        plot_frame["production_rating"],
        plot_frame["player_impact_projected_net_rating"],
    )
    ax.plot([lower, upper], [lower, upper], color="#3E4650", linestyle="--")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Team-shrunk historical rating")
    ax.set_ylabel("Phase 3 player-impact projection")
    ax.set_title(
        "Historical lineup performance versus player-impact projection",
        loc="left",
        weight="bold",
    )
    ax.text(
        0,
        1.015,
        "Lineups with 25+ possessions; distance from the diagonal shows disagreement",
        transform=ax.transAxes,
        fontsize=10,
        color="#555D66",
    )
    style_axis(ax)
    ax.legend(frameon=False)
    return save_figure(fig, output_path, dpi)


def plot_team_leaders(
    frame: pd.DataFrame,
    team: str,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Create a focused qualifying-lineup chart for one team."""
    ranked = ranked_lineups(frame, team)
    if ranked.empty:
        raise ValueError(f"No production-ranked lineups are available for {team}.")

    fig, ax = plt.subplots(figsize=(14.5, max(5.5, 0.72 * len(ranked) + 2.4)))
    draw_ranked_interval_axis(
        ax,
        ranked,
        f"Best qualifying {team} lineups",
        show_raw_legend=True,
    )
    fig.text(
        0.5,
        0.01,
        "Labels include estimated possessions; horizontal bars are 95% "
        "game-bootstrap intervals.",
        ha="center",
        fontsize=9,
        color="#555D66",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_figure(fig, output_path, dpi)


def build_visualizations(
    frame: pd.DataFrame,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dpi: int = 200,
) -> list[Path]:
    """Build all six Phase 4 production visualizations."""
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero.")
    frame = validate_lineup_analysis(frame)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_raw_vs_shrunk(frame, output_dir / OUTPUT_FILENAMES[0], dpi),
        plot_possessions_vs_net_rating(
            frame, output_dir / OUTPUT_FILENAMES[1], dpi
        ),
        plot_confidence_interval_rankings(
            frame, output_dir / OUTPUT_FILENAMES[2], dpi
        ),
        plot_history_vs_player_impact(
            frame, output_dir / OUTPUT_FILENAMES[3], dpi
        ),
        plot_team_leaders(frame, "HOU", output_dir / OUTPUT_FILENAMES[4], dpi),
        plot_team_leaders(frame, "OKC", output_dir / OUTPUT_FILENAMES[5], dpi),
    ]
    return paths


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build the Phase 4 lineup-analysis visualizations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    """Build and report the production chart files."""
    args = parse_args()
    frame = load_lineup_analysis(args.input)
    paths = build_visualizations(frame, args.output_dir, args.dpi)

    ranked = ranked_lineups(frame)
    diagnostic = frame.loc[frame["possessions"] >= MIN_DIAGNOSTIC_POSSESSIONS]
    print("\nPhase 4 lineup visualizations")
    print(f"Input lineups: {len(frame):,}")
    print(f"Diagnostic lineups (25+ possessions): {len(diagnostic):,}")
    print(f"Production-ranked lineups (100+ possessions): {len(ranked):,}")
    for team, count in ranked.groupby("team").size().items():
        print(f"{team}: {count:,} ranked lineups")
    print("\nSaved charts")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
