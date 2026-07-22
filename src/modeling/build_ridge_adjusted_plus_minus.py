"""Build team-specific ridge adjusted plus-minus estimates.

This is not full NBA RAPM because the project stores the five
players on the analyzed team's court rather than all ten players.

The model controls for:

- Analyzed team
- Opponent team
- Period
- Home versus away
- Teammate combinations

Each positive-possession lineup stint is one observation.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit


SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR


MINIMUM_POSSESSIONS = 200

RIDGE_ALPHAS = [
    0.1,
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
    25000.0,
    50000.0,
]

TEAM_COLORS = {
    "HOU": "#CE1141",
    "OKC": "#007AC1",
}


def load_data() -> dict[str, pd.DataFrame]:
    """Load datasets required for ridge APM."""

    lineup_stints = pd.read_csv(
        RAW_DATA_DIR / "lineup_stints.csv",
        dtype={"game_id": str},
    )

    lineup_stint_players = pd.read_csv(
        RAW_DATA_DIR
        / "lineup_stint_players.csv"
    )

    games = pd.read_csv(
        RAW_DATA_DIR / "games.csv",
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
        games,
    ):
        frame["game_id"] = (
            frame["game_id"]
            .astype(str)
            .str.zfill(10)
        )

    games["game_date"] = pd.to_datetime(
        games["game_date"]
    )

    return {
        "lineup_stints": lineup_stints,
        "lineup_stint_players": (
            lineup_stint_players
        ),
        "games": games,
        "players": players,
        "teams": teams,
    }


def build_design_matrix(
    datasets: dict[str, pd.DataFrame],
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
]:
    """Create the ridge regression design matrix."""

    stints = datasets[
        "lineup_stints"
    ].copy()

    stints = stints[
        stints["estimated_possessions"] > 0
    ].copy()

    stints["target_net_points_per_100"] = (
        100
        * (
            stints["points_for"]
            - stints["points_against"]
        )
        / stints["estimated_possessions"]
    )

    games = datasets["games"][
        [
            "game_id",
            "game_date",
            "home_team_id",
            "away_team_id",
        ]
    ].drop_duplicates("game_id")

    stints = stints.merge(
        games,
        on="game_id",
        how="left",
        validate="many_to_one",
    )

    stints["is_home"] = (
        stints["team_id"]
        == stints["home_team_id"]
    ).astype(float)

    player_matrix = pd.crosstab(
        datasets[
            "lineup_stint_players"
        ]["stint_id"],
        datasets[
            "lineup_stint_players"
        ]["player_id"],
    )

    player_matrix = (
        player_matrix > 0
    ).astype(float)

    player_matrix.columns = [
        f"player_{int(player_id)}"
        for player_id in player_matrix.columns
    ]

    player_matrix = (
        player_matrix
        .reset_index()
    )

    model_frame = stints.merge(
        player_matrix,
        on="stint_id",
        how="inner",
        validate="one_to_one",
    )

    player_columns = [
        column
        for column in model_frame.columns
        if column.startswith("player_")
    ]

    team_controls = pd.get_dummies(
        model_frame["team_id"].astype(str),
        prefix="team",
        dtype=float,
    )

    opponent_controls = pd.get_dummies(
        model_frame[
            "opponent_team_id"
        ].astype(str),
        prefix="opponent",
        dtype=float,
    )

    period_controls = pd.get_dummies(
        model_frame["period"].astype(str),
        prefix="period",
        dtype=float,
    )

    context_controls = pd.concat(
        [
            team_controls,
            opponent_controls,
            period_controls,
            model_frame[
                ["is_home"]
            ].reset_index(drop=True),
        ],
        axis=1,
    )

    context_columns = (
        context_controls.columns.tolist()
    )

    design_frame = pd.concat(
        [
            model_frame[
                player_columns
            ].reset_index(drop=True),
            context_controls.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    feature_columns = (
        player_columns + context_columns
    )

    model_frame = model_frame.sort_values(
        [
            "game_date",
            "game_id",
            "start_action_id",
            "team_id",
        ]
    ).reset_index(drop=True)

    design_frame = design_frame.loc[
        model_frame.index
    ].reset_index(drop=True)

    # Recreate the design frame after sorting to guarantee
    # exact row alignment.
    player_features = model_frame[
        player_columns
    ].reset_index(drop=True)

    team_controls = pd.get_dummies(
        model_frame["team_id"].astype(str),
        prefix="team",
        dtype=float,
    )

    opponent_controls = pd.get_dummies(
        model_frame[
            "opponent_team_id"
        ].astype(str),
        prefix="opponent",
        dtype=float,
    )

    period_controls = pd.get_dummies(
        model_frame["period"].astype(str),
        prefix="period",
        dtype=float,
    )

    context_controls = pd.concat(
        [
            team_controls.reset_index(drop=True),
            opponent_controls.reset_index(
                drop=True
            ),
            period_controls.reset_index(
                drop=True
            ),
            model_frame[
                ["is_home"]
            ].reset_index(drop=True),
        ],
        axis=1,
    )

    design_frame = pd.concat(
        [
            player_features,
            context_controls,
        ],
        axis=1,
    )

    context_columns = (
        context_controls.columns.tolist()
    )

    feature_columns = (
        player_columns + context_columns
    )

    target = model_frame[
        "target_net_points_per_100"
    ].to_numpy(dtype=float)

    sample_weights = model_frame[
        "estimated_possessions"
    ].to_numpy(dtype=float)

    player_count_per_stint = (
        design_frame[player_columns]
        .sum(axis=1)
    )

    invalid_player_counts = int(
        (player_count_per_stint != 5).sum()
    )

    if invalid_player_counts > 0:
        raise RuntimeError(
            f"{invalid_player_counts} modeling "
            "stints do not contain five players."
        )

    if design_frame.isna().any().any():
        raise RuntimeError(
            "Design matrix contains missing values."
        )

    return (
        model_frame,
        design_frame.to_numpy(dtype=float),
        target,
        sample_weights,
        player_columns,
        feature_columns,
    )


def weighted_rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Calculate possession-weighted RMSE."""

    squared_errors = (
        actual - predicted
    ) ** 2

    return float(
        np.sqrt(
            np.average(
                squared_errors,
                weights=weights,
            )
        )
    )


def weighted_mae(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Calculate possession-weighted MAE."""

    absolute_errors = np.abs(
        actual - predicted
    )

    return float(
        np.average(
            absolute_errors,
            weights=weights,
        )
    )


def build_game_folds(
    model_frame: pd.DataFrame,
    number_of_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create chronological game-level folds."""

    ordered_games = (
        model_frame[
            ["game_id", "game_date"]
        ]
        .drop_duplicates("game_id")
        .sort_values(
            ["game_date", "game_id"]
        )
        .reset_index(drop=True)
    )

    splitter = TimeSeriesSplit(
        n_splits=number_of_splits
    )

    folds = []

    for train_game_indices, test_game_indices in (
        splitter.split(ordered_games)
    ):
        train_game_ids = set(
            ordered_games.iloc[
                train_game_indices
            ]["game_id"]
        )

        test_game_ids = set(
            ordered_games.iloc[
                test_game_indices
            ]["game_id"]
        )

        train_rows = np.flatnonzero(
            model_frame["game_id"].isin(
                train_game_ids
            )
        )

        test_rows = np.flatnonzero(
            model_frame["game_id"].isin(
                test_game_ids
            )
        )

        folds.append(
            (train_rows, test_rows)
        )

    return folds


def cross_validate_alpha(
    model_frame: pd.DataFrame,
    design_matrix: np.ndarray,
    target: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[
    float,
    pd.DataFrame,
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Select the ridge penalty chronologically."""

    folds = build_game_folds(
        model_frame
    )

    result_rows = []

    for alpha in RIDGE_ALPHAS:
        fold_rmses = []
        fold_maes = []

        for (
            fold_number,
            (train_rows, test_rows),
        ) in enumerate(
            folds,
            start=1,
        ):
            model = Ridge(
                alpha=alpha,
                fit_intercept=True,
            )

            model.fit(
                design_matrix[train_rows],
                target[train_rows],
                sample_weight=(
                    sample_weights[train_rows]
                ),
            )

            predictions = model.predict(
                design_matrix[test_rows]
            )

            fold_rmse = weighted_rmse(
                target[test_rows],
                predictions,
                sample_weights[test_rows],
            )

            fold_mae = weighted_mae(
                target[test_rows],
                predictions,
                sample_weights[test_rows],
            )

            fold_rmses.append(fold_rmse)
            fold_maes.append(fold_mae)

            result_rows.append(
                {
                    "alpha": alpha,
                    "fold": fold_number,
                    "weighted_rmse": (
                        fold_rmse
                    ),
                    "weighted_mae": (
                        fold_mae
                    ),
                    "training_stints": (
                        len(train_rows)
                    ),
                    "testing_stints": (
                        len(test_rows)
                    ),
                }
            )

        print(
            f"Alpha {alpha:>7}: "
            f"mean RMSE={np.mean(fold_rmses):.3f}, "
            f"mean MAE={np.mean(fold_maes):.3f}"
        )

    results = pd.DataFrame(
        result_rows
    )

    alpha_summary = (
        results
        .groupby(
            "alpha",
            as_index=False,
        )
        .agg(
            mean_weighted_rmse=(
                "weighted_rmse",
                "mean",
            ),
            mean_weighted_mae=(
                "weighted_mae",
                "mean",
            ),
        )
        .sort_values(
            [
                "mean_weighted_rmse",
                "mean_weighted_mae",
                "alpha",
            ]
        )
    )

    best_alpha = float(
        alpha_summary.iloc[0]["alpha"]
    )

    print(
        f"\nSelected ridge alpha: {best_alpha}"
    )

    return best_alpha, results, folds


def calculate_coefficient_stability(
    design_matrix: np.ndarray,
    target: np.ndarray,
    sample_weights: np.ndarray,
    folds: list[
        tuple[np.ndarray, np.ndarray]
    ],
    best_alpha: float,
    player_columns: list[str],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Measure player coefficient stability across folds."""

    player_column_indices = [
        feature_columns.index(column)
        for column in player_columns
    ]

    fold_coefficients = []

    for train_rows, _ in folds:
        model = Ridge(
            alpha=best_alpha,
            fit_intercept=True,
        )

        model.fit(
            design_matrix[train_rows],
            target[train_rows],
            sample_weight=(
                sample_weights[train_rows]
            ),
        )

        fold_coefficients.append(
            model.coef_[
                player_column_indices
            ]
        )

    coefficient_matrix = np.vstack(
        fold_coefficients
    )

    coefficient_mean = (
        coefficient_matrix.mean(axis=0)
    )

    coefficient_standard_deviation = (
        coefficient_matrix.std(
            axis=0,
            ddof=1,
        )
    )

    positive_fraction = (
        coefficient_matrix >= 0
    ).mean(axis=0)

    negative_fraction = (
        coefficient_matrix <= 0
    ).mean(axis=0)

    sign_consistency = np.maximum(
        positive_fraction,
        negative_fraction,
    )

    stability = pd.DataFrame(
        {
            "feature": player_columns,
            "fold_coefficient_mean": (
                coefficient_mean
            ),
            "coefficient_stability_std": (
                coefficient_standard_deviation
            ),
            "sign_consistency": (
                sign_consistency
            ),
        }
    )

    return stability


def fit_final_model(
    design_matrix: np.ndarray,
    target: np.ndarray,
    sample_weights: np.ndarray,
    best_alpha: float,
) -> Ridge:
    """Fit the final ridge model on all stints."""

    model = Ridge(
        alpha=best_alpha,
        fit_intercept=True,
    )

    model.fit(
        design_matrix,
        target,
        sample_weight=sample_weights,
    )

    return model


def build_player_results(
    datasets: dict[str, pd.DataFrame],
    model_frame: pd.DataFrame,
    model: Ridge,
    player_columns: list[str],
    feature_columns: list[str],
    stability: pd.DataFrame,
    best_alpha: float,
) -> pd.DataFrame:
    """Create the final player coefficient table."""

    player_column_indices = [
        feature_columns.index(column)
        for column in player_columns
    ]

    final_coefficients = model.coef_[
        player_column_indices
    ]

    coefficients = pd.DataFrame(
        {
            "feature": player_columns,
            "ridge_apm": final_coefficients,
        }
    )

    coefficients["player_id"] = (
        coefficients["feature"]
        .str.replace(
            "player_",
            "",
            regex=False,
        )
        .astype("int64")
    )

    coefficients = coefficients.merge(
        stability,
        on="feature",
        how="left",
        validate="one_to_one",
    )

    positive_stints = model_frame[
        [
            "stint_id",
            "team_id",
            "seconds_played",
            "estimated_possessions",
        ]
    ]

    exposure = (
        datasets[
            "lineup_stint_players"
        ]
        .merge(
            positive_stints,
            on=["stint_id", "team_id"],
            how="inner",
            validate="many_to_one",
        )
        .groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            modeling_stints=(
                "stint_id",
                "nunique",
            ),
            modeling_seconds=(
                "seconds_played",
                "sum",
            ),
            modeling_possessions=(
                "estimated_possessions",
                "sum",
            ),
        )
    )

    exposure["modeling_minutes"] = (
        exposure["modeling_seconds"] / 60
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

    player_results = (
        exposure
        .merge(
            coefficients,
            on="player_id",
            how="left",
            validate="many_to_one",
        )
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

    player_results["meets_threshold"] = (
        player_results[
            "modeling_possessions"
        ]
        >= MINIMUM_POSSESSIONS
    )

    player_results["ridge_alpha"] = (
        best_alpha
    )

    numeric_columns = [
        "modeling_minutes",
        "modeling_possessions",
        "ridge_apm",
        "fold_coefficient_mean",
        "coefficient_stability_std",
        "sign_consistency",
        "ridge_alpha",
    ]

    player_results[numeric_columns] = (
        player_results[numeric_columns]
        .round(4)
    )

    output_columns = [
        "team_id",
        "team_abbreviation",
        "player_id",
        "full_name",
        "modeling_stints",
        "modeling_minutes",
        "modeling_possessions",
        "ridge_apm",
        "fold_coefficient_mean",
        "coefficient_stability_std",
        "sign_consistency",
        "meets_threshold",
        "ridge_alpha",
    ]

    player_results = player_results[
        output_columns
    ].sort_values(
        "ridge_apm",
        ascending=False,
    ).reset_index(drop=True)

    return player_results


def validate_results(
    model_frame: pd.DataFrame,
    design_matrix: np.ndarray,
    target: np.ndarray,
    sample_weights: np.ndarray,
    model: Ridge,
    player_results: pd.DataFrame,
) -> None:
    """Validate ridge inputs and final results."""

    predictions = model.predict(
        design_matrix
    )

    model_rmse = weighted_rmse(
        target,
        predictions,
        sample_weights,
    )

    model_mae = weighted_mae(
        target,
        predictions,
        sample_weights,
    )

    baseline_prediction = np.full(
        len(target),
        np.average(
            target,
            weights=sample_weights,
        ),
    )

    baseline_rmse = weighted_rmse(
        target,
        baseline_prediction,
        sample_weights,
    )

    missing_coefficients = int(
        player_results["ridge_apm"]
        .isna()
        .sum()
    )

    duplicate_players = int(
        player_results.duplicated(
            subset=["team_id", "player_id"]
        ).sum()
    )

    invalid_weights = int(
        (sample_weights <= 0).sum()
    )

    print("\nRidge APM validation")
    print(
        f"Modeling stints: "
        f"{len(model_frame):,}"
    )
    print(
        f"Design-matrix columns: "
        f"{design_matrix.shape[1]:,}"
    )
    print(
        f"Players estimated: "
        f"{len(player_results):,}"
    )
    print(
        "Players meeting possession threshold: "
        f"{player_results['meets_threshold'].sum():,}"
    )
    print(
        "Missing player coefficients: "
        f"{missing_coefficients:,}"
    )
    print(
        "Duplicate team-player records: "
        f"{duplicate_players:,}"
    )
    print(
        f"Invalid sample weights: "
        f"{invalid_weights:,}"
    )
    print(
        f"Baseline weighted RMSE: "
        f"{baseline_rmse:.3f}"
    )
    print(
        f"Final-model weighted RMSE: "
        f"{model_rmse:.3f}"
    )
    print(
        f"Final-model weighted MAE: "
        f"{model_mae:.3f}"
    )

    if (
        missing_coefficients > 0
        or duplicate_players > 0
        or invalid_weights > 0
        or not np.isfinite(
            design_matrix
        ).all()
        or not np.isfinite(target).all()
    ):
        raise RuntimeError(
            "Ridge APM validation failed."
        )

    print("Ridge APM validation: PASS")


def print_leaders(
    player_results: pd.DataFrame,
) -> None:
    """Print qualifying ridge APM leaders."""

    qualified = player_results[
        player_results["meets_threshold"]
    ]

    columns = [
        "team_abbreviation",
        "full_name",
        "modeling_minutes",
        "modeling_possessions",
        "ridge_apm",
        "coefficient_stability_std",
        "sign_consistency",
    ]

    print(
        "\nTeam-specific ridge APM leaders"
    )

    print(
        qualified[columns]
        .head(15)
        .to_string(index=False)
    )


def create_ridge_plot(
    player_results: pd.DataFrame,
) -> Path:
    """Plot qualifying ridge-adjusted coefficients."""

    qualified = player_results[
        player_results["meets_threshold"]
    ].copy()

    qualified = qualified.sort_values(
        "ridge_apm",
        ascending=True,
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
        qualified["ridge_apm"],
        xerr=qualified[
            "coefficient_stability_std"
        ],
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        error_kw={
            "ecolor": "#333333",
            "capsize": 3,
            "elinewidth": 1,
        },
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.set_title(
        "Team-Specific Ridge Adjusted Plus-Minus\n"
        f"Minimum {MINIMUM_POSSESSIONS} "
        "Estimated Possessions",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Estimated points per 100 possessions"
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
        qualified["ridge_apm"]
        .abs()
        .max(),
        1,
    )

    label_offset = (
        maximum_absolute_value * 0.02
    )

    for bar, value in zip(
        bars,
        qualified["ridge_apm"],
    ):
        position = (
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
            position,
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
        "Error bars show coefficient variation "
        "across chronological training folds. "
        "This is team-specific APM, not full NBA RAPM.",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.03, 1, 1]
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "ridge_adjusted_plus_minus.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def main() -> None:
    """Build team-specific ridge adjusted plus-minus."""

    print("Loading ridge APM datasets...")

    datasets = load_data()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Building regression design matrix...")

    (
        model_frame,
        design_matrix,
        target,
        sample_weights,
        player_columns,
        feature_columns,
    ) = build_design_matrix(datasets)

    print(
        f"Positive-possession stints: "
        f"{len(model_frame):,}"
    )
    print(
        f"Player features: "
        f"{len(player_columns):,}"
    )
    print(
        f"Total features: "
        f"{len(feature_columns):,}"
    )

    print(
        "\nRunning chronological "
        "ridge cross-validation..."
    )

    (
        best_alpha,
        cross_validation_results,
        folds,
    ) = cross_validate_alpha(
        model_frame,
        design_matrix,
        target,
        sample_weights,
    )

    stability = (
        calculate_coefficient_stability(
            design_matrix,
            target,
            sample_weights,
            folds,
            best_alpha,
            player_columns,
            feature_columns,
        )
    )

    final_model = fit_final_model(
        design_matrix,
        target,
        sample_weights,
        best_alpha,
    )

    player_results = build_player_results(
        datasets,
        model_frame,
        final_model,
        player_columns,
        feature_columns,
        stability,
        best_alpha,
    )

    validate_results(
        model_frame,
        design_matrix,
        target,
        sample_weights,
        final_model,
        player_results,
    )

    print_leaders(
        player_results
    )

    output_csv = (
        PROCESSED_DATA_DIR
        / "ridge_adjusted_plus_minus.csv"
    )

    player_results.to_csv(
        output_csv,
        index=False,
    )

    output_plot = create_ridge_plot(
        player_results
    )

    print("\nRidge APM analysis complete.")
    print(
        f"Selected alpha: {best_alpha}"
    )
    print(f"Saved metrics: {output_csv}")
    print(f"Saved plot: {output_plot}")


if __name__ == "__main__":
    main()