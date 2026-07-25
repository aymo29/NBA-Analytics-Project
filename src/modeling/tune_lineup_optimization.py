"""Analyze Phase 5 weight sensitivity around the learned production blend.

The production weights are learned by ``learn_lineup_blend_weights.py``.
This module compares that frozen blend with earlier baselines and coarse
diagnostic alternatives. Its validation results must not be used to refit
the production blend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.optimize_lineups import (
    BASE_SCENARIO_WEIGHT as PRODUCTION_BASE_WEIGHT,
    HISTORICAL_EVIDENCE_WEIGHT as PRODUCTION_HISTORY_WEIGHT,
    PAIR_CHEMISTRY_WEIGHT as PRODUCTION_PAIR_WEIGHT,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAINING_SCORES_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_training_scores.csv"
)
PREDICTIONS_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_validation_predictions.csv"
)

WEIGHT_SEARCH_OUTPUT_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_weight_search.csv"
)
SCENARIO_METRICS_OUTPUT_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_weight_scenario_metrics.csv"
)
SENSITIVITY_OUTPUT_PATH = (
    PROCESSED_DIR
    / "lineup_optimization_weight_sensitivity.csv"
)

ORIGINAL_BASE_WEIGHT = 0.75
ORIGINAL_HISTORY_WEIGHT = 0.10
ORIGINAL_PAIR_WEIGHT = 0.15

GRID_BASE_WEIGHT = 0.60
GRID_HISTORY_WEIGHT = 0.25
GRID_PAIR_WEIGHT = 0.15

FUTURE_RELIABILITY_POSSESSIONS = 25.0
TOP_N = 10


def normalize_boolean(
    values: pd.Series,
) -> pd.Series:
    return (
        values.fillna(False)
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def weighted_correlation(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> float:
    if len(x) < 2:
        return np.nan

    if (
        np.std(x) <= 0
        or np.std(y) <= 0
        or weights.sum() <= 0
    ):
        return np.nan

    mean_x = np.average(x, weights=weights)
    mean_y = np.average(y, weights=weights)

    covariance = np.average(
        (x - mean_x) * (y - mean_y),
        weights=weights,
    )

    variance_x = np.average(
        (x - mean_x) ** 2,
        weights=weights,
    )

    variance_y = np.average(
        (y - mean_y) ** 2,
        weights=weights,
    )

    denominator = np.sqrt(
        variance_x * variance_y
    )

    if denominator <= 0:
        return np.nan

    return float(covariance / denominator)


def load_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    training_scores = pd.read_csv(
        TRAINING_SCORES_PATH,
        dtype={"lineup_key": str},
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        dtype={"lineup_key": str},
    )

    required_training = {
        "team_abbreviation",
        "scenario",
        "lineup_key",
        "meets_scenario_constraints",
        "weighted_z_score",
        "historical_evidence_z",
        "pair_chemistry_z",
    }

    required_predictions = {
        "team_abbreviation",
        "scenario",
        "lineup_key",
        "future_possessions",
        "future_net_rating_vs_team",
        "weighted_z_score",
        "historical_evidence_z",
        "pair_chemistry_z",
    }

    missing_training = (
        required_training
        .difference(training_scores.columns)
    )

    missing_predictions = (
        required_predictions
        .difference(predictions.columns)
    )

    if missing_training:
        raise ValueError(
            "Training scores are missing columns: "
            f"{sorted(missing_training)}"
        )

    if missing_predictions:
        raise ValueError(
            "Validation predictions are missing columns: "
            f"{sorted(missing_predictions)}"
        )

    training_scores[
        "meets_scenario_constraints"
    ] = normalize_boolean(
        training_scores[
            "meets_scenario_constraints"
        ]
    )

    return training_scores, predictions


def generate_weight_grid() -> pd.DataFrame:
    """Build legacy coarse diagnostics plus frozen reference blends."""
    rows = []

    for base_percent in range(60, 101, 5):
        for history_percent in range(0, 26, 5):
            pair_percent = (
                100
                - base_percent
                - history_percent
            )

            if pair_percent < 0:
                continue

            if pair_percent > 30:
                continue

            rows.append(
                {
                    "base_weight": (
                        base_percent / 100
                    ),
                    "history_weight": (
                        history_percent / 100
                    ),
                    "pair_weight": (
                        pair_percent / 100
                    ),
                }
            )

    grid = pd.DataFrame(rows)

    production_row = pd.DataFrame(
        [
            {
                "base_weight": (
                    PRODUCTION_BASE_WEIGHT
                ),
                "history_weight": (
                    PRODUCTION_HISTORY_WEIGHT
                ),
                "pair_weight": (
                    PRODUCTION_PAIR_WEIGHT
                ),
            }
        ]
    )

    grid = (
        pd.concat(
            [grid, production_row],
            ignore_index=True,
        )
        .drop_duplicates(
            [
                "base_weight",
                "history_weight",
                "pair_weight",
            ]
        )
        .reset_index(drop=True)
    )

    production_mask = (
        np.isclose(
            grid["base_weight"],
            PRODUCTION_BASE_WEIGHT,
        )
        & np.isclose(
            grid["history_weight"],
            PRODUCTION_HISTORY_WEIGHT,
        )
        & np.isclose(
            grid["pair_weight"],
            PRODUCTION_PAIR_WEIGHT,
        )
    )

    original_mask = (
        np.isclose(
            grid["base_weight"],
            ORIGINAL_BASE_WEIGHT,
        )
        & np.isclose(
            grid["history_weight"],
            ORIGINAL_HISTORY_WEIGHT,
        )
        & np.isclose(
            grid["pair_weight"],
            ORIGINAL_PAIR_WEIGHT,
        )
    )

    prior_grid_mask = (
        np.isclose(
            grid["base_weight"],
            GRID_BASE_WEIGHT,
        )
        & np.isclose(
            grid["history_weight"],
            GRID_HISTORY_WEIGHT,
        )
        & np.isclose(
            grid["pair_weight"],
            GRID_PAIR_WEIGHT,
        )
    )

    grid["configuration_id"] = grid.apply(
        lambda row: (
            "sensitivity_"
            f"b{int(round(row['base_weight'] * 100)):02d}_"
            f"h{int(round(row['history_weight'] * 100)):02d}_"
            f"p{int(round(row['pair_weight'] * 100)):02d}"
        ),
        axis=1,
    )

    grid.loc[
        production_mask,
        "configuration_id",
    ] = "production_ridge"

    grid.loc[
        original_mask,
        "configuration_id",
    ] = "original_75_10_15"

    grid.loc[
        prior_grid_mask,
        "configuration_id",
    ] = "grid_60_25_15"

    grid["configuration_role"] = (
        "sensitivity_diagnostic"
    )
    grid.loc[
        original_mask,
        "configuration_role",
    ] = "reference_original"
    grid.loc[
        prior_grid_mask,
        "configuration_role",
    ] = "reference_grid"
    grid.loc[
        production_mask,
        "configuration_role",
    ] = "production_learned"

    grid["is_production_configuration"] = (
        production_mask
    )

    if grid["configuration_id"].duplicated().any():
        raise RuntimeError(
            "Sensitivity configuration IDs "
            "must be unique."
        )

    weight_sums = grid[
        [
            "base_weight",
            "history_weight",
            "pair_weight",
        ]
    ].sum(axis=1)

    if not np.allclose(weight_sums, 1.0):
        raise RuntimeError(
            "Every sensitivity configuration "
            "must sum to one."
        )

    return (
        grid.sort_values(
            [
                "is_production_configuration",
                "base_weight",
                "history_weight",
                "pair_weight",
            ],
            ascending=[
                False,
                True,
                True,
                True,
            ],
        )
        .reset_index(drop=True)
    )


def calculate_score(
    frame: pd.DataFrame,
    base_weight: float,
    history_weight: float,
    pair_weight: float,
) -> pd.Series:
    return (
        base_weight
        * frame["weighted_z_score"]
        + history_weight
        * frame["historical_evidence_z"]
        + pair_weight
        * frame["pair_chemistry_z"]
    )


def prediction_metrics(
    predictions: pd.DataFrame,
    score: pd.Series,
) -> dict:
    frame = predictions.copy()
    frame["validation_score"] = score

    reliable = frame[
        frame["future_possessions"].ge(
            FUTURE_RELIABILITY_POSSESSIONS
        )
        & frame["validation_score"].notna()
        & frame[
            "future_net_rating_vs_team"
        ].notna()
    ].copy()

    if reliable.empty:
        return {
            "reliable_lineups": 0,
            "future_possessions": 0.0,
            "correlation": np.nan,
            "weighted_correlation": np.nan,
            "ranking_stability": np.nan,
        }

    predicted = reliable[
        "validation_score"
    ].to_numpy(dtype=float)

    actual = reliable[
        "future_net_rating_vs_team"
    ].to_numpy(dtype=float)

    weights = reliable[
        "future_possessions"
    ].to_numpy(dtype=float)

    correlation = np.nan
    ranking_stability = np.nan

    if (
        len(reliable) >= 2
        and np.std(predicted) > 0
        and np.std(actual) > 0
    ):
        correlation = float(
            np.corrcoef(
                predicted,
                actual,
            )[0, 1]
        )

        ranking_stability = float(
            pd.Series(predicted)
            .rank()
            .corr(
                pd.Series(actual).rank()
            )
        )

    return {
        "reliable_lineups": int(
            len(reliable)
        ),
        "future_possessions": float(
            weights.sum()
        ),
        "correlation": correlation,
        "weighted_correlation": (
            weighted_correlation(
                predicted,
                actual,
                weights,
            )
        ),
        "ranking_stability": (
            ranking_stability
        ),
    }


def top_n_future_performance(
    training_scores: pd.DataFrame,
    predictions: pd.DataFrame,
    base_weight: float,
    history_weight: float,
    pair_weight: float,
) -> dict:
    eligible = training_scores[
        training_scores[
            "meets_scenario_constraints"
        ]
    ].copy()

    eligible["validation_score"] = (
        calculate_score(
            eligible,
            base_weight,
            history_weight,
            pair_weight,
        )
    )

    top_lineups = (
        eligible.sort_values(
            [
                "team_abbreviation",
                "scenario",
                "validation_score",
                "lineup_key",
            ],
            ascending=[
                True,
                True,
                False,
                True,
            ],
        )
        .groupby(
            ["team_abbreviation", "scenario"],
            group_keys=False,
        )
        .head(TOP_N)
    )

    future_outcomes = predictions[
        [
            "team_abbreviation",
            "scenario",
            "lineup_key",
            "future_possessions",
            "future_net_rating_vs_team",
        ]
    ].drop_duplicates(
        [
            "team_abbreviation",
            "scenario",
            "lineup_key",
        ]
    )

    evaluated = top_lineups[
        [
            "team_abbreviation",
            "scenario",
            "lineup_key",
        ]
    ].merge(
        future_outcomes,
        on=[
            "team_abbreviation",
            "scenario",
            "lineup_key",
        ],
        how="left",
        validate="one_to_one",
    )

    appeared = evaluated[
        evaluated["future_possessions"].gt(0)
        & evaluated[
            "future_net_rating_vs_team"
        ].notna()
    ]

    weighted_future_rating = np.nan

    if not appeared.empty:
        weighted_future_rating = float(
            np.average(
                appeared[
                    "future_net_rating_vs_team"
                ],
                weights=appeared[
                    "future_possessions"
                ],
            )
        )

    return {
        "top_n_recommendations": int(
            len(evaluated)
        ),
        "top_n_future_appearances": int(
            len(appeared)
        ),
        "top_n_future_coverage": float(
            len(appeared) / len(evaluated)
        ),
        "top_n_future_possessions": float(
            appeared[
                "future_possessions"
            ].sum()
        ),
        "top_n_weighted_future_net_vs_team": (
            weighted_future_rating
        ),
    }


def ranking_sensitivity(
    training_scores: pd.DataFrame,
    base_weight: float,
    history_weight: float,
    pair_weight: float,
) -> tuple[pd.DataFrame, dict]:
    eligible = training_scores[
        training_scores[
            "meets_scenario_constraints"
        ]
    ].copy()

    eligible["production_score"] = (
        calculate_score(
            eligible,
            PRODUCTION_BASE_WEIGHT,
            PRODUCTION_HISTORY_WEIGHT,
            PRODUCTION_PAIR_WEIGHT,
        )
    )

    eligible["candidate_score"] = (
        calculate_score(
            eligible,
            base_weight,
            history_weight,
            pair_weight,
        )
    )

    rows = []

    for (
        team,
        scenario,
    ), group in eligible.groupby(
        ["team_abbreviation", "scenario"]
    ):
        production_ranks = (
            group["production_score"]
            .rank(
                method="average",
                ascending=False,
            )
        )

        candidate_ranks = (
            group["candidate_score"]
            .rank(
                method="average",
                ascending=False,
            )
        )

        rank_correlation = (
            production_ranks.corr(
                candidate_ranks
            )
        )

        production_top_10 = set(
            group.nlargest(
                10,
                "production_score",
            )["lineup_key"]
        )

        candidate_top_10 = set(
            group.nlargest(
                10,
                "candidate_score",
            )["lineup_key"]
        )

        production_top_5 = set(
            group.nlargest(
                5,
                "production_score",
            )["lineup_key"]
        )

        candidate_top_5 = set(
            group.nlargest(
                5,
                "candidate_score",
            )["lineup_key"]
        )

        production_top_1 = str(
            group.nlargest(
                1,
                "production_score",
            )["lineup_key"].iloc[0]
        )

        candidate_top_1 = str(
            group.nlargest(
                1,
                "candidate_score",
            )["lineup_key"].iloc[0]
        )

        rows.append(
            {
                "team_abbreviation": team,
                "scenario": scenario,
                "rank_correlation_vs_production": (
                    rank_correlation
                ),
                "top_10_overlap": (
                    len(
                        production_top_10
                        & candidate_top_10
                    )
                    / 10
                ),
                "top_5_overlap": (
                    len(
                        production_top_5
                        & candidate_top_5
                    )
                    / 5
                ),
                "top_1_matches": int(
                    production_top_1
                    == candidate_top_1
                ),
            }
        )

    details = pd.DataFrame(rows)

    summary = {
        "mean_rank_correlation_vs_production": (
            float(
                details[
                    "rank_correlation_vs_production"
                ].mean()
            )
        ),
        "mean_top_10_overlap": float(
            details["top_10_overlap"].mean()
        ),
        "mean_top_5_overlap": float(
            details["top_5_overlap"].mean()
        ),
        "top_1_match_rate": float(
            details["top_1_matches"].mean()
        ),
    }

    return details, summary


def evaluate_scenarios(
    predictions: pd.DataFrame,
    configuration: pd.Series,
) -> list[dict]:
    rows = []

    for scenario, group in predictions.groupby(
        "scenario"
    ):
        score = calculate_score(
            group,
            configuration["base_weight"],
            configuration["history_weight"],
            configuration["pair_weight"],
        )

        metrics = prediction_metrics(
            group,
            score,
        )

        rows.append(
            {
                "configuration_id": (
                    configuration[
                        "configuration_id"
                    ]
                ),
                "scenario": scenario,
                **metrics,
            }
        )

    return rows


def main() -> None:
    (
        training_scores,
        predictions,
    ) = load_inputs()

    weight_grid = generate_weight_grid()

    search_rows = []
    scenario_rows = []
    sensitivity_rows = []

    for configuration in (
        weight_grid.itertuples(index=False)
    ):
        configuration_series = pd.Series(
            configuration._asdict()
        )

        validation_score = calculate_score(
            predictions,
            configuration.base_weight,
            configuration.history_weight,
            configuration.pair_weight,
        )

        metrics = prediction_metrics(
            predictions,
            validation_score,
        )

        top_n = top_n_future_performance(
            training_scores,
            predictions,
            configuration.base_weight,
            configuration.history_weight,
            configuration.pair_weight,
        )

        (
            sensitivity_details,
            sensitivity_summary,
        ) = ranking_sensitivity(
            training_scores,
            configuration.base_weight,
            configuration.history_weight,
            configuration.pair_weight,
        )

        search_rows.append(
            {
                **configuration._asdict(),
                **metrics,
                **top_n,
                **sensitivity_summary,
            }
        )

        scenario_rows.extend(
            evaluate_scenarios(
                predictions,
                configuration_series,
            )
        )

        sensitivity_details[
            "configuration_id"
        ] = configuration.configuration_id

        sensitivity_rows.append(
            sensitivity_details
        )

    search = pd.DataFrame(search_rows)

    scenario_metrics = pd.DataFrame(
        scenario_rows
    )

    sensitivity = pd.concat(
        sensitivity_rows,
        ignore_index=True,
    )

    search = search.sort_values(
        [
            "weighted_correlation",
            "ranking_stability",
            "mean_top_10_overlap",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    search["diagnostic_rank"] = (
        np.arange(len(search)) + 1
    )

    numeric_columns = search.select_dtypes(
        include=["float64", "float32"]
    ).columns

    search[numeric_columns] = search[
        numeric_columns
    ].round(4)

    weight_columns = [
        "base_weight",
        "history_weight",
        "pair_weight",
    ]
    search[weight_columns] = search[
        weight_columns
    ].round(6)

    scenario_numeric = (
        scenario_metrics.select_dtypes(
            include=["float64", "float32"]
        ).columns
    )

    scenario_metrics[scenario_numeric] = (
        scenario_metrics[
            scenario_numeric
        ].round(4)
    )

    sensitivity_numeric = (
        sensitivity.select_dtypes(
            include=["float64", "float32"]
        ).columns
    )

    sensitivity[sensitivity_numeric] = (
        sensitivity[
            sensitivity_numeric
        ].round(4)
    )

    search.to_csv(
        WEIGHT_SEARCH_OUTPUT_PATH,
        index=False,
    )

    scenario_metrics.to_csv(
        SCENARIO_METRICS_OUTPUT_PATH,
        index=False,
    )

    sensitivity.to_csv(
        SENSITIVITY_OUTPUT_PATH,
        index=False,
    )

    print(
        "\nPhase 5 evidence-weight "
        "sensitivity analysis"
    )
    print("=" * 80)
    print(f"Configurations evaluated: {len(search)}")
    print(
        "Production weights are frozen; "
        "these comparisons do not refit them."
    )

    print(
        "\nTop 10 diagnostic results:"
    )
    print(
        search.head(10)[
            [
                "diagnostic_rank",
                "configuration_id",
                "configuration_role",
                "base_weight",
                "history_weight",
                "pair_weight",
                "reliable_lineups",
                "weighted_correlation",
                "ranking_stability",
                "top_n_future_appearances",
                "top_n_weighted_future_net_vs_team",
                "mean_top_10_overlap",
                "top_1_match_rate",
            ]
        ].to_string(index=False)
    )

    production = search[
        search[
            "is_production_configuration"
        ]
    ]

    print("\nCurrent production configuration:")
    print(
        production[
            [
                "diagnostic_rank",
                "configuration_id",
                "base_weight",
                "history_weight",
                "pair_weight",
                "weighted_correlation",
                "ranking_stability",
                "top_n_future_appearances",
                "top_n_weighted_future_net_vs_team",
                "mean_rank_correlation_vs_production",
                "mean_top_10_overlap",
                "top_1_match_rate",
            ]
        ].to_string(index=False)
    )

    comparison_ids = {
        "production_ridge",
        "original_75_10_15",
        "grid_60_25_15",
    }

    comparison = scenario_metrics[
        scenario_metrics[
            "configuration_id"
        ].isin(comparison_ids)
    ]

    print(
        "\nFrozen production and "
        "reference baselines by scenario:"
    )
    print(
        comparison[
            [
                "configuration_id",
                "scenario",
                "reliable_lineups",
                "weighted_correlation",
                "ranking_stability",
            ]
        ]
        .sort_values(
            ["configuration_id", "scenario"]
        )
        .to_string(index=False)
    )

    print(f"\nSaved: {WEIGHT_SEARCH_OUTPUT_PATH}")
    print(
        f"Saved: {SCENARIO_METRICS_OUTPUT_PATH}"
    )
    print(f"Saved: {SENSITIVITY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
