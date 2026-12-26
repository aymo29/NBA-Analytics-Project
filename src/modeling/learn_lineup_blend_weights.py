"""Learn Phase 5 lineup-score blending weights without final-test leakage.

The first 60 percent of games build the Phase 3/4/5 component estimates.
The next 20 percent provide out-of-time outcomes for learning the blend.
The final 20 percent remain untouched until the learned weights are frozen.
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.modeling.build_lineup_analysis import (
    load_inputs as load_lineup_inputs,
)
from src.modeling.build_optimization_features import (
    build_features,
)
from src.modeling.optimize_lineups import (
    score_scenarios,
)
from src.modeling.validate_lineup_analysis import (
    fit_training_player_impacts,
    load_games,
    split_games_chronologically,
    subset_stint_data,
)
from src.modeling.validate_lineup_optimization import (
    build_future_lineups,
    build_training_candidates,
    build_training_impact_metrics,
    build_validation_predictions,
    load_training_feature_inputs,
    weighted_correlation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LEARNING_PREDICTIONS_PATH = (
    PROCESSED_DIR
    / "lineup_blend_learning_predictions.csv"
)
FINAL_PREDICTIONS_PATH = (
    PROCESSED_DIR
    / "lineup_blend_final_test_predictions.csv"
)
CV_RESULTS_PATH = (
    PROCESSED_DIR
    / "lineup_blend_ridge_cv.csv"
)
WEIGHTS_PATH = (
    PROCESSED_DIR
    / "lineup_blend_learned_weights.csv"
)
FINAL_METRICS_PATH = (
    PROCESSED_DIR
    / "lineup_blend_final_test_metrics.csv"
)
MODEL_METADATA_PATH = (
    PROCESSED_DIR
    / "lineup_blend_model.json"
)

OUTER_TRAIN_FRACTION = 0.80
INNER_TRAIN_FRACTION = 0.75
FUTURE_RELIABILITY_POSSESSIONS = 25.0
POSSESSION_WEIGHT_CAP = 250.0
BOOTSTRAP_SAMPLES = 500
RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "weighted_z_score",
    "historical_evidence_z",
    "pair_chemistry_z",
]

FEATURE_LABELS = {
    "weighted_z_score": "base_weight",
    "historical_evidence_z": "history_weight",
    "pair_chemistry_z": "pair_weight",
}

RIDGE_ALPHAS = [
    0.01,
    0.1,
    1.0,
    10.0,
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

REFERENCE_CONFIGURATIONS = {
    "original_75_10_15": np.array(
        [0.75, 0.10, 0.15],
        dtype=float,
    ),
    "grid_60_25_15": np.array(
        [0.60, 0.25, 0.15],
        dtype=float,
    ),
}


def normalized_coefficients(
    coefficients: np.ndarray,
) -> np.ndarray:
    """Convert nonnegative Ridge coefficients into weights summing to one."""
    coefficients = np.clip(
        np.asarray(coefficients, dtype=float),
        0.0,
        None,
    )
    coefficient_sum = float(coefficients.sum())

    if coefficient_sum <= 1e-12:
        raise RuntimeError(
            "Positive Ridge produced no positive component coefficients."
        )

    return coefficients / coefficient_sum


def score_from_weights(
    frame: pd.DataFrame,
    weights: np.ndarray,
) -> pd.Series:
    """Calculate a lineup blend from the three standardized components."""
    matrix = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    return pd.Series(
        matrix @ weights,
        index=frame.index,
        dtype=float,
    )


def build_prediction_block(
    training_game_ids: set[str],
    evaluation_game_ids: set[str],
    lineup_stints: pd.DataFrame,
    lineup_memberships: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame,
    games: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build leakage-safe scores and future outcomes for one time block."""
    (
        training_stints,
        training_memberships,
    ) = subset_stint_data(
        lineup_stints,
        lineup_memberships,
        training_game_ids,
    )

    (
        evaluation_stints,
        evaluation_memberships,
    ) = subset_stint_data(
        lineup_stints,
        lineup_memberships,
        evaluation_game_ids,
    )

    training_games = games[
        games["game_id"].isin(training_game_ids)
    ].copy()

    (
        training_ridge_impacts,
        ridge_alpha,
        _,
    ) = fit_training_player_impacts(
        training_stints,
        training_memberships,
        training_games,
        players,
        teams,
    )

    training_impact_metrics = (
        build_training_impact_metrics(
            training_stints,
            training_memberships,
            training_ridge_impacts,
        )
    )

    feature_inputs = load_training_feature_inputs(
        training_game_ids,
        players,
        teams,
        training_impact_metrics,
    )

    training_features = build_features(
        inputs=feature_inputs
    )

    training_candidates = build_training_candidates(
        training_features,
        training_stints,
        training_memberships,
        players,
        teams,
    )

    scoring_candidates = training_candidates[
        training_candidates[
            "meets_core_constraints"
        ]
    ].copy()

    scored_candidates = score_scenarios(
        scoring_candidates
    )

    future_lineups = build_future_lineups(
        evaluation_stints,
        evaluation_memberships,
        players,
        teams,
    )

    predictions = build_validation_predictions(
        future_lineups,
        scored_candidates,
    )

    metadata = {
        "training_games": len(training_game_ids),
        "evaluation_games": len(
            evaluation_game_ids
        ),
        "training_features": len(
            training_features
        ),
        "training_candidates": len(
            training_candidates
        ),
        "scored_rows": len(
            scored_candidates
        ),
        "future_rows": len(predictions),
        "ridge_apm_alpha": float(
            ridge_alpha
        ),
    }

    return (
        scored_candidates,
        predictions,
        metadata,
    )


def prepare_regression_frame(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Keep reliable outcomes and construct capped, de-duplicated weights."""
    required_columns = {
        "team_id",
        "lineup_key",
        "scenario",
        "future_possessions",
        "future_net_rating_vs_team",
        *FEATURE_COLUMNS,
    }

    missing = required_columns.difference(
        predictions.columns
    )
    if missing:
        raise ValueError(
            "Blend predictions are missing columns: "
            f"{sorted(missing)}"
        )

    reliable = predictions[
        predictions["future_possessions"].ge(
            FUTURE_RELIABILITY_POSSESSIONS
        )
        & predictions[
            "future_net_rating_vs_team"
        ].notna()
        & predictions[
            FEATURE_COLUMNS
        ].notna().all(axis=1)
    ].copy()

    if reliable.empty:
        raise RuntimeError(
            "No reliable lineup outcomes are available for blend learning."
        )

    reliable["regression_group"] = (
        reliable["team_id"]
        .astype(str)
        + ":"
        + reliable["lineup_key"]
        .astype(str)
    )

    scenario_appearances = reliable.groupby(
        "regression_group"
    )["scenario"].transform("count")

    reliable["regression_weight"] = (
        reliable["future_possessions"]
        .clip(
            lower=FUTURE_RELIABILITY_POSSESSIONS,
            upper=POSSESSION_WEIGHT_CAP,
        )
        / scenario_appearances
    )

    return reliable.reset_index(drop=True)


def fit_positive_ridge(
    frame: pd.DataFrame,
    alpha: float,
) -> Ridge:
    """Fit possession-weighted Ridge with nonnegative coefficients."""
    x = frame[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)
    y = frame[
        "future_net_rating_vs_team"
    ].to_numpy(dtype=float)
    sample_weight = frame[
        "regression_weight"
    ].to_numpy(dtype=float)

    attempts = [
        (50000, 1e-6),
        (100000, 1e-4),
    ]

    last_error: Exception | None = None

    for max_iter, tolerance in attempts:
        model = Ridge(
            alpha=alpha,
            fit_intercept=True,
            positive=True,
            solver="lbfgs",
            max_iter=max_iter,
            tol=tolerance,
        )

        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            try:
                model.fit(
                    x,
                    y,
                    sample_weight=sample_weight,
                )
                return model
            except ConvergenceWarning as error:
                last_error = error

    raise RuntimeError(
        "Positive Ridge did not converge after retrying."
    ) from last_error


def ridge_cross_validation(
    learning_frame: pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    """Choose Ridge alpha without putting one lineup in both fold sides."""
    groups = learning_frame[
        "regression_group"
    ].to_numpy()
    unique_group_count = int(
        learning_frame[
            "regression_group"
        ].nunique()
    )

    split_count = min(5, unique_group_count)
    if split_count < 2:
        raise RuntimeError(
            "At least two distinct lineups are required for Ridge CV."
        )

    splitter = GroupKFold(
        n_splits=split_count
    )
    rows = []

    x = learning_frame[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)
    y = learning_frame[
        "future_net_rating_vs_team"
    ].to_numpy(dtype=float)
    sample_weights = learning_frame[
        "regression_weight"
    ].to_numpy(dtype=float)

    for alpha in RIDGE_ALPHAS:
        out_of_fold = np.full(
            len(learning_frame),
            np.nan,
            dtype=float,
        )

        for training_index, testing_index in (
            splitter.split(
                x,
                y,
                groups=groups,
            )
        ):
            fold_model = fit_positive_ridge(
                learning_frame.iloc[
                    training_index
                ],
                alpha,
            )

            out_of_fold[testing_index] = (
                fold_model.predict(
                    x[testing_index]
                )
            )

        valid = np.isfinite(out_of_fold)
        errors = out_of_fold[valid] - y[valid]
        valid_weights = sample_weights[valid]

        weighted_rmse = float(
            np.sqrt(
                np.average(
                    errors**2,
                    weights=valid_weights,
                )
            )
        )

        correlation = np.nan
        ranking_stability = np.nan
        if (
            valid.sum() >= 2
            and np.std(out_of_fold[valid]) > 0
            and np.std(y[valid]) > 0
        ):
            correlation = float(
                np.corrcoef(
                    out_of_fold[valid],
                    y[valid],
                )[0, 1]
            )
            ranking_stability = float(
                pd.Series(
                    out_of_fold[valid]
                )
                .rank()
                .corr(
                    pd.Series(y[valid]).rank()
                )
            )

        weighted_corr = weighted_correlation(
            out_of_fold[valid],
            y[valid],
            valid_weights,
        )

        full_model = fit_positive_ridge(
            learning_frame,
            alpha,
        )

        try:
            full_weights = normalized_coefficients(
                full_model.coef_
            )
        except RuntimeError:
            full_weights = np.full(
                len(FEATURE_COLUMNS),
                np.nan,
            )

        rows.append(
            {
                "alpha": alpha,
                "folds": split_count,
                "rows": int(valid.sum()),
                "weighted_rmse": (
                    weighted_rmse
                ),
                "correlation": correlation,
                "weighted_correlation": (
                    weighted_corr
                ),
                "ranking_stability": (
                    ranking_stability
                ),
                "base_weight": (
                    full_weights[0]
                ),
                "history_weight": (
                    full_weights[1]
                ),
                "pair_weight": (
                    full_weights[2]
                ),
            }
        )

    results = pd.DataFrame(rows)

    eligible_results = results[
        [
            "base_weight",
            "history_weight",
            "pair_weight",
        ]
    ].notna().all(axis=1)

    eligible = results[
        eligible_results
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No Ridge alpha produced usable positive blend weights."
        )

    if eligible[
        "weighted_correlation"
    ].notna().any():
        ordered = eligible.sort_values(
            [
                "weighted_correlation",
                "weighted_rmse",
                "alpha",
            ],
            ascending=[False, True, True],
        )
    else:
        ordered = eligible.sort_values(
            ["weighted_rmse", "alpha"],
            ascending=[True, True],
        )

    selected_alpha = float(
        ordered.iloc[0]["alpha"]
    )

    results["selected"] = results[
        "alpha"
    ].eq(selected_alpha)

    numeric_columns = [
        "weighted_rmse",
        "correlation",
        "weighted_correlation",
        "ranking_stability",
        "base_weight",
        "history_weight",
        "pair_weight",
    ]
    results[numeric_columns] = results[
        numeric_columns
    ].round(6)

    return selected_alpha, results


def bootstrap_weights(
    learning_frame: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    """Estimate coefficient uncertainty by resampling whole lineups."""
    rng = np.random.default_rng(
        RANDOM_SEED
    )

    groups = learning_frame[
        "regression_group"
    ].unique()

    estimates = []

    for sample_number in range(
        BOOTSTRAP_SAMPLES
    ):
        sampled_groups = rng.choice(
            groups,
            size=len(groups),
            replace=True,
        )

        pieces = [
            learning_frame[
                learning_frame[
                    "regression_group"
                ].eq(group)
            ]
            for group in sampled_groups
        ]

        sample = pd.concat(
            pieces,
            ignore_index=True,
        )

        try:
            model = fit_positive_ridge(
                sample,
                alpha,
            )
            weights = normalized_coefficients(
                model.coef_
            )
        except RuntimeError:
            continue

        estimates.append(
            {
                "bootstrap_sample": (
                    sample_number + 1
                ),
                "base_weight": weights[0],
                "history_weight": weights[1],
                "pair_weight": weights[2],
            }
        )

    if not estimates:
        raise RuntimeError(
            "Every bootstrap Ridge fit produced zero coefficients."
        )

    return pd.DataFrame(estimates)


def build_weight_summary(
    learned_weights: np.ndarray,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize fitted weights and grouped-bootstrap uncertainty."""
    rows = []

    for index, feature in enumerate(
        FEATURE_COLUMNS
    ):
        label = FEATURE_LABELS[feature]
        values = bootstrap[label]

        rows.append(
            {
                "feature": feature,
                "weight_name": label,
                "learned_weight": (
                    learned_weights[index]
                ),
                "bootstrap_mean": float(
                    values.mean()
                ),
                "bootstrap_std": float(
                    values.std(ddof=1)
                ),
                "bootstrap_ci_lower": float(
                    values.quantile(0.025)
                ),
                "bootstrap_ci_upper": float(
                    values.quantile(0.975)
                ),
                "bootstrap_samples": len(
                    bootstrap
                ),
            }
        )

    summary = pd.DataFrame(rows)
    numeric_columns = [
        "learned_weight",
        "bootstrap_mean",
        "bootstrap_std",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
    ]
    summary[numeric_columns] = summary[
        numeric_columns
    ].round(6)
    return summary


def configuration_metric_rows(
    predictions: pd.DataFrame,
    configuration: str,
    score_column: str,
) -> list[dict[str, object]]:
    """Measure overall and scenario-specific final-test ranking quality."""
    base_reliable = (
        predictions[
            "future_possessions"
        ].ge(
            FUTURE_RELIABILITY_POSSESSIONS
        )
        & predictions[
            "future_net_rating_vs_team"
        ].notna()
    )

    scopes: list[
        tuple[str, pd.Series]
    ] = [
        ("ALL", base_reliable),
    ]

    for scenario in sorted(
        predictions["scenario"]
        .dropna()
        .unique()
    ):
        scopes.append(
            (
                str(scenario),
                base_reliable
                & predictions[
                    "scenario"
                ].eq(scenario),
            )
        )

    rows = []

    for scenario, scope_mask in scopes:
        denominator = int(
            scope_mask.sum()
        )
        sample = predictions[
            scope_mask
            & predictions[
                score_column
            ].notna()
        ].copy()

        if sample.empty:
            rows.append(
                {
                    "configuration": (
                        configuration
                    ),
                    "scenario": scenario,
                    "lineups": 0,
                    "coverage": 0.0,
                    "future_possessions": (
                        0.0
                    ),
                    "correlation": np.nan,
                    "weighted_correlation": (
                        np.nan
                    ),
                    "ranking_stability": (
                        np.nan
                    ),
                    "mean_group_ranking_stability": (
                        np.nan
                    ),
                }
            )
            continue

        predicted = sample[
            score_column
        ].to_numpy(dtype=float)
        actual = sample[
            "future_net_rating_vs_team"
        ].to_numpy(dtype=float)
        weights = sample[
            "future_possessions"
        ].to_numpy(dtype=float)

        correlation = np.nan
        ranking_stability = np.nan
        if (
            len(sample) >= 2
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

        group_correlations = []
        for _, group in sample.groupby(
            [
                "team_abbreviation",
                "scenario",
            ]
        ):
            if (
                len(group) < 3
                or group[
                    score_column
                ].std() <= 0
                or group[
                    "future_net_rating_vs_team"
                ].std() <= 0
            ):
                continue

            group_correlation = (
                group[score_column]
                .rank()
                .corr(
                    group[
                        "future_net_rating_vs_team"
                    ].rank()
                )
            )
            if pd.notna(group_correlation):
                group_correlations.append(
                    float(group_correlation)
                )

        rows.append(
            {
                "configuration": (
                    configuration
                ),
                "scenario": scenario,
                "lineups": len(sample),
                "coverage": (
                    len(sample) / denominator
                    if denominator
                    else 0.0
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
                "mean_group_ranking_stability": (
                    float(
                        np.mean(
                            group_correlations
                        )
                    )
                    if group_correlations
                    else np.nan
                ),
            }
        )

    return rows


def add_configuration_scores(
    predictions: pd.DataFrame,
    configurations: dict[
        str,
        np.ndarray,
    ],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add all comparison scores and calculate final-test metrics."""
    output = predictions.copy()
    metric_rows = []

    for name, weights in configurations.items():
        score_column = f"{name}_score"
        rank_column = f"{name}_rank"

        complete_features = output[
            FEATURE_COLUMNS
        ].notna().all(axis=1)

        output[score_column] = np.nan
        output.loc[
            complete_features,
            score_column,
        ] = score_from_weights(
            output.loc[
                complete_features
            ],
            weights,
        )

        output[rank_column] = (
            output.groupby(
                [
                    "team_abbreviation",
                    "scenario",
                ]
            )[score_column]
            .rank(
                method="first",
                ascending=False,
            )
        )

        metric_rows.extend(
            configuration_metric_rows(
                output,
                name,
                score_column,
            )
        )

    metrics = pd.DataFrame(metric_rows)
    numeric_columns = [
        "coverage",
        "future_possessions",
        "correlation",
        "weighted_correlation",
        "ranking_stability",
        "mean_group_ranking_stability",
    ]
    metrics[numeric_columns] = metrics[
        numeric_columns
    ].round(4)

    return output, metrics


def date_text(
    frame: pd.DataFrame,
) -> str:
    """Return a compact date range for diagnostics and metadata."""
    return (
        f"{frame['game_date'].min().date()} "
        f"to {frame['game_date'].max().date()}"
    )


def main() -> None:
    (
        lineup_stints,
        lineup_memberships,
        players,
        teams,
    ) = load_lineup_inputs()

    if teams is None:
        raise ValueError(
            "teams.csv is required."
        )

    games = load_games()

    (
        outer_training_index,
        final_testing_index,
    ) = split_games_chronologically(
        games,
        train_fraction=(
            OUTER_TRAIN_FRACTION
        ),
    )

    (
        development_index,
        blend_learning_index,
    ) = split_games_chronologically(
        outer_training_index,
        train_fraction=(
            INNER_TRAIN_FRACTION
        ),
    )

    development_ids = set(
        development_index["game_id"]
    )
    blend_learning_ids = set(
        blend_learning_index["game_id"]
    )
    outer_training_ids = set(
        outer_training_index["game_id"]
    )
    final_testing_ids = set(
        final_testing_index["game_id"]
    )

    blocks = [
        development_ids,
        blend_learning_ids,
        final_testing_ids,
    ]
    for index, left in enumerate(blocks):
        for right in blocks[index + 1 :]:
            if left.intersection(right):
                raise RuntimeError(
                    "Chronological game blocks overlap."
                )

    print(
        "Building the middle-period "
        "blend-learning dataset..."
    )

    (
        _,
        learning_predictions,
        learning_metadata,
    ) = build_prediction_block(
        development_ids,
        blend_learning_ids,
        lineup_stints,
        lineup_memberships,
        players,
        teams,
        games,
    )

    learning_frame = (
        prepare_regression_frame(
            learning_predictions
        )
    )

    (
        selected_alpha,
        cv_results,
    ) = ridge_cross_validation(
        learning_frame
    )

    learned_model = fit_positive_ridge(
        learning_frame,
        selected_alpha,
    )
    learned_weights = (
        normalized_coefficients(
            learned_model.coef_
        )
    )

    bootstrap = bootstrap_weights(
        learning_frame,
        selected_alpha,
    )
    weight_summary = (
        build_weight_summary(
            learned_weights,
            bootstrap,
        )
    )

    print(
        "Rebuilding component estimates "
        "through the first 80%..."
    )

    (
        _,
        final_predictions,
        final_metadata,
    ) = build_prediction_block(
        outer_training_ids,
        final_testing_ids,
        lineup_stints,
        lineup_memberships,
        players,
        teams,
        games,
    )

    configurations = {
        **REFERENCE_CONFIGURATIONS,
        "learned_positive_ridge": (
            learned_weights
        ),
    }

    (
        final_predictions,
        final_metrics,
    ) = add_configuration_scores(
        final_predictions,
        configurations,
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    learning_predictions.to_csv(
        LEARNING_PREDICTIONS_PATH,
        index=False,
    )
    final_predictions.to_csv(
        FINAL_PREDICTIONS_PATH,
        index=False,
    )
    cv_results.to_csv(
        CV_RESULTS_PATH,
        index=False,
    )
    weight_summary.to_csv(
        WEIGHTS_PATH,
        index=False,
    )
    final_metrics.to_csv(
        FINAL_METRICS_PATH,
        index=False,
    )

    metadata = {
        "model": (
            "positive_possession_weighted_ridge"
        ),
        "feature_columns": (
            FEATURE_COLUMNS
        ),
        "target": (
            "future_net_rating_vs_team"
        ),
        "selected_ridge_alpha": (
            selected_alpha
        ),
        "intercept": float(
            learned_model.intercept_
        ),
        "weights": {
            FEATURE_LABELS[feature]: float(
                learned_weights[index]
            )
            for index, feature in enumerate(
                FEATURE_COLUMNS
            )
        },
        "development_games": len(
            development_index
        ),
        "development_dates": (
            date_text(development_index)
        ),
        "blend_learning_games": len(
            blend_learning_index
        ),
        "blend_learning_dates": (
            date_text(
                blend_learning_index
            )
        ),
        "final_testing_games": len(
            final_testing_index
        ),
        "final_testing_dates": (
            date_text(
                final_testing_index
            )
        ),
        "learning_reliable_rows": len(
            learning_frame
        ),
        "learning_distinct_lineups": int(
            learning_frame[
                "regression_group"
            ].nunique()
        ),
        "learning_pipeline": (
            learning_metadata
        ),
        "final_pipeline": (
            final_metadata
        ),
        "possession_reliability_minimum": (
            FUTURE_RELIABILITY_POSSESSIONS
        ),
        "possession_weight_cap": (
            POSSESSION_WEIGHT_CAP
        ),
        "bootstrap_samples": len(
            bootstrap
        ),
        "random_seed": RANDOM_SEED,
    }

    MODEL_METADATA_PATH.write_text(
        json.dumps(
            metadata,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "\nLearned lineup-blend diagnostics"
    )
    print("=" * 78)
    print(
        "Development block: "
        f"{len(development_index):,} games "
        f"({date_text(development_index)})"
    )
    print(
        "Blend-learning block: "
        f"{len(blend_learning_index):,} games "
        f"({date_text(blend_learning_index)})"
    )
    print(
        "Final untouched block: "
        f"{len(final_testing_index):,} games "
        f"({date_text(final_testing_index)})"
    )
    print(
        "Reliable learning rows: "
        f"{len(learning_frame):,}"
    )
    print(
        "Distinct learning lineups: "
        f"{learning_frame['regression_group'].nunique():,}"
    )
    print(
        "Development-only Phase 3 Ridge alpha: "
        f"{learning_metadata['ridge_apm_alpha']:g}"
    )
    print(
        "Outer-training Phase 3 Ridge alpha: "
        f"{final_metadata['ridge_apm_alpha']:g}"
    )

    print("\nBlend Ridge cross-validation:")
    print(
        cv_results[
            [
                "alpha",
                "weighted_rmse",
                "weighted_correlation",
                "ranking_stability",
                "base_weight",
                "history_weight",
                "pair_weight",
                "selected",
            ]
        ].to_string(index=False)
    )

    print(
        "\nSelected blend Ridge alpha: "
        f"{selected_alpha:g}"
    )
    print("\nLearned normalized weights:")
    print(
        weight_summary[
            [
                "weight_name",
                "learned_weight",
                "bootstrap_ci_lower",
                "bootstrap_ci_upper",
            ]
        ].to_string(index=False)
    )

    print(
        "\nFinal untouched-test comparison:"
    )
    overall = final_metrics[
        final_metrics["scenario"].eq(
            "ALL"
        )
    ]
    print(
        overall[
            [
                "configuration",
                "lineups",
                "coverage",
                "weighted_correlation",
                "ranking_stability",
                "mean_group_ranking_stability",
            ]
        ].to_string(index=False)
    )

    learned_scenarios = final_metrics[
        final_metrics[
            "configuration"
        ].eq("learned_positive_ridge")
        & final_metrics[
            "scenario"
        ].ne("ALL")
    ]
    print(
        "\nLearned model by scenario:"
    )
    print(
        learned_scenarios[
            [
                "scenario",
                "lineups",
                "weighted_correlation",
                "ranking_stability",
                "mean_group_ranking_stability",
            ]
        ].to_string(index=False)
    )

    for output_path in [
        LEARNING_PREDICTIONS_PATH,
        FINAL_PREDICTIONS_PATH,
        CV_RESULTS_PATH,
        WEIGHTS_PATH,
        FINAL_METRICS_PATH,
        MODEL_METADATA_PATH,
    ]:
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    # Keep historical helper functions available for regression tests while
    # routing the public command through the current leakage-corrected recipe.
    from src.modeling.benchmark_lineup_optimization import main as current_benchmark
    current_benchmark()
