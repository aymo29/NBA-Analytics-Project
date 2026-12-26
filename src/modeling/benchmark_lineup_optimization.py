"""Build a chronological, training-only Phase 5 benchmark report.

This report refits the shot model within each training block, learns a new
blend in the middle block, and freezes weights and calibration before the
final block. Existing production files and MySQL tables are not overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LINEUP_MODEL_VERSION
import sklearn

from src.cleaning.build_expected_shots import (
    ALL_FEATURES, TARGET, build_model, create_scored_shots,
)
from src.modeling.build_lineup_analysis import (
    DEFAULT_RANKING_MIN_POSSESSIONS, load_inputs,
)
from src.modeling.build_optimization_features import build_features
from src.modeling.learn_lineup_blend_weights import (
    FEATURE_COLUMNS, bootstrap_weights, build_weight_summary,
    fit_positive_ridge, normalized_coefficients, prepare_regression_frame,
    ridge_cross_validation,
)
from src.modeling.optimize_lineups import SCENARIOS, score_scenarios
from src.modeling.validate_lineup_analysis import (
    fit_training_player_impacts, load_games, split_games_chronologically,
    subset_stint_data,
)
from src.modeling.validate_lineup_optimization import (
    build_future_lineups, build_training_candidates,
    build_training_impact_metrics, load_training_feature_inputs,
    weighted_correlation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/lineup_optimizer_benchmark"
KEYS = ["team_id", "lineup_key", "scenario"]
METHODS = {
    "raw_history": "Raw historical net rating",
    "shrunk_history": "Team-shrunk historical net rating",
    "phase4_production": "Phase 4 production (100+ training possessions)",
    "sum_ridge_apm": "Sum of team-specific ridge APM",
    "base_scenario": "Base scenario score",
    "learned_blend": "Training-only learned evidence blend",
}
TARGET_COLUMN = "future_net_rating_vs_team"
MIN_FUTURE_POSSESSIONS = 25.0
TOP_N = 5


def training_shot_values(shots, training_ids):
    """Fit and score using training-game shots only."""
    frame = shots.copy()
    frame["game_id"] = frame["game_id"].astype(str).str.zfill(10)
    allowed = {str(game_id).zfill(10) for game_id in training_ids}
    frame = frame[frame["game_id"].isin(allowed)].copy()
    if frame.empty or frame[TARGET].nunique() != 2:
        raise ValueError("Training shots must contain both made and missed shots.")
    model = build_model()
    model.fit(frame[ALL_FEATURES], frame[TARGET].astype(int))
    probabilities = model.predict_proba(frame[ALL_FEATURES])[:, 1]
    return create_scored_shots(frame, probabilities)


def build_block(training_ids, evaluation_ids, stints, memberships,
                players, teams, games):
    """Build component scores from the past and outcomes from a later block."""
    if training_ids & evaluation_ids:
        raise ValueError("Training and evaluation games overlap.")
    training, training_members = subset_stint_data(
        stints, memberships, training_ids
    )
    future, future_members = subset_stint_data(
        stints, memberships, evaluation_ids
    )
    training_games = games[games["game_id"].isin(training_ids)].copy()
    impacts, ridge_alpha, _ = fit_training_player_impacts(
        training, training_members, training_games, players, teams
    )
    impact_metrics = build_training_impact_metrics(
        training, training_members, impacts
    )
    inputs = load_training_feature_inputs(
        training_ids, players, teams, impact_metrics
    )
    # Replace the full-season production predictions before feature building.
    inputs["shot_expected_values"] = training_shot_values(
        inputs["shots"], training_ids
    )
    features = build_features(inputs=inputs)
    candidates = build_training_candidates(
        features, training, training_members, players, teams
    )
    scores = score_scenarios(
        candidates[candidates["meets_core_constraints"]].copy()
    )
    outcomes = build_future_lineups(future, future_members, players, teams)
    metadata = {
        "training_games": len(training_ids),
        "evaluation_games": len(evaluation_ids),
        "training_shots": len(inputs["shot_expected_values"]),
        "training_players": len(features),
        "scored_lineup_scenario_rows": len(scores),
        "ridge_alpha": float(ridge_alpha),
    }
    return scores, outcomes, metadata


def add_methods(scores, weights):
    """Create six ranking signals; enforce existing hard constraints."""
    result = scores.copy()
    result["raw_history"] = (
        result["historical_net_rating"] - result["team_net_rating"]
    )
    result["shrunk_history"] = result["historical_production_rating_vs_team"]
    result["phase4_production"] = result["shrunk_history"].where(
        result["historical_possessions"] >= DEFAULT_RANKING_MIN_POSSESSIONS
    )
    result["sum_ridge_apm"] = result["lineup_ridge_apm"]
    result["base_scenario"] = result["weighted_z_score"]
    result["learned_blend"] = (
        result[FEATURE_COLUMNS].to_numpy(dtype=float) @ np.asarray(weights)
    )
    valid = result["meets_core_constraints"] & result["meets_scenario_constraints"]
    for method in METHODS:
        result[method] = pd.to_numeric(result[method], errors="coerce").where(valid)
        result[method] = result[method].replace([np.inf, -np.inf], np.nan)
    if result.duplicated(KEYS).any():
        raise ValueError("Duplicate lineup-scenario score identities.")
    return result


def attach_outcomes(scores, outcomes, columns):
    future = pd.concat(
        [outcomes.assign(scenario=scenario) for scenario in SCENARIOS],
        ignore_index=True,
    )
    return future.merge(
        scores[KEYS + list(columns)], on=KEYS, how="left", validate="one_to_one"
    )


def balanced_weights(frame, cap=None):
    """Avoid giving one lineup extra total weight for appearing in more scenarios."""
    count = frame.groupby(["team_id", "lineup_key"])["scenario"].transform("count")
    possessions = frame["future_possessions"].astype(float)
    if cap is not None:
        possessions = possessions.clip(upper=cap)
    return possessions / count


def fit_calibrations(learning):
    """Map every method to rating units using only middle-block outcomes.

    Nonnegative affine slopes preserve score direction. A zero slope is an
    explicitly recorded constant fallback; ranking still uses the original score.
    """
    rows = []
    for method in METHODS:
        sample = learning[
            learning["future_possessions"].ge(MIN_FUTURE_POSSESSIONS)
        ].dropna(subset=[method, TARGET_COLUMN]).copy()
        record = {"method": method, "rows": len(sample),
                  "distinct_lineups": len(sample[["team_id", "lineup_key"]].drop_duplicates())}
        if sample.empty:
            rows.append({**record, "slope": np.nan, "intercept": np.nan,
                         "status": "unavailable"})
            continue
        x = sample[method].to_numpy(dtype=float)
        y = sample[TARGET_COLUMN].to_numpy(dtype=float)
        w = balanced_weights(sample, cap=250.0).to_numpy()
        mean_x, mean_y = np.average(x, weights=w), np.average(y, weights=w)
        variance = np.average((x - mean_x) ** 2, weights=w)
        slope = max(0.0, np.average((x - mean_x) * (y - mean_y), weights=w)
                    / variance) if variance > 1e-12 else 0.0
        rows.append({**record, "slope": float(slope),
                     "intercept": float(mean_y - slope * mean_x),
                     "status": "affine" if slope > 0 else "constant_fallback"})
    return pd.DataFrame(rows)


def evaluate_metrics(predictions, calibrations):
    """Report method-specific coverage and a fair shared-sample comparison."""
    frame = predictions.copy()
    models = calibrations.set_index("method")
    for method in METHODS:
        frame[f"{method}_prediction"] = (
            models.loc[method, "intercept"] + models.loc[method, "slope"] * frame[method]
        )
    groupings = [("ALL", "ALL", frame)]
    groupings += [(team, "ALL", group) for team, group in frame.groupby("team_abbreviation")]
    groupings += [("ALL", scenario, group) for scenario, group in frame.groupby("scenario")]
    groupings += [(team, scenario, group) for (team, scenario), group
                  in frame.groupby(["team_abbreviation", "scenario"])]
    rows = []
    predicted_columns = [f"{method}_prediction" for method in METHODS]
    for team, scenario, group in groupings:
        reliable = group[group["future_possessions"].ge(MIN_FUTURE_POSSESSIONS)]
        reliable = reliable.dropna(subset=[TARGET_COLUMN])
        common = reliable.dropna(subset=list(METHODS) + predicted_columns)
        for scope, pool in [("method_available", reliable), ("common_sample", common)]:
            for method in METHODS:
                sample = pool.dropna(subset=[method, f"{method}_prediction"])
                row = {"team_abbreviation": team, "scenario": scenario,
                       "evaluation_scope": scope, "method": method,
                       "lineup_scenario_rows": len(sample),
                       "distinct_lineups": len(sample[["team_id", "lineup_key"]].drop_duplicates()),
                       "coverage": len(sample) / len(reliable) if len(reliable) else 0.0}
                row.update({name: np.nan for name in [
                    "mae", "rmse", "weighted_mae", "weighted_rmse",
                    "score_correlation", "weighted_score_correlation", "rank_correlation",
                ]})
                if not sample.empty:
                    score = sample[method].to_numpy(dtype=float)
                    actual = sample[TARGET_COLUMN].to_numpy(dtype=float)
                    errors = sample[f"{method}_prediction"].to_numpy(dtype=float) - actual
                    w = balanced_weights(sample).to_numpy()
                    row.update({"mae": np.mean(np.abs(errors)),
                                "rmse": np.sqrt(np.mean(errors ** 2)),
                                "weighted_mae": np.average(np.abs(errors), weights=w),
                                "weighted_rmse": np.sqrt(np.average(errors ** 2, weights=w))})
                    if len(sample) >= 2 and np.std(score) > 0 and np.std(actual) > 0:
                        row.update({
                            "score_correlation": np.corrcoef(score, actual)[0, 1],
                            "weighted_score_correlation": weighted_correlation(score, actual, w),
                            "rank_correlation": pd.Series(score).rank().corr(pd.Series(actual).rank()),
                        })
                rows.append(row)
    return pd.DataFrame(rows)


def select_top_five(scores):
    selections = []
    for method in METHODS:
        eligible = scores.dropna(subset=[method]).sort_values(
            ["team_abbreviation", "scenario", method, "lineup_key"],
            ascending=[True, True, False, True],
        )
        top = eligible.groupby(["team_abbreviation", "scenario"]).head(TOP_N).copy()
        top["recommendation_rank"] = top.groupby(["team_abbreviation", "scenario"]).cumcount() + 1
        top["method"] = method
        top["ranking_score"] = top[method]
        selections.append(top[[
            "team_id", "team_abbreviation", "scenario", "method", "recommendation_rank",
            "lineup_key", "player_names", "ranking_score", "historical_possessions",
        ]])
    return pd.concat(selections, ignore_index=True)


def evaluate_top_five(selections, outcomes):
    observed = selections.merge(
        outcomes[["team_id", "lineup_key", "future_possessions",
                  "future_net_rating", TARGET_COLUMN]],
        on=["team_id", "lineup_key"], how="left", validate="many_to_one",
    )
    rows = []
    for (team, scenario, method), group in observed.groupby(
        ["team_abbreviation", "scenario", "method"]
    ):
        appeared = group[group["future_possessions"].gt(0)].dropna(subset=[TARGET_COLUMN])
        rows.append({
            "team_abbreviation": team, "scenario": scenario, "method": method,
            "recommendations": len(group), "future_appearances": len(appeared),
            "future_coverage": len(appeared) / len(group),
            "reliable_future_appearances": int(appeared["future_possessions"].ge(25).sum()),
            "future_possessions": appeared["future_possessions"].sum(),
            "weighted_future_net_rating": np.average(
                appeared["future_net_rating"], weights=appeared["future_possessions"]
            ) if len(appeared) else np.nan,
            "weighted_future_net_vs_team": np.average(
                appeared[TARGET_COLUMN], weights=appeared["future_possessions"]
            ) if len(appeared) else np.nan,
        })
    return pd.DataFrame(rows), observed


def snapshot_stability(earlier, later):
    rows = []
    keys = ["team_abbreviation", "scenario", "method"]
    groups = pd.concat([earlier[keys], later[keys]]).drop_duplicates()
    for team, scenario, method in groups.itertuples(index=False, name=None):
        def selected(frame):
            return frame[frame["team_abbreviation"].eq(team)
                         & frame["scenario"].eq(scenario) & frame["method"].eq(method)]
        old = selected(earlier).sort_values("recommendation_rank")
        new = selected(later).sort_values("recommendation_rank")
        a, b = set(old["lineup_key"]), set(new["lineup_key"])
        rows.append({
            "team_abbreviation": team, "scenario": scenario, "method": method,
            "earlier_top_count": len(a), "later_top_count": len(b),
            "shared_lineups": len(a & b),
            "retained_fraction": len(a & b) / len(a) if a else np.nan,
            "jaccard_overlap": len(a & b) / len(a | b) if a | b else np.nan,
            "top_one_matches": bool(old.iloc[0]["lineup_key"] == new.iloc[0]["lineup_key"])
            if len(old) and len(new) else None,
        })
    return pd.DataFrame(rows)


def write_report(directory, metrics, metadata):
    overall = metrics[metrics["team_abbreviation"].eq("ALL") & metrics["scenario"].eq("ALL")]
    lines = ["# All-team training-only optimizer benchmark", "",
             "This release covers all 30 teams in the 2024–25 regular season.",
             "Earlier two-team benchmark results are preserved separately as legacy studies.", "",
             "## Evaluation rules", "",
             "- Shot models are fitted separately on each training block, never on the final block.",
             "- The blend is learned in the middle block and frozen before final evaluation.",
             "- Every method receives a nonnegative affine calibration fitted only in the middle block.",
             "- MAE/RMSE use calibrated predictions in net-rating points relative to the team baseline.",
             "- Correlations and recommendations use each method's original ranking signal.",
             "- A zero calibration slope is a recorded constant fallback, not a reversed ranking.",
             "- Common-sample results compare all methods on identical final observations.",
             "- Possession weights are divided across repeated lineup-scenario rows for the same lineup.",
             "- Phase 4 production uses the shrunk estimate only for 100+ training possessions.",
             "- Historical baselines abstain on unobserved lineups; coverage is reported explicitly.",
             "- The final block has been inspected before; this is a chronological re-evaluation, not a newly unseen test.",
             "- No final outcome selects blend weights, calibration parameters, or methods.", "",
             "## Overall results", ""]
    for scope in ["common_sample", "method_available"]:
        lines += [f"### {scope}", "",
                  "| Method | Rows | Distinct lineups | Coverage | Weighted MAE | Weighted RMSE | Weighted score correlation |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in overall[overall["evaluation_scope"].eq(scope)].itertuples(index=False):
            lines.append(f"| {METHODS[row.method]} | {row.lineup_scenario_rows} | "
                         f"{row.distinct_lineups} | {row.coverage:.1%} | {row.weighted_mae:.4f} | "
                         f"{row.weighted_rmse:.4f} | {row.weighted_score_correlation:.4f} |")
        lines.append("")
    lines += ["## Top-five interpretation", "",
              "Top-five performance is evaluated only on the final block. Unplayed recommendations",
              "have unknown performance, not zero performance. No causal benefit is established.", "",
              "Snapshot stability compares the 60% and 80% input snapshots with the same frozen",
              "blend. It is a retrospective sensitivity diagnostic, not a second prospective test.",
              "Retention uses the earlier list size when fewer than five candidates are available.", "",
              "## Reproducibility", "", "```json", json.dumps(metadata, indent=2), "```", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    stints, memberships, players, teams = load_inputs()
    games = load_games()
    first80, final = split_games_chronologically(games, train_fraction=0.80)
    development, middle = split_games_chronologically(first80, train_fraction=0.75)
    ids = [set(frame["game_id"]) for frame in [development, middle, final]]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Chronological blocks overlap.")

    print("Building middle-block features with a training-only shot model...", flush=True)
    early_scores, middle_outcomes, early_metadata = build_block(
        ids[0], ids[1], stints, memberships, players, teams, games
    )
    middle_predictions = attach_outcomes(early_scores, middle_outcomes, FEATURE_COLUMNS)
    learning = prepare_regression_frame(middle_predictions)
    alpha, cv_results = ridge_cross_validation(learning)
    blend = fit_positive_ridge(learning, alpha)
    weights = normalized_coefficients(blend.coef_)
    weight_summary = build_weight_summary(weights, bootstrap_weights(learning, alpha))
    early_scores = add_methods(early_scores, weights)
    calibration_data = attach_outcomes(early_scores, middle_outcomes, METHODS)
    calibrations = fit_calibrations(calibration_data)

    print("Weights and calibrations frozen. Building the final reporting block...", flush=True)
    late_scores, final_outcomes, late_metadata = build_block(
        ids[0] | ids[1], ids[2], stints, memberships, players, teams, games
    )
    late_scores = add_methods(late_scores, weights)
    final_predictions = attach_outcomes(late_scores, final_outcomes, METHODS)
    metrics = evaluate_metrics(final_predictions, calibrations)
    earlier_top = select_top_five(early_scores)
    later_top = select_top_five(late_scores)
    top_metrics, selections = evaluate_top_five(later_top, final_outcomes)
    stability = snapshot_stability(earlier_top, later_top)
    metadata = {
        "benchmark_version": LINEUP_MODEL_VERSION,
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "target": TARGET_COLUMN, "minimum_future_possessions": 25,
        "selected_blend_alpha": float(alpha),
        "blend_weights": dict(zip(["base", "history", "pair"], weights.tolist())),
        "blocks": {label: {"games": len(frame),
                           "start": frame["game_date"].min().date().isoformat(),
                           "end": frame["game_date"].max().date().isoformat()}
                   for label, frame in [("development", development), ("middle", middle), ("final", final)]},
        "middle_pipeline": early_metadata, "final_pipeline": late_metadata,
        "calibration": "nonnegative affine; middle block only; all methods",
        "legacy_production_files_modified": False,
        "teams": sorted(teams.loc[teams["team_id"].isin(stints["team_id"]), "abbreviation"].tolist()),
    }
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {
        "metrics.csv": metrics, "calibrations.csv": calibrations,
        "top5_metrics.csv": top_metrics, "top5_selections.csv": selections,
        "top5_stability.csv": stability, "blend_weights.csv": weight_summary,
        "blend_cv.csv": cv_results, "final_predictions.csv": final_predictions,
    }
    for name, frame in outputs.items():
        frame.to_csv(directory / name, index=False, float_format="%.8f")
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_report(directory, metrics, metadata)
    overall = metrics[metrics["team_abbreviation"].eq("ALL") & metrics["scenario"].eq("ALL")
                      & metrics["evaluation_scope"].eq("common_sample")]
    print(overall[["method", "lineup_scenario_rows", "distinct_lineups", "weighted_mae",
                   "weighted_rmse", "weighted_score_correlation"]].to_string(index=False))
    print(f"\nSaved benchmark files to {directory}")


if __name__ == "__main__":
    main()
