"""Prepare a versioned all-team lineup release without changing the live database."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import json
import platform
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from src.config import LINEUP_MODEL_VERSION

from src.modeling.optimize_lineups import (
    build_recommendations, load_candidates, score_scenarios,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data/processed"
BENCHMARK = PROCESSED / "lineup_optimizer_benchmark"
RELEASES = PROCESSED / "lineup_model_releases"
MODEL_VERSION = LINEUP_MODEL_VERSION
TOP_N = 10
COMPONENTS = {
    "base": ("weighted_z_score", "base_score_contribution", "base_weight"),
    "history": ("historical_evidence_z", "historical_evidence_contribution", "history_weight"),
    "pair": ("pair_chemistry_z", "pair_chemistry_contribution", "pair_weight"),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_benchmark(directory=BENCHMARK):
    metadata = json.loads((directory / "metadata.json").read_text())
    summary = pd.read_csv(directory / "blend_weights.csv")
    if not isinstance(metadata, dict) or metadata.get("benchmark_version") != MODEL_VERSION:
        raise ValueError("Run the corrected version 3 all-team benchmark before preparing a release.")
    weights = metadata.get("blend_weights", {})
    if set(weights) != set(COMPONENTS):
        raise ValueError("Benchmark metadata must contain base, history, and pair weights.")
    values = np.array([weights[key] for key in COMPONENTS], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("Blend weights must be finite, nonnegative, and sum to one.")
    required = {"feature", "weight_name", "learned_weight", "bootstrap_mean", "bootstrap_std",
                "bootstrap_ci_lower", "bootstrap_ci_upper", "bootstrap_samples"}
    if required.difference(summary.columns):
        raise ValueError("The benchmark weight summary is incomplete.")
    numeric = ["learned_weight", "bootstrap_mean", "bootstrap_std", "bootstrap_ci_lower",
               "bootstrap_ci_upper", "bootstrap_samples"]
    summary[numeric] = summary[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(summary[numeric].to_numpy()).all():
        raise ValueError("The benchmark weight summary contains nonfinite values.")
    if (summary["bootstrap_std"] < 0).any() or (summary["bootstrap_samples"] <= 0).any():
        raise ValueError("Invalid bootstrap uncertainty or sample counts.")
    expected_names = {columns[2] for columns in COMPONENTS.values()}
    if len(summary) != 3 or set(summary["weight_name"]) != expected_names:
        raise ValueError("Expected exactly three distinct benchmark weight rows.")
    summary = summary.set_index("weight_name")
    for key, (feature, _, name) in COMPONENTS.items():
        row = summary.loc[name]
        if row["feature"] != feature or not np.isclose(row["learned_weight"], weights[key], atol=1e-6):
            raise ValueError("Benchmark CSV weights do not match the model metadata.")
        if not 0 <= row["bootstrap_ci_lower"] <= row["bootstrap_ci_upper"] <= 1:
            raise ValueError("A bootstrap interval is invalid.")
        # Preserve the full-precision frozen coefficients in production artifacts.
        summary.loc[name, "learned_weight"] = float(weights[key])
    summary = summary.loc[[columns[2] for columns in COMPONENTS.values()]].reset_index()
    blocks = metadata.get("blocks", {})
    if set(blocks) != {"development", "middle", "final"}:
        raise ValueError("The benchmark must record all three chronological blocks.")
    dates = {}
    for key, block in blocks.items():
        dates[key] = (pd.Timestamp(block["start"]), pd.Timestamp(block["end"]))
        if dates[key][0] > dates[key][1] or block["games"] <= 0:
            raise ValueError("Invalid benchmark dates or game counts.")
    if not dates["development"][1] < dates["middle"][0] or not dates["middle"][1] < dates["final"][0]:
        raise ValueError("Benchmark time blocks overlap.")
    return metadata, {key: float(weights[key]) for key in COMPONENTS}, summary


def reweight_scores(scored, weights):
    """Apply frozen all-team blend coefficients and rebuild all within-scenario ranks."""
    values = np.array([weights[key] for key in COMPONENTS], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("Invalid production blend weights.")
    result = scored.copy()
    for key, (feature, contribution, _) in COMPONENTS.items():
        result[contribution] = result[feature] * weights[key]
    contributions = [columns[1] for columns in COMPONENTS.values()]
    result["evidence_adjusted_score"] = result[contributions].sum(axis=1, min_count=3)
    valid_mask = result["meets_core_constraints"] & result["meets_scenario_constraints"]
    if not np.isfinite(result.loc[valid_mask, "evidence_adjusted_score"]).all():
        raise ValueError("Eligible lineups have missing or nonfinite score components.")
    result["lineup_score"] = np.nan
    result["scenario_rank"] = np.nan
    valid = result.loc[valid_mask].copy()
    group_columns = ["team_id", "scenario"]
    valid["lineup_score"] = valid.groupby(group_columns)["evidence_adjusted_score"].rank(
        method="average", pct=True
    ) * 100.0
    valid = valid.sort_values(
        group_columns + ["evidence_adjusted_score", "player_impact_projected_net_rating",
                         "mean_impact_reliability", "lineup_key"],
        ascending=[True, True, False, False, False, True],
    )
    valid["scenario_rank"] = valid.groupby(group_columns).cumcount() + 1
    result.loc[valid.index, "lineup_score"] = valid["lineup_score"]
    result.loc[valid.index, "scenario_rank"] = valid["scenario_rank"]
    result["scenario_rank"] = result["scenario_rank"].astype("Int64")
    return result


def validate_release(scores, recommendations):
    if scores.empty or recommendations.empty:
        raise ValueError("The production release cannot be empty.")
    if scores.duplicated(["team_id", "lineup_key", "scenario"]).any():
        raise ValueError("Duplicate lineup-scenario identities.")
    player_columns = [f"player_{number}_id" for number in range(1, 6)]
    if not scores[player_columns].nunique(axis=1).eq(5).all():
        raise ValueError("Each lineup must contain five distinct player IDs.")
    valid = scores["meets_core_constraints"] & scores["meets_scenario_constraints"]
    if scores.loc[~valid, ["scenario_rank", "lineup_score"]].notna().any().any():
        raise ValueError("Invalid lineups cannot have production ranks or presentation scores.")
    eligible = scores.loc[valid]
    if eligible[["scenario_rank", "lineup_score"]].isna().any().any():
        raise ValueError("Eligible lineups must have ranks and presentation scores.")
    if not eligible["lineup_score"].between(0, 100).all():
        raise ValueError("Presentation scores must be between zero and 100.")
    expected = build_recommendations(scores, top_n=TOP_N)
    identity = ["team_id", "scenario", "scenario_rank", "lineup_key"]
    if set(map(tuple, expected[identity].to_numpy())) != set(map(tuple, recommendations[identity].to_numpy())):
        raise ValueError("Recommendations do not match the top-ranked eligible lineups.")
    for _, group in eligible.groupby(["team_id", "scenario"]):
        ordered = group.sort_values("scenario_rank")
        if ordered["scenario_rank"].tolist() != list(range(1, len(ordered) + 1)):
            raise ValueError("Scenario ranks must be consecutive and unique.")
        if not ordered["evidence_adjusted_score"].is_monotonic_decreasing:
            raise ValueError("Scenario ranks disagree with the final blend score.")


def verify_snapshot(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, expected in manifest["artifact_sha256"].items():
        if Path(name).name != name or sha256(directory / name) != expected:
            raise ValueError(f"Release artifact verification failed: {name}")
    return manifest


def main():
    try:
        benchmark, weights, weight_summary = read_benchmark()
    except FileNotFoundError as error:
        raise SystemExit("Run python -m src.modeling.benchmark_lineup_optimization first.") from error
    candidates = load_candidates()
    scored = reweight_scores(score_scenarios(candidates), weights)
    recommendations = build_recommendations(scored, top_n=TOP_N)
    validate_release(scored, recommendations)
    source_paths = [
        BENCHMARK / "metadata.json", BENCHMARK / "blend_weights.csv",
        PROCESSED / "lineup_candidates.csv", PROCESSED / "lineup_candidate_evidence.csv",
        PROCESSED / "player_optimization_features.csv", PROJECT_ROOT / "data/raw/games.csv",
        Path(__file__), PROJECT_ROOT / "src/modeling/optimize_lineups.py",
        PROJECT_ROOT / "src/config.py",
        PROJECT_ROOT / "src/modeling/build_optimization_features.py",
        PROCESSED / "lineup_analysis.csv", PROCESSED / "player_impact_metrics.csv",
        PROJECT_ROOT / "data/raw/lineup_stints.csv",
        PROJECT_ROOT / "data/raw/lineup_stint_players.csv",
        PROJECT_ROOT / "data/raw/player_game_boxscores.csv",
        PROJECT_ROOT / "data/raw/shots.csv",
        PROJECT_ROOT / "data/raw/shot_expected_values.csv",
    ]
    sources = {str(path.resolve().relative_to(PROJECT_ROOT)): sha256(path) for path in source_paths}
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    identity = json.dumps({"sources": sources, "runtime": runtime}, sort_keys=True).encode()
    release_id = "lineup-v3-" + hashlib.sha256(identity).hexdigest()[:16]
    games = pd.read_csv(PROJECT_ROOT / "data/raw/games.csv")
    as_of = pd.to_datetime(games["game_date"]).max().date().isoformat()
    RELEASES.mkdir(parents=True, exist_ok=True)
    destination = RELEASES / release_id
    if destination.exists():
        manifest = verify_snapshot(destination)
        if manifest["source_sha256"] != sources:
            raise ValueError("An existing release has different source fingerprints.")
        print("Verified the existing immutable release.")
    else:
        with tempfile.TemporaryDirectory(prefix=".building-", dir=RELEASES) as temporary:
            payload = Path(temporary) / release_id
            payload.mkdir()
            scored.to_csv(payload / "lineup_scenario_scores.csv", index=False, float_format="%.10f")
            recommendations.to_csv(payload / "lineup_recommendations.csv", index=False, float_format="%.10f")
            weight_summary.to_csv(payload / "lineup_blend_learned_weights.csv", index=False, float_format="%.10f")
            (payload / "player_optimization_features.csv").write_bytes(
                (PROCESSED / "player_optimization_features.csv").read_bytes()
            )
            artifacts = {path.name: sha256(path) for path in sorted(payload.iterdir())}
            manifest = {
                "schema_version": 1, "model_name": "lineup_optimizer", "model_version": MODEL_VERSION,
                "release_id": release_id, "snapshot_as_of": as_of, "blend_weights": weights,
                "weight_learning_blocks": benchmark["blocks"], "runtime": runtime,
                "source_sha256": sources, "artifact_sha256": artifacts,
                "scored_rows": len(scored), "recommendation_rows": len(recommendations),
                "ranking_policy": "Existing scenario constraints and profiles; frozen all-team evidence blend.",
                "evaluation_policy": "Final outcomes did not select release weights or the production method.",
            }
            (payload / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            verify_snapshot(payload)
            payload.rename(destination)
    # Portable current results stay small enough for GitHub. Full release CSVs
    # remain reproducible local intermediates rather than stale public files.
    with (destination / "lineup_scenario_scores.csv").open("rb") as source:
        with (PROCESSED / "lineup_scenario_scores.csv.gz").open("wb") as target:
            with gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=6, mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
    shutil.copyfile(destination / "lineup_recommendations.csv", PROCESSED / "lineup_recommendations.csv")
    obsolete = PROCESSED / "lineup_scenario_scores.csv"
    if obsolete.exists():
        obsolete.unlink()
    pointer = {"status": "prepared", "release_id": release_id,
               "manifest": str((destination / "manifest.json").relative_to(PROJECT_ROOT))}
    temporary_pointer = RELEASES / "prepared.tmp"
    temporary_pointer.write_text(json.dumps(pointer, indent=2) + "\n")
    temporary_pointer.replace(RELEASES / "prepared.json")
    print(f"Model version: {MODEL_VERSION}")
    print(f"Release ID: {release_id}")
    print(f"Snapshot date: {as_of}")
    print("Frozen weights: " + ", ".join(f"{key}={value:.6f}" for key, value in weights.items()))
    print(f"Scored rows: {manifest['scored_rows']:,}")
    print(f"Recommendation rows: {manifest['recommendation_rows']:,}")
    print(f"Prepared release: {destination}")
    print("The release is prepared; it is ready for dashboard activation or snapshot export.")


if __name__ == "__main__":
    main()
