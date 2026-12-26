"""Build the read-only dashboard database from a verified all-team release."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd

from src.modeling.build_lineup_release import (
    PROJECT_ROOT, RELEASES, sha256, verify_snapshot,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT = PROJECT_ROOT / "data/dashboard/nba_analytics.sqlite"
SCORE_COLUMNS = [
    "team_id", "team_abbreviation", "lineup_key", "scenario", "player_names",
    *[f"player_{number}_id" for number in range(1, 6)],
    "meets_core_constraints", "meets_scenario_constraints", "scenario_rank", "lineup_score",
    "historical_possessions", "historical_confidence", "pair_chemistry_score",
    "evidence_adjusted_score", "projected_offense_score", "projected_defense_score",
    "spacing_score", "turnover_risk_score", "historically_observed",
    "base_score_contribution", "historical_evidence_contribution", "pair_chemistry_contribution",
    "mean_impact_reliability", "player_impact_projected_net_rating",
]


def read_csv(path, usecols=None):
    columns = pd.read_csv(path, nrows=0).columns
    frame = pd.read_csv(path, usecols=usecols, dtype={"game_id": str} if "game_id" in columns else None)
    if "game_id" in frame:
        frame["game_id"] = frame["game_id"].str.zfill(10)
    return frame


def build_snapshot(output=DEFAULT_OUTPUT):
    prepared = json.loads((RELEASES / "prepared.json").read_text())
    manifest_path = (PROJECT_ROOT / prepared["manifest"]).resolve()
    if not manifest_path.is_relative_to(RELEASES.resolve()):
        raise ValueError("The prepared release points outside the release directory.")
    manifest = verify_snapshot(manifest_path.parent)
    if prepared["release_id"] != manifest["release_id"]:
        raise ValueError("The prepared release ID and manifest disagree.")
    release = manifest_path.parent
    benchmark = PROJECT_ROOT / "data/processed/lineup_optimizer_benchmark"
    for name in ["metadata.json", "blend_weights.csv"]:
        relative = f"data/processed/lineup_optimizer_benchmark/{name}"
        if sha256(benchmark / name) != manifest["source_sha256"][relative]:
            raise ValueError("Benchmark files changed after release preparation; rebuild the release.")
    tables = {}
    for name in ["teams", "players", "game_teams", "shots", "shot_expected_values",
                 "lineup_stints", "lineup_stint_players"]:
        tables[name] = read_csv(PROJECT_ROOT / f"data/raw/{name}.csv")
    for name in ["lineup_analysis", "player_impact_metrics"]:
        tables[name] = read_csv(PROJECT_ROOT / f"data/processed/{name}.csv")
    for name in ["player_optimization_features", "lineup_blend_learned_weights"]:
        tables[name] = read_csv(release / f"{name}.csv")
    for name in ["lineup_scenario_scores", "lineup_recommendations"]:
        tables[name] = read_csv(release / f"{name}.csv", usecols=SCORE_COLUMNS)
    tables["lineup_benchmark_metrics"] = read_csv(benchmark / "metrics.csv")
    raw = tables["lineup_analysis"].rename(
        columns={"player_names": "lineup_players", "stints_played": "stints"}
    )
    tables["vw_lineup_performance"] = raw[[
        "team_id", "lineup_key", "lineup_players", "stints", "minutes", "possessions",
        "points_for", "points_against", "offensive_rating", "defensive_rating", "net_rating",
        "expected_offensive_rating",
    ]]
    ingestion_path = PROJECT_ROOT / "data/raw/ingestion_manifest.json"
    ingestion = json.loads(ingestion_path.read_text()) if ingestion_path.is_file() else {}
    quality = json.loads((PROJECT_ROOT / "data/processed/season_quality_report.json").read_text())
    if quality.get("status") != "passed":
        raise ValueError("The complete-season data quality checks must pass before exporting the dashboard")
    metadata = {
        "snapshot_schema": 1, "model_version": manifest["model_version"],
        "release_id": manifest["release_id"], "snapshot_as_of": manifest["snapshot_as_of"],
        "blend_weights": manifest["blend_weights"],
        "benchmark_metadata_sha256": sha256(benchmark / "metadata.json"),
        "benchmark_weights_sha256": sha256(benchmark / "blend_weights.csv"),
        "tables": {name: len(frame) for name, frame in tables.items()},
        "teams_covered": sorted(tables["game_teams"]["team_id"].unique().astype(int).tolist()),
        "data_refreshed_at_utc": ingestion.get("refreshed_at_utc"),
        "source": ingestion.get("source", "Official NBA data feeds"),
        "data_quality": quality,
    }
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=output.parent) as temporary:
        temporary_db = Path(temporary) / "nba_analytics.sqlite"
        connection = sqlite3.connect(temporary_db)
        try:
            for name, frame in tables.items():
                frame.to_sql(name, connection, index=False)
                LOGGER.info("Loaded %s: %s rows", name, len(frame))
            pd.DataFrame([{"metadata_json": json.dumps(metadata, sort_keys=True)}]).to_sql(
                "dashboard_metadata", connection, index=False
            )
            connection.executescript("""
                CREATE VIEW vw_player_impact AS SELECT * FROM player_impact_metrics;
                CREATE VIEW vw_lineup_rankings AS
                SELECT team_id, team AS team_abbreviation, production_rank_team,
                       lineup_key, player_names, games_played, stints_played,
                       minutes, possessions, points_for, points_against,
                       offensive_rating, defensive_rating, net_rating AS raw_net_rating,
                       expected_offensive_rating, production_rating_method, production_rating,
                       production_rating_vs_team,
                       shrunk_net_rating_ci_lower AS production_ci_lower,
                       shrunk_net_rating_ci_upper AS production_ci_upper,
                       lineup_player_impact, player_impact_projected_net_rating,
                       projected_lineup_rating, sample_size_category
                FROM lineup_analysis WHERE production_ranking_eligible = 1;
                CREATE VIEW vw_available_optimization_players AS
                SELECT * FROM player_optimization_features
                WHERE is_eligible_for_optimization = 1 AND is_available = 1;
                CREATE VIEW vw_lineup_recommendations AS SELECT * FROM lineup_recommendations;
                CREATE VIEW vw_player_shooting AS
                SELECT s.player_id, p.full_name, s.team_id, COUNT(*) AS shot_attempts,
                       SUM(s.shot_made) AS shots_made,
                       AVG(s.shot_made) AS field_goal_percentage,
                       AVG(s.points_value * s.shot_made) AS actual_points_per_shot,
                       AVG(x.expected_make_probability) AS expected_field_goal_percentage,
                       AVG(x.expected_points) AS expected_points_per_shot,
                       AVG(s.shot_made - x.expected_make_probability) AS shooting_over_expected
                FROM shots s JOIN players p ON p.player_id = s.player_id
                LEFT JOIN shot_expected_values x
                  ON x.game_id = s.game_id AND x.event_number = s.event_number
                GROUP BY s.player_id, p.full_name, s.team_id;
                CREATE INDEX idx_players_id ON players(player_id);
                CREATE INDEX idx_shots_team_player ON shots(team_id, player_id);
                CREATE INDEX idx_expected_shots ON shot_expected_values(game_id, event_number);
                CREATE INDEX idx_stint_membership ON lineup_stint_players(team_id, stint_id, player_id);
                CREATE INDEX idx_stints_team_game ON lineup_stints(team_id, game_id, stint_id);
                CREATE INDEX idx_members_player ON lineup_stint_players(team_id, player_id, stint_id);
                CREATE INDEX idx_game_teams ON game_teams(team_id, game_id);
                CREATE INDEX idx_scenario_lookup ON lineup_scenario_scores(team_id, scenario, scenario_rank);
            """)
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("The dashboard snapshot failed SQLite integrity checks.")
            recommendations = tables["lineup_recommendations"]
            counts = recommendations.groupby(["team_id", "scenario"]).size()
            if len(metadata["teams_covered"]) != 30 or len(counts) != 150 or not counts.eq(10).all():
                raise ValueError("The public snapshot must cover 30 teams and ten lineups for all five scenarios.")
            connection.commit()
        finally:
            connection.close()
        temporary_db.replace(output)
    (output.parent / "snapshot_manifest.json").write_text(
        json.dumps({**metadata, "database_sha256": sha256(output)}, indent=2) + "\n"
    )
    output.with_suffix(".sqlite.gz").write_bytes(gzip.compress(output.read_bytes(), compresslevel=6, mtime=0))
    (output.parent / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    LOGGER.info("Public snapshot ready: %s (%s bytes)", output, output.stat().st_size)
    return output


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build_snapshot(parser.parse_args().output)


if __name__ == "__main__":
    main()
