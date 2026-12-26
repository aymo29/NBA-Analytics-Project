"""Refresh, validate, and prepare all-team data for an atomic Git publication.

The working dashboard is never used as a staging area. A failed ingestion,
model build, or test leaves the published snapshot intact. GitHub Actions
commits the prepared files only after this command succeeds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from src.ingestion.refresh_season import refresh_season

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
ACTIVE_PROCESSED = [
    "ridge_adjusted_plus_minus.csv", "player_impact_metrics.csv", "lineup_analysis.csv",
    "player_optimization_features.csv", "lineup_candidates.csv", "teammate_pair_metrics.csv",
    "teammate_pair_evidence.csv", "lineup_candidate_evidence.csv",
    "season_quality_report.json", "lineup_recommendations.csv", "lineup_scenario_scores.csv.gz",
    "ridge_adjusted_plus_minus.png", "player_impact_comparison.png",
    "top_lineup_net_ratings.png", "teammate_pair_impact.png",
]
BUILD_STEPS = [
    "src.cleaning.build_lineup_stints", "src.cleaning.build_expected_shots",
    "src.modeling.build_ridge_adjusted_plus_minus", "src.modeling.compare_player_impact",
    "src.modeling.build_lineup_context", "src.modeling.build_lineup_analysis",
    "src.modeling.build_optimization_features", "src.modeling.build_lineup_candidates",
    "src.modeling.build_lineup_evidence", "src.modeling.benchmark_lineup_optimization",
    "src.modeling.build_lineup_release", "src.export_dashboard_snapshot",
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_fingerprint(raw, source_root=ROOT):
    files = {"data/raw/" + path.name: sha256(path) for path in sorted(Path(raw).glob("*.csv"))}
    for path in sorted((source_root / "src").rglob("*.py")):
        files[str(path.relative_to(source_root))] = sha256(path)
    dependencies = source_root / "requirements-pipeline.txt"
    if dependencies.is_file():
        files[dependencies.name] = sha256(dependencies)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def run_module(module, directory):
    LOGGER.info("Running %s", module)
    environment = os.environ.copy()
    environment.update({"MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
                        "NUMEXPR_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
    subprocess.run([sys.executable, "-m", module], cwd=directory, env=environment, check=True)


def validate_snapshot(directory):
    # Runs against the staging directory, including its versioned benchmark.
    environment = os.environ.copy()
    environment.update({"MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                   cwd=directory, env=environment, check=True)


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".refresh-tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def publish_prepared(staging, target=ROOT):
    """Copy only verified data outputs; publishing the Git commit is separate."""
    paths = list((staging / "data/raw").glob("*.csv"))
    paths.append(staging / "data/raw/ingestion_manifest.json")
    paths += [staging / "data/processed" / name for name in ACTIVE_PROCESSED]
    paths += [path for path in (staging / "data/processed/lineup_optimizer_benchmark").iterdir() if path.is_file()]
    paths += [staging / "data/dashboard" / name for name in
              ["nba_analytics.sqlite.gz", "model_manifest.json", "snapshot_manifest.json", "refresh_status.json"]]
    releases = staging / "data/processed/lineup_model_releases"
    pointer = json.loads((releases / "prepared.json").read_text())
    release = (releases / pointer["release_id"]).resolve()
    if not release.is_relative_to(releases.resolve()):
        raise ValueError("Prepared release must stay within its release directory")
    from src.modeling.build_lineup_release import verify_snapshot
    verify_snapshot(release)
    # Reject GitHub's per-file limit before modifying any prepared public file.
    oversized = [str(path.relative_to(staging)) for path in paths if path.stat().st_size >= 100 * 1024 * 1024]
    if oversized:
        raise ValueError("Data artifacts exceed GitHub's per-file limit: " + ", ".join(oversized))
    for path in paths:
        atomic_copy(path, target / path.relative_to(staging))
    shutil.copytree(release, target / "data/processed/lineup_model_releases" / release.name, dirs_exist_ok=True)
    atomic_copy(releases / "prepared.json", target / "data/processed/lineup_model_releases/prepared.json")
    obsolete = target / "data/processed/lineup_scenario_scores.csv"
    if obsolete.exists():
        obsolete.unlink()
    # An unpacked old local database must never shadow the new committed archive.
    unpacked = target / "data/dashboard/nba_analytics.sqlite"
    if unpacked.exists():
        unpacked.unlink()
    return paths


def refresh(force=False, workers=8, build_only=False):
    staging_parent = ROOT / "data/staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="refresh-", dir=staging_parent) as temporary:
        staging = Path(temporary)
        for name in ["src", "tests", "dashboard", "sql"]:
            shutil.copytree(ROOT / name, staging / name, ignore=shutil.ignore_patterns("__pycache__"))
        (staging / ".streamlit").mkdir()
        shutil.copyfile(ROOT / ".streamlit/config.toml", staging / ".streamlit/config.toml")
        shutil.copytree(ROOT / "data/processed", staging / "data/processed",
                        ignore=shutil.ignore_patterns("lineup_model_releases", "*.joblib", "*.png", "__pycache__"))
        if build_only:
            shutil.copytree(ROOT / "data/raw", staging / "data/raw")
            raw_manifest = staging / "data/raw/ingestion_manifest.json"
            if not raw_manifest.is_file():
                raise ValueError("--build-only requires an already validated all-team import")
            fingerprint_source = {path.name for path in (staging / "data/raw").glob("*.csv")}
            for name in ["lineup_stints.csv", "lineup_stint_players.csv", "shot_expected_values.csv"]:
                fingerprint_source.discard(name)
            # Derived inputs must not affect the decision to refresh source data.
            with tempfile.TemporaryDirectory(dir=staging) as raw_inputs:
                for name in fingerprint_source:
                    shutil.copyfile(staging / "data/raw" / name, Path(raw_inputs) / name)
                fingerprint = input_fingerprint(raw_inputs)
        else:
            refresh_season(staging / "data/raw", ROOT / "data/cache/2024-25", workers, force)
            fingerprint = input_fingerprint(staging / "data/raw")
        previous_path = ROOT / "data/dashboard/model_manifest.json"
        previous = json.loads(previous_path.read_text()) if previous_path.is_file() else {}
        now = datetime.now(timezone.utc).isoformat()
        # Offline rebuilds retain the last actual source-download timestamp.
        checked_at = (json.loads((staging / "data/raw/ingestion_manifest.json").read_text())["refreshed_at_utc"]
                      if build_only else now)
        refresh_mode = "local_rebuild" if build_only else "official_source_refresh"
        if previous.get("refresh_input_sha256") == fingerprint:
            status = {"status": "success", "checked_at_utc": checked_at, "prepared_at_utc": now, "refresh_mode": refresh_mode, "source_changed": False,
                      "season": "2024-25", "teams": 30, "games": 1230,
                      "release_id": previous["release_id"]}
            path = ROOT / "data/dashboard/refresh_status.json"
            path.write_text(json.dumps(status, indent=2) + "\n")
            LOGGER.info("Official source data and model recipe are unchanged; the existing release remains current")
            return status
        for module in BUILD_STEPS:
            run_module(module, staging)
        validate_snapshot(staging)
        model_path = staging / "data/dashboard/model_manifest.json"
        model = json.loads(model_path.read_text())
        model["refresh_input_sha256"] = fingerprint
        model_path.write_text(json.dumps(model, indent=2) + "\n")
        status = {"status": "success", "checked_at_utc": checked_at, "prepared_at_utc": now, "refresh_mode": refresh_mode, "source_changed": True,
                  "season": "2024-25", "teams": 30, "games": 1230, "release_id": model["release_id"]}
        (staging / "data/dashboard/refresh_status.json").write_text(json.dumps(status, indent=2) + "\n")
        paths = publish_prepared(staging)
        LOGGER.info("Prepared %s verified data files for atomic Git publication", len(paths))
        return status


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Refresh every historical game feed to detect corrections")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--build-only", action="store_true", help="Rebuild from an existing validated 30-team raw import")
    arguments = parser.parse_args()
    refresh(arguments.force, arguments.workers, arguments.build_only)


if __name__ == "__main__":
    main()
