import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from dashboard.data_access import PROJECT_ROOT, connect_snapshot, run_query, snapshot_info


class DashboardSnapshotTests(unittest.TestCase):
    def test_version_and_benchmark_match(self):
        metadata = snapshot_info()
        self.assertEqual(metadata["model_version"], "3.0-all-teams-training-only-shots")
        for name, key in [("metadata.json", "benchmark_metadata_sha256"),
                          ("blend_weights.csv", "benchmark_weights_sha256")]:
            path = PROJECT_ROOT / "data/processed/lineup_optimizer_benchmark" / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), metadata[key])

    def test_shipped_archive_matches_manifest(self):
        directory = PROJECT_ROOT / "data/dashboard"
        manifest = json.loads((directory / "snapshot_manifest.json").read_text())
        content = gzip.decompress((directory / "nba_analytics.sqlite.gz").read_bytes())
        self.assertEqual(hashlib.sha256(content).hexdigest(), manifest["database_sha256"])

    def test_database_rejects_writes(self):
        connection = connect_snapshot()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("CREATE TABLE should_never_exist (id INTEGER)")
        finally:
            connection.close()

    def test_all_teams_and_scenarios_have_ten_valid_lineups(self):
        rows = run_query("SELECT team_abbreviation, scenario, COUNT(*) AS n "
                         "FROM vw_lineup_recommendations GROUP BY team_abbreviation, scenario")
        self.assertEqual(len(rows), 150)
        self.assertTrue(rows["n"].eq(10).all())
        frame = run_query("SELECT * FROM vw_lineup_recommendations")
        for row in frame.to_dict("records"):
            self.assertEqual(len({row[f"player_{i}_id"] for i in range(1, 6)}), 5)
            self.assertTrue(row["meets_core_constraints"])
            self.assertTrue(row["meets_scenario_constraints"])

    def test_frozen_weights_are_active(self):
        weights = run_query("SELECT learned_weight FROM lineup_blend_learned_weights")
        actual = sorted(weights["learned_weight"].tolist())
        expected = sorted(snapshot_info()["blend_weights"].values())
        for left, right in zip(actual, expected):
            self.assertAlmostEqual(left, right, places=8)

    def test_parameterized_team_and_shot_views(self):
        teams = run_query("SELECT DISTINCT t.team_id FROM teams t JOIN game_teams g ON g.team_id=t.team_id")
        self.assertEqual(len(teams), 30)
        for team_id in teams["team_id"]:
            data = run_query("SELECT * FROM vw_player_shooting WHERE team_id = %s", (int(team_id),))
            self.assertGreater(len(data), 10)
            self.assertTrue(data["field_goal_percentage"].between(0, 1).all())

    def test_complete_season_coverage(self):
        frame = run_query("SELECT team_id, COUNT(*) AS games FROM game_teams GROUP BY team_id")
        self.assertEqual(len(frame), 30)
        self.assertTrue(frame["games"].eq(82).all())
        self.assertEqual(int(run_query("SELECT COUNT(DISTINCT game_id) AS n FROM game_teams").iloc[0, 0]), 1230)

    def test_compressed_only_snapshot_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.sqlite"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE sample (value INTEGER)")
            connection.execute("INSERT INTO sample VALUES (42)")
            connection.commit()
            connection.close()
            content = path.read_bytes()
            path.with_suffix(".sqlite.gz").write_bytes(gzip.compress(content))
            manifest = path.parent / "snapshot_manifest.json"
            manifest.write_text(json.dumps({"database_sha256": hashlib.sha256(content).hexdigest()}))
            path.unlink()
            self.assertEqual(run_query("SELECT value FROM sample", path=path).iloc[0, 0], 42)
            manifest.write_text(json.dumps({"database_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "does not match"):
                connect_snapshot(path)


if __name__ == "__main__":
    unittest.main()
