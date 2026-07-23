from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The schema and validation tests do not open a database connection. Stubbing
# mysql.connector keeps them runnable in environments without that package.
mysql_module = types.ModuleType("mysql")
connector_module = types.ModuleType("mysql.connector")


class DummyMySQLError(Exception):
    pass


connector_module.Error = DummyMySQLError
connector_module.connect = None
mysql_module.connector = connector_module
sys.modules.setdefault("mysql", mysql_module)
sys.modules.setdefault("mysql.connector", connector_module)

config_module = types.ModuleType("config")
config_module.MYSQL_DATABASE = "nba_analytics"
config_module.MYSQL_HOST = "127.0.0.1"
config_module.MYSQL_PORT = 3306
config_module.MYSQL_USER = "root"
config_module.PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
config_module.RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
config_module.SQL_DIR = PROJECT_ROOT / "sql"
sys.modules.setdefault("config", config_module)

SCRIPT_PATH = PROJECT_ROOT / "src" / "load_mysql.py"
SPEC = importlib.util.spec_from_file_location("load_mysql", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def valid_lineup_row() -> dict[str, object]:
    row = {column: 0 for column in MODULE.LINEUP_ANALYSIS_COLUMNS}
    row.update(
        {
            "team_id": 10,
            "team": "TST",
            "team_name": "Test Team",
            "lineup_key": "1-2-3-4-5",
            "player_names": "One, Two, Three, Four, Five",
            "games_played": 10,
            "stints_played": 20,
            "minutes": 50.0,
            "possessions": 100.0,
            "sample_size_category": "Moderate sample",
            "sample_size_usage": "More reliable",
            "qualifies_for_default_ranking": True,
            "bootstrap_ci_eligible": True,
            "lineup_player_impact": 1.0,
            "player_impact_players": 5,
            "qualified_player_impacts": 5,
            "all_player_impacts_qualified": True,
            "shrunk_net_rating": 5.0,
            "production_rating_method": "team_shrunk_net_rating",
            "production_rating": 5.0,
            "production_ranking_eligible": True,
            "production_rank_team": 1,
        }
    )
    return row


class LineupMySQLIntegrationTests(unittest.TestCase):
    def test_schema_contains_phase4_table_indexes_and_view(self):
        schema = (PROJECT_ROOT / "sql" / "create_tables.sql").read_text(
            encoding="utf-8"
        )

        self.assertIn("CREATE TABLE lineup_analysis", schema)
        self.assertIn("PRIMARY KEY (team_id, lineup_key)", schema)
        self.assertIn("idx_lineup_production_rank", schema)
        self.assertIn("CREATE OR REPLACE VIEW vw_lineup_rankings", schema)
        self.assertIn("production_ranking_eligible = TRUE", schema)

    def test_loader_column_contract_contains_all_58_columns(self):
        columns = MODULE.LINEUP_ANALYSIS_COLUMNS

        self.assertEqual(len(columns), 58)
        self.assertEqual(len(columns), len(set(columns)))
        self.assertIn("shrunk_net_rating_ci_lower", columns)
        self.assertIn("lineup_player_impact", columns)
        self.assertIn("production_rank_team", columns)

    def test_valid_production_frame_passes_loader_validation(self):
        frame = pd.DataFrame([valid_lineup_row()])

        result = MODULE.validate_lineup_analysis(frame)

        self.assertEqual(len(result), 1)
        self.assertTrue(result.loc[0, "production_ranking_eligible"])

    def test_loader_rejects_incorrect_ranking_eligibility(self):
        row = valid_lineup_row()
        row["possessions"] = 99.0
        frame = pd.DataFrame([row])

        with self.assertRaisesRegex(RuntimeError, "100-possession"):
            MODULE.validate_lineup_analysis(frame)


if __name__ == "__main__":
    unittest.main()
