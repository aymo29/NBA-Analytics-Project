from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
SQL_DIR = PROJECT_ROOT / "sql"

SEASON = "2024-25"
SEASON_TYPE = "Regular Season"
TEAM_ABBREVIATIONS = ["HOU", "OKC"]

MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3000
MYSQL_USER = "aymo"
MYSQL_DATABASE = "nba_analytics"

for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)
