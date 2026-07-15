from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DATA_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATABASE_DIR = PROJECT_ROOT / "database"

SEASON = "2024-25"
SEASON_TYPE = "Regular Season"

TEAM_ABBREVIATIONS = ["HOU", "OKC"]

for directory in [
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    DATABASE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
