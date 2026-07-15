import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run(relative_path: str) -> None:
    path = PROJECT_ROOT / relative_path
    subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, check=True)


def main() -> None:
    print("1/5 Reference data and games")
    run("src/extract_data.py")

    print("\n2/5 Box scores, play-by-play, and shots")
    run("src/ingestion/get_advanced_data.py")

    print("\n3/5 Reconstructing lineup stints")
    run("src/cleaning/build_lineup_stints.py")

    print("\n4/5 Training expected-shot model")
    run("src/cleaning/build_expected_shots.py")

    print("\n5/5 Creating and loading MySQL")
    run("src/load_mysql.py")


if __name__ == "__main__":
    main()
