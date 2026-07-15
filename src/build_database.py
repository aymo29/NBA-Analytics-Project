import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_script(script_name: str) -> None:
    script_path = PROJECT_ROOT / "src" / script_name

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    print("Step 1: Downloading and cleaning NBA data...")
    run_script("extract_data.py")

    print("\nStep 2: Creating and loading the MySQL database...")
    run_script("load_mysql.py")


if __name__ == "__main__":
    main()
