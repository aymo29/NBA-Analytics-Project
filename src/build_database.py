"""Run the complete NBA analytics production pipeline."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run(relative_path: str) -> None:
    """Run one project script and stop if it fails."""

    path = PROJECT_ROOT / relative_path

    subprocess.run(
        [sys.executable, str(path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    """Build every project dataset, model, and table."""

    print("1/10 Reference data and games")
    run("src/extract_data.py")

    print(
        "\n2/10 Box scores, "
        "play-by-play, and shots"
    )
    run(
        "src/ingestion/get_advanced_data.py"
    )

    print(
        "\n3/10 Reconstructing lineup stints"
    )
    run(
        "src/cleaning/build_lineup_stints.py"
    )

    print(
        "\n4/10 Training expected-shot model"
    )
    run(
        "src/cleaning/build_expected_shots.py"
    )

    print(
        "\n5/10 Building raw player impact"
    )
    run(
        "src/modeling/build_player_impact.py"
    )

    print(
        "\n6/10 Building player on/off impact"
    )
    run(
        "src/modeling/build_player_on_off.py"
    )

    print(
        "\n7/10 Building lineup context"
    )
    run(
        "src/modeling/build_lineup_context.py"
    )

    print(
        "\n8/10 Building ridge adjusted "
        "plus-minus"
    )
    run(
        "src/modeling/"
        "build_ridge_adjusted_plus_minus.py"
    )

    print(
        "\n9/10 Comparing player-impact metrics"
    )
    run(
        "src/modeling/compare_player_impact.py"
    )

    print(
        "\n10/10 Creating and loading MySQL"
    )
    run("src/load_mysql.py")


if __name__ == "__main__":
    main()