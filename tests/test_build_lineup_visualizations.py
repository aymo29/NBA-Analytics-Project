from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import pandas as pd

from src.modeling import build_lineup_visualizations as visualizations


def sample_lineup_frame() -> pd.DataFrame:
    rows = []
    teams = [(10, "HOU", 4.0), (20, "OKC", 12.0)]
    for team_id, team, baseline in teams:
        for index, possessions in enumerate([40.0, 110.0, 180.0, 300.0]):
            rank = index if index > 0 else None
            raw = baseline + 16.0 - 5.0 * index
            production = baseline + 8.0 - 2.0 * index
            rows.append(
                {
                    "team_id": team_id,
                    "team": team,
                    "lineup_key": f"{team_id}-{index}",
                    "player_names": (
                        "Fred VanVleet, Dillon Brooks, Alperen Sengun, "
                        "Jabari Smith Jr., Amen Thompson"
                    ),
                    "possessions": possessions,
                    "net_rating": raw,
                    "shrunk_net_rating": production,
                    "shrunk_net_rating_ci_lower": production - 4.0,
                    "shrunk_net_rating_ci_upper": production + 4.0,
                    "player_impact_projected_net_rating": baseline + 5.0,
                    "production_rating_method": "team_shrunk_net_rating",
                    "production_rating": production,
                    "production_ranking_eligible": index > 0,
                    "production_rank_team": rank,
                }
            )
    return pd.DataFrame(rows)


class LineupVisualizationTests(unittest.TestCase):
    def test_compact_lineup_label_preserves_suffix(self):
        label = visualizations.format_lineup_label(
            "Fred VanVleet, Jabari Smith Jr., Shai Gilgeous-Alexander"
        )

        self.assertEqual(label, "VanVleet / Smith Jr. / Gilgeous-Alexander")

    def test_ranked_lineups_are_sorted_within_team(self):
        frame = visualizations.validate_lineup_analysis(sample_lineup_frame())

        ranked = visualizations.ranked_lineups(frame, "HOU")

        self.assertEqual(ranked["production_rank_team"].tolist(), [1.0, 2.0, 3.0])
        self.assertTrue((ranked["possessions"] >= 100).all())

    def test_visualization_validation_rejects_wrong_method(self):
        frame = sample_lineup_frame()
        frame["production_rating_method"] = "blended_projection"

        with self.assertRaisesRegex(ValueError, "team_shrunk_net_rating"):
            visualizations.validate_lineup_analysis(frame)

    def test_visualization_validation_rejects_reversed_interval(self):
        frame = sample_lineup_frame()
        eligible_row = frame.index[frame["production_ranking_eligible"]][0]
        frame.loc[eligible_row, "shrunk_net_rating_ci_lower"] = 20.0
        frame.loc[eligible_row, "shrunk_net_rating_ci_upper"] = 10.0

        with self.assertRaisesRegex(ValueError, "lower bound"):
            visualizations.validate_lineup_analysis(frame)

    def test_build_visualizations_writes_six_png_files(self):
        frame = sample_lineup_frame()

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            paths = visualizations.build_visualizations(
                frame,
                output_dir=output_dir,
                dpi=60,
            )

            self.assertEqual(
                [path.name for path in paths],
                list(visualizations.OUTPUT_FILENAMES),
            )
            self.assertTrue(all(path.exists() for path in paths))
            self.assertTrue(all(path.stat().st_size > 1_000 for path in paths))


if __name__ == "__main__":
    unittest.main()
