from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import pandas as pd

from src.modeling import (
    build_optimization_visualizations as visualizations,
)


def sample_recommendations() -> pd.DataFrame:
    team_players = {
        "HOU": [
            "Fred VanVleet",
            "Aaron Holiday",
            "Alperen Sengun",
            "Tari Eason",
            "Amen Thompson",
            "Dillon Brooks",
        ],
        "OKC": [
            "Shai Gilgeous-Alexander",
            "Kenrich Williams",
            "Luguentz Dort",
            "Isaiah Joe",
            "Jaylin Williams",
            "Alex Caruso",
        ],
    }
    rows = []

    for team_index, (
        team,
        players,
    ) in enumerate(team_players.items()):
        for scenario_index, scenario in enumerate(
            visualizations.SCENARIO_ORDER
        ):
            for rank in (1, 2):
                offset = (
                    scenario_index + rank - 1
                ) % len(players)
                lineup = [
                    players[
                        (offset + player_index)
                        % len(players)
                    ]
                    for player_index in range(5)
                ]
                rows.append(
                    {
                        "team_abbreviation": team,
                        "scenario": scenario,
                        "scenario_rank": rank,
                        "lineup_key": (
                            f"{team_index}-"
                            f"{scenario_index}-{rank}"
                        ),
                        "player_names": ", ".join(
                            lineup
                        ),
                        "lineup_size": 5,
                        "lineup_score": (
                            101.0 - rank
                        ),
                        "projected_offense_score": (
                            58.0
                            + 2.0 * scenario_index
                            - rank
                        ),
                        "projected_defense_score": (
                            72.0
                            - 2.0 * scenario_index
                            - rank
                        ),
                        "spacing_score": (
                            55.0
                            + 3.0 * scenario_index
                            - rank
                        ),
                        "turnover_risk_score": (
                            67.0
                            - 2.0 * scenario_index
                            - rank
                        ),
                    }
                )

    return pd.DataFrame(rows)


def sample_weights() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "weight_name": "base_weight",
                "learned_weight": 0.15,
                "bootstrap_ci_lower": 0.00,
                "bootstrap_ci_upper": 0.34,
                "bootstrap_samples": 500,
            },
            {
                "weight_name": "history_weight",
                "learned_weight": 0.60,
                "bootstrap_ci_lower": 0.13,
                "bootstrap_ci_upper": 1.00,
                "bootstrap_samples": 500,
            },
            {
                "weight_name": "pair_weight",
                "learned_weight": 0.25,
                "bootstrap_ci_lower": 0.00,
                "bootstrap_ci_upper": 0.56,
                "bootstrap_samples": 500,
            },
        ]
    )


def sample_validation_metrics() -> pd.DataFrame:
    rows = []
    scenarios = (
        "ALL",
        *visualizations.SCENARIO_ORDER,
    )
    for scenario_index, scenario in enumerate(
        scenarios
    ):
        for method in visualizations.METHOD_ORDER:
            is_learned = (
                method
                == "evidence_adjusted_score"
            )
            rows.append(
                {
                    "team_abbreviation": "ALL",
                    "scenario": scenario,
                    "method": method,
                    "evaluation_scope": (
                        visualizations
                        .VALIDATION_SCOPE
                    ),
                    "lineups": (
                        70 - 4 * scenario_index
                    ),
                    "coverage": (
                        0.56
                        - 0.02 * scenario_index
                    ),
                    "weighted_correlation": (
                        0.35
                        + 0.02 * scenario_index
                        if is_learned
                        else -0.16
                        + 0.01 * scenario_index
                    ),
                    "ranking_stability": (
                        0.33
                        + 0.02 * scenario_index
                        if is_learned
                        else -0.09
                        + 0.01 * scenario_index
                    ),
                }
            )

    return pd.DataFrame(rows)


class OptimizationVisualizationTests(
    unittest.TestCase
):
    def test_short_name_preserves_suffix(self):
        self.assertEqual(
            visualizations.short_player_name(
                "Jabari Smith Jr."
            ),
            "Smith Jr.",
        )

    def test_top_recommendations_are_complete(self):
        top = visualizations.top_recommendations(
            sample_recommendations()
        )

        self.assertEqual(len(top), 10)
        self.assertTrue(
            top["scenario_rank"].eq(1).all()
        )
        self.assertTrue(
            top.groupby(
                [
                    "team_abbreviation",
                    "scenario",
                ]
            ).size().eq(1).all()
        )

    def test_recommendations_reject_non_five_player_lineup(
        self,
    ):
        frame = sample_recommendations()
        frame.loc[0, "player_names"] = (
            "Fred VanVleet, Aaron Holiday"
        )

        with self.assertRaisesRegex(
            ValueError,
            "five unique players",
        ):
            visualizations.validate_recommendations(
                frame
            )

    def test_recommendations_reject_duplicate_rank(
        self,
    ):
        frame = sample_recommendations()
        duplicate = frame.iloc[[0]].copy()
        duplicate["lineup_key"] = "duplicate"
        frame = pd.concat(
            [frame, duplicate],
            ignore_index=True,
        )

        with self.assertRaisesRegex(
            ValueError,
            "duplicates",
        ):
            visualizations.validate_recommendations(
                frame
            )

    def test_weights_sum_to_one(self):
        weights = (
            visualizations.validate_weights(
                sample_weights()
            )
        )

        self.assertAlmostEqual(
            float(weights["learned_weight"].sum()),
            1.0,
        )
        self.assertEqual(
            weights["weight_name"].tolist(),
            list(visualizations.WEIGHT_ORDER),
        )

    def test_weights_reject_reversed_interval(self):
        weights = sample_weights()
        weights.loc[
            weights["weight_name"].eq(
                "pair_weight"
            ),
            "bootstrap_ci_lower",
        ] = 0.80

        with self.assertRaisesRegex(
            ValueError,
            "lower bound",
        ):
            visualizations.validate_weights(
                weights
            )

    def test_validation_rows_include_both_methods(
        self,
    ):
        selected = (
            visualizations
            .production_validation_rows(
                sample_validation_metrics()
            )
        )

        self.assertEqual(len(selected), 12)
        self.assertEqual(
            set(selected["method"]),
            set(visualizations.METHOD_ORDER),
        )

    def test_validation_rows_reject_missing_method(
        self,
    ):
        metrics = sample_validation_metrics()
        metrics = metrics.loc[
            ~(
                metrics["scenario"].eq("closing")
                & metrics["method"].eq(
                    "base_scenario_score"
                )
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "both production methods",
        ):
            (
                visualizations
                .production_validation_rows(
                    metrics
                )
            )

    def test_build_visualizations_writes_four_pngs(
        self,
    ):
        with tempfile.TemporaryDirectory() as (
            temporary_directory
        ):
            output_dir = Path(
                temporary_directory
            )
            paths = (
                visualizations
                .build_visualizations(
                    sample_recommendations(),
                    sample_weights(),
                    sample_validation_metrics(),
                    output_dir=output_dir,
                    dpi=60,
                )
            )

            self.assertEqual(
                [path.name for path in paths],
                list(
                    visualizations
                    .OUTPUT_FILENAMES
                ),
            )
            self.assertTrue(
                all(path.exists() for path in paths)
            )
            self.assertTrue(
                all(
                    path.stat().st_size > 1_000
                    for path in paths
                )
            )


if __name__ == "__main__":
    unittest.main()
