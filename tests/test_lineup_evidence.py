import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from src.modeling.build_lineup_evidence import (
    PAIR_COUNT_PER_LINEUP,
    PAIR_SHRINKAGE_K,
    build_candidate_evidence,
    build_pair_evidence,
    load_inputs,
    parse_lineup_key,
)
from src.modeling.optimize_lineups import (
    BASE_SCENARIO_WEIGHT,
    HISTORICAL_EVIDENCE_WEIGHT,
    PAIR_CHEMISTRY_WEIGHT,
    load_candidates,
    score_scenarios,
)


class LineupEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        (
            cls.raw_pairs,
            cls.raw_candidates,
        ) = load_inputs()

        cls.pair_evidence = build_pair_evidence(
            cls.raw_pairs,
            cls.raw_candidates,
        )

        cls.lineup_evidence = (
            build_candidate_evidence(
                cls.raw_candidates,
                cls.pair_evidence,
            )
        )

        cls.scoring_candidates = (
            load_candidates()
        )

        cls.scored = score_scenarios(
            cls.scoring_candidates
        )

    def test_zero_possession_pair_uses_the_team_prior(self):
        pairs = pd.DataFrame([{"team_id": 1, "team_abbreviation": "TST",
                               "possessions": 0.0, "net_rating": np.nan}])
        candidates = pd.DataFrame([{"team_id": 1, "team_abbreviation": "TST", "team_net_rating": 4.0}])
        result = build_pair_evidence(pairs, candidates)
        self.assertEqual(result.loc[0, "pair_shrunk_net_rating"], 4.0)
        self.assertEqual(result.loc[0, "pair_shrunk_net_rating_vs_team"], 0.0)
        self.assertEqual(result.loc[0, "pair_shrinkage_weight"], 0.0)
        self.assertTrue(pd.isna(result.loc[0, "net_rating"]))
        pairs.loc[0, "possessions"] = 10
        with self.assertRaisesRegex(ValueError, "positive-possession"):
            build_pair_evidence(pairs, candidates)

    def test_expected_evidence_row_counts(
        self,
    ) -> None:
        self.assertEqual(
            len(self.pair_evidence),
            len(self.raw_pairs),
        )

        self.assertEqual(
            len(self.lineup_evidence),
            len(self.raw_candidates),
        )

    def test_evidence_keys_are_unique(
        self,
    ) -> None:
        self.assertFalse(
            self.pair_evidence.duplicated(
                [
                    "team_id",
                    "player_id_a",
                    "player_id_b",
                ]
            ).any()
        )

        self.assertFalse(
            self.lineup_evidence.duplicated(
                ["team_id", "lineup_key"]
            ).any()
        )

    def test_pair_shrinkage_formula(
        self,
    ) -> None:
        expected_weight = (
            self.pair_evidence["possessions"]
            / (
                self.pair_evidence["possessions"]
                + PAIR_SHRINKAGE_K
            )
        )

        expected_value = (
            expected_weight
            * self.pair_evidence[
                "pair_net_rating_vs_team"
            ]
        )

        self.assertTrue(
            np.allclose(
                self.pair_evidence[
                    "pair_shrinkage_weight"
                ],
                expected_weight,
                atol=0.0001,
            )
        )

        expected_value = expected_value.where(self.pair_evidence["possessions"].gt(0), 0.0)

        self.assertTrue(
            np.allclose(
                self.pair_evidence[
                    "pair_shrunk_net_rating_vs_team"
                ],
                expected_value,
                atol=0.0001,
            )
        )

    def test_shrinkage_reduces_magnitude(
        self,
    ) -> None:
        raw_magnitude = self.pair_evidence[
            "pair_net_rating_vs_team"
        ].abs()

        shrunk_magnitude = self.pair_evidence[
            "pair_shrunk_net_rating_vs_team"
        ].abs()

        self.assertTrue(
            shrunk_magnitude[self.pair_evidence["possessions"].gt(0)].le(
                raw_magnitude[self.pair_evidence["possessions"].gt(0)] + 0.0001
            ).all()
        )

    def test_pair_sample_categories(
        self,
    ) -> None:
        checks = [
            (
                self.pair_evidence[
                    "possessions"
                ].lt(25),
                "Insufficient",
            ),
            (
                self.pair_evidence[
                    "possessions"
                ].ge(25)
                & self.pair_evidence[
                    "possessions"
                ].lt(100),
                "Small sample",
            ),
            (
                self.pair_evidence[
                    "possessions"
                ].ge(100)
                & self.pair_evidence[
                    "possessions"
                ].lt(250),
                "Moderate",
            ),
            (
                self.pair_evidence[
                    "possessions"
                ].ge(250),
                "Established",
            ),
        ]

        for mask, expected_category in checks:
            self.assertTrue(
                self.pair_evidence.loc[
                    mask,
                    "pair_sample_category",
                ]
                .eq(expected_category)
                .all()
            )

    def test_each_lineup_has_ten_pairs(
        self,
    ) -> None:
        self.assertTrue(
            self.lineup_evidence[
                "total_possible_pairs"
            ]
            .eq(PAIR_COUNT_PER_LINEUP)
            .all()
        )

        self.assertTrue(
            self.lineup_evidence[
                "observed_pair_count"
            ]
            .between(
                0,
                PAIR_COUNT_PER_LINEUP,
            )
            .all()
        )

    def test_pair_coverage_matches_dataset(
        self,
    ) -> None:
        observed_pairs = {(int(row.team_id), int(row.player_id_a), int(row.player_id_b))
                          for row in self.raw_pairs.itertuples(index=False)}
        expected = [sum((int(row.team_id), a, b) in observed_pairs
                        for a, b in combinations(parse_lineup_key(row.lineup_key), 2)) / PAIR_COUNT_PER_LINEUP
                    for row in self.lineup_evidence.itertuples(index=False)]
        self.assertTrue(np.allclose(self.lineup_evidence["pair_coverage"], expected))

        self.assertTrue(
            self.lineup_evidence[
                "pair_evidence_reliability"
            ]
            .between(0.0, 1.0)
            .all()
        )

    def test_pair_chemistry_calculation(
        self,
    ) -> None:
        sample = self.lineup_evidence.iloc[0]

        player_ids = parse_lineup_key(
            sample["lineup_key"]
        )

        lookup = {
            (
                int(row.team_id),
                int(row.player_id_a),
                int(row.player_id_b),
            ): float(
                row.pair_shrunk_net_rating_vs_team
            )
            for row in self.pair_evidence.itertuples(
                index=False
            )
        }

        values = []

        for player_a, player_b in combinations(
            player_ids,
            2,
        ):
            values.append(
                lookup.get(
                    (
                        int(sample["team_id"]),
                        player_a,
                        player_b,
                    ),
                    0.0,
                )
            )

        expected = float(np.mean(values))

        self.assertAlmostEqual(
            float(
                sample["pair_chemistry_score"]
            ),
            expected,
            places=3,
        )

    def test_unobserved_lineups_have_no_history(
        self,
    ) -> None:
        unobserved = self.lineup_evidence[
            ~self.lineup_evidence[
                "historically_observed"
            ]
        ]

        self.assertTrue(
            unobserved[
                "historical_lineup_evidence"
            ].eq(0.0).all()
        )

        self.assertTrue(
            unobserved[
                "historical_evidence_reliability"
            ].eq(0.0).all()
        )

    def test_history_receives_reliability_adjustment(
        self,
    ) -> None:
        expected = (
            self.scoring_candidates[
                "historical_lineup_evidence"
            ]
            * self.scoring_candidates[
                "historical_evidence_reliability"
            ]
        )

        self.assertTrue(
            np.allclose(
                self.scoring_candidates[
                    "historical_reliability_adjusted_evidence"
                ],
                expected,
                atol=0.0001,
            )
        )

    def test_final_weights_sum_to_one(
        self,
    ) -> None:
        weight_sum = (
            BASE_SCENARIO_WEIGHT
            + HISTORICAL_EVIDENCE_WEIGHT
            + PAIR_CHEMISTRY_WEIGHT
        )

        self.assertAlmostEqual(
            weight_sum,
            1.0,
        )

    def test_evidence_adjusted_score_formula(
        self,
    ) -> None:
        expected = (
            BASE_SCENARIO_WEIGHT
            * self.scored[
                "weighted_z_score"
            ]
            + HISTORICAL_EVIDENCE_WEIGHT
            * self.scored[
                "historical_evidence_z"
            ]
            + PAIR_CHEMISTRY_WEIGHT
            * self.scored[
                "pair_chemistry_z"
            ]
        )

        self.assertTrue(
            np.allclose(
                self.scored[
                    "evidence_adjusted_score"
                ],
                expected,
                atol=0.0001,
            )
        )

    def test_rank_uses_final_score(self) -> None:
        valid = self.scored[
            self.scored[
                "meets_scenario_constraints"
            ]
        ]

        for _, group in valid.groupby(
            ["team_abbreviation", "scenario"]
        ):
            top = group[
                group["scenario_rank"].eq(1)
            ]

            self.assertEqual(len(top), 1)

            self.assertAlmostEqual(
                float(
                    top[
                        "evidence_adjusted_score"
                    ].iloc[0]
                ),
                float(
                    group[
                        "evidence_adjusted_score"
                    ].max()
                ),
                places=4,
            )


if __name__ == "__main__":
    unittest.main()