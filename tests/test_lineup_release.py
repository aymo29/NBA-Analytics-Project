import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.modeling import build_lineup_release as release
from src.modeling.optimize_lineups import build_recommendations


WEIGHTS = {"base": 0.2, "history": 0.5, "pair": 0.3}


def score_frame():
    rows = []
    for number in range(3):
        row = {
            "team_id": 1, "team_abbreviation": "HOU", "scenario": "balanced",
            "lineup_key": f"{number + 1}-10-20-30-40",
            "weighted_z_score": float(number), "historical_evidence_z": float(1 - number),
            "pair_chemistry_z": 1.0, "meets_core_constraints": True,
            "meets_scenario_constraints": number != 2,
            "player_impact_projected_net_rating": float(number), "mean_impact_reliability": 0.8,
        }
        row.update({f"player_{slot}_id": value for slot, value
                    in enumerate([number + 1, 10, 20, 30, 40], start=1)})
        rows.append(row)
    return pd.DataFrame(rows)


def write_benchmark(directory):
    metadata = {
        "benchmark_version": release.MODEL_VERSION, "blend_weights": WEIGHTS,
        "blocks": {key: {"games": 1, "start": date, "end": date}
                   for key, date in [("development", "2024-01-01"),
                                     ("middle", "2024-01-02"), ("final", "2024-01-03")]},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    rows = []
    for key, (feature, _, name) in release.COMPONENTS.items():
        rows.append({"feature": feature, "weight_name": name, "learned_weight": WEIGHTS[key],
                     "bootstrap_mean": WEIGHTS[key], "bootstrap_std": 0.01,
                     "bootstrap_ci_lower": 0.0, "bootstrap_ci_upper": 1.0,
                     "bootstrap_samples": 500})
    pd.DataFrame(rows).to_csv(directory / "blend_weights.csv", index=False)
    return metadata


class LineupReleaseTests(unittest.TestCase):
    def test_loads_matching_frozen_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_benchmark(directory)
            _, weights, summary = release.read_benchmark(directory)
            self.assertEqual(weights, WEIGHTS)
            self.assertEqual(len(summary), 3)

    def test_rejects_legacy_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            metadata = write_benchmark(directory)
            metadata["benchmark_version"] = "legacy"
            (directory / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                release.read_benchmark(directory)

    def test_rejects_mismatched_csv_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_benchmark(directory)
            frame = pd.read_csv(directory / "blend_weights.csv")
            frame.loc[0, "learned_weight"] = 0.9
            frame.to_csv(directory / "blend_weights.csv", index=False)
            with self.assertRaises(ValueError):
                release.read_benchmark(directory)

    def test_rejects_overlapping_learning_and_test_dates(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            metadata = write_benchmark(directory)
            metadata["blocks"]["final"]["start"] = "2024-01-02"
            (directory / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "overlap"):
                release.read_benchmark(directory)

    def test_rejects_invalid_coefficients(self):
        for weights in [{"base": -0.2, "history": 0.9, "pair": 0.3},
                        {"base": np.nan, "history": 0.5, "pair": 0.3},
                        {"base": 0.2, "history": 0.2, "pair": 0.3}]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                release.reweight_scores(score_frame(), weights)

    def test_new_weights_and_invalid_lineup_handling(self):
        source = score_frame()
        scored = release.reweight_scores(source, WEIGHTS)
        expected = source["weighted_z_score"] * 0.2 + source["historical_evidence_z"] * 0.5 + 0.3
        np.testing.assert_allclose(scored["evidence_adjusted_score"], expected)
        self.assertTrue(pd.isna(scored.loc[2, "scenario_rank"]))
        self.assertTrue(pd.isna(scored.loc[2, "lineup_score"]))
        recommendations = build_recommendations(scored, top_n=10)
        release.validate_release(scored, recommendations)

    def test_ranking_is_deterministic_after_input_shuffle(self):
        source = score_frame()
        source["weighted_z_score"] = 1.0
        source["historical_evidence_z"] = 1.0
        first = release.reweight_scores(source, WEIGHTS).set_index("lineup_key")
        second = release.reweight_scores(source.sample(frac=1, random_state=4), WEIGHTS).set_index("lineup_key")
        pd.testing.assert_series_equal(first.scenario_rank.sort_index(), second.scenario_rank.sort_index())

    def test_rejects_duplicate_player_ids(self):
        scored = release.reweight_scores(score_frame(), WEIGHTS)
        scored.loc[0, "player_2_id"] = scored.loc[0, "player_1_id"]
        with self.assertRaisesRegex(ValueError, "five distinct"):
            release.validate_release(scored, build_recommendations(scored, top_n=10))

    def test_detects_modified_release_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifact = directory / "lineups.csv"
            artifact.write_text("score\n1\n")
            manifest = {"artifact_sha256": {artifact.name: release.sha256(artifact)}}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            release.verify_snapshot(directory)
            artifact.write_text("score\n2\n")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                release.verify_snapshot(directory)


if __name__ == "__main__":
    unittest.main()
