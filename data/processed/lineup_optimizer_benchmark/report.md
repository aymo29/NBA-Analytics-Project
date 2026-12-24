# Phase 5 training-only optimizer benchmark

This is a new benchmark version. Earlier production results, including the
dashboard's 0.3547 result, remain legacy results and are not overwritten.

## Evaluation rules

- Shot models are fitted separately on each training block, never on the final block.
- The blend is learned in the middle block and frozen before final evaluation.
- Every method receives a nonnegative affine calibration fitted only in the middle block.
- MAE/RMSE use calibrated predictions in net-rating points relative to the team baseline.
- Correlations and recommendations use each method's original ranking signal.
- A zero calibration slope is a recorded constant fallback, not a reversed ranking.
- Common-sample results compare all methods on identical final observations.
- Possession weights are divided across repeated lineup-scenario rows for the same lineup.
- Phase 4 production uses the shrunk estimate only for 100+ training possessions.
- Historical baselines abstain on unobserved lineups; coverage is reported explicitly.
- The final block has been inspected before; this is a chronological re-evaluation, not a newly unseen test.
- No final outcome selects blend weights, calibration parameters, or methods.

## Overall results

### common_sample

| Method | Rows | Distinct lineups | Coverage | Weighted MAE | Weighted RMSE | Weighted score correlation |
|---|---:|---:|---:|---:|---:|---:|
| Raw historical net rating | 28 | 7 | 22.4% | 13.4812 | 18.3219 | 0.5065 |
| Team-shrunk historical net rating | 28 | 7 | 22.4% | 11.7173 | 17.6777 | 0.5022 |
| Phase 4 production (100+ training possessions) | 28 | 7 | 22.4% | 18.7424 | 20.8868 | 0.5022 |
| Sum of team-specific ridge APM | 28 | 7 | 22.4% | 17.3871 | 19.2771 | 0.2263 |
| Base scenario score | 28 | 7 | 22.4% | 17.1278 | 20.6344 | -0.2037 |
| Training-only learned evidence blend | 28 | 7 | 22.4% | 17.3873 | 22.1807 | 0.2246 |

### method_available

| Method | Rows | Distinct lineups | Coverage | Weighted MAE | Weighted RMSE | Weighted score correlation |
|---|---:|---:|---:|---:|---:|---:|
| Raw historical net rating | 56 | 14 | 44.8% | 16.0967 | 22.6336 | 0.5689 |
| Team-shrunk historical net rating | 61 | 15 | 48.8% | 17.3512 | 25.1220 | 0.4904 |
| Phase 4 production (100+ training possessions) | 28 | 7 | 22.4% | 18.7424 | 20.8868 | 0.5022 |
| Sum of team-specific ridge APM | 70 | 18 | 56.0% | 19.9944 | 26.6805 | 0.0483 |
| Base scenario score | 70 | 18 | 56.0% | 20.2841 | 26.9250 | -0.1395 |
| Training-only learned evidence blend | 70 | 18 | 56.0% | 23.3502 | 28.8786 | 0.2756 |

## Top-five interpretation

Top-five performance is evaluated only on the final block. Unplayed recommendations
have unknown performance, not zero performance. No causal benefit is established.

Snapshot stability compares the 60% and 80% input snapshots with the same frozen
blend. It is a retrospective sensitivity diagnostic, not a second prospective test.
Retention uses the earlier list size when fewer than five candidates are available.

## Reproducibility

```json
{
  "benchmark_version": "2.0-training-only-shots",
  "python": "3.12.16",
  "numpy": "2.3.5",
  "pandas": "2.2.3",
  "scikit_learn": "1.8.0",
  "target": "future_net_rating_vs_team",
  "minimum_future_possessions": 25,
  "selected_blend_alpha": 500.0,
  "blend_weights": {
    "base": 0.24493602862090583,
    "history": 0.5041145970997064,
    "pair": 0.25094937427938785
  },
  "blocks": {
    "development": {
      "games": 94,
      "start": "2024-10-23",
      "end": "2025-02-03"
    },
    "middle": {
      "games": 32,
      "start": "2025-02-04",
      "end": "2025-03-10"
    },
    "final": {
      "games": 33,
      "start": "2025-03-12",
      "end": "2025-04-13"
    }
  },
  "middle_pipeline": {
    "training_games": 94,
    "evaluation_games": 32,
    "training_shots": 9016,
    "training_players": 35,
    "scored_lineup_scenario_rows": 10380,
    "ridge_alpha": 1000.0
  },
  "final_pipeline": {
    "training_games": 126,
    "evaluation_games": 33,
    "training_shots": 12095,
    "training_players": 36,
    "scored_lineup_scenario_rows": 12725,
    "ridge_alpha": 1000.0
  },
  "calibration": "nonnegative affine; middle block only; all methods",
  "legacy_production_files_modified": false
}
```
