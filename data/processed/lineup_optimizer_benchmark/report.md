# All-team training-only optimizer benchmark

This release covers all 30 teams in the 2024–25 regular season.
Earlier two-team benchmark results are preserved separately as legacy studies.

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
| Raw historical net rating | 181 | 43 | 9.7% | 10.6806 | 15.3622 | 0.0200 |
| Team-shrunk historical net rating | 181 | 43 | 9.7% | 10.5957 | 15.3499 | 0.0374 |
| Phase 4 production (100+ training possessions) | 181 | 43 | 9.7% | 10.2685 | 15.4293 | 0.0374 |
| Sum of team-specific ridge APM | 181 | 43 | 9.7% | 11.0851 | 15.4751 | 0.0913 |
| Base scenario score | 181 | 43 | 9.7% | 11.0913 | 15.7047 | -0.0363 |
| Training-only learned evidence blend | 181 | 43 | 9.7% | 11.0893 | 15.8114 | -0.0186 |

### method_available

| Method | Rows | Distinct lineups | Coverage | Weighted MAE | Weighted RMSE | Weighted score correlation |
|---|---:|---:|---:|---:|---:|---:|
| Raw historical net rating | 693 | 179 | 37.2% | 16.5513 | 22.4865 | -0.0439 |
| Team-shrunk historical net rating | 698 | 180 | 37.4% | 16.6481 | 22.6999 | -0.0687 |
| Phase 4 production (100+ training possessions) | 181 | 43 | 9.7% | 10.2685 | 15.4293 | 0.0374 |
| Sum of team-specific ridge APM | 813 | 217 | 43.6% | 17.0949 | 23.1476 | 0.1175 |
| Base scenario score | 813 | 217 | 43.6% | 17.2895 | 23.3058 | 0.0441 |
| Training-only learned evidence blend | 813 | 217 | 43.6% | 17.2212 | 23.3597 | 0.0226 |

## Top-five interpretation

Top-five performance is evaluated only on the final block. Unplayed recommendations
have unknown performance, not zero performance. No causal benefit is established.

Snapshot stability compares the 60% and 80% input snapshots with the same frozen
blend. It is a retrospective sensitivity diagnostic, not a second prospective test.
Retention uses the earlier list size when fewer than five candidates are available.

## Reproducibility

```json
{
  "benchmark_version": "3.0-all-teams-training-only-shots",
  "python": "3.12.16",
  "numpy": "2.5.5",
  "pandas": "3.1.2",
  "scikit_learn": "1.8.0",
  "target": "future_net_rating_vs_team",
  "minimum_future_possessions": 25,
  "selected_blend_alpha": 0.01,
  "blend_weights": {
    "base": 0.0,
    "history": 0.0,
    "pair": 1.0
  },
  "blocks": {
    "development": {
      "games": 735,
      "start": "2024-10-22",
      "end": "2025-02-03"
    },
    "middle": {
      "games": 246,
      "start": "2025-02-04",
      "end": "2025-03-12"
    },
    "final": {
      "games": 249,
      "start": "2025-03-13",
      "end": "2025-04-13"
    }
  },
  "middle_pipeline": {
    "training_games": 735,
    "evaluation_games": 246,
    "training_shots": 130821,
    "training_players": 538,
    "scored_lineup_scenario_rows": 151745,
    "ridge_alpha": 2500.0
  },
  "final_pipeline": {
    "training_games": 981,
    "evaluation_games": 249,
    "training_shots": 175174,
    "training_players": 626,
    "scored_lineup_scenario_rows": 154200,
    "ridge_alpha": 2500.0
  },
  "calibration": "nonnegative affine; middle block only; all methods",
  "legacy_production_files_modified": false,
  "teams": [
    "ATL",
    "BKN",
    "BOS",
    "CHA",
    "CHI",
    "CLE",
    "DAL",
    "DEN",
    "DET",
    "GSW",
    "HOU",
    "IND",
    "LAC",
    "LAL",
    "MEM",
    "MIA",
    "MIL",
    "MIN",
    "NOP",
    "NYK",
    "OKC",
    "ORL",
    "PHI",
    "PHX",
    "POR",
    "SAC",
    "SAS",
    "TOR",
    "UTA",
    "WAS"
  ]
}
```
