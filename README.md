# NBA Analytics Dashboard and Pipeline

**Live demo:** [Open the NBA Analytics Dashboard](https://aymo29-nba-analytics-project-dashboardapp-codexpublic-de-oll1jp.streamlit.app/)

A reproducible basketball analytics project covering **all 30 NBA teams in the 2024–25 regular season**. It combines official game records, shot-quality modeling, player impact, historical lineup analysis, and five-player recommendations in a public Streamlit dashboard.

## Scope and data

| Dataset | Coverage |
|---|---:|
| NBA teams | 30 |
| Regular-season games | 1,230 |
| Team-game records | 2,460 — 82 per team |
| Players who appeared | 569 |
| Player box-score records, including DNPs | 43,369 |
| Field-goal attempts | 219,527 |
| Recommendation scenarios | 5 |

The NBA Cup championship is excluded because it does not count toward regular-season statistics. Availability and recommendations are historical views of the 2024–25 season, rather than current injury or roster information.

The dashboard includes every team: ATL, BKN, BOS, CHA, CHI, CLE, DAL, DEN, DET, GSW, HOU, IND, LAC, LAL, MEM, MIA, MIL, MIN, NOP, NYK, OKC, ORL, PHI, PHX, POR, SAC, SAS, TOR, UTA, and WAS.

## Dashboard features

- Season records, scoring, and point differential for each team.
- Player shooting, expected shot value, court zones, and shot maps.
- Official raw plus-minus, on/off impact, and regularized player estimates.
- Historical five-player lineups, teammate pairs, possession thresholds, and uncertainty intervals.
- Balanced, offensive, defensive, closing, and small-ball recommendations.
- Required-player and excluded-player filters across the full eligible candidate pool.
- Model validation, recommendation coverage, stability, and CSV downloads.

The public app reads a verified, compressed SQLite snapshot. Visitors do not need MySQL, a database password, an NBA API key, or a model-training environment.

## Run the dashboard

From the repository root:

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

For Streamlit Community Cloud, use `dashboard/app.py` and Python 3.12. The existing demo is deployed from `codex/public-demo-v2`; the scheduled updater keeps that branch synchronized with `main` when both can advance without overwriting other work.

Docker is also supported:

```bash
docker build -t nba-analytics-demo .
docker run --rm -p 8501:8501 nba-analytics-demo
```

## Rebuild or refresh the complete season

```bash
python -m pip install -r requirements.txt -r requirements-pipeline.txt -r dashboard/requirements.txt
python -m src.refresh_project --force
```

The refresh command downloads official reference feeds and rechecks completed game archives, reconstructs lineups, rebuilds the analytical outputs and chronological benchmark, prepares a versioned model release, and runs the tests. New outputs are built in a staging directory. A failed ingestion, model build, or test leaves the previously published dashboard intact.

Responses are cached under `data/cache/2024-25` so interrupted downloads can resume. `--force` requests fresh completed-game feeds to detect historical corrections. For development, `python -m src.ingestion.refresh_season --from-cache` rebuilds raw tables from previously downloaded responses. Neither cache files nor temporary staging files belong in Git.

`python -m src.build_database` is an alias for the current complete refresh pipeline. MySQL remains an optional analysis destination, available through `python src/load_mysql.py` after preparing the current release; the public app uses SQLite.

## Automatic refresh and deployment

[The refresh workflow](.github/workflows/refresh-data.yml) runs every Monday and can also be started from **Actions → Refresh NBA season data → Run workflow**.

It performs the following sequence:

1. Fetch official 2024–25 game logs, player statistics, season rosters, shot charts, box scores, and play-by-play.
2. Validate coverage, final scores, player identities, substitutions, shot events, and reconstructed player minutes.
3. Compare source-data and model-recipe fingerprints with the published release.
4. Rebuild models and the snapshot when inputs change, then run the full tests.
5. Commit verified data and advance `main` and the live-demo branch in one atomic Git push.

An unchanged dataset retains its existing model release and receives a small successful-refresh status update. An actual data change produces a newly fingerprinted release and snapshot. Publication never force-pushes a diverged branch.

This is a refresh of the **2024–25 historical season**. It detects source corrections; it does not silently add games from a different season. The sidebar displays the data date, model version, release ID, and last successful source check.

## Data provenance and quality

The underlying statistics originate from **NBA.com**. Reference logs and shot charts use NBA Stats feeds; game box scores and play-by-play use official NBA live-data archives. Season roster metadata supplies positions for players who never started a game. Departed bench players absent from final team rosters use official NBA CommonPlayerInfo position metadata.

The ingestion pipeline reconciles known differences between official feeds. For example, neutral-site games can list both teams as away in a game log, and archived live feeds can predate a scoring or timing correction. Home/away designations are resolved from official game box scores, and corrected NBA Stats play-by-play is used when live-feed shot events, final scores, or chronology disagree. Corrected NBA Stats playing times and substitution histories replace stale live records when player-minute or team-minute totals disagree.

No missing game outcomes are invented. Inconsistent records stop the refresh. Source fingerprints and the corrected-feed game list are stored in `data/raw/ingestion_manifest.json`. Complete-season quality results are stored in [season_quality_report.json](data/processed/season_quality_report.json).

NBA data access in the refresh pipeline uses standard Python HTTP requests. The original `nba_api` experiments remain available in the repository history. This independent project is not affiliated with or endorsed by the NBA.

## Models and interpretation

### Shot quality

A location-based Random Forest uses shot distance, court coordinates, shot type, zones, and action type. Player identity is excluded. The descriptive production fit uses the full historical season. Benchmark shot models are refitted using only the corresponding training games.

### Player impact

The project compares official cumulative plus-minus, on/off ratings, and possession-weighted Ridge estimates with teammate and game-context controls. Ridge inputs use sparse matrices, and cross-validation keeps an entire calendar date on the same side of each boundary.

The Ridge model is **team-specific adjusted plus-minus**, rather than a full ten-player RAPM model. Its coefficients and the on/off results are descriptive estimates, not causal effects.

### Historical lineups

Lineups use stable keys containing five distinct player IDs. Raw ratings remain available, while production rankings use empirical-Bayes shrinkage toward each team's baseline. Game-level bootstrap intervals describe estimation uncertainty. Low-possession and meaningful zero-duration stints retain explicit sample-size information.

### Recommendations

The optimizer enumerates available five-player combinations. Core rules require a primary ball handler and at least two capable shooters, followed by scenario-specific positional and role rules. Closing lineups require two ball handlers. Positions come from official starter and season-roster data, with the previously reviewed hybrid-role overrides retained where applicable. Additional teams use the same data-derived ball-handling and shooting thresholds.

Availability uses observed appearances within the dataset and assigns a traded player to their latest observed team in the relevant input period. Required and excluded players can be set explicitly in the dashboard.

The production blend combines scenario features, shrunk lineup history, and reliability-adjusted teammate-pair evidence. Displayed scores are relative to the selected team and situation. They are not win probabilities or guaranteed future net ratings.

The shipped all-team fit assigns 100% of the blend to teammate-pair evidence, with zero fitted scenario-feature and lineup-history coefficients. These coefficients were learned before final reporting and are displayed as fitted. Scenario rules still determine which lineups qualify. The learned blend did not beat the historical baselines on the common final sample of 43 distinct lineups; the model should be treated as an exploratory ranking tool.

The original plan names six scenarios but defines five. All five defined scenarios are implemented.

## Chronological evaluation

The current lineup model is **`3.0-all-teams-training-only-shots`**. Whole game dates define development, blend-learning/calibration, and final reporting blocks. Training features never use later-game outcomes. Blend weights and error-unit calibration are frozen before final reporting.

Six methods are compared: raw history, team-shrunk history, Phase 4 production, summed Ridge APM, the base scenario score, and the learned blend. The reports include MAE, RMSE, correlations, sample sizes, recommendation appearance coverage, later performance, and top-five stability.

Use the **common sample** for comparisons on identical observations. Method-specific results have different coverage. A lineup can appear in several scenario rows, so distinct-lineup counts are shown separately. Unplayed recommendations have unknown outcomes, not zero performance.

This season has already been inspected during development. These results are a chronological re-evaluation, rather than a newly untouched prospective test. Final reporting outcomes do not select the production method or its blend weights. Future model selection should use later-season data or a nested evaluation.

See [the benchmark report](data/processed/lineup_optimizer_benchmark/report.md) and the dashboard's **Model Validation** page for the actual current results and limitations. The earlier corrected two-team benchmark is preserved in `data/processed/legacy_two_team_benchmark`. Other `lineup_blend_*`, `lineup_optimization_*`, and `lineup_validation_*` experiment files outside the current benchmark directory are historical two-team studies and are not the dashboard's current evaluation.

## Tests and reproducibility

```bash
python -m unittest discover -s tests
python -m compileall -q dashboard src tests
git diff --check
```

[Continuous integration](.github/workflows/ci.yml) checks the dataset, model contracts, lineup constraints, all-team dashboard interactions, versioned snapshot, Docker build, and container health endpoint.

`data/dashboard/model_manifest.json` records the model version, frozen coefficients, source fingerprints, and runtime. `snapshot_manifest.json` fingerprints the database and records coverage and quality checks. `refresh_status.json` records the last successful official-source refresh.

Large, reproducible intermediate release CSVs are generated locally under `data/processed/lineup_model_releases` and are excluded from Git. The public app uses the committed compressed SQLite database and current benchmark files. Current full scenario scores are available in `data/processed/lineup_scenario_scores.csv.gz`, and current top-ten recommendations are in `data/processed/lineup_recommendations.csv`.

## Project layout

```text
dashboard/                  Public Streamlit app and validation page
src/ingestion/              Cached official-feed ingestion and reconciliation
src/cleaning/               Lineup reconstruction and expected-shot scoring
src/modeling/               Impact, lineup features, benchmarks, and releases
src/validation/             Coverage, timing, and quality checks
src/refresh_project.py      Staged refresh, validation, and publication preparation
data/raw/                   Verified season input tables and provenance
data/processed/             Analytical outputs, current benchmark, and legacy studies
data/dashboard/             Compressed read-only snapshot and release metadata
sql/                        Optional MySQL schema and analytical queries
tests/                      Domain, regression, ingestion, and dashboard tests
```

The project covers one completed season. Live injury feeds, multi-season prediction, opponent-specific matchup optimization, full ten-player RAPM, and rotation-minute allocation are potential extensions rather than claims of the current model.
