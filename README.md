# NBA Analytics Dashboard and Pipeline

This project builds an NBA analytics pipeline and relational MySQL database for the **Houston Rockets (HOU)** and **Oklahoma City Thunder (OKC)** during the **2024–25 regular season**.

The project supports:

- Shot-quality modeling
- Player raw plus-minus
- Player on/off statistics
- Five-player lineup analysis
- Teammate-pair analysis
- Team-specific ridge adjusted plus-minus
- Empirical-Bayes lineup shrinkage and confidence intervals
- Constraint-based lineup recommendations for five game scenarios
- Reliability-weighted historical and teammate-pair evidence
- Chronological optimization validation
- Positive-Ridge learning of production blend weights
- MySQL reporting views
- An interactive Streamlit dashboard

## Public demo (Phase 6)

Demo Link: https://aymo29-nba-analytics-project-dashboardapp-codexpublic-de-oll1jp.streamlit.app/

The dashboard runs from a committed, read-only SQLite snapshot. No MySQL server,
credentials, live NBA requests, or model training are required for visitors.

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

To publish on Streamlit Community Cloud, select this repository, branch
`codex/public-demo-v2`, and entrypoint `dashboard/app.py`. Choose Python 3.12.
The dashboard folder has its own lightweight requirements file.

Docker is also supported:

```bash
docker build -t nba-analytics-demo .
docker run --rm -p 8501:8501 nba-analytics-demo
```

The public dashboard displays its model version, release ID, and data date.
`data/dashboard/snapshot_manifest.json` fingerprints the database;
`model_manifest.json` records the frozen coefficients, source fingerprints,
and build environment. The compressed snapshot is verified before opening
in SQLite read-only mode. Each query closes its connection.

After an intentional data or code update, rebuild locally:

```bash
python -m pip install -r requirements.txt
python -m src.modeling.build_lineup_release
python -m src.export_dashboard_snapshot
python -m unittest discover -s tests
```

Commit the compressed snapshot and both manifests together. Model release
payloads are regenerated locally and are excluded from Git. Existing legacy
MySQL loaders remain available for analysis; the public dashboard uses the snapshot.

GitHub Actions runs tests, dashboard interactions, snapshot rebuilding, Python
compilation, a container build, and an HTTP health check on pushes and pull requests.
The Monday schedule repeats these checks on the default branch after merge.
This dataset is a frozen 2024–25 season: scheduled checks do not ingest current
NBA games, retrain against the inspected final block, or silently change the public model.
Exports log table counts and release metadata for troubleshooting.

### Corrected version 2 benchmark

The public dashboard uses `2.0-training-only-shots`. The expected-shot model
is fitted within each training period for the chronological benchmark.
Middle-block data chooses the blend and error-unit calibration, which are
frozen before the final reporting block. The older Phase 5 statistics below
are retained as historical results and used expected-shot features fitted on
the full season; they are superseded by this corrected re-evaluation.

| Frozen component | Weight |
|---|---:|
| Base scenario | 0.244936 |
| Historical evidence | 0.504115 |
| Pair chemistry | 0.250949 |

On the identical final sample of **7 distinct lineups / 28 lineup–scenario rows**:

| Method | Weighted MAE | Weighted RMSE |
|---|---:|---:|
| Raw history | 13.4812 | 18.3219 |
| Team-shrunk history | 11.7173 | 17.6777 |
| Phase 4 production | 18.7424 | 20.8868 |
| Sum of ridge APM | 17.3871 | 19.2771 |
| Base scenario | 17.1278 | 20.6344 |
| Learned blend | 17.3873 | 22.1807 |

Shrinkage has lower error on this small shared sample. The blend is retained
with the feature-boundary correction; the final results did not choose a new
production winner. These results do not establish causal lineup improvements.
Unplayed recommendations have unknown outcomes. The final period has already
been inspected, so future model selection needs a later season or nested evaluation.
See the Model Validation page for coverage, confidence intervals, top-five
recommendation checks, stability, and downloadable reports.

The original plan lists six scenarios but defines five: balanced, offensive,
defensive, closing, and small ball. All five are implemented. Six meaningful
zero-duration lineup stints are retained because scoring or possession events
occurred at the same game-clock timestamp; five-player membership is still enforced.

## Current dataset

| Dataset | Rows |
|---|---:|
| Teams | 30 |
| Players | 5,103 |
| Games | 159 |
| Team-game records | 164 |
| Player box scores | 4,252 |
| Shots | 15,259 |
| Play-by-play actions | 79,726 |
| Lineup stints | 4,972 |
| Lineup-stint players | 24,860 |
| Shot expected values | 15,259 |
| Player-impact records | 37 |
| Historical lineup-analysis records | 1,142 |
| Player optimization features | 37 |
| Scenario-scored lineups | 26,410 |
| Top lineup recommendations | 100 |
| Learned blend weights | 3 |
| Optimization validation metrics | 64 |

Every reconstructed lineup stint contains exactly five players.

## Data source

The underlying basketball records originate from **NBA.com Stats**. The project accesses NBA.com endpoints through the open-source Python package [`nba_api`](https://github.com/swar/nba_api).

`nba_api` is the API client and is not the original owner of the statistics. This project is independent and is not affiliated with or endorsed by the NBA.

The database records data provenance in the `data_sources` table. Each game also carries a `source_id`.

## Project questions

### Shot analysis

- Where does each player shoot from?
- Which court zones produce the highest expected value?
- Which players outperform the expected make probability of their shots?
- How does shot quality vary by player and lineup?

### Player impact

- Which players have the strongest official cumulative plus-minus?
- How does the team perform with a player on the court?
- How does the team perform with that player off the court?
- Which players have the strongest on/off net-rating swing?
- Which players retain strong estimates after teammate and context adjustment?
- Which player-impact estimates are unstable?

### Lineup analysis

- Which five-player lineups played the most?
- Which lineups had the best offensive, defensive, and net ratings?
- Which teammate pairs performed best together?
- How stable are lineup results at different possession thresholds?

### Lineup optimization

- Which available five-player units satisfy required roster roles?
- Which lineups best fit balanced, offensive, defensive, closing, and
  small-ball situations?
- How should player projections, lineup history, and teammate-pair chemistry
  be combined?
- Do recommended lineup rankings remain useful in future games?
- How sensitive are the recommendations to the blend weights?

## Database tables

| Table | Purpose |
|---|---|
| `data_sources` | NBA.com and `nba_api` data provenance |
| `teams` | NBA team reference data |
| `players` | NBA player reference data |
| `games` | One row per game |
| `game_teams` | One row per selected-team perspective in each game |
| `player_game_boxscores` | Official player game statistics |
| `shots` | Shot coordinates, zones, outcomes, and point values |
| `play_by_play` | Chronological game actions |
| `lineup_stints` | Intervals with unchanged five-player units |
| `lineup_stint_players` | Players assigned to each lineup stint |
| `shot_expected_values` | Model-estimated shot probabilities and values |
| `player_impact_metrics` | Combined raw, on/off, ridge, and stability metrics |
| `lineup_analysis` | Phase 4 lineup ratings, shrinkage, intervals, and production ranks |
| `player_optimization_features` | Availability, roles, positions, and player projections |
| `lineup_scenario_scores` | Every core-qualified lineup scored for each scenario |
| `lineup_recommendations` | Materialized top-ten recommendations by team and scenario |
| `lineup_blend_learned_weights` | Frozen learned blend weights and bootstrap intervals |
| `lineup_optimization_validation_metrics` | Chronological final-holdout results |

## Analysis views

| View | Purpose |
|---|---|
| `vw_player_shooting` | Actual and expected shooting performance |
| `vw_shot_zone_value` | Actual and expected value by court zone |
| `vw_lineup_performance` | Lineup minutes, possessions, points, and ratings |
| `vw_player_raw_plus_minus` | Official cumulative and rate-based raw plus-minus |
| `vw_player_on_off` | On-court, off-court, and net-rating swing |
| `vw_player_impact` | Combined Phase 3 player-impact results |
| `vw_lineup_rankings` | Phase 4 production-ranked historical lineups |
| `vw_available_optimization_players` | Current eligible player pools and roles |
| `vw_lineup_recommendations` | Top-ten recommendations and their evidence |
| `vw_lineup_validation_summary` | Reliable-future chronological validation results |

## Expected-shot model

`src/cleaning/build_expected_shots.py` trains the selected location-based
Random Forest model using:

- Shot distance
- Horizontal and vertical court coordinates
- Two-point or three-point shot type
- NBA shot-zone classifications
- Shot action type

Player identity is excluded from the model. This allows actual shooting results to be compared with the difficulty and location of each player’s attempts.

The production model was selected after a chronological comparison with
logistic regression and XGBoost.

## Lineup reconstruction

`src/cleaning/build_lineup_stints.py` reconstructs chronological five-player lineups from box-score starters, play-by-play activity, and substitution events.

The reconstruction includes:

- Chronological action-ID boundaries
- Period-opening lineup inference
- Official period-one starters
- Lineup resets at every period
- First-substitution and player-activity evidence
- Fallback logic for ambiguous period-opening lineups
- Same-clock action ordering
- Score validation against play-by-play totals

### Lineup validation results

- Lineup stints: **4,972**
- Stint-player rows: **24,860**
- Stints with exactly five players: **4,972**
- Stints with invalid player counts: **0**
- Negative-duration stints: **0**
- Play-by-play score mismatches: **0**
- Reconstructed player-game records: **1,777**
- Official player-game records: **1,777**
- Player-game minute matches: **1,777 / 1,777**
- Mean absolute minute difference: approximately **0.00 minutes**

Some substitutions and scoring actions share the same displayed game clock. Action IDs preserve their chronological ordering, but same-clock event ambiguity can still create small reconstructed plus-minus differences. Official box-score plus-minus is therefore used for the raw plus-minus metric.

## Phase 3: Player impact

### Raw plus-minus

Raw plus-minus uses the official box-score plus-minus value:

\[
\text{Raw Plus-Minus}
=
\text{Points For}
-
\text{Points Against}
\]

The analysis also reports:

- Games
- Minutes
- Estimated possessions
- Points for
- Points against
- Plus-minus per game
- Plus-minus per 100 possessions
- Offensive rating
- Defensive rating
- Raw net rating

Raw plus-minus is descriptive and does not isolate a player from teammates, opponents, role, or game context.

### On/off statistics

On/off analysis compares team performance with a player on the court against team performance while that player is off the court.

\[
\text{On/Off Net Swing}
=
\text{On-Court Net Rating}
-
\text{Off-Court Net Rating}
\]

The analysis includes on-court and off-court:

- Minutes
- Possessions
- Offensive rating
- Defensive rating
- Net rating

On/off results remain influenced by teammate quality, opponent quality, injuries, rotation patterns, and game situations.

### Lineup context

Lineup context includes:

- Historical five-player lineup performance
- Player minutes with each teammate
- Teammate-pair ratings
- Number of distinct lineups used by each player
- Player-weighted lineup performance
- Lineup and pair sample sizes

Recommended minimum sample thresholds are:

| Analysis | Minimum estimated possessions |
|---|---:|
| Player impact | 200 |
| Five-player lineup | 50 |
| Teammate pair | 100 |

The current dataset contains:

- **1,142** historical five-player lineups
- **273** historical teammate pairs
- **46** lineups with at least 50 possessions
- **200** teammate pairs with at least 100 possessions

### Team-specific ridge adjusted plus-minus

Each positive-possession lineup stint becomes one regression observation.

The response variable is stint net points per 100 estimated possessions:

\[
y_i
=
100
\times
\frac{
    \text{Points For}_i
    -
    \text{Points Against}_i
}{
    \text{Possessions}_i
}
\]

Ridge regression reduces unstable estimates caused by highly correlated teammate combinations:

\[
\text{Loss}
=
\sum_i
(y_i-\hat{y}_i)^2
+
\lambda
\sum_j
\beta_j^2
\]

The model uses:

- Player lineup indicators
- Analyzed team
- Opponent team
- Period
- Home or away context
- Possession-based sample weights
- Chronological game-level cross-validation

The selected ridge penalty is:

```text
alpha = 1000
```

This value was selected from an expanded penalty grid using chronological cross-validation.

The model covers:

- 4,928 positive-possession stints
- 37 player features
- 75 total model features
- 32 players meeting the 200-possession threshold

### Important ridge limitation

The current lineup tables store the five players for the analyzed team, not all ten players from both teams.

The model is therefore labeled **team-specific ridge adjusted plus-minus**. It controls for teammates and available game context, but it is not full NBA RAPM.

Full NBA RAPM would require the opposing five-player lineup for every stint.

### Impact comparison

The final player-impact dataset combines:

- Official raw plus-minus
- Raw net rating
- On/off net-rating swing
- Team-specific ridge APM
- Coefficient variation across chronological folds
- Sign consistency
- Consensus rank
- Lineup-context flags
- Stability flags

This helps identify:

- Players ranking highly across all metrics
- Players helped by strong lineup context
- Players potentially hurt by weaker lineup context
- High on/off performers with unstable estimates
- Players whose adjusted impact differs from raw performance

## Generated Phase 3 outputs

```text
data/processed/player_raw_plus_minus.png
data/processed/player_on_off_impact.png
data/processed/top_lineup_net_ratings.png
data/processed/teammate_pair_impact.png
data/processed/ridge_adjusted_plus_minus.csv
data/processed/ridge_adjusted_plus_minus.png
data/processed/player_impact_metrics.csv
data/processed/player_impact_comparison.png
```

## Phase 4: Historical lineup analysis

`src/modeling/build_lineup_analysis.py` aggregates the reconstructed stints
into stable five-player lineup identities. Raw lineup ratings remain
available, but production rankings account for the extreme uncertainty in
small samples.

### Sample-size treatment

The historical dataset contains **1,142** five-player lineups. Only **16**
lineups reached the default 100-possession production-ranking threshold:

| Team | Ranked lineups |
|---|---:|
| HOU | 9 |
| OKC | 7 |

The Phase 4 model applies empirical-Bayes shrinkage toward each team's
baseline:

\[
\text{Shrunk Rating}
=
\frac{n}{n+k}
\left(\text{Raw Rating}\right)
+
\frac{k}{n+k}
\left(\text{Team Rating}\right)
\]

where \(n\) is lineup possessions and \(k=100\). As the sample grows, the
lineup retains more of its raw performance. Small samples remain closer to
the team baseline.

The analysis also uses **1,000 game-level bootstrap samples** with seed
**42**. Confidence intervals are reported only when the lineup has enough
valid bootstrap support.

### Production ranking

Chronological validation selected:

```text
production_rating_method = team_shrunk_net_rating
```

The production method is used to rank historically observed lineups with
100+ possessions. Raw ratings, confidence intervals, and Phase 3
player-impact projections remain diagnostic signals.

### Generated Phase 4 outputs

```text
data/processed/lineup_analysis.csv
data/processed/lineup_visualizations/lineup_raw_vs_shrunk_net_rating.png
data/processed/lineup_visualizations/lineup_possessions_vs_net_rating.png
data/processed/lineup_visualizations/lineup_confidence_interval_rankings.png
data/processed/lineup_visualizations/lineup_history_vs_player_impact_projection.png
data/processed/lineup_visualizations/hou_best_qualifying_lineups.png
data/processed/lineup_visualizations/okc_best_qualifying_lineups.png
```

## Phase 5: Lineup optimization

Phase 5 turns the player-impact and lineup-analysis outputs into scenario
recommendations. It separates hard eligibility rules from predictive
ranking so an invalid lineup cannot rank above a valid one.

### Optimization player features

`src/modeling/build_optimization_features.py` creates one current
optimization profile per team-player. The feature set includes:

- Roster availability and optimization eligibility
- Guard, wing, big, and hybrid position groups
- Primary ball-handler and capable-shooter flags
- Ball-handling and spacing scores
- Turnover-risk score
- Projected offense and defense
- Ridge APM and player-impact reliability

Hybrid position groups are intentionally multi-label. For example, `G-F`
sets both guard and wing flags, while `F-C` sets both wing and big flags.

The current available pools are:

| Team | Available players | Primary ball handlers | Capable shooters |
|---|---:|---:|---:|
| HOU | 14 | 4 | 9 |
| OKC | 16 | 4 | 12 |

### Candidate generation and hard constraints

`src/modeling/build_lineup_candidates.py` enumerates every five-player
combination from the available roster.

Every core-qualified lineup must have:

1. Exactly five available players
2. At least one primary ball handler
3. At least two capable shooters

Scenario-specific positional rules are applied later by
`src/modeling/optimize_lineups.py`.

| Team | Five-player combinations | Core-qualified |
|---|---:|---:|
| HOU | 2,002 | 1,710 |
| OKC | 4,368 | 3,572 |
| **Total** | **6,370** | **5,282** |

### Historical and teammate-pair evidence

`src/modeling/build_lineup_evidence.py` adds two reliability-aware evidence
signals:

- Historical performance for the exact five-player lineup
- Average chemistry across the lineup's ten teammate pairs

Raw pair net rating relative to the team is shrunk using:

\[
\text{Shrunk Pair Adjustment}
=
\frac{n}{n+250}
\left(\text{Pair Net Rating vs. Team}\right)
\]

The lineup chemistry score averages the ten shrunk pair adjustments. Missing
or low-possession evidence receives less influence through separate
reliability measures. An unobserved five-player lineup has no direct
historical-lineup contribution, but it can still receive teammate-pair
evidence.

### Scenario scoring

Every core-qualified candidate is evaluated for five game situations:

- `balanced`
- `offensive`
- `defensive`
- `closing`
- `small_ball`

The base score combines standardized lineup features with scenario-specific
weights:

\[
B
=
w_o z_{\text{offense}}
+
w_d z_{\text{defense}}
+
w_s z_{\text{spacing}}
+
w_t z_{\text{turnover}}
\]

The production evidence score then combines the base scenario score,
reliability-adjusted historical lineup evidence, and teammate-pair
chemistry:

\[
\text{Evidence-Adjusted Score}
=
0.152318B
+
0.597500H
+
0.250182P
\]

where \(H\) and \(P\) are the standardized historical and pair-evidence
components. Valid scores are scaled to a 0–100 `lineup_score` within each
team and scenario for presentation. The ranking itself uses the
evidence-adjusted score.

The valid scenario pools are:

| Team | Balanced | Offensive | Defensive | Closing | Small ball |
|---|---:|---:|---:|---:|---:|
| HOU | 1,309 | 1,236 | 1,309 | 462 | 597 |
| OKC | 2,578 | 3,264 | 2,578 | 1,194 | 1,833 |

The optimizer saves the top ten valid recommendations for every
team-scenario pair, producing **100** recommendation rows.

### Learning the blend weights

`src/modeling/learn_lineup_blend_weights.py` learns the three nonnegative
production weights with possession-weighted positive Ridge regression. The
games are split chronologically so future results cannot influence earlier
feature construction:

| Block | Games | Dates | Purpose |
|---|---:|---|---|
| Development | 94 | 2024-10-23 to 2025-02-03 | Build component estimates |
| Blend learning | 32 | 2025-02-04 to 2025-03-10 | Learn blend weights |
| Final reporting block (legacy) | 33 | 2025-03-12 to 2025-04-13 | Final evaluation only |

The learning dataset contains **54 reliable scenario rows** representing
**13 distinct lineups**. Possession weights are capped at 250 so one
high-usage lineup cannot dominate the fit. Chronological cross-validation
selected:

```text
blend_ridge_alpha = 1000
```

The frozen normalized weights are:

| Component | Weight | Bootstrap lower | Bootstrap upper |
|---|---:|---:|---:|
| Base scenario score | 0.152318 | 0.000000 | 0.337442 |
| Historical lineup evidence | 0.597500 | 0.130650 | 1.000000 |
| Teammate-pair chemistry | 0.250182 | 0.000000 | 0.562216 |

These are legacy results. The corrected version 2 benchmark at the top of
this README supersedes them; coefficient uncertainty remains substantial.

### Chronological validation results

On reliable future lineups with at least 25 possessions:

| Production method | Lineups | Coverage | Weighted correlation | Rank correlation |
|---|---:|---:|---:|---:|
| Base scenario score | 70 | 0.56 | -0.1613 | -0.0863 |
| Learned evidence blend | 70 | 0.56 | 0.3547 | 0.3267 |

The learned blend also improved over the manually selected grid reference:

| Blend configuration | Weighted correlation | Rank correlation |
|---|---:|---:|
| Original 75/10/15 | 0.1893 | 0.0802 |
| Grid 60/25/15 | 0.3226 | 0.2326 |
| Learned positive Ridge | **0.3548** | **0.3267** |

The separately saved validation summaries can differ by 0.0001 after
rounding, which explains the 0.3547 and 0.3548 displays above.

Final learned-blend results by scenario:

| Scenario | Reliable lineups | Weighted correlation | Rank correlation |
|---|---:|---:|---:|
| Balanced | 18 | 0.2758 | 0.2611 |
| Closing | 7 | 0.6411 | 0.5714 |
| Defensive | 18 | 0.2775 | 0.2611 |
| Offensive | 17 | 0.2714 | 0.2868 |
| Small ball | 10 | 0.6491 | 0.5758 |

The final test block is reporting-only. The sensitivity grid does not refit
or replace the frozen production weights.

### Run Phase 5

Build the Phase 5 datasets in dependency order:

```bash
python -m src.modeling.build_optimization_features
python -m src.modeling.build_lineup_candidates
python -m src.modeling.build_lineup_evidence
python -m src.modeling.optimize_lineups
python -m src.modeling.validate_lineup_optimization
python -m src.modeling.learn_lineup_blend_weights
python -m src.modeling.tune_lineup_optimization
python -m src.modeling.build_optimization_visualizations
```

Filter the saved recommendations without retraining:

```bash
python -m src.modeling.optimize_lineups \
  --team HOU \
  --scenario balanced \
  --exclude-player "Alperen Sengun" \
  --top-n 5
```

The same interface supports `--require-player` and `--exclude-player`
filters.

### Generated Phase 5 outputs

```text
data/processed/player_optimization_features.csv
data/processed/lineup_candidates.csv
data/processed/teammate_pair_metrics.csv
data/processed/teammate_pair_evidence.csv
data/processed/lineup_candidate_evidence.csv
data/processed/lineup_scenario_scores.csv
data/processed/lineup_recommendations.csv
data/processed/lineup_optimization_training_scores.csv
data/processed/lineup_optimization_validation_predictions.csv
data/processed/lineup_optimization_validation_metrics.csv
data/processed/lineup_optimization_weight_search.csv
data/processed/lineup_optimization_weight_scenario_metrics.csv
data/processed/lineup_optimization_weight_sensitivity.csv
data/processed/lineup_blend_learning_predictions.csv
data/processed/lineup_blend_final_test_predictions.csv
data/processed/lineup_blend_ridge_cv.csv
data/processed/lineup_blend_learned_weights.csv
data/processed/lineup_blend_final_test_metrics.csv
data/processed/lineup_blend_model.json
data/processed/optimization_visualizations/top_lineup_scenario_composition.png
data/processed/optimization_visualizations/top_lineup_component_profiles.png
data/processed/optimization_visualizations/lineup_blend_validation_comparison.png
data/processed/optimization_visualizations/lineup_blend_learned_weights.png
```

## Build or refresh the project

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the ingestion and core modeling pipeline:

```bash
python -u src/build_database.py
```

The core builder performs:

1. Base NBA data extraction
2. Advanced play-by-play and shot ingestion
3. Five-player lineup reconstruction
4. Expected-shot model creation
5. Raw player-impact analysis
6. Player on/off analysis
7. Lineup-context analysis
8. Ridge adjusted plus-minus modeling
9. Player-impact comparison
10. MySQL schema creation and data loading

Phase 4 and Phase 5 are explicit modeling workflows. After the core processed
data is available, run the Phase 4 analysis and the Phase 5 commands shown
above, then reload MySQL:

```bash
python -m src.modeling.build_lineup_analysis
python -m src.modeling.build_lineup_visualizations
python -m src.modeling.build_optimization_features
python -m src.modeling.build_lineup_candidates
python -m src.modeling.build_lineup_evidence
python -m src.modeling.optimize_lineups
python -m src.modeling.validate_lineup_optimization
python -m src.modeling.learn_lineup_blend_weights
python -m src.modeling.tune_lineup_optimization
python -m src.modeling.build_optimization_visualizations
python -u src/load_mysql.py
```

NBA.com may throttle repeated requests. Full ingestion can require retries
and may take significant time.

## Load existing processed data into MySQL

If the CSV and model outputs already exist, reload MySQL without downloading
the NBA data:

```bash
python -u src/load_mysql.py
```

The password is requested at runtime and is not stored in the repository.
The Phase 5 load includes:

- 37 player optimization profiles
- 26,410 scenario-score rows
- 100 materialized recommendations
- 3 learned blend weights
- 64 chronological validation metrics

## Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard includes:

- Team season summaries
- Player shooting analysis
- Shot-zone value
- Combined player-impact analysis
- Five-player lineup ratings
- Teammate-pair ratings
- Player shot maps
- Filtered CSV downloads

## Run SQL analysis

Open `sql/analysis_queries.sql` in MySQL Workbench or run the queries using
the connection settings from `src/config.py`. The file includes examples for
shot value, player impact, historical lineup rankings, optimization player
pools, scenario recommendations, evidence, and chronological validation.

## Run the tests

Run the complete test suite:

```bash
python -m unittest discover -s tests
```

Check patch whitespace before committing:

```bash
git diff --check
```

## Important reset behavior

`sql/create_tables.sql` drops and recreates the project tables and views.
Running `src/load_mysql.py` or the core builder resets the project schema
before loading the generated datasets.

## Current limitations

Phases 1–5 are complete for the current Houston and Oklahoma City dataset.
The recommendations should be interpreted as decision support rather than
causal estimates or guaranteed future performance.

- The data covers only HOU and OKC in one regular season.
- Ridge APM is team-specific because opposing five-player identities are not
  stored for every stint.
- Availability is dataset-based and is not a live injury-report feed.
- The blend-learning sample contains only 13 distinct reliable lineups, so
  the bootstrap intervals remain wide.
- One global blend is shared across teams and scenarios.
- The optimizer ranks five-player units but does not allocate rotation
  minutes.
- The final reporting block contains only 33 games and has already been inspected.
  Use new data or nested evaluation for future model selection.

Future extensions could add opponent-specific matchups, live availability,
multi-season training data, full ten-player RAPM, and rotation-minute
optimization.
