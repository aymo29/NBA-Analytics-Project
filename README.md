# NBA Analytics MySQL Database

This project builds an NBA analytics pipeline and relational MySQL database for the **Houston Rockets (HOU)** and **Oklahoma City Thunder (OKC)** during the **2024–25 regular season**.

The project supports:

- Shot-quality modeling
- Player raw plus-minus
- Player on/off statistics
- Five-player lineup analysis
- Teammate-pair analysis
- Team-specific ridge adjusted plus-minus
- MySQL reporting views
- An interactive Streamlit dashboard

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

## Analysis views

| View | Purpose |
|---|---|
| `vw_player_shooting` | Actual and expected shooting performance |
| `vw_shot_zone_value` | Actual and expected value by court zone |
| `vw_lineup_performance` | Lineup minutes, possessions, points, and ratings |
| `vw_player_raw_plus_minus` | Official cumulative and rate-based raw plus-minus |
| `vw_player_on_off` | On-court, off-court, and net-rating swing |
| `vw_player_impact` | Combined Phase 3 player-impact results |

## Expected-shot model

`src/cleaning/build_expected_shots.py` trains a logistic-regression model using:

- Shot distance
- Horizontal and vertical court coordinates
- Two-point or three-point shot type
- NBA shot-zone classifications
- Shot action type

Player identity is excluded from the model. This allows actual shooting results to be compared with the difficulty and location of each player’s attempts.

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

## Build the complete database

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete pipeline:

```bash
python -u src/build_database.py
```

The pipeline performs:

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

NBA.com may throttle repeated requests. Full ingestion can require retries and may take significant time.

## Load existing processed data into MySQL

If the CSV and model outputs already exist, reload MySQL without downloading the NBA data:

```bash
python -u src/load_mysql.py
```

The password is requested at runtime and is not stored in the repository.

## Run the dashboard

```bash
streamlit run dashboard/app.py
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

Open `sql/analysis_queries.sql` in MySQL Workbench or run the queries using the connection settings from `src/config.py`.

## Important reset behavior

`sql/create_tables.sql` drops and recreates the project tables and views. Running `src/load_mysql.py` or the complete builder resets the project schema before loading the generated datasets.

## Current limitation and next phase

Phase 3 is complete for the current Houston and Oklahoma City dataset.

Phase 4 will address historical lineup analysis with stronger small-sample treatment, including:

- Minimum possession thresholds
- Shrinkage toward team averages
- Confidence intervals
- Additional player-impact estimates

The raw Phase 4 plus-minus view has intentionally not been added yet.