# NBA Analytics MySQL Database

This project builds a relational MySQL database for the **Houston Rockets (HOU)** and **Oklahoma City Thunder (OKC)** in the **2024–25 regular season**. It is designed to answer shot-quality, player-impact, teammate-interaction, and five-player-lineup questions.

## Where the NBA data comes from

The underlying basketball records originate from **NBA.com Stats** (`https://www.nba.com/stats`). The project accesses NBA.com Stats endpoints through the open-source Python package **`nba_api`** (`https://github.com/swar/nba_api`).

`nba_api` is the client used to make the requests; it is not the original owner of the statistics. This project is independent and is not affiliated with or endorsed by the NBA. Review NBA.com terms and data-use restrictions before publishing, redistributing, or commercializing the data.

The database records this provenance in the `data_sources` table. Each game also carries a `source_id`.

## Questions supported

### Shot analysis

- Where does each player shoot from?
- What percentage of shots does each player make?
- Which locations produce the highest expected points per attempt?
- Which players outperform location-based expected shooting percentage?
- How does shot quality differ by five-player lineup?

### Player impact

- How does the team perform while a player is on the court?
- How does the team perform while that player is off the court?
- Which players are associated with stronger offense or defense?
- How does impact change depending on teammates?
- Which players have the strongest cumulative raw plus-minus?

### Lineups

- Which five-player lineups played together?
- How many estimated possessions did each lineup play?
- How many points did each lineup score and allow?
- Which lineups had the best offensive, defensive, and net ratings?
- Which lineups generated the best expected shot quality?

## Database tables

| Table | Purpose |
|---|---|
| `data_sources` | Documents NBA.com Stats and `nba_api` provenance |
| `teams` | NBA team reference table |
| `players` | NBA player reference table |
| `games` | One row per game |
| `game_teams` | One row per selected-team perspective per game |
| `player_game_boxscores` | Player game statistics and starter status |
| `shots` | Shot coordinates, zones, outcomes, and point values |
| `play_by_play` | Event-by-event game log |
| `lineup_stints` | Time intervals with unchanged five-player units |
| `lineup_stint_players` | The five players belonging to each stint |
| `shot_expected_values` | Model-estimated make probability and expected points |

## Analysis views

| View | Answers |
|---|---|
| `vw_player_shooting` | Actual FG%, expected FG%, points per shot, shooting over expected |
| `vw_shot_zone_value` | Actual and expected value by court zone |
| `vw_lineup_performance` | Minutes, possessions, points, ratings, and shot quality by lineup |
| `vw_player_on_off` | On-court and off-court offense, defense, and net-rating swing |
| `vw_player_raw_plus_minus` | Official cumulative, per-game, and per-36-minute raw plus-minus |

### Raw plus-minus methodology

`vw_player_raw_plus_minus` aggregates the official game-level `plus_minus`
field from `player_game_boxscores` for Houston and Oklahoma City players.

Raw plus-minus measures the team’s point differential while a player was on
the court. For example, a raw plus-minus of `+918` means the player’s team
outscored its opponents by 918 total points during that player’s minutes.

This is an unadjusted descriptive statistic. It does not separate the player’s
individual impact from teammates, opponents, role, playing time, or game
context. Later Phase 3 models will account for some of these factors.

## Expected-shot model

`src/cleaning/build_expected_shots.py` trains a logistic-regression model using:

- shot distance
- x/y court coordinates
- two-point versus three-point shot type
- NBA shot-zone labels
- action type

Player identity is deliberately excluded. That lets `shooting_over_expected` compare a player's actual makes with the quality of the locations and shot types they attempted.

## Lineup methodology

`src/cleaning/build_lineup_stints.py` starts with box-score starters and applies play-by-play substitution events. A new stint begins whenever a lineup changes. Points come from score changes during the stint.

Possessions are **estimated**, using play-by-play field-goal attempts, free throws, turnovers, and detected offensive rebounds. Ratings and lineup results should therefore be treated as exploratory and validated before publication-quality use.

## MySQL connection

The current local configuration in `src/config.py` is:

```text
Host: 127.0.0.1
Port: 3000
User: aymo
Database: nba_analytics
```

The password is requested at runtime and is never stored in the repository. You can also set `MYSQL_PASSWORD` in your shell.

## Build the complete database

```bash
python -m pip install -r requirements.txt
python src/build_database.py
```

The full build performs five stages:

1. Download team, player, and game reference data.
2. Download player box scores, play-by-play, and shot charts.
3. Reconstruct five-player lineup stints.
4. Train and apply the expected-shot model.
5. Create the MySQL schema and insert all generated data.

NBA.com may throttle repeated requests. The ingestion script uses retries and delays, but a complete season can take time.

## Run example analysis

Open `sql/analysis_queries.sql`, or run it from Terminal:

```bash
mysql -h 127.0.0.1 -P 3000 -u aymo -p < sql/analysis_queries.sql
```

## Important reset behavior

`sql/create_tables.sql` drops and recreates the project tables. Running the full builder resets the `nba_analytics` database tables before reloading them.
