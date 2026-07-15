# NBA Analytics MySQL Database

This project creates a MySQL database containing:

- `teams`: Houston Rockets and Oklahoma City Thunder reference data
- `players`: NBA player reference data
- `games`: 2024-25 regular-season games for Houston and Oklahoma City
- `play_by_play`: an empty table prepared for later play-by-play extraction

## 1. Open Terminal and enter the project folder

```bash
cd ~/Desktop/NBA-Analytics-Database
```

## 2. Install the Python packages

```bash
python -m pip install -r requirements.txt
```

## 3. Build the entire database

```bash
python src/build_database.py
```

The program will:

1. Download the team, player, and game data.
2. Save CSV copies in `data/raw`.
3. Ask for your MySQL root password.
4. Create the `nba_analytics` database.
5. Create the tables.
6. Insert the data.
7. Print the final row counts.

This method uses `mysql-connector-python`, so it does not require
`LOAD DATA LOCAL INFILE`.

## MySQL checks

Open MySQL:

```bash
mysql -u root -p
```

Then run:

```sql
USE nba_analytics;

SHOW TABLES;

SELECT * FROM teams;

SELECT COUNT(*) AS player_count
FROM players;

SELECT
    t.team_name,
    COUNT(*) AS game_count
FROM games AS g
JOIN teams AS t
    ON g.team_id = t.team_id
GROUP BY t.team_name;
```

## Project structure

```text
NBA-Analytics-Database/
├── data/
│   └── raw/
├── sql/
│   └── create_tables.sql
├── src/
│   ├── build_database.py
│   ├── extract_data.py
│   └── load_mysql.py
├── requirements.txt
└── README.md
```
