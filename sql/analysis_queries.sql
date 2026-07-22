USE nba_analytics;

-- 1. Where does each player shoot from?
SELECT p.full_name, s.shot_zone_basic, s.shot_zone_area,
       COUNT(*) AS attempts, ROUND(AVG(s.shot_made), 3) AS fg_pct
FROM shots s
JOIN players p ON p.player_id = s.player_id
GROUP BY p.full_name, s.shot_zone_basic, s.shot_zone_area
HAVING COUNT(*) >= 5
ORDER BY attempts DESC;
-- 2. What percentage of shots does each player make, and who beats expectation?
SELECT *
FROM vw_player_shooting
WHERE shot_attempts >= 25
ORDER BY shooting_over_expected DESC;
-- 3. Which locations produce the highest expected value?
SELECT *
FROM vw_shot_zone_value
WHERE attempts >= 25
ORDER BY expected_points_per_shot DESC;
-- 4. Which five-player lineups performed best?
SELECT *
FROM vw_lineup_performance
WHERE possessions >= 20
ORDER BY net_rating DESC;

-- 5. Which players have the best raw plus-minus?
-- The minutes requirement helps filter out small samples.
SELECT *
FROM vw_player_raw_plus_minus
WHERE minutes >= 200
ORDER BY raw_plus_minus DESC;

-- 6. Player on/off impact.
SELECT *
FROM vw_player_on_off
WHERE on_minutes >= 50
ORDER BY on_off_net_rating_swing DESC;
-- 7. Teammate interaction: net rating when two players share the floor.
SELECT
    a.team_id,
    pa.full_name AS player_a,
    pb.full_name AS player_b,
    ROUND(SUM(ls.seconds_played) / 60, 2) AS minutes_together,
    ROUND(100 * SUM(ls.points_for - ls.points_against)
        / NULLIF(SUM(ls.estimated_possessions), 0), 2) AS net_rating
FROM lineup_stint_players a
JOIN lineup_stint_players b
  ON a.stint_id = b.stint_id
 AND a.team_id = b.team_id
 AND a.player_id < b.player_id
JOIN lineup_stints ls ON ls.stint_id = a.stint_id
JOIN players pa ON pa.player_id = a.player_id
JOIN players pb ON pb.player_id = b.player_id
GROUP BY a.team_id, a.player_id, b.player_id, pa.full_name, pb.full_name
HAVING minutes_together >= 25
ORDER BY net_rating DESC;
-- 8. Final Phase 3 player-impact comparison.
SELECT
    team_abbreviation,
    full_name,
    minutes,
    possessions,
    raw_plus_minus,
    raw_net_rating,
    on_off_net_rating_swing,
    ridge_apm,
    coefficient_stability_std,
    sign_consistency,
    consensus_rank,
    lineup_context_flag,
    stability_flag
FROM vw_player_impact
WHERE meets_possession_threshold = 1
ORDER BY consensus_rank, ridge_apm DESC;