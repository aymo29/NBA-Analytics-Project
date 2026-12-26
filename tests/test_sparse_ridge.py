import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from src.modeling.build_ridge_adjusted_plus_minus import build_design_matrix, build_game_folds, fit_final_model


class SparseRidgeTests(unittest.TestCase):
    def dataset(self):
        stints, members, games = [], [], []
        for index in range(12):
            game_id = str(index // 2)
            games.append({"game_id": game_id, "game_date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=index // 2),
                          "home_team_id": 10, "away_team_id": 20})
            team_id = 10 if index % 2 == 0 else 20
            stints.append({"stint_id": 12 - index, "game_id": game_id, "team_id": team_id,
                           "opponent_team_id": 30 - team_id, "period": 1, "start_action_id": index,
                           "seconds_played": 60, "estimated_possessions": index + 1,
                           "points_for": index % 5, "points_against": index % 3})
            members.extend({"stint_id": 12 - index, "team_id": team_id, "player_id": team_id + number}
                           for number in range(5))
        return {"lineup_stints": pd.DataFrame(stints), "lineup_stint_players": pd.DataFrame(members),
                "games": pd.DataFrame(games).drop_duplicates("game_id")}

    def test_sparse_predictions_match_dense_solution(self):
        frame, matrix, target, weights, players, features = build_design_matrix(self.dataset())
        self.assertTrue(sparse.issparse(matrix))
        self.assertTrue(np.asarray(matrix[:, :len(players)].sum(axis=1)).ravel().tolist() == [5] * len(frame))
        sparse_model = fit_final_model(matrix, target, weights, 100)
        dense_model = Ridge(alpha=100, solver="lsqr", tol=1e-8).fit(matrix.toarray(), target, sample_weight=weights)
        np.testing.assert_allclose(sparse_model.predict(matrix), dense_model.predict(matrix.toarray()), atol=1e-6)

    def test_cross_validation_never_splits_a_calendar_date(self):
        frame, *_ = build_design_matrix(self.dataset())
        for training, testing in build_game_folds(frame, number_of_splits=3):
            self.assertLess(frame.iloc[training]["game_date"].max(), frame.iloc[testing]["game_date"].min())


if __name__ == "__main__":
    unittest.main()
