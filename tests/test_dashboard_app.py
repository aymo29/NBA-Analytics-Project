import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install dashboard/requirements.txt for UI tests")
class DashboardAppTests(unittest.TestCase):
    def app(self, path):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(ROOT / path)).run(timeout=60)

    def assert_clean(self, app):
        self.assertEqual([item.message for item in app.exception], [])
        self.assertEqual([item.value for item in app.error], [])

    def test_team_and_scenario_navigation(self):
        app = self.app("dashboard/app.py")
        self.assert_clean(app)
        team_options = next(item for item in app.selectbox if item.label == "Select a team").options
        self.assertEqual(len(team_options), 30)
        for team in team_options:
            next(item for item in app.selectbox if item.label == "Select a team").set_value(team)
            app.run(timeout=60)
            for scenario in ["balanced", "offensive", "defensive", "closing", "small_ball"]:
                app.selectbox(key="recommendation_scenario").set_value(scenario).run(timeout=60)
                self.assert_clean(app)

    def test_recommendation_player_filters(self):
        app = self.app("dashboard/app.py")
        required = next(item for item in app.multiselect if item.label.startswith("Players every"))
        from dashboard.data_access import run_query
        player_id = int(run_query("SELECT player_id FROM vw_available_optimization_players WHERE full_name = %s", (required.options[0],)).iloc[0, 0])
        required.select(player_id).run(timeout=60)
        self.assert_clean(app)
        excluded = next(item for item in app.multiselect if item.label.startswith("Players to exclude"))
        excluded.select(player_id).run(timeout=60)
        self.assert_clean(app)
        self.assertTrue(any("both required and excluded" in item.value for item in app.warning))

    def test_validation_filters_and_version_status(self):
        app = self.app("dashboard/pages/2_Model_Validation.py")
        self.assert_clean(app)
        self.assertTrue(any("corrected" in item.value.lower() for item in app.success))
        from src.config import TEAM_ABBREVIATIONS
        for team in ["ALL", *TEAM_ABBREVIATIONS]:
            next(item for item in app.selectbox if item.label == "Team").set_value(team)
            for scenario in ["ALL", "balanced", "offensive", "defensive", "closing", "small_ball"]:
                next(item for item in app.selectbox if item.label == "Scenario").set_value(scenario)
                for scope in ["common_sample", "method_available"]:
                    next(item for item in app.selectbox if item.label == "Evaluation sample").set_value(scope)
                    app.run(timeout=60)
                    self.assert_clean(app)


if __name__ == "__main__":
    unittest.main()
