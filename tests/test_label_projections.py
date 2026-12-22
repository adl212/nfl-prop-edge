import unittest

import pandas as pd

from evaluation.label_projections import label_projections


class LabelProjectionsTests(unittest.TestCase):
    def setUp(self):
        self.projections = pd.DataFrame(
            [
                {
                    "player_name": "Dak Prescott",
                    "team_abbreviation": "DAL",
                    "away_team": "DAL",
                    "home_team": "SEA",
                    "game_start_time": "2026-12-07T20:15:00-05:00",
                    "line_score": 99.5,
                    "stat_type": "Pass Yards",
                },
                {
                    "player_name": "Dak Prescott",
                    "team_abbreviation": "DAL",
                    "away_team": "DAL",
                    "home_team": "SEA",
                    "game_start_time": "2026-12-07T20:15:00-05:00",
                    "line_score": 110.0,
                    "stat_type": "Pass+Rush Yds",
                },
                {
                    "player_name": "Dak Prescott",
                    "team_abbreviation": "DAL",
                    "away_team": "DAL",
                    "home_team": "SEA",
                    "game_start_time": "2026-12-07T20:15:00-05:00",
                    "line_score": 100.0,
                    "stat_type": "Longest Completion",
                },
            ]
        )
        self.schedules = pd.DataFrame(
            [
                {
                    "game_id": "2026_13_DAL_SEA",
                    "season": 2026,
                    "week": 13,
                    "gameday": "2026-12-07",
                    "away_team": "DAL",
                    "home_team": "SEA",
                    "away_score": 24,
                    "home_score": 20,
                }
            ]
        )
        self.player_stats = pd.DataFrame(
            [
                {
                    "player_id": "00-0033077",
                    "player_display_name": "Dak Prescott",
                    "team": "DAL",
                    "game_id": "2026_13_DAL_SEA",
                    "passing_yards": 100,
                    "rushing_yards": 10,
                }
            ]
        )

    def test_labels_direct_and_combined_markets_and_marks_unsupported(self):
        labeled = label_projections(self.projections, self.schedules, self.player_stats)

        self.assertEqual(labeled.loc[0, "actual_stat"], 100)
        self.assertEqual(labeled.loc[0, "actual_side"], "over")
        self.assertTrue(labeled.loc[0, "over_hit"])
        self.assertEqual(labeled.loc[1, "actual_stat"], 110)
        self.assertEqual(labeled.loc[1, "actual_side"], "push")
        self.assertEqual(labeled.loc[1, "label_status"], "labeled")
        self.assertEqual(labeled.loc[2, "label_status"], "unsupported_market")

    def test_unfinished_game_is_left_unlabeled(self):
        schedules = self.schedules.copy()
        schedules.loc[0, ["away_score", "home_score"]] = [None, None]

        labeled = label_projections(self.projections.iloc[[0]], schedules, self.player_stats)

        self.assertEqual(labeled.loc[0, "game_status"], "not_final")
        self.assertEqual(labeled.loc[0, "label_status"], "game_not_final")
        self.assertTrue(pd.isna(labeled.loc[0, "actual_stat"]))


if __name__ == "__main__":
    unittest.main()
