"""The injury-report timing rules in the Kaggle notebook (section 5d), run from the notebook's own code."""
import json
import unittest

import numpy as np
import polars as pl

from shared.project_paths import EDGE_NOTEBOOK


def notebook_cell(cell_id):
    notebook = json.loads(EDGE_NOTEBOOK.read_text(encoding='utf-8'))
    return next(''.join(cell['source']) for cell in notebook['cells'] if cell.get('id') == cell_id)


TIMING = {'np': np, 'pl': pl, 'MARKET_FEATURE_COLUMNS': {'Rush Yards': ['carries', 'injury_report_status', 'avail_ol_out']}}
exec(notebook_cell('report-timing-code'), TIMING)


class ReportTimingTests(unittest.TestCase):
    def test_report_is_public_two_days_before_a_weekend_game_and_one_day_before_midweek_games(self):
        for kickoff, release in (
            ('2026-12-20T13:00:00.000-05:00', '2026-12-18T18:00:00-05:00'),  # Sunday game: Friday
            ('2026-12-21T20:15:00.000-05:00', '2026-12-19T18:00:00-05:00'),  # Monday game: Saturday
            ('2026-12-19T17:00:00.000-05:00', '2026-12-17T18:00:00-05:00'),  # Saturday game: Thursday
            ('2026-12-17T20:15:00.000-05:00', '2026-12-16T18:00:00-05:00'),  # Thursday game: Wednesday
            ('2026-12-25T13:00:00.000-05:00', '2026-12-24T18:00:00-05:00'),  # Friday game: Thursday
        ):
            self.assertEqual(TIMING['report_release'](kickoff).isoformat(), release)

    def test_a_line_sees_the_report_only_after_its_release(self):
        kickoff = '2026-12-20T13:00:00.000-05:00'
        moments = ['2026-12-18 22:59:00+00:00', '2026-12-18 23:00:00+00:00', None]  # 5:59 pm and 6:00 pm Eastern
        self.assertEqual(TIMING['report_public']([kickoff] * 3, moments).tolist(), [False, True, False])
        self.assertEqual(TIMING['report_public']([None], moments[:1]).tolist(), [False])

    def test_hiding_the_report_changes_only_report_features_on_hidden_rows(self):
        X = pl.DataFrame({'carries': [10.0, 12.0], 'injury_report_status': ['Questionable', None],
                          'injury_record_present': [1, 0], 'avail_ol_out': [0.5, 0.0]})
        hidden = TIMING['hide_injury_report'](X, [True, False])
        self.assertEqual(hidden.row(0), (10.0, 'not published', None, None))
        self.assertEqual(hidden.row(1), X.row(1))
        self.assertEqual(hidden.columns, X.columns)

    def test_training_rows_hide_about_half_of_the_reports_and_always_the_same_ones(self):
        rows = pl.DataFrame({'carries': [1.0] * 4000, 'injury_report_status': ['Out'] * 4000, 'avail_ol_out': [0.0] * 4000})
        first, second = (TIMING['training_features'](rows, 'Rush Yards') for _ in range(2))
        self.assertTrue(first.equals(second))
        self.assertAlmostEqual((first['injury_report_status'] == 'not published').mean(), 0.5, delta=0.05)
        self.assertEqual(first['avail_ol_out'].null_count(), (first['injury_report_status'] == 'not published').sum())


if __name__ == '__main__':
    unittest.main()
