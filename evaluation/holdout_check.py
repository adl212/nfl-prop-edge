"""Hold-out check on the latest walk-forward predictions, run locally (no projection-model training).

  py evaluation/holdout_check.py            # hold out the last 5 walk-forward weeks
  py evaluation/holdout_check.py --weeks 4

Everything chosen on graded lines (calibration and its penalties, line-context and line-move terms, the markets the
entry builder trusts) is chosen on the earlier weeks only, then scored once on the held-out weeks. The walk-forward
probabilities in data/walk_forward_predictions.csv are already out-of-sample (fitted on Kaggle); this only refits the
small calibration on top of them.

The functions are loaded from the Kaggle notebook's own code cell, so this script and the notebook's weekly hold-out
report always use the same code. Writes outputs/holdout_summary.json.
"""
import argparse
import ast
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import ndtr, ndtri
from scipy.stats import nbinom, poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.project_paths import EDGE_NOTEBOOK, MIRROR_LABELS_CSV, OUTPUT_DIR, WALK_FORWARD_CSV  # noqa: E402

NOTEBOOK_CELL = '61a54bf5'  # the notebook cell holding the prediction, calibration, walk-forward and hold-out code
SUMMARY_JSON = OUTPUT_DIR / 'holdout_summary.json'
MIRROR_COLUMNS = ['nfl_player_id', 'nfl_season', 'nfl_week', 'stat_type', 'line_score']


def notebook_namespace():
    """Every function and UPPER_CASE constant of the notebook cell, without running its top-level code."""
    notebook = json.loads(EDGE_NOTEBOOK.read_text(encoding='utf-8'))
    source = ''.join(next(cell for cell in notebook['cells'] if cell.get('id') == NOTEBOOK_CELL)['source'])
    namespace = {'np': np, 'pl': pl, 'json': json, 'gc': gc, 'time': time, 'ndtr': ndtr, 'ndtri': ndtri,
                 'nbinom': nbinom, 'poisson': poisson, 'display': print}
    for node in ast.parse(source).body:
        names = [n for t in getattr(node, 'targets', []) for n in (t.elts if isinstance(t, ast.Tuple) else [t])]
        constant = isinstance(node, ast.Assign) and all(isinstance(n, ast.Name) and n.id.isupper() for n in names)
        if isinstance(node, ast.FunctionDef) or constant:
            try:
                exec(compile(ast.Module([node], []), str(EDGE_NOTEBOOK), 'exec'), namespace)
            except NameError:
                pass  # a constant built from another cell's names; the hold-out code does not use those
    return namespace


def schedule_context(seasons):
    """Team-side division-game flag and spread per game, as the notebook's schedule_side builds them."""
    import nflreadpy as nfl
    schedule = nfl.load_schedules(seasons=sorted(seasons))
    sides = []
    for is_home in (True, False):
        team, opponent = ('home', 'away') if is_home else ('away', 'home')
        sides.append(schedule.select(
            pl.col('season').cast(pl.Int32), pl.col('week').cast(pl.Int32), 'game_id',
            pl.col(f'{team}_team').cast(pl.String).alias('team'), pl.col(f'{opponent}_team').cast(pl.String).alias('opponent_team'),
            (pl.col('spread_line').cast(pl.Float32, strict=False) * (1.0 if is_home else -1.0)).alias('schedule_team_spread'),
            pl.col('div_game').cast(pl.Int8, strict=False).alias('schedule_div_game'),
        ))
    return pl.concat(sides).drop_nulls(['team', 'opponent_team'])


def load_inputs(weeks=None):
    """(notebook namespace with schedule_context set, walk-forward lines, line context) for hold-out work."""
    try:  # Norton's HTTPS scanning: trust the Windows certificate store for the nflverse download
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    if not WALK_FORWARD_CSV.is_file():
        raise SystemExit(f'No {WALK_FORWARD_CSV}: pull a Kaggle run that did the walk-forward backfill first.')
    ns = notebook_namespace()
    missing = [name for name in ('run_holdout_check', 'print_holdout', 'build_line_context', '_json_safe') if name not in ns]
    if missing:
        raise SystemExit(f'The notebook has no {missing}; is it the current version?')
    if weeks:
        ns['HOLDOUT_WEEKS'] = weeks
    walk_forward = pl.read_csv(WALK_FORWARD_CSV, infer_schema_length=None,
                               schema_overrides={'player_id': pl.String, 'team_abbreviation': pl.String})
    ns['schedule_context'] = schedule_context(set(walk_forward['season'].drop_nulls().cast(pl.Int32).to_list()))
    # The same graded past lines the notebook reads as mirror_lines_graded.csv (labeled rows of mirror_labels.csv).
    mirror = pd.read_csv(MIRROR_LABELS_CSV, low_memory=False)
    mirror = mirror[(mirror['label_status'] == 'labeled') & mirror['nfl_player_id'].notna()][MIRROR_COLUMNS]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'mirror_lines_graded.csv'
        mirror.to_csv(path, index=False)
        line_context = ns['build_line_context'](path)
    return ns, walk_forward, line_context


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weeks', type=int, default=None, help='number of most recent weeks to hold out (default: the notebook value)')
    args = parser.parse_args()
    ns, walk_forward, line_context = load_inputs(args.weeks)

    started = time.time()
    summary = ns['run_holdout_check'](walk_forward, line_context)
    ns['print_holdout'](summary)
    for entry in summary.get('flex5_entries', []):
        print(f"    week {entry['week']} entry {entry['entry']}: {entry['hits']}/5 hit, profit {entry['profit']:+.2f} | "
              + '; '.join(entry['legs']))
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(ns['_json_safe'](summary), indent=2), encoding='utf-8')
    print(f'Saved {SUMMARY_JSON} ({time.time() - started:.0f}s)')


if __name__ == '__main__':
    main()
