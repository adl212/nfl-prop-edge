"""Convert the newest PrizePicks board JSON to projections.csv and publish it as a new dataset version.

Usage:
  py kaggle_pipeline/step2_push_projections.py                      # newest of data/league_projections.json and data/snapshots/*.json
  py kaggle_pipeline/step2_push_projections.py --json FILE          # a specific board JSON
  py kaggle_pipeline/step2_push_projections.py --dry-run            # build projections.csv locally, do not upload
  py kaggle_pipeline/step2_push_projections.py --with-model-bundle  # also attach data/model_bundle.pkl (for a predict-only run)

A dataset version is a full replacement. Each version holds these files:
  projections.csv          built from the board JSON
  league_projections.json  the board JSON itself, always under this name (snapshot names are not kept)
  feature_importance.csv   the local copy, or the dataset's current copy when there is no local one
  projections_history.csv  graded past picks (data/projections_history.csv), used by the notebook to
                           calibrate p_over; skipped with a warning when there is no local copy
  mirror_lines_graded.csv  graded past PrizePicks lines (labeled rows of data/mirror_labels.csv, from
                           evaluation/load_mirror_history.py) for the notebook's walk-forward backfill; skipped when absent
  model_bundle.pkl         only with --with-model-bundle: the fitted models of the last full run, which a
                           PREDICT_ONLY notebook run loads instead of training
Anything else in the dataset is dropped from the new version.
"""
import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from kaggle_pipeline.step4_pull_predictions import kaggle_api  # noqa: E402
from shared.project_paths import (BOARD_JSON, FEATURE_IMPORTANCE_CSV, HISTORY_CSV, MIRROR_LABELS_CSV, PLAYERS_CSV, PROJECTIONS_CSV,  # noqa: E402
                                  MODEL_BUNDLE, SNAPSHOT_DIR)
from shared.projections import build_projection_tables  # noqa: E402

DATASET = 'adl212/nfl-prizepicks'
REQUIRED_COLUMNS = {'player_name', 'stat_type', 'line_score', 'team_abbreviation', 'opponent_team', 'game_start_time'}
# Keys of the downloaded metadata that a new version accepts; "resources" is dropped so the
# upload is not validated against per-file descriptions of the old file list.
METADATA_KEYS = ('id', 'id_no', 'title', 'subtitle', 'description', 'keywords', 'licenses')
MIRROR_COLUMNS = ['projection_id', 'pp_game_id', 'nfl_player_id', 'nfl_season', 'nfl_week', 'nfl_game_id', 'player_name',
                  'team_abbreviation', 'stat_type', 'line_score', 'last_line', 'game_start_time', 'first_seen', 'last_seen',
                  'actual_stat', 'actual_side']


def newest_board_json():
    candidates = [BOARD_JSON, *SNAPSHOT_DIR.glob('*.json')]
    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        raise SystemExit('No board JSON found; run kaggle_pipeline/step1_scrape_board.py or paste league_projections.json first.')
    return max(candidates, key=lambda path: path.stat().st_mtime)


def board_updated_at(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f).get('data', [])
    stamps = [item.get('attributes', {}).get('updated_at') for item in data]
    return max((stamp for stamp in stamps if stamp), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--json', type=Path, help='board JSON to convert (default: the newest one)')
    parser.add_argument('--dry-run', action='store_true', help='write projections.csv locally but do not upload')
    parser.add_argument('--with-model-bundle', action='store_true',
                        help=f'also upload {MODEL_BUNDLE.name} (the last full run\'s fitted models) for a predict-only run')
    args = parser.parse_args()

    if args.with_model_bundle and not MODEL_BUNDLE.is_file():
        raise SystemExit(f'No {MODEL_BUNDLE}: run a full Kaggle version and pull it first (kaggle_pipeline/step4_pull_predictions.py). '
                         'Nothing uploaded.')
    source = args.json or newest_board_json()
    updated_at = board_updated_at(source)
    projections, players = build_projection_tables(source)
    missing = REQUIRED_COLUMNS - set(projections.columns)
    if projections.empty or missing:
        raise SystemExit(f'Refusing to publish: {len(projections)} rows, missing columns {sorted(missing)}')

    projections.to_csv(PROJECTIONS_CSV, index=True)
    players.to_csv(PLAYERS_CSV, index=True)
    games = projections.groupby(['away_team', 'home_team']).size()
    print(f'Built projections.csv from {source.name} (board updated {updated_at}): '
          f'{len(projections):,} standard lines, {len(games)} games')
    if args.dry_run:
        print('Dry run: nothing uploaded.')
        return

    api = kaggle_api()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(PROJECTIONS_CSV, folder / 'projections.csv')
        shutil.copyfile(source, folder / 'league_projections.json')
        local_importance = FEATURE_IMPORTANCE_CSV
        if local_importance.is_file():
            shutil.copyfile(local_importance, folder / 'feature_importance.csv')
            importance_source = 'local copy'
        else:
            api.dataset_download_file(DATASET, 'feature_importance.csv', path=str(folder), force=True, quiet=True, unzip=True)
            if not (folder / 'feature_importance.csv').is_file():
                raise SystemExit('No feature_importance.csv locally or in the dataset. Nothing uploaded.')
            importance_source = "dataset's current copy"
        if HISTORY_CSV.is_file():
            shutil.copyfile(HISTORY_CSV, folder / 'projections_history.csv')
        else:
            print(f'Warning: {HISTORY_CSV} not found; the notebook will use uncalibrated p_over.')
        if MIRROR_LABELS_CSV.is_file():
            mirror = pd.read_csv(MIRROR_LABELS_CSV, low_memory=False)
            if 'nfl_player_id' not in mirror.columns:
                raise SystemExit(f'{MIRROR_LABELS_CSV.name} predates nfl_player_id; re-run evaluation/load_mirror_history.py first.')
            mirror = mirror[(mirror['label_status'] == 'labeled') & mirror['nfl_player_id'].notna()]
            mirror[[column for column in MIRROR_COLUMNS if column in mirror.columns]].to_csv(
                folder / 'mirror_lines_graded.csv', index=False)
            print(f'Staged {len(mirror):,} graded mirror lines for the walk-forward backfill')
        else:
            print(f'Note: {MIRROR_LABELS_CSV.name} not found (run evaluation/load_mirror_history.py); no walk-forward backfill.')
        if args.with_model_bundle:
            shutil.copyfile(MODEL_BUNDLE, folder / MODEL_BUNDLE.name)
            print(f'Staged {MODEL_BUNDLE.name} ({MODEL_BUNDLE.stat().st_size / 1e6:.0f} MB) for a predict-only run')
        uploaded = sorted(path.name for path in folder.iterdir())

        metadata_dir = folder / '_metadata'
        api.dataset_metadata(DATASET, path=str(metadata_dir))
        metadata_file = next(metadata_dir.glob('*.json'))
        raw = json.loads(metadata_file.read_text(encoding='utf-8'))
        raw = raw.get('info', raw)  # some client versions nest the fields under "info"
        metadata = {key: raw[key] for key in METADATA_KEYS if raw.get(key) not in (None, '', [])}
        metadata.setdefault('id', DATASET)
        shutil.rmtree(metadata_dir)
        (folder / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

        notes = (f'projections.csv from {source.name}; board updated {updated_at}; '
                 f'uploaded {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC')
        response = api.dataset_create_version(str(folder), version_notes=notes, quiet=False, dir_mode='skip')

    error = getattr(response, 'error', None)
    if error:
        raise SystemExit(f'Kaggle rejected the new version: {error}')
    print(f'Uploaded a new version of {DATASET} with {uploaded} '
          f'(league_projections.json from {source.name}; feature_importance.csv from the {importance_source})')
    print(getattr(response, 'url', '') or f'https://www.kaggle.com/datasets/{DATASET}')


if __name__ == '__main__':
    main()
