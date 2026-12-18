"""Reprice a newer PrizePicks board with the week's Kaggle model, without retraining.

A projection (e.g. 58.4 rush yards) does not depend on the line; only P(over) does. The Kaggle run exports, next to
projection_predictions.csv, the fitted residual distributions (line_models.json) and each row's place in them, so a
moved line is repriced here with the same projection, distribution and calibration the notebook would use. This
applies numbers fitted on Kaggle; nothing is trained locally.

Usage:
  py main.py                    # scrape a fresh board (data/league_projections.json)
  py rescore_lines.py           # reprice it -> data/projection_predictions.csv
  py rescore_lines.py --json FILE

The Kaggle predictions are kept as data/projection_predictions_kaggle.csv and every rescore starts from them, so
rescoring twice is safe. Lines that are new since the Kaggle run (a player or market it did not see) cannot be
priced and are listed; lines no longer on the board are dropped. A moved line also gets the Kaggle-fitted line-move
term (p_over_calibration.json: line_move), which says whether past lines that moved this way beat the moved line. Injury news does not reach a rescore: the
projections stay as of the Kaggle run, so re-run the pipeline after a big status change.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import nbinom, poisson

from project_paths import BOARD_JSON, CALIBRATION_JSON, KAGGLE_PREDICTIONS_CSV, LINE_MODELS_JSON, PREDICTIONS_CSV
from line_outliers import add_outlier_flags, print_suspects
from projections import build_projection_tables
from tacos import TACO_COLUMNS, apply_tacos, board_tacos, print_tacos

CONTEXT_TERMS = ['line_raised_catch', 'line_raised_other', 'line_size', 'division_game', 'big_spread']
MATCH_KEYS = ['player_id', 'stat_type', 'game_id']
BOARD_COLUMNS = ['projection_id', 'line_score', 'allowed_wager_types', 'game_start_time']  # taken from the new board


def as_key(series):
    """IDs as strings ('123', not '123.0'), so CSV and JSON sources compare equal."""
    text = series.astype(str).str.strip()
    return text.str.replace(r'\.0$', '', regex=True).where(series.notna())


# ---- P(over) for a line, as in the notebook's line_probabilities ---------------------------------------------
def count_over_probability(mu, line, alpha):
    """Whole-number lines can push, so P(over) = P(Y > line) / P(Y != line)."""
    def cdf(k):
        if alpha > 0:
            size = 1.0 / alpha
            return nbinom.cdf(k, size, size / (size + mu))
        return poisson.cdf(k, mu)
    above, below = 1.0 - cdf(np.floor(line)), cdf(np.ceil(line) - 1)
    total = above + below
    return np.where(total > 0, above / np.where(total > 0, total, 1.0), np.nan)


def raw_p_over(frame, models):
    """Uncalibrated P(over) of frame['line_score'] from each row's projection and residual distribution."""
    p_over = np.full(len(frame), np.nan)
    predicted = frame['predicted_stat'].to_numpy(float)
    mean = frame['validation_residual_mean'].to_numpy(float)
    sigma = frame['validation_residual_std'].to_numpy(float)
    line = frame['line_score'].to_numpy(float)
    bins = frame['residual_bin'].to_numpy(float)
    keys = frame['line_model'].to_numpy(object)
    with np.errstate(invalid='ignore', divide='ignore'):
        threshold = (line - predicted - mean) / sigma
    for key in pd.unique(keys[pd.notna(keys)]):
        model = models.get(key)
        rows = (keys == key) & np.isfinite(predicted) & np.isfinite(line)
        if model is None or not rows.any():
            continue
        if model['kind'] == 'count':
            mu = np.maximum(predicted[rows] * model['factor'], 1e-6)
            p_over[rows] = count_over_probability(mu, line[rows], model['alpha'])
        elif model['kind'] == 'normal':
            usable = rows & np.isfinite(threshold)
            p_over[usable] = ndtr(-threshold[usable])
        else:
            for number, values in enumerate(model['bins']):
                selection = rows & np.isfinite(threshold) & (bins == number)
                z = np.asarray(values, dtype=float)
                p_over[selection] = 1.0 - np.searchsorted(z, threshold[selection], side='right') / len(z)
    return p_over


# ---- Calibration, as in the notebook's line_context_matrix / _recalibrated ----------------------------------
def line_context(frame, export):
    """ctx_* values for frame['line_score']: line_raised_* and line_size are recomputed for the new line; the
    division and spread terms do not depend on the line and keep the Kaggle values."""
    out = frame[[f'ctx_{name}' for name in CONTEXT_TERMS]].astype(float).fillna(0.0).to_numpy().copy()
    line = frame['line_score'].to_numpy(float)
    previous = frame['previous_line'].to_numpy(float) if 'previous_line' in frame else np.full(len(frame), np.nan)
    with np.errstate(invalid='ignore'):
        change = np.nan_to_num(np.sign(line - previous))
    markets = frame['stat_type'].to_numpy(object)
    catch = np.isin(markets, export['catch_markets'])
    out[:, 0] = np.where(catch, change, 0.0)
    out[:, 1] = np.where(catch, 0.0, change)
    out[:, 2] = 0.0
    for market, sizes in export['line_sizes'].items():
        values, counts = np.asarray(sizes['values'], float), np.asarray(sizes['counts'], float)
        total = counts.sum()
        selection = (markets == market) & np.isfinite(line)
        if total < 20 or not selection.any():
            continue
        cumulative = np.concatenate([[0.0], np.cumsum(counts)])
        below = cumulative[np.searchsorted(values, line[selection], 'left')]       # lines < this one
        at_or_below = cumulative[np.searchsorted(values, line[selection], 'right')]  # lines <= this one
        out[selection, 2] = (below + at_or_below) / 2 / total - 0.5
    return out


def calibrate(p_raw, markets, context, calibration, clip, moved=None):
    """The notebook's calibration; moved (sign of new line - Kaggle line) adds the fitted line-move term."""
    if not calibration.get('used'):
        return p_raw.copy()
    p = np.clip(p_raw, clip, 1 - clip)
    logit = np.log(p / (1 - p))
    intercepts = calibration['market_intercepts']
    market_shift = np.array([intercepts.get(market, 0.0) for market in markets])
    terms = calibration.get('context_terms') or {}
    shift = context @ np.array([terms.get(name, 0.0) for name in CONTEXT_TERMS])
    move = calibration.get('line_move') or {}
    if moved is not None and move.get('used'):
        shift = shift + move['term'] * moved
    calibrated = 1 / (1 + np.exp(-(calibration['intercept_a'] + calibration['slope_b'] * logit + market_shift + shift)))
    return np.where(np.isnan(p_raw), np.nan, calibrated)


def price(frame, export, calibration):
    """Write p_over_raw, ctx_*, p_over, p_under, edge, standardized edge and lean for frame['line_score']."""
    frame = frame.copy()
    p_raw = raw_p_over(frame, export['models'])
    context = line_context(frame, export)
    moved = None
    if 'kaggle_line_score' in frame:
        with np.errstate(invalid='ignore'):
            moved = np.nan_to_num(np.sign(frame['line_score'].to_numpy(float) - frame['kaggle_line_score'].to_numpy(float)))
        frame['line_moved'] = moved
    p_over = calibrate(p_raw, frame['stat_type'].to_numpy(object), context, calibration, export['clip'], moved)
    for i, name in enumerate(CONTEXT_TERMS):
        frame[f'ctx_{name}'] = context[:, i]
    frame['p_over_raw'], frame['p_over'], frame['p_under'] = p_raw, p_over, 1 - p_over
    frame['edge_vs_line'] = frame['predicted_stat'] - frame['line_score']
    with np.errstate(invalid='ignore'):
        frame['standardized_line_edge'] = ndtri(np.clip(p_over, 0.001, 0.999))
    edge = frame['edge_vs_line']
    frame['model_lean'] = np.select(
        [frame['predicted_stat'].isna(), p_over > 0.5, p_over < 0.5, np.isnan(p_over) & (edge > 0), np.isnan(p_over) & (edge < 0)],
        ['unscored', 'over', 'under', 'over', 'under'], default='at_line')
    return frame


def kaggle_predictions():
    """The Kaggle run's predictions. The pull saves them as the base; a fresh file from an older pull (neither
    rescored nor taco-priced yet) is saved as the base here."""
    current = pd.read_csv(PREDICTIONS_CSV, low_memory=False) if PREDICTIONS_CSV.is_file() else None
    if current is not None and not {'rescored_at', 'is_taco'} & set(current.columns):
        shutil.copyfile(PREDICTIONS_CSV, KAGGLE_PREDICTIONS_CSV)
        return current
    if not KAGGLE_PREDICTIONS_CSV.is_file():
        raise SystemExit(f'No Kaggle predictions found ({PREDICTIONS_CSV.name} / {KAGGLE_PREDICTIONS_CSV.name}); run the pipeline first.')
    return pd.read_csv(KAGGLE_PREDICTIONS_CSV, low_memory=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--json', type=Path, default=BOARD_JSON, help='board JSON to reprice (default: %(default)s)')
    parser.add_argument('--check', action='store_true',
                        help='reprice the Kaggle lines themselves and compare with the Kaggle P(over) (no board needed)')
    args = parser.parse_args()

    base = kaggle_predictions()
    if 'line_model' not in base.columns or not LINE_MODELS_JSON.is_file():
        raise SystemExit('These predictions come from a notebook version without the line-model export. '
                         'Run the pipeline once with the current notebook, then rescore.')
    export = json.loads(LINE_MODELS_JSON.read_text(encoding='utf-8'))
    calibration = json.loads(CALIBRATION_JSON.read_text(encoding='utf-8')) if CALIBRATION_JSON.is_file() else {'used': False}

    if args.check:
        repriced = price(base, export, calibration)
        difference = (repriced['p_over'] - base['p_over']).abs()
        print(f'Repriced {difference.notna().sum():,} Kaggle lines: largest |P(over) difference| {difference.max():.2e} '
              f'(mean {difference.mean():.2e}).')
        return

    board, _ = build_projection_tables(args.json)
    board = board.reset_index()
    if 'odds_type' in board.columns:
        board = board[board['odds_type'].fillna('standard') == 'standard']
    for frame in (base, board):
        for column in MATCH_KEYS + ['projection_id']:
            frame[column] = as_key(frame[column])
    # A taco can sit next to a regular line for the same player and market: keep both, and compare with the regular one.
    tacos = board_tacos(args.json)
    board['_taco'] = board['projection_id'].isin(tacos)
    board = board.drop_duplicates(MATCH_KEYS + ['_taco'])
    base = base.iloc[np.argsort(base['projection_id'].isin(tacos).to_numpy(), kind='stable')]
    base_keyed = base.drop_duplicates(MATCH_KEYS).set_index(MATCH_KEYS).copy()

    keys = pd.MultiIndex.from_frame(board[MATCH_KEYS])
    known = keys.isin(base_keyed.index)
    new = base_keyed.loc[keys[known]].reset_index().copy()
    new = new.rename(columns={'line_score': 'kaggle_line_score', 'projection_id': 'kaggle_projection_id'})
    for column in BOARD_COLUMNS:
        new[column] = board.loc[known, column].to_numpy() if column in board.columns else new.get(f'kaggle_{column}')
    new['line_score'] = pd.to_numeric(new['line_score'], errors='coerce')
    new = add_outlier_flags(price(new, export, calibration))  # the gap is recomputed at the new line
    new = apply_tacos(new, tacos, export)
    new['rescored_at'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    new = new[[column for column in base.columns if column in new.columns]
              + [column for column in ['line_gap_z', 'model_suspect', *TACO_COLUMNS, 'kaggle_line_score', 'kaggle_projection_id', 'line_moved', 'rescored_at']
                 if column in new.columns and column not in base.columns]]
    new.to_csv(PREDICTIONS_CSV, index=False)

    moved = new[(new['line_score'] != new['kaggle_line_score']) & new['p_over'].notna() & ~new['is_taco']]
    unknown = board.loc[~known]
    dropped = int((~base_keyed.index.isin(keys)).sum())
    print(f'Repriced {len(new):,} lines from {args.json.name} with the Kaggle model -> {PREDICTIONS_CSV}')
    move = calibration.get('line_move') or {}
    if move.get('used'):
        print(f"  line-move term {move['term']:+.3f} (logit, per direction of move) applied to moved lines")
    else:
        print('  no line-move term:', move.get('reason', 'not fitted by this Kaggle run' if not move else 'did not help on held-out weeks'))
    print(f'  {len(moved):,} moved since the Kaggle run | {dropped:,} Kaggle lines no longer on the board (dropped) | '
          f'{len(unknown):,} new lines the Kaggle run did not see (not priced)')
    if len(moved):
        old = base_keyed.loc[pd.MultiIndex.from_frame(moved[MATCH_KEYS]), 'p_over'].to_numpy(float)
        shown = moved.assign(old_p_over=old, change=moved['p_over'].to_numpy(float) - old)
        shown = shown.reindex(shown['change'].abs().sort_values(ascending=False).index).head(15)
        print('\nBiggest moves (P(over) at the Kaggle line -> now):')
        for row in shown.itertuples():
            print(f'  {row.player_name:<24} {row.stat_type:<20} {row.kaggle_line_score:>6g} -> {row.line_score:<6g} '
                  f'P(over) {row.old_p_over:.1%} -> {row.p_over:.1%}')
    if len(unknown):
        counts = unknown['stat_type'].value_counts()
        print('\nNot priced (needs a Kaggle run):', ', '.join(f'{market} {n}' for market, n in counts.items()))
    print()
    print_tacos(new)
    print_suspects(new)


if __name__ == '__main__':
    main()
