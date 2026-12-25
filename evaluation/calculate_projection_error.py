"""Grade every model pick whose game is final, add it to data/projections_history.csv, then show where the model wins and loses.

Usage:
  py evaluation/calculate_projection_error.py                                                           # grade every archived prediction file
  py evaluation/calculate_projection_error.py --predictions old_predictions.csv # also grade this file
  py evaluation/calculate_projection_error.py --no-show                                                 # save the figures without opening windows
  py evaluation/calculate_projection_error.py --raw                                                     # grade the model's uncalibrated P(over)

Sources: every file in data/prediction_archive/ (kaggle_pipeline/step4_pull_predictions.py saves each pull there), plus the current
data/projection_predictions.csv. Each run labels all of their lines against nflverse box scores (evaluation/label_projections.py),
so a game is graded whenever its stats are posted, whichever board it was on. A pick is one line per player, market and
game: the earliest prediction is kept (bets use the earliest lines), and picks already in the history are never
replaced. Tacos (promo lines) are left out.

Every past pick is regraded with the newest P(over) calibration (data/p_over_calibration.json, fitted by the
Kaggle notebook): p_over and the chosen side are recomputed from p_over_raw, which is never changed.

Figures are saved to outputs/projection_error/. Pushes are left out of every hit rate, as PrizePicks
removes a pushed leg from the entry.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from evaluation.label_projections import label_projections, load_nfl_tables  # noqa: E402
from shared.project_paths import (CALIBRATION_JSON, HISTORY_CSV, LABELS_CSV, PAIR_RESULTS_CSV, PP_PROBABILITIES_CSV,  # noqa: E402
                                  PREDICTION_ARCHIVE_DIR, PREDICTIONS_CSV, PROJECTION_ERROR_DIR, SNAPSHOT_DIR)
from shared.tacos import as_id, board_tacos  # noqa: E402

FIGURE_DIR = PROJECTION_ERROR_DIR
BREAK_EVEN = 0.542       # best per-leg break-even (6-pick Flex); see predictions/prizepicks_probabilities.ipynb
MIN_PLAYER_PICKS = 6     # players with fewer graded picks are too noisy to rank
MAX_PLAYERS = 25         # the player chart shows only the most-picked players (most data, most often on the board)
MIN_CELL_PICKS = 8       # market x side (and position x market x side) cells with fewer picks are left off

# Reference palette (light mode): one hue per job, text in text inks, recessive grid.
BLUE, ORANGE = '#257de0', '#f47230'
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e7e7e7'
HISTORY_COLUMNS = ['player_id_x', 'game_id_x', 'player_name_x', 'stat_type_x', 'line_score_x', 'predicted_stat',
                   'chosen_side', 'p_over', 'p_under', 'p_over_raw', 'actual_stat', 'actual_side', 'standardized_line_edge',
                   'edge_vs_line', 'position', 'matchup']
# Line-context values the notebook writes per line (ctx_* in projection_predictions.csv); the calibration's
# context_terms multiply them. Rows recorded before they existed count as 0 (no context shift).
CONTEXT_TERMS = ['line_raised_catch', 'line_raised_other', 'line_size', 'division_game', 'big_spread']
CONTEXT_COLUMNS = [f'ctx_{name}' for name in CONTEXT_TERMS]
HISTORY_COLUMNS += CONTEXT_COLUMNS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', action='append', default=[],
                        help='also grade this predictions file (made before its games); may be repeated')
    parser.add_argument('--no-show', action='store_true', help='save figures without displaying them')
    parser.add_argument('--raw', action='store_true', help="use the model's uncalibrated P(over) for every pick")
    return parser.parse_args()


def recalibrate_history(history, raw=False):
    """Recompute p_over, p_under, chosen_side and standardized_line_edge from p_over_raw with the newest calibration.

    Same formula as the notebook: P(over) = sigmoid(a + u[market] + b * logit(clip(p_raw, 0.01, 0.99)) + sum c_j z_j),
    where u is the market's intercept (0 for markets the calibration has not seen) and z_j the row's line-context
    values (ctx_* columns, 0 when missing) times the calibration's context_terms c_j. With --raw, no
    calibration file, or a calibration the notebook did not use, p_over is the raw probability.
    """
    calibration = json.loads(CALIBRATION_JSON.read_text(encoding='utf-8')) if CALIBRATION_JSON.is_file() else {}
    p_raw = history['p_over_raw'].astype(float)
    if raw or not calibration.get('used'):
        p_over = p_raw
        print('P(over): raw model probabilities' + ('' if raw else ' (no calibration in use)'))
    else:
        clipped = p_raw.clip(0.01, 0.99)
        a, b = calibration['intercept_a'], calibration['slope_b']
        market_shift = history['stat_type_x'].map(calibration.get('market_intercepts', {})).fillna(0.0).astype(float)
        context_shift = pd.Series(0.0, index=history.index)
        for name, coefficient in (calibration.get('context_terms') or {}).items():
            column = f'ctx_{name}'
            if column in history.columns:
                context_shift += coefficient * history[column].astype(float).fillna(0.0)
        p_over = 1 / (1 + np.exp(-(a + market_shift + b * np.log(clipped / (1 - clipped)) + context_shift)))
        print(f"P(over): calibrated, a={a:.3f}, b={b:.3f} (fitted on {calibration['rows']:,} graded lines: "
              f"{calibration.get('source') or str(calibration['games']) + ' games'}); past picks regraded with it")
    history = history.copy()
    history['p_over'] = p_over
    history['p_under'] = 1 - p_over
    history['standardized_line_edge'] = norm.ppf(p_over.clip(0.001, 0.999))
    side_from_edge = np.where(history['edge_vs_line'] > 0, 'over', 'under')
    history['chosen_side'] = np.where(p_over.notna(), np.where(p_over > 0.5, 'over', 'under'), side_from_edge)
    return history


# Columns of a board row (projections.csv); labels are built from these so they merge with the predictions as before.
BOARD_COLUMNS = ['projection_id', 'player_id', 'allowed_wager_types', 'line_score', 'stat_type', 'odds_type', 'game_id',
                 'player_name', 'team_id', 'team_name', 'position', 'team_abbreviation', 'away_team', 'home_team',
                 'game_start_time', 'opponent_team', 'opponent_team_name']
PICK_KEY = ['player_id', 'stat_type', 'game_id']


def prediction_sources(extra=()):
    """Archived prediction files, oldest first, then any extra files, then the current predictions."""
    sources = sorted(PREDICTION_ARCHIVE_DIR.glob('projection_predictions_*.csv')) if PREDICTION_ARCHIVE_DIR.is_dir() else []
    for path in [*map(Path, extra), PREDICTIONS_CSV]:
        if path.is_file() and path.resolve() not in {source.resolve() for source in sources}:
            sources.append(path)
    return sources


def known_tacos():
    """Projection ids of every taco seen in the archived boards."""
    ids = set()
    for path in sorted(SNAPSHOT_DIR.glob('league_projections_*.json')) if SNAPSHOT_DIR.is_dir() else []:
        try:
            ids |= set(board_tacos(path))
        except (OSError, ValueError, KeyError):
            continue
    return ids


def collect_predictions(sources):
    """One row per pick from every source: the earliest prediction per projection, then per player/market/game."""
    frames = []
    for order, path in enumerate(sources):
        frame = pd.read_csv(path, low_memory=False)
        if not {'projection_id', 'predicted_stat', 'line_score', 'stat_type'} <= set(frame.columns):
            print(f'Skipped {path.name}: not a predictions file')
            continue
        frames.append(frame.assign(_order=order, _source=path.name))
    if not frames:
        return pd.DataFrame()
    predictions = pd.concat(frames, ignore_index=True)
    for column in ['projection_id', *PICK_KEY]:
        predictions[column] = as_id(predictions[column]).to_numpy()
    tacos = known_tacos()
    is_taco = predictions['projection_id'].isin(tacos)
    if 'is_taco' in predictions.columns:
        is_taco |= predictions['is_taco'].fillna(False).astype(bool)
    predictions = predictions[~is_taco & predictions['predicted_stat'].notna()]
    predictions = predictions.sort_values('_order', kind='stable')
    predictions = predictions.drop_duplicates('projection_id').drop_duplicates(PICK_KEY)
    return predictions.drop(columns='_order').reset_index(drop=True)


def label_predictions(predictions, history):
    """Label the picks not yet in the history whose games have kicked off."""
    known = set(history.index.astype(str)) if len(history) else set()
    kicked_off = pd.to_datetime(predictions['game_start_time'], utc=True, errors='coerce') < pd.Timestamp.now(tz='UTC')
    todo = predictions[kicked_off & ~predictions['projection_id'].isin(known)]
    if todo.empty:
        return pd.DataFrame(columns=BOARD_COLUMNS + ['label_status'])
    board = todo[[column for column in BOARD_COLUMNS if column in todo.columns]]
    schedules, player_stats = load_nfl_tables(board)
    labels = label_projections(board, schedules, player_stats)
    labels.to_csv(LABELS_CSV, index=False)
    counts = labels['label_status'].value_counts()
    print(f"Labeled {len(labels):,} lines from {predictions['_source'].nunique()} prediction file(s): "
          + ', '.join(f'{status} {n:,}' for status, n in counts.items()))
    return labels


def label_context(labels):
    """projection_id -> position and matchup, used to fill those columns for every history row."""
    context = labels.drop_duplicates('projection_id').set_index('projection_id')
    matchup = context['away_team'].astype(str) + '@' + context['home_team'].astype(str)
    return pd.DataFrame({'position': context['position'], 'matchup': matchup})


def update_history(predictions, labels):
    history = pd.read_csv(HISTORY_CSV, index_col='projection_id') if HISTORY_CSV.is_file() else pd.DataFrame()
    if len(history):
        history.index = as_id(history.index).to_numpy()
        # Repair rows recorded under the old NaN-probability bug: no p_over means the side comes from the edge's sign.
        missing_probability = history['p_over'].isna() & history['edge_vs_line'].notna()
        history.loc[missing_probability, 'chosen_side'] = np.where(
            history.loc[missing_probability, 'edge_vs_line'] > 0, 'over', 'under')

    if 'is_taco' in predictions.columns:  # discounted promo lines are not market lines: keep them out of the calibration data
        predictions = predictions[~predictions['is_taco'].fillna(False).astype(bool)]
    merged = predictions[predictions['position'] != 'K'].merge(labels, on='projection_id', how='inner')
    labeled = merged[merged['label_status'] == 'labeled'].copy()
    if 'p_over' in labeled.columns:
        # Newer prediction files carry the model's own P(over): empirical residual distribution, volume-dependent spread.
        p_over = labeled['p_over'].astype(float)
    else:
        z = (labeled['predicted_stat'] + labeled['validation_residual_mean'] - labeled['line_score_x']) / labeled['validation_residual_std']
        p_over = pd.Series(norm.cdf(z), index=labeled.index)
    labeled['p_over'] = p_over
    labeled['p_under'] = 1 - p_over
    # The notebook's calibration is refit on the uncalibrated probability, so record it separately.
    labeled['p_over_raw'] = labeled['p_over_raw'].astype(float) if 'p_over_raw' in labeled.columns else p_over
    # Where no probability exists (e.g. combined markets in older files), use the sign of the edge.
    side_from_edge = np.where(labeled['edge_vs_line'] > 0, 'over', 'under')
    labeled['chosen_side'] = np.where(p_over.notna(), np.where(p_over > 0.5, 'over', 'under'), side_from_edge)

    new = labeled.set_index('projection_id')
    new = new[[column for column in HISTORY_COLUMNS if column in new.columns]]
    added = new.loc[new.index.difference(history.index)]
    if len(history) and len(added):  # one pick per player, market and game: an earlier line already graded wins
        key = lambda frame: as_id(frame['player_id_x']) + '|' + frame['stat_type_x'].astype(str) + '|' + as_id(frame['game_id_x'])
        added = added[~key(added.reset_index()).isin(set(key(history.reset_index()))).to_numpy()]
    combined = pd.concat([history, added])

    # Rows recorded before calibration existed hold the raw probability in p_over.
    if 'p_over_raw' not in combined.columns:
        combined['p_over_raw'] = np.nan
    combined['p_over_raw'] = combined['p_over_raw'].fillna(combined['p_over'])
    for column in CONTEXT_COLUMNS:
        if column not in combined.columns:
            combined[column] = np.nan

    # Fill position/matchup from the labels for any rows recorded before those columns existed.
    context = label_context(labels)
    for column in ['position', 'matchup']:
        if column not in combined.columns:
            combined[column] = np.nan
        combined[column] = combined[column].fillna(context[column].reindex(combined.index))
    combined.index.name = 'projection_id'
    combined[HISTORY_COLUMNS].to_csv(HISTORY_CSV)
    print(f'History: {len(combined)} graded picks ({len(added)} new) -> {HISTORY_CSV.name}')
    return combined


def wilson(hits, n, z=1.96):
    """95% Wilson interval for a hit rate; stays sensible at small n where a plain +/- band does not."""
    hits, n = np.asarray(hits, float), np.asarray(n, float)
    p = np.where(n > 0, hits / np.maximum(n, 1), np.nan)
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def hit_table(picks, by):
    table = (picks.groupby(by, dropna=False)['hit']
             .agg(hits='sum', n='count').reset_index())
    table['hit_rate'] = table['hits'] / table['n']
    table['low'], table['high'] = wilson(table['hits'], table['n'])
    return table


def style(ax, title, subtitle=None):
    ax.set_title(title, loc='left', fontsize=12, color=TEXT, pad=30 if subtitle else 8)
    if subtitle:  # offset in points, so the gap to the title does not grow with figure height
        ax.annotate(subtitle, xy=(0, 1), xycoords='axes fraction', xytext=(0, 18), textcoords='offset points',
                    fontsize=9, color=TEXT_2, va='bottom')
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.grid(axis='y', visible=False)
    ax.set_axisbelow(True)
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def reference_lines(ax):
    ax.axvline(0.5, color=TEXT_2, linewidth=1, linestyle=':')
    ax.axvline(BREAK_EVEN, color=TEXT_2, linewidth=1, linestyle='--')
    top = ax.get_ylim()[1]
    ax.text(0.5, top, ' coin flip', color=TEXT_2, fontsize=8, va='bottom', ha='right', rotation=0)
    ax.text(BREAK_EVEN, top, ' break-even', color=TEXT_2, fontsize=8, va='bottom', ha='left')


def count_label(ax, y, text):
    """hits/picks in a margin right of the plot, clear of dots and intervals near 100%."""
    ax.annotate(text, xy=(1, y), xycoords=('axes fraction', 'data'), xytext=(8, 0), textcoords='offset points',
                va='center', ha='left', fontsize=8, color=TEXT_2, annotation_clip=False)


def dot_interval(ax, table, label_column, color=BLUE, offset=0.0, label=None):
    """Hit rate as a dot with its 95% interval as a thin bar; n printed at the right."""
    y = np.arange(len(table)) + offset
    ax.hlines(y, table['low'], table['high'], color=color, linewidth=2, alpha=0.45)
    ax.scatter(table['hit_rate'], y, s=46, color=color, edgecolor='white', linewidth=1.5, zorder=3, label=label)
    return y


def plot_ranked(table, label_column, title, subtitle, path, show, margin=None):
    """One dot + interval per row, best at the top. margin(row) gives the text right of the plot (default hits/picks)."""
    table = table.sort_values(['hit_rate', 'n'], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11 if margin else 9, max(3.0, 0.34 * len(table) + 1.4)))
    y = dot_interval(ax, table, label_column)
    ax.set_yticks(y, table[label_column])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.7, len(table) - 0.3)
    for yi, row in zip(y, table.itertuples()):
        count_label(ax, yi, margin(row) if margin else f'{row.hits}/{row.n}')
    style(ax, title, subtitle)
    reference_lines(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def consistency_margin(row):
    """hits/picks, games won-lost-tied (+ one-pick games) and first/second-half hit rates, ▲/▼ when both halves agree."""
    halves = '/'.join('–' if np.isnan(value) else f'{value:.0%}' for value in (row.first_half, row.second_half))
    mark = {'wins both halves': '  ▲', 'loses both halves': '  ▼'}.get(row.verdict, '')
    return f'{int(row.hits)}/{int(row.n)}  games {int(row.games_won)}-{int(row.games_lost)}-{int(row.games_tied)} +{int(row.games_single)} one-pick  halves {halves}{mark}'


def plot_sides(picks, path):
    """Over vs under hit rate within each position: shows whether the model's lean is paying off."""
    table = hit_table(picks, ['position', 'chosen_side'])
    positions = sorted(table['position'].dropna().unique())
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(positions) + 1.8))
    for side, color, offset in [('over', BLUE, -0.15), ('under', ORANGE, 0.15)]:
        rows = table[table['chosen_side'] == side].set_index('position').reindex(positions)
        valid = rows['n'].notna().to_numpy()
        rows = rows.reset_index()
        y = np.arange(len(positions)) + offset
        ax.hlines(y[valid], rows['low'][valid], rows['high'][valid], color=color, linewidth=2, alpha=0.45)
        ax.scatter(rows['hit_rate'][valid], y[valid], s=46, color=color, edgecolor='white', linewidth=1.5, zorder=3,
                   label=f'{side.title()} picks')
        for yi, row in zip(y[valid], rows[valid].itertuples()):
            count_label(ax, yi, f'{side} {int(row.hits)}/{int(row.n)}')
    ax.set_yticks(np.arange(len(positions)), positions)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.7, len(positions) - 0.3)
    style(ax, 'Over vs under picks by position', 'Dot = hit rate, bar = 95% interval')
    reference_lines(ax)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.08), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def plot_confidence(picks, path):
    """Does a more confident pick hit more often? Left: model's probability; right: size of the edge."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    picks = picks.copy()
    picks['confidence'] = np.where(picks['chosen_side'] == 'over', picks['p_over'], picks['p_under'])

    scored = picks.dropna(subset=['confidence']).copy()
    # Equal-count bins: calibrated probabilities sit in a narrow band, so fixed-width bins would hold almost every pick.
    scored['bucket'] = pd.qcut(scored['confidence'].rank(method='first'), q=min(5, len(scored)), labels=False)
    table = hit_table(scored, 'bucket').dropna(subset=['n'])
    table = table[table['n'] > 0]
    mids = scored.groupby('bucket')['confidence'].mean().reindex(table['bucket']).to_numpy()
    low, high = 0.5, max(0.55, np.nanmax(mids) + 0.02)
    ax = axes[0]
    ax.plot([low, high], [low, high], color=TEXT_2, linewidth=1, linestyle=':')
    ax.vlines(mids, table['low'], table['high'], color=BLUE, linewidth=2, alpha=0.45)
    ax.scatter(mids, table['hit_rate'], s=46, color=BLUE, edgecolor='white', linewidth=1.5, zorder=3)
    ax.set_xlim(low - 0.005, high)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Model's probability for the side it picked (bin average; {len(table)} bins of "
                  f"~{len(scored) // max(len(table), 1)} picks)", color=TEXT_2)
    ax.set_ylabel('Hit rate', color=TEXT_2)
    style(ax, 'Is the model calibrated?', 'On the dotted line, stated probability = actual hit rate')
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0 if high - low > 0.1 else 1))
    ax.grid(axis='y', color=GRID, linewidth=0.8)

    # Edge size from the model's raw probability (calibration only rescales it), on a standard-deviation scale.
    sized = picks.dropna(subset=['p_over_raw']).copy()
    sized['edge_size'] = np.abs(norm.ppf(sized['p_over_raw'].clip(0.001, 0.999)))
    ax = axes[1]
    style(ax, 'Do bigger edges hit more?', 'Dashed = break-even, dotted = coin flip')
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.grid(axis='x', visible=False)
    if len(sized) >= 8:
        sized['bucket'] = pd.qcut(sized['edge_size'], q=min(4, sized['edge_size'].nunique()), duplicates='drop')
        table = hit_table(sized, 'bucket')
        table = table[table['n'] > 0].reset_index(drop=True)
        labels = [f'{interval.left:.2f}-{interval.right:.2f}' for interval in table['bucket']]
        x = np.arange(len(table))
        ax.vlines(x, table['low'], table['high'], color=BLUE, linewidth=2, alpha=0.45)
        ax.scatter(x, table['hit_rate'], s=46, color=BLUE, edgecolor='white', linewidth=1.5, zorder=3)
        for xi, row in zip(x, table.itertuples()):
            ax.annotate(f'n={row.n}', (xi, row.hit_rate), textcoords='offset points', xytext=(7, -3), fontsize=8, color=TEXT_2)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.4, len(table) - 0.4)
        ax.axhline(BREAK_EVEN, color=TEXT_2, linewidth=1, linestyle='--')
        ax.axhline(0.5, color=TEXT_2, linewidth=1, linestyle=':')
    ax.set_ylim(0, 1)
    ax.set_xlabel('Edge size: |prediction - line| in standard deviations (quartiles)', color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def consistency_table(picks, keys, names):
    """Hit rate per group, with how consistent it is across games and across the two halves of the history.

    Halves: the graded games split by schedule order into an earlier and a later group. A real strength or weakness
    should show up in both; a lucky streak usually shows up in only one.
    """
    order = picks.groupby('matchup')['game_id_x'].min().sort_values().index.tolist()  # game ids run in schedule order
    half = len(order) // 2
    picks = picks.assign(half=np.where(picks['matchup'].isin(order[:half]), 'first', 'second'))
    rows = []
    for key, group in picks.groupby(keys):
        per_game = group.groupby('matchup')['hit'].agg(['mean', 'count'])
        single = int((per_game['count'] == 1).sum())  # one pick can't show a game-level edge: counted apart
        per_game = per_game[per_game['count'] >= 2]
        halves = group.groupby('half')['hit'].agg(['mean', 'count'])
        first = halves['mean'].get('first', np.nan) if halves['count'].get('first', 0) >= 5 else np.nan
        second = halves['mean'].get('second', np.nan) if halves['count'].get('second', 0) >= 5 else np.nan
        if first > 0.5 and second > 0.5:
            verdict = 'wins both halves'
        elif first < 0.5 and second < 0.5:
            verdict = 'loses both halves'
        else:
            verdict = ''
        rows.append({**dict(zip(names, key)), 'hits': int(group['hit'].sum()), 'n': len(group),
                     'games_won': int((per_game['mean'] > 0.5).sum()), 'games_lost': int((per_game['mean'] < 0.5).sum()),
                     'games_tied': int((per_game['mean'] == 0.5).sum()), 'games_single': single,
                     'first_half': first, 'second_half': second, 'verdict': verdict})
    table = pd.DataFrame(rows)
    table['hit_rate'] = table['hits'] / table['n']
    table['low'], table['high'] = wilson(table['hits'], table['n'])
    return table


def market_side_table(picks):
    return consistency_table(picks, ['stat_type_x', 'chosen_side'], ['market', 'side'])


def plot_split_by_side(shown, row_column, rows, title, subtitle, path):
    """Over (blue) and under (orange) dot + interval for each row, consistency details in the right margin.

    rows: row labels in bottom-to-top order.
    """
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 2.0))
    for side, color, offset in [('over', BLUE, -0.17), ('under', ORANGE, 0.17)]:
        side_rows = shown[shown['side'] == side].set_index(row_column).reindex(rows)
        valid = side_rows['n'].notna().to_numpy()
        side_rows = side_rows.reset_index()
        y = np.arange(len(rows)) + offset
        ax.hlines(y[valid], side_rows['low'][valid], side_rows['high'][valid], color=color, linewidth=2, alpha=0.45)
        ax.scatter(side_rows['hit_rate'][valid], y[valid], s=46, color=color, edgecolor='white', linewidth=1.5, zorder=3,
                   label=f'{side.title()} picks')
        for yi, row in zip(y[valid], side_rows[valid].itertuples()):
            count_label(ax, yi, f'{side:<5} {consistency_margin(row)}')
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    style(ax, title, subtitle)
    reference_lines(ax)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.06 * 14 / max(len(rows), 14)), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def side_subtitle(picks, min_picks, what):
    games = picks['matchup'].nunique()
    return (f'{len(picks)} graded picks over {games} games; {what} with {min_picks}+ picks. Margin: hits/picks, games '
            f'won-lost-tied (2+ picks) + games with one pick, first/second-half hit rate; ▲/▼ = above/below 50% in both halves')


def plot_market_side(picks, path, min_picks=MIN_CELL_PICKS):
    """Over and under hit rate for each market, with games won-lost and first/second-half hit rates in the margin."""
    table = market_side_table(picks)
    shown = table[table['n'] >= min_picks]
    if shown.empty:
        return None, table
    # Markets with the best-hitting side at the top (same order as the position figure).
    markets = shown.groupby('market')['hit_rate'].max().sort_values().index.tolist()
    fig = plot_split_by_side(shown, 'market', markets, 'Hit rate by market and side',
                             side_subtitle(picks, min_picks, 'sides'), path)
    return fig, table


def plot_market_position(picks, path, min_picks=MIN_CELL_PICKS):
    """Over and under hit rate for each position + market pair; pairs with the best side at the top."""
    table = consistency_table(picks, ['position', 'stat_type_x', 'chosen_side'], ['position', 'market', 'side'])
    table['pair'] = table['position'] + ' · ' + table['market']
    shown = table[table['n'] >= min_picks]
    if shown.empty:
        return table
    pairs = shown.groupby('pair')['hit_rate'].max().sort_values().index.tolist()
    plot_split_by_side(shown, 'pair', pairs, 'Hit rate by position, market and side',
                       side_subtitle(picks, min_picks, 'sides'), path)
    return table


def print_market_position(table, min_picks=MIN_CELL_PICKS):
    shown = table[table['n'] >= min_picks].sort_values('hit_rate', ascending=False)
    percent = '{:.0%}'.format
    print(f'\nPosition x market x side ({min_picks}+ picks, best first):')
    print(shown[['position', 'market', 'side', 'hits', 'n', 'hit_rate', 'low', 'high', 'games_won', 'games_lost', 'games_tied', 'games_single',
                 'first_half', 'second_half', 'verdict']].to_string(index=False, na_rep='-', formatters={
        'hit_rate': '{:.1%}'.format, 'low': percent, 'high': percent, 'first_half': percent, 'second_half': percent}))


def print_market_side(table, min_picks=MIN_CELL_PICKS):
    shown = table[table['n'] >= min_picks].sort_values('hit_rate')
    percent = '{:.0%}'.format
    print(f'\nMarket x side ({min_picks}+ picks, worst first):')
    print(shown[['market', 'side', 'hits', 'n', 'hit_rate', 'low', 'high', 'games_won', 'games_lost', 'games_tied', 'games_single', 'first_half',
                 'second_half', 'verdict']].to_string(index=False, na_rep='-', formatters={
        'hit_rate': '{:.1%}'.format, 'low': percent, 'high': percent, 'first_half': percent, 'second_half': percent}))


def attach_prizepicks(picks):
    """Add PrizePicks' raw ladder probability for the side the model picked (saved by the probabilities notebook).

    The raw ladder is used, not the notebook's calibrated one: that calibration is fitted on these same graded
    games, so using it here would grade PrizePicks with hindsight.
    """
    picks = picks.copy()
    picks['model_side_p'] = np.where(picks['chosen_side'] == 'over', picks['p_over'], picks['p_under'])
    picks['pp_side_p'] = np.nan
    if not PP_PROBABILITIES_CSV.is_file():
        print(f'\n{PP_PROBABILITIES_CSV.name} not found: run predictions/prizepicks_probabilities.ipynb to compare with PrizePicks.')
        return picks
    ladder = (pd.read_csv(PP_PROBABILITIES_CSV).drop_duplicates('standard_projection_id')
              .set_index('standard_projection_id')['p_over_standard'])
    pp_over = ladder.reindex(picks.index).to_numpy()
    picks['pp_side_p'] = np.where(picks['chosen_side'] == 'over', pp_over, 1 - pp_over)
    return picks


def plot_both_clear(picks, path):
    """Picks where the model AND PrizePicks' own ladder both put the chosen side above break-even."""
    compared = picks.dropna(subset=['model_side_p', 'pp_side_p']).copy()
    if compared.empty:
        print('\nNo graded picks have both a model probability and a PrizePicks ladder yet; skipping the both-clear figure.')
        return None
    compared['model_clears'] = compared['model_side_p'] >= BREAK_EVEN
    compared['pp_clears'] = compared['pp_side_p'] >= BREAK_EVEN
    groups = [
        ('Every pick with a ladder', compared),
        ('Model clears break-even', compared[compared['model_clears']]),
        ('PrizePicks clears break-even', compared[compared['pp_clears']]),
        ('Both clear break-even', compared[compared['model_clears'] & compared['pp_clears']]),
    ]
    table = pd.DataFrame([{'group': name, 'hits': int(rows['hit'].sum()), 'n': len(rows)} for name, rows in groups])
    table['hit_rate'] = table['hits'] / table['n'].where(table['n'] > 0)
    table['low'], table['high'] = wilson(table['hits'], table['n'].where(table['n'] > 0))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1.1, 1]})
    ax = axes[0]
    shown = table[table['n'] > 0].iloc[::-1].reset_index(drop=True)  # "Both" on top
    y = dot_interval(ax, shown, 'group')
    ax.set_yticks(y, shown['group'])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.7, len(shown) - 0.3)
    for yi, row in zip(y, shown.itertuples()):
        count_label(ax, yi, f'{row.hits}/{row.n}')
    style(ax, 'Do picks both sources like hit more?',
          f'Side = model\'s pick; PrizePicks = raw ladder P for that side. Break-even {BREAK_EVEN:.1%}')
    reference_lines(ax)

    ax = axes[1]
    # Fit both axes to the data (PrizePicks' ladder rarely strays far from 50%; the model ranges much wider).
    x_low = min(compared['pp_side_p'].min(), BREAK_EVEN) - 0.02
    x_high = max(compared['pp_side_p'].max(), BREAK_EVEN + 0.05) + 0.02
    y_low = min(compared['model_side_p'].min(), BREAK_EVEN) - 0.02
    y_high = min(1.0, compared['model_side_p'].max() + 0.02)
    ax.add_patch(plt.Rectangle((BREAK_EVEN, BREAK_EVEN), x_high - BREAK_EVEN, y_high - BREAK_EVEN,
                               color=BLUE, alpha=0.07, linewidth=0, zorder=0))
    ax.text(x_high - 0.005, y_high - 0.005, 'both clear', ha='right', va='top', fontsize=9, color=TEXT_2)
    for hit, color, marker, label in [(1, BLUE, 'o', 'Hit'), (0, ORANGE, 'X', 'Miss')]:
        rows = compared[compared['hit'] == hit]
        ax.scatter(rows['pp_side_p'], rows['model_side_p'], s=40, color=color, marker=marker, edgecolor='white',
                   linewidth=0.8, alpha=0.85, label=f'{label} ({len(rows)})', zorder=3)
    ax.axvline(BREAK_EVEN, color=TEXT_2, linewidth=1, linestyle='--')
    ax.axhline(BREAK_EVEN, color=TEXT_2, linewidth=1, linestyle='--')
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    style(ax, 'Every graded pick with a ladder', 'Dashed lines = break-even; top-right box = both clear')
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_xlabel("PrizePicks' probability for the model's side", color=TEXT_2)
    ax.set_ylabel("Model's probability for its side", color=TEXT_2)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.12), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')

    both =compared[compared['model_clears'] & compared['pp_clears']]
    print(f"\nBoth clear break-even: {int(both['hit'].sum())}/{len(both)} hit "
          f"(vs {int(compared['hit'].sum())}/{len(compared)} for every pick with a ladder)")
    if len(both):
        both = both.assign(average_side_p=(both['model_side_p'] + both['pp_side_p']) / 2)
        print(both[['matchup', 'player_name_x', 'stat_type_x', 'line_score_x', 'chosen_side', 'model_side_p', 'pp_side_p',
                    'average_side_p', 'actual_stat', 'hit']].sort_values('average_side_p', ascending=False)
              .to_string(index=False, float_format='{:.3f}'.format))
    return fig


def print_summary(picks, pushes):
    n, hits = len(picks), int(picks['hit'].sum())
    low, high = wilson(hits, n)
    print(f'\nOverall: {hits}/{n} = {hits / n:.1%} (95% interval {low:.1%}-{high:.1%}), {pushes} pushes excluded; '
          f'break-even {BREAK_EVEN:.1%}')
    print(f"Over picks:  {hit_table(picks, 'chosen_side').set_index('chosen_side').loc['over', 'hit_rate']:.1%} "
          f"| Under picks: {hit_table(picks, 'chosen_side').set_index('chosen_side').loc['under', 'hit_rate']:.1%}")
    games = hit_table(picks, 'matchup')
    print('\nBy game:\n' + games[['matchup', 'hits', 'n', 'hit_rate']].to_string(index=False, float_format='{:.1%}'.format))
    errors = picks.assign(abs_error=(picks['actual_stat'] - picks['predicted_stat']).abs())
    markets = hit_table(picks, 'stat_type_x').merge(
        errors.groupby('stat_type_x')['abs_error'].mean().rename('mean_abs_error').reset_index(), on='stat_type_x')
    print('\nBy market (best first):\n' + markets.sort_values('hit_rate', ascending=False)[
        ['stat_type_x', 'hits', 'n', 'hit_rate', 'low', 'high', 'mean_abs_error']].to_string(
        index=False, float_format='{:.2f}'.format))


def main():
    args = parse_args()
    warnings.filterwarnings('ignore')
    pd.set_option('display.width', 160)
    sources = prediction_sources(args.predictions)
    predictions = collect_predictions(sources)
    existing = pd.read_csv(HISTORY_CSV, index_col='projection_id') if HISTORY_CSV.is_file() else pd.DataFrame()
    labels = label_predictions(predictions, existing) if len(predictions) else pd.DataFrame()
    if len(labels):
        history = update_history(predictions.drop(columns='_source'), labels)
    else:
        print('No new picks to grade.')
        history = existing
    history = recalibrate_history(history, raw=args.raw)
    history[HISTORY_COLUMNS].to_csv(HISTORY_CSV)

    graded = history[history['actual_side'].isin(['over', 'under', 'push'])].copy()
    pushes = int((graded['actual_side'] == 'push').sum())
    picks = graded[graded['actual_side'] != 'push'].copy()
    picks['hit'] = (picks['chosen_side'] == picks['actual_side']).astype(int)
    picks['position'] = picks['position'].fillna('unknown')
    if picks.empty:
        print('No graded picks yet.')
        return
    print_summary(picks, pushes)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    games = picks['matchup'].nunique()
    note = f'{len(picks)} graded picks over {games} game{"s" if games != 1 else ""}. Dot = hit rate, bar = 95% interval, right = hits/picks'
    plot_ranked(hit_table(picks, 'stat_type_x'), 'stat_type_x', 'Hit rate by market', note,
                FIGURE_DIR / 'hit_rate_by_market.png', not args.no_show)
    players = hit_table(picks, 'player_name_x')
    players = players[players['n'] >= MIN_PLAYER_PICKS].nlargest(MAX_PLAYERS, 'n', keep='first')
    if len(players):
        plot_ranked(players, 'player_name_x', f'Hit rate for the {len(players)} most-picked players',
                    f'Players with the most graded picks ({MIN_PLAYER_PICKS}+ each). Dot = hit rate, bar = 95% interval, '
                    f'right = hits/picks', FIGURE_DIR / 'hit_rate_by_player.png', not args.no_show)
    plot_sides(picks, FIGURE_DIR / 'hit_rate_by_position_and_side.png')
    _, market_side = plot_market_side(picks, FIGURE_DIR / 'hit_rate_by_market_and_side.png')
    print_market_side(market_side)
    pair_results = plot_market_position(picks, FIGURE_DIR / 'hit_rate_by_position_and_market.png')
    print_market_position(pair_results)
    # Read by predictions/prizepicks_probabilities.ipynb to keep only agreed picks in winning position/market/side pairs.
    pair_results.drop(columns='pair').assign(break_even=BREAK_EVEN, games=picks['matchup'].nunique()).to_csv(
        PAIR_RESULTS_CSV, index=False)
    plot_confidence(picks, FIGURE_DIR / 'confidence_and_edge.png')
    plot_both_clear(attach_prizepicks(picks), FIGURE_DIR / 'both_clear_break_even.png')
    print(f'\nFigures saved to {FIGURE_DIR}')
    if args.no_show:
        plt.close('all')
    else:
        plt.show()


if __name__ == '__main__':
    main()
