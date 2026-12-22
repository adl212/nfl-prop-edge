"""Logistic second stage for P(over), tested on the hold-out weeks against the current calibration.

  py evaluation/second_stage.py            # hold out the last 5 walk-forward weeks
  py evaluation/second_stage.py --weeks 4

The current calibration is  P(over) = σ(a + b·logit(p_raw) + u[market] + Σ c·context).
The second stage adds inputs known before kickoff, each with its own penalized weight:

  b[market]      a slope per market, shrunk toward the shared slope: how much the model's opinion is worth in each
                 market (replaces the yes/no "best markets" filter)
  form_season    (player's season average before this game − line) / market scale
  form_recent    (player's last-3 average − line) / market scale
  line_move      (line − the player's previous line in this market) / market scale

Market scale = standard deviation of (actual − line) for that market on the training weeks. Player form comes from
nflverse weekly box scores (regular season, games before this one, same season, at least 2 games), so it is defined
the same way for every market and for past and live lines.

Both models are fitted on the earlier weeks only (penalties chosen by leave-one-week-out log loss) and scored once
on the held-out weeks. Three versions are compared so the source of any gain is visible:
  A  current calibration (the notebook's own code)
  B  A + per-market slopes
  C  B + player form and line-move size
Nothing here trains the projection model; it refits small logistic models on saved walk-forward predictions.
Writes outputs/second_stage_holdout.json.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from evaluation.holdout_check import load_inputs  # noqa: E402
from evaluation.label_projections import COMBINED_TARGETS, DIRECT_TARGETS  # noqa: E402
from shared.project_paths import OUTPUT_DIR  # noqa: E402

SUMMARY_JSON = OUTPUT_DIR / 'second_stage_holdout.json'
FORM_MIN_GAMES = 2
FEATURE_CLIP = 3.0
PENALTY_GRID = {'market_intercept': (3.0, 30.0, np.inf), 'market_slope': (3.0, 30.0, 300.0, np.inf),
                'extra': (3.0, 30.0, 300.0, np.inf)}
TOP_SHARE = 0.2
FLEX5_BREAK_EVEN = 0.543


# ---- Player form from nflverse box scores ----------------------------------------------------------------------
def market_values(stats):
    """Long table (player_id, season, week, stat_type, value) of every PrizePicks market's box-score value."""
    number = lambda column: pd.to_numeric(stats[column], errors='coerce') if column in stats else pd.Series(np.nan, index=stats.index)
    columns = {market: number(column) for market, column in DIRECT_TARGETS.items()}
    for market, parts in COMBINED_TARGETS.items():
        columns[market] = sum(number(part) for part in parts)
    attempts, carries = number('attempts'), number('carries')
    columns['Completion Percentage'] = (number('completions') / attempts * 100).where(attempts > 0)
    columns['Rush Yards Per Carry'] = (number('rushing_yards') / carries).where(carries > 0)
    columns['Kicking Points'] = number('fg_made') * 3 + number('pat_made')
    pieces = [((number('completions') / attempts) - 0.3) * 5, ((number('passing_yards') / attempts) - 3) * 0.25,
              (number('passing_tds') / attempts) * 20, 2.375 - (number('passing_interceptions') / attempts) * 25]
    columns['Passer Rating'] = (sum(piece.clip(0, 2.375) for piece in pieces) / 6 * 100).where(attempts > 0)
    wide = pd.DataFrame(columns)
    wide[['player_id', 'season', 'week']] = stats[['player_id', 'season', 'week']].to_numpy()
    long = wide.melt(id_vars=['player_id', 'season', 'week'], var_name='stat_type', value_name='value').dropna(subset=['value'])
    long['season'] = long['season'].astype(int)
    long['week'] = long['week'].astype(int)
    return long


def player_form(seasons):
    """Per player, market and game: season average and last-3 average of the games before it (same season)."""
    import nflreadpy as nfl
    stats = nfl.load_player_stats(seasons=sorted(seasons), summary_level='week').to_pandas()
    if 'season_type' in stats:
        stats = stats[stats['season_type'] == 'REG']
    long = market_values(stats).sort_values(['player_id', 'stat_type', 'season', 'week'])
    grouped = long.groupby(['player_id', 'stat_type', 'season'], sort=False)['value']
    long['games_before'] = grouped.cumcount()
    before = grouped.cumsum() - long['value']                      # sum of the earlier games this season
    long['season_mean'] = (before / long['games_before']).where(long['games_before'] > 0)
    last3 = pd.concat([grouped.shift(k) for k in (1, 2, 3)], axis=1)
    long['recent_mean'] = last3.mean(axis=1)                       # mean of up to the last 3 earlier games
    return long


# ---- The logistic models --------------------------------------------------------------------------------------
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    return np.log(p / (1 - p))


def fit_logistic(design, y, ridge):
    """Penalized logistic regression by Newton steps; ridge[j] = inf fixes coefficient j at 0."""
    theta = np.zeros(design.shape[1])
    free = np.flatnonzero(np.isfinite(ridge))
    X = design[:, free]
    penalty = ridge[free] + 1e-6
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ theta[free])))
        gradient = X.T @ (p - y) + penalty * theta[free]
        hessian = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        theta[free] -= step
        if np.abs(step).max() < 1e-9:
            break
    return theta


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class SecondStage:
    """Design: [1, logit p_raw, market intercepts..., market slope deviations..., extra inputs...]."""

    def __init__(self, markets, extra_names):
        self.markets = list(markets)
        self.extra_names = list(extra_names)

    def design(self, x, markets, extras):
        n, m = len(x), len(self.markets)
        index = np.array([self.markets.index(k) if k in self.markets else -1 for k in markets])
        onehot = np.zeros((n, m))
        known = index >= 0
        onehot[np.flatnonzero(known), index[known]] = 1.0
        return np.column_stack([np.ones(n), x, onehot, onehot * x[:, None], extras])

    def ridge(self, penalties):
        m, e = len(self.markets), len(self.extra_names)
        return np.concatenate([[0.0, 0.0], np.full(m, penalties['market_intercept']), np.full(m, penalties['market_slope']),
                               np.full(e, penalties['extra'])])

    def describe(self, theta):
        m = len(self.markets)
        return {'intercept': float(theta[0]), 'slope': float(theta[1]),
                'market_intercepts': {k: float(v) for k, v in zip(self.markets, theta[2:2 + m])},
                'market_slopes': {k: float(theta[1] + v) for k, v in zip(self.markets, theta[2 + m:2 + 2 * m])},
                'extra': {k: float(v) for k, v in zip(self.extra_names, theta[2 + 2 * m:])}}


def choose_penalties(model, design, y, weeks, grid):
    """Leave-one-week-out log loss over the grid; ties go to the stronger penalty."""
    scores = {}
    for values in itertools.product(*grid.values()):
        penalties = dict(zip(grid, values))
        ridge = model.ridge(penalties)
        held = np.empty(len(y))
        for week in np.unique(weeks):
            test = weeks == week
            theta = fit_logistic(design[~test], y[~test], ridge)
            held[test] = 1 / (1 + np.exp(-(design[test] @ theta)))
        scores[values] = log_loss(y, held)
    best = min(scores, key=lambda v: (round(scores[v], 6), *[-x for x in v]))
    return dict(zip(grid, best)), scores[best]


# ---- Scoring ----------------------------------------------------------------------------------------------------
def scores(y, p, week, top_threshold, label):
    hit = ((p > 0.5) == (y == 1)).astype(float)
    top = np.abs(p - 0.5) >= top_threshold
    rng, diffs = np.random.default_rng(11), []
    weeks = np.unique(week)
    for _ in range(2000):
        chosen = rng.choice(weeks, len(weeks))
        rows = np.concatenate([np.flatnonzero(top & (week == w)) for w in chosen])
        diffs.append(hit[rows].mean() if len(rows) else np.nan)
    return {'model': label, 'log_loss': log_loss(y, p), 'hit_rate': float(hit.mean()), 'top_picks': int(top.sum()),
            'top_hit_rate': float(hit[top].mean()) if top.any() else None,
            'top_hit_ci': [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
            'top_under_share': float((p[top] < 0.5).mean()) if top.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weeks', type=int, default=None, help='number of most recent weeks to hold out (default: the notebook value)')
    args = parser.parse_args()
    started = time.time()
    ns, walk_forward, line_context = load_inputs(args.weeks)

    lines = walk_forward.with_columns(pl.col('p_over_raw').fill_nan(None)).filter(
        pl.col('p_over_raw').is_not_null() & pl.col('actual_side').is_in(['over', 'under'])
    ).with_columns((pl.col('season') * 100 + pl.col('week')).alias('week_id'))
    week_ids = sorted(lines['week_id'].unique().to_list())
    held = set(week_ids[-ns['HOLDOUT_WEEKS']:])
    is_test = lines['week_id'].is_in(sorted(held)).to_numpy()

    # Inputs for every line.
    form = player_form(set(lines['season'].to_list()))
    keyed = lines.select('player_id', 'stat_type', 'season', 'week', 'line_score').to_pandas()
    keyed = keyed.merge(form[['player_id', 'stat_type', 'season', 'week', 'value', 'games_before', 'season_mean', 'recent_mean']],
                        on=['player_id', 'stat_type', 'season', 'week'], how='left')
    assert len(keyed) == lines.height, 'player form must match one row per line'
    actual_minus_line = keyed['value'] - keyed['line_score']
    train_frame = keyed[~is_test]
    scale = (actual_minus_line[~is_test].groupby(train_frame['stat_type']).std()).to_dict()
    market_scale = keyed['stat_type'].map(scale).fillna(np.nanmedian(list(scale.values()))).to_numpy()
    enough = (keyed['games_before'] >= FORM_MIN_GAMES).to_numpy()
    line = keyed['line_score'].to_numpy()
    clip = lambda v: np.clip(np.nan_to_num(v), -FEATURE_CLIP, FEATURE_CLIP)
    form_season = clip(np.where(enough, (keyed['season_mean'].to_numpy() - line) / market_scale, 0.0))
    form_recent = clip(np.where(enough, (keyed['recent_mean'].to_numpy() - line) / market_scale, 0.0))
    previous = ns['previous_line_values'](lines, line_context)
    line_move = clip((line - previous) / market_scale)
    context = ns['line_context_matrix'](lines, line_context)
    extras = np.column_stack([form_season, form_recent, line_move, context])
    extra_names = ['form_season', 'form_recent', 'line_move'] + list(ns['CONTEXT_TERMS'])
    print(f"Player form found for {enough.mean():.0%} of lines (>= {FORM_MIN_GAMES} earlier games this season)")

    y = (lines['actual_side'] == 'over').to_numpy().astype(float)
    x = logit(lines['p_over_raw'].to_numpy())
    markets = np.array(lines['stat_type'].to_list(), dtype=object)
    weeks = lines['week_id'].to_numpy()
    train, test = ~is_test, is_test

    # A: the current calibration, fitted with the notebook's own code on the training weeks.
    theta_a, calibration = ns['fit_p_over_calibration'](ns['calibration_rows'](None, lines.filter(pl.Series(train)), line_context))
    names = list(calibration['market_intercepts'])
    index = np.array([names.index(k) if k in names else -1 for k in markets])
    p_a = ns['_recalibrated'](theta_a, ns['_calibration_logit'](lines['p_over_raw'].to_numpy()), index, context)

    results, coefficients = [], {}
    p_models = {'A current calibration': p_a}
    for label, use in (('B + market slopes', ['line_raised_catch', 'line_raised_other', 'line_size', 'division_game', 'big_spread']),
                       ('C + form and line move', extra_names)):
        keep = [extra_names.index(name) for name in use]
        model = SecondStage(sorted(set(markets[train])), [extra_names[i] for i in keep])
        design = model.design(x, markets, extras[:, keep])
        penalties, held_out = choose_penalties(model, design[train], y[train], weeks[train], PENALTY_GRID)
        theta = fit_logistic(design[train], y[train], model.ridge(penalties))
        p_models[label] = 1 / (1 + np.exp(-(design @ theta)))
        coefficients[label] = {'penalties': {k: (None if np.isinf(v) else v) for k, v in penalties.items()},
                               'leave_one_week_out_log_loss': held_out, **model.describe(theta)}

    base_rate = y[train].mean()
    print(f"\nHeld-out weeks {sorted(held)} ({test.sum():,} lines), fitted on {len(week_ids) - len(held)} earlier weeks "
          f"({train.sum():,} lines). Base-rate log loss {log_loss(y[test], np.full(test.sum(), base_rate)):.4f}; "
          f"always-under {1 - y[test].mean():.1%}.")
    print(f"{'model':<26}{'log loss':>10}{'hit':>8}{'top picks':>11}{'top hit':>9}{'  95% (weeks)':>16}{'unders':>8}")
    for label, p in p_models.items():
        threshold = float(np.quantile(np.abs(p[train] - 0.5), 1 - TOP_SHARE))
        row = scores(y[test], p[test], weeks[test], threshold, label)
        results.append(row)
        print(f"{label:<26}{row['log_loss']:>10.4f}{row['hit_rate']:>8.1%}{row['top_picks']:>11,}{row['top_hit_rate']:>9.1%}"
              f"   {row['top_hit_ci'][0]:.1%}-{row['top_hit_ci'][1]:.1%}{row['top_under_share']:>8.0%}")
    print(f"(top picks: confidence above the training weeks' top {TOP_SHARE:.0%}; Flex 5 breaks even at {FLEX5_BREAK_EVEN:.1%} per leg)")

    final = coefficients['C + form and line move']
    print('\nVersion C weights (logit; + favours the over):')
    print('  ' + ', '.join(f"{k} {v:+.3f}" for k, v in final['extra'].items()))
    print('  market slopes on logit(p_raw): ' + ', '.join(f"{k} {v:.2f}" for k, v in sorted(final['market_slopes'].items(), key=lambda kv: -kv[1])))
    print(f"  penalties: {final['penalties']}")

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps({'holdout_weeks': sorted(int(w) for w in held), 'results': results,
                                        'coefficients': coefficients, 'market_scale': scale}, indent=2, default=float),
                            encoding='utf-8')
    print(f'\nSaved {SUMMARY_JSON} ({time.time() - started:.0f}s)')


if __name__ == '__main__':
    main()
