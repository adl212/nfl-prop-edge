"""PrizePicks tacos: promo lines cut well below the real line.

On the board a taco keeps the original number in line_score; the number on offer is flash_sale_line_score. Scoring it
as a regular line therefore prices a bet nobody can make. Here it is priced at the discounted line, over only.

    logit P(over taco line) = logit P_cal(over original line) + [logit P_raw(taco line) - logit P_raw(original line)]

The original line is a normal market line, so the normal calibration applies there; the discount then moves it by the
model's own distribution. The calibration is not applied at the discounted line: it was fitted on market lines and
would shrink a deliberate discount back toward 50%.

Checked on 1,932 past yardage lines cut by about 28% on paper: log loss 0.5815 this way, 0.6069 with the raw
probability, 0.6497 with the calibration applied at the cut line. Real tacos are hand-picked, so they may do worse.
"""
import json

import numpy as np
import pandas as pd

from shared.line_pricing import raw_p_over

TACO_COLUMNS = ['is_taco', 'taco_original_line']


def as_id(values):
    return pd.Series(values).astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def board_tacos(json_file):
    """{projection_id: discounted line} for the promo lines of a board JSON."""
    with open(json_file, encoding='utf-8') as file:
        data = json.load(file)['data']
    tacos = {}
    for item in data:
        attributes = item.get('attributes', {})
        line = attributes.get('flash_sale_line_score')
        if item.get('type') == 'projection' and attributes.get('odds_type') == 'standard' and line is not None:
            tacos[str(item['id'])] = float(line)
    return tacos


def _logit(p, clip):
    p = np.clip(p, clip, 1 - clip)
    return np.log(p / (1 - p))


def apply_tacos(frame, tacos, export):
    """Move taco rows, already priced at their original line, to the discounted line. Other rows are unchanged."""
    frame = frame.copy()
    discounted = as_id(frame['projection_id']).map(tacos).to_numpy(float)
    is_taco = np.isfinite(discounted)
    frame['is_taco'] = is_taco
    frame['taco_original_line'] = np.where(is_taco, frame['line_score'].astype(float), np.nan)
    if not is_taco.any():
        return frame
    original = frame.loc[is_taco].copy()
    cut = original.assign(line_score=discounted[is_taco])
    raw = raw_p_over(cut, export['models'])
    clip = export['clip']
    logit = (_logit(original['p_over'].to_numpy(float), clip) + _logit(raw, clip)
             - _logit(original['p_over_raw'].to_numpy(float), clip))
    p_over = 1 / (1 + np.exp(-logit))
    from scipy.special import ndtri
    values = {'line_score': discounted[is_taco], 'p_over_raw': raw, 'p_over': p_over, 'p_under': 1 - p_over,
              'edge_vs_line': original['predicted_stat'].to_numpy(float) - discounted[is_taco],
              'standardized_line_edge': ndtri(np.clip(p_over, 0.001, 0.999)), 'allowed_wager_types': 'over',
              'model_lean': np.where(np.isnan(p_over), 'unscored', np.where(p_over > 0.5, 'over', 'no_pick'))}
    for column, value in values.items():
        frame.loc[is_taco, column] = value
    return frame


def print_tacos(frame):
    for row in frame[frame['is_taco']].itertuples():
        chance = 'not scored by the model' if pd.isna(row.p_over) else (
            f'projection {row.predicted_stat:.1f}, estimated P(over) {row.p_over:.0%}')
        warning = '; the model is probably missing something' if getattr(row, 'model_suspect', False) else ''
        print(f'Taco: {row.player_name} {row.stat_type} over {row.line_score:g} (was {row.taco_original_line:g}): {chance}{warning}')
