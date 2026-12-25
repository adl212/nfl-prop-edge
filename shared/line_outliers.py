"""Flag lines where the model is probably missing something.

line_gap_z is how far the projection sits from the line, in the model's own residual standard deviations:
    (predicted_stat + validation_residual_mean - line_score) / validation_residual_std
A line far from the projection usually means PrizePicks knows something the model does not: a role change (a
backup who now starts, a starter retiring), news after the data was pulled, or a stat the model does not cover
(kickers' Fantasy Score, which the model projects without kicking points).

Walk-forward check (graded past lines, v60):
    projection 0.5-1 sd below the line   525 lines, model side won 56.6%
    more than 1.5 sd below               46 lines, model side won 45.7%
    more than 2 sd below                 13 lines, model side won 30.8%
The far groups are small, so their exact rates are uncertain, but there is no sign that a huge gap is a real edge.
Gaps above the line this large have not occurred in the past lines; they are flagged too, as a precaution.
Flagged lines keep their probabilities, but the entry builder leaves them out.
"""
import numpy as np
import pandas as pd

OUTLIER_Z = 1.5


def line_gap_z(frame):
    """Gap between projection and line in residual standard deviations (NaN when either is missing)."""
    predicted = pd.to_numeric(frame['predicted_stat'], errors='coerce')
    line = pd.to_numeric(frame['line_score'], errors='coerce')
    mean = pd.to_numeric(frame.get('validation_residual_mean', 0.0), errors='coerce')
    sigma = pd.to_numeric(frame['validation_residual_std'], errors='coerce')
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (predicted + np.nan_to_num(mean) - line) / sigma.where(sigma > 0)
    return z


def add_outlier_flags(frame, threshold=OUTLIER_Z):
    """Add line_gap_z and model_suspect (True when |line_gap_z| > threshold) to a predictions frame."""
    frame = frame.copy()
    frame['line_gap_z'] = line_gap_z(frame)
    frame['model_suspect'] = frame['line_gap_z'].abs() > threshold
    return frame


def describe_suspects(frame, limit=20):
    """One line per flagged row, biggest gaps first."""
    flagged = frame[frame['model_suspect']].sort_values('line_gap_z', key=np.abs, ascending=False)
    lines = [f"  {row.player_name} {row.stat_type} {row.line_score:g}: projection {row.predicted_stat:.1f} "
             f"({row.line_gap_z:+.1f} sd)" for row in flagged.head(limit).itertuples()]
    if len(flagged) > limit:
        lines.append(f'  ... and {len(flagged) - limit} more')
    return lines


def print_suspects(frame, threshold=OUTLIER_Z):
    flagged = int(frame['model_suspect'].sum())
    if flagged:
        print(f'{flagged} line(s) more than {threshold:g} sd from the projection: the model is probably missing '
              'something (role change, news, uncovered stat). Check before betting either side:')
        print('\n'.join(describe_suspects(frame)))
