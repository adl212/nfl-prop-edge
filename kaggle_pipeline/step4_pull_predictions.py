"""Download projection_predictions.csv from the latest saved run of the Kaggle notebook.

Usage:  py kaggle_pipeline/step4_pull_predictions.py [--dest data/projection_predictions.csv]

Also downloads p_over_calibration.json (the calibration the notebook applied to p_over) to data/,
which evaluation/calculate_projection_error.py uses to recalibrate past picks, and the walk-forward backfill
(walk_forward_predictions.csv, walk_forward_summary.json) when the run produced it, and the fitted
models (model_bundle.pkl) after a full run.

Kaggle only exposes outputs of a *saved version* ("Save Version" -> "Save & Run All"),
not of an interactive editor session.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.line_outliers import add_outlier_flags, print_suspects  # noqa: E402
from shared.project_paths import (BOARD_JSON, CALIBRATION_JSON, KAGGLE_PREDICTIONS_CSV, LINE_MODELS_JSON, MODEL_BUNDLE, PREDICTIONS_CSV,  # noqa: E402
                                  PREDICTION_ARCHIVE_DIR, WALK_FORWARD_CSV, WALK_FORWARD_SUMMARY_JSON)
from shared.tacos import apply_tacos, board_tacos, print_tacos  # noqa: E402

KERNEL = 'adl212/nfl-prizepicks-line-edge'
OUTPUT_NAME = PREDICTIONS_CSV.name


def kaggle_api():
    try:
        # Verify HTTPS against the Windows certificate store, which trusts the root that
        # Norton's SSL scanning re-signs traffic with (Python's bundled list does not).
        import truststore  # pip install truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi  # pip install kaggle six

    api = KaggleApi()
    api.authenticate()
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dest', type=Path, default=PREDICTIONS_CSV)
    args = parser.parse_args()
    download_predictions(kaggle_api(), args.dest)


def download_predictions(api, dest=PREDICTIONS_CSV):
    dest = Path(dest)
    try:
        status = api.kernels_status(KERNEL)
        print(f'Latest version of {KERNEL}: {getattr(status, "status", status)}')
        if getattr(status, 'failure_message', None):
            print(f'  failure message: {status.failure_message}')
    except Exception as error:  # status is informational only
        print(f'Could not read notebook status ({error}); continuing.')

    if not download_output(api, OUTPUT_NAME, dest):
        raise SystemExit(
            f'{OUTPUT_NAME} is not among the outputs of the latest saved version of {KERNEL}. '
            'Run "Save Version -> Save & Run All" on Kaggle and wait for it to finish.'
        )

    predictions = pd.read_csv(dest, low_memory=False)
    if {'predicted_stat', 'line_score', 'validation_residual_std'} <= set(predictions.columns):
        if dest == PREDICTIONS_CSV:
            shutil.copyfile(dest, KAGGLE_PREDICTIONS_CSV)  # the untouched Kaggle output: every rescore starts from it
        predictions = add_outlier_flags(predictions)
        predictions.to_csv(dest, index=False)
    header = list(predictions.columns)
    print(f'Saved {dest} ({len(predictions):,} rows, {len(header)} columns)')
    if 'model_suspect' in predictions.columns:
        print_suspects(predictions)
    if 'p_over' not in header:
        print('Warning: no p_over column; this output may come from an older notebook version.')
    if download_output(api, CALIBRATION_JSON.name, CALIBRATION_JSON):
        print(f'Saved {CALIBRATION_JSON}')
    else:
        print(f'No {CALIBRATION_JSON.name} in this run (older notebook version); kept any existing local copy.')
    if download_output(api, LINE_MODELS_JSON.name, LINE_MODELS_JSON):
        print(f'Saved {LINE_MODELS_JSON} (predictions/rescore_lines.py can now reprice moved lines)')
        if BOARD_JSON.is_file() and 'line_model' in predictions.columns:  # promo lines: price the discounted number
            predictions = apply_tacos(predictions, board_tacos(BOARD_JSON), json.loads(LINE_MODELS_JSON.read_text(encoding='utf-8')))
            predictions.to_csv(dest, index=False)
            print_tacos(predictions)
    if dest == PREDICTIONS_CSV:  # evaluation/calculate_projection_error.py grades every archived file once its games are final
        PREDICTION_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        archived = PREDICTION_ARCHIVE_DIR / f"projection_predictions_{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%MZ}.csv"
        shutil.copyfile(dest, archived)
        print(f'Archived {archived.name}')
    if download_output(api, MODEL_BUNDLE.name, MODEL_BUNDLE):  # full runs only; predict-only runs keep the local copy
        print(f'Saved {MODEL_BUNDLE} ({MODEL_BUNDLE.stat().st_size / 1e6:.0f} MB; kaggle_pipeline/run_pipeline.py --predict-only can now '
              'score new boards without retraining)')
    for path in (WALK_FORWARD_CSV, WALK_FORWARD_SUMMARY_JSON):  # only when the run did the walk-forward backfill
        if download_output(api, path.name, path):
            print(f'Saved {path}')


def download_output(api, name, dest):
    """Copy one output file of the latest saved version to dest; False when the run has no such file."""
    pattern = rf'(^|/){name.replace(".", r"\.")}$'
    with tempfile.TemporaryDirectory() as tmp:
        token, files = None, []
        while True:  # output listings are paged; stop once the file is found
            files, token = api.kernels_output(KERNEL, tmp, file_pattern=pattern, force=True, page_token=token, page_size=100)
            if files or not token:
                break
        if not files:
            return False
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(files[0]), dest)
    return True


if __name__ == '__main__':
    main()
