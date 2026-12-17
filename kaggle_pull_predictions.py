"""Download projection_predictions.csv from the latest saved run of the Kaggle notebook.

Usage:  py kaggle_pull_predictions.py [--dest data/projection_predictions.csv]

Also downloads p_over_calibration.json (the calibration the notebook applied to p_over) to data/,
which calculate_projection_error.py uses to recalibrate past picks, and the walk-forward backfill
(walk_forward_predictions.csv, walk_forward_summary.json) when the run produced it, and the fitted
models (model_bundle.pkl) after a full run.

Kaggle only exposes outputs of a *saved version* ("Save Version" -> "Save & Run All"),
not of an interactive editor session.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from project_paths import (CALIBRATION_JSON, LINE_MODELS_JSON, MODEL_BUNDLE, PREDICTIONS_CSV, WALK_FORWARD_CSV,
                           WALK_FORWARD_SUMMARY_JSON)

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

    with open(dest, encoding='utf-8') as f:
        header = f.readline().strip().split(',')
        rows = sum(1 for _ in f)
    print(f'Saved {dest} ({rows:,} rows, {len(header)} columns)')
    if 'p_over' not in header:
        print('Warning: no p_over column; this output may come from an older notebook version.')
    if download_output(api, CALIBRATION_JSON.name, CALIBRATION_JSON):
        print(f'Saved {CALIBRATION_JSON}')
    else:
        print(f'No {CALIBRATION_JSON.name} in this run (older notebook version); kept any existing local copy.')
    if download_output(api, LINE_MODELS_JSON.name, LINE_MODELS_JSON):
        print(f'Saved {LINE_MODELS_JSON} (rescore_lines.py can now reprice moved lines)')
    if download_output(api, MODEL_BUNDLE.name, MODEL_BUNDLE):  # full runs only; predict-only runs keep the local copy
        print(f'Saved {MODEL_BUNDLE} ({MODEL_BUNDLE.stat().st_size / 1e6:.0f} MB; run_pipeline.py --predict-only can now '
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
