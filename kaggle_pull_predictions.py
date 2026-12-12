"""Download projection_predictions.csv from the latest saved run of the Kaggle notebook.

Usage:  py kaggle_pull_predictions.py [--dest data/projection_predictions.csv]

Kaggle only exposes outputs of a *saved version* ("Save Version" -> "Save & Run All"),
not of an interactive editor session.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from project_paths import PREDICTIONS_CSV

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

    pattern = rf'(^|/){OUTPUT_NAME.replace(".", r"\.")}$'
    with tempfile.TemporaryDirectory() as tmp:
        token, files = None, []
        while True:  # output listings are paged; stop once the file is found
            files, token = api.kernels_output(KERNEL, tmp, file_pattern=pattern, force=True, page_token=token, page_size=100)
            if files or not token:
                break
        if not files:
            raise SystemExit(
                f'{OUTPUT_NAME} is not among the outputs of the latest saved version of {KERNEL}. '
                'Run "Save Version -> Save & Run All" on Kaggle and wait for it to finish.'
            )
        downloaded = Path(files[0])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(downloaded, dest)

    with open(dest, encoding='utf-8') as f:
        header = f.readline().strip().split(',')
        rows = sum(1 for _ in f)
    print(f'Saved {dest} ({rows:,} rows, {len(header)} columns)')
    if 'p_over' not in header:
        print('Warning: no p_over column; this output may come from an older notebook version.')


if __name__ == '__main__':
    main()
