"""Run the eight stages and show their own results without starting a web server."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peakhour import Run


def show_results(path):
    # A VS Code task explicitly requests a tab. Terminal users get the printed path.
    if os.environ.get('PEAKHOUR_RESULTS_TAB') != '1':
        return
    code = shutil.which('code')
    if code:
        try:
            result = subprocess.run([code, '--reuse-window', str(path)], timeout=15,
                                    capture_output=True, check=False)
            if result.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
    print('Open the Results.md file shown above in the VS Code Explorer.')


if __name__ == '__main__':
    run = Run()
    for number in range(1, 9):
        run.stage(number)
    show_results(run.report)
