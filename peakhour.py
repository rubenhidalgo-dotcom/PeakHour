"""Run the eight stages from a fresh copy, or check the supplied Mac evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'model'
SAVED = ROOT / 'saved' / 'a366510c3fef'
STAGES = ['environment', 'audit', 'protocol', 'baselines', 'fit', 'validate', 'scenarios', 'final']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files():
    """Check the delivered files, including the review workbook and forecast archive."""
    manifest = json.loads((ROOT / 'checksums.json').read_text(encoding='utf-8'))
    for name, sha in manifest.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f'File changed: {name}. Start with an intact project copy.')
    record = json.loads((SAVED / '08_final/freeze_extract.json').read_text(encoding='utf-8'))
    prefix = 'reruns/a366510c3fef/outputs/'
    for name, sha in record['inputs'].items():
        file = SAVED / name[len(prefix):] if name.startswith(prefix) else SOURCE / name
        expected = record['teaching_copy'].get(name, sha)
        if digest(file) != expected:
            raise ValueError(f'Frozen dependency mismatch: {name}')
    if digest(SAVED / '08_final/street_model.joblib') != record['model_sha256']:
        raise ValueError('The saved model no longer matches its recorded digest.')
    if digest(ROOT / 'runtime' / 'street_model.joblib') != record['model_sha256']:
        raise ValueError('Streamlit model differs from the selected Mac model.')
    print(f'Checked {len(manifest)} files. Saved run a366510c3fef verified.', flush=True)


def interpreter():
    """Use an existing Python 3.12 kernel or find a local Python 3.12 installation."""
    if sys.version_info[:2] == (3, 12):
        return [sys.executable]
    for command in (['py', '-3.12'], ['python3.12'], ['python3'], ['python']):
        if shutil.which(command[0]):
            check = subprocess.run(command + ['-c', 'import sys;sys.exit(sys.version_info[:2]!=(3,12))'],
                                   capture_output=True)
            if check.returncode == 0:
                return command
    raise RuntimeError('Install 64-bit Python 3.12 from python.org, then run again.')


def prepare(website=False):
    """Set up dependencies once, without installing anything in the global Python."""
    verify_files()
    env = ROOT / ('.venv_site' if website else '.venv')
    python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        subprocess.run(interpreter() + ['-m', 'venv', str(env)], check=True)
    req = ROOT / ('requirements.txt' if website else 'training.txt')
    marker = env / 'peakhour-requirements.sha256'
    if not marker.exists() or marker.read_text().strip() != digest(req):
        print('Setting up the Python environment. Only this step needs internet.', flush=True)
        subprocess.run([str(python), '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--only-binary=:all:', '-r', str(req)], check=True)
        subprocess.run([str(python), '-m', 'pip', 'check'], check=True)
        marker.write_text(digest(req), encoding='ascii')
    return python


def call(python, script, *args):
    # Separate interpreters prevent notebook state from leaking between stages.
    env = dict(os.environ, PEAKHOUR_OUTPUT_DIR='outputs', PYTHONUTF8='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE', None)
    env.pop('PYTHONPATH', None)
    output = subprocess.run([str(python), '-u', str(script), *map(str, args)], cwd=script.parent,
                            env=env, capture_output=True, encoding='utf-8', errors='replace')
    if output.stdout:
        print(output.stdout.rstrip(), flush=True)
    if output.stderr:
        print(output.stderr.rstrip(), file=sys.stderr, flush=True)
    output.check_returncode()


class Run:
    """One independent output directory per run. No saved estimator is copied into it."""
    def __init__(self):
        self.python = prepare()
        parent = ROOT / 'results'
        parent.mkdir(exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        self.output = self.work / 'outputs'
        self.done = 0
        self.failed = False
        for path in [*SOURCE.glob('*.py'), SOURCE / 'config.json']:
            shutil.copyfile(path, self.work / path.name)
        # Stage 3 must regenerate the three split files from raw data.
        shutil.copytree(SOURCE / 'data', self.work / 'data',
                        ignore=shutil.ignore_patterns('train.csv.gz', 'validation.csv.gz',
                                                      'test.csv.gz', '.*', '__pycache__'))
        print('Fresh workspace:', self.work, flush=True)

    def stage(self, number):
        if self.failed or number != self.done + 1 or not 1 <= number <= 8:
            raise RuntimeError('Run the notebook from the top in order. Use Run All for a clean start.')
        self.failed = True
        name = STAGES[number - 1]
        script = self.work / f'stage{number}_{name}.py'
        print(f'Stage {number} of 8 | {name}', flush=True)
        if number < 8:
            call(self.python, script)
        else:
            for action in ('freeze', 'evaluate', 'export'):
                print('Stage 8 |', action, flush=True)
                call(self.python, script, action)
            call(self.python, ROOT / 'tools' / 'evaluate.py', self.output, SAVED)
            verify_files()
            self.report = self.output / 'Results.md'
            if not self.report.is_file():
                raise RuntimeError('Stage 8 finished without a results summary.')
            print('Evaluation complete. Review the Results.md tab in VS Code or Codespaces, '
                  'or the Stage 8 output in Jupyter.', flush=True)
            print('Results file:', self.report, flush=True)
        self.done = number
        self.failed = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify supplied files without fitting')
    parser.add_argument('--setup', action='store_true', help='Prepare the private environment only')
    args = parser.parse_args()
    if args.check:
        verify_files()
    elif args.setup:
        print(prepare())
    else:
        run = Run()
        for number in range(1, 9):
            run.stage(number)


if __name__ == '__main__':
    main()
