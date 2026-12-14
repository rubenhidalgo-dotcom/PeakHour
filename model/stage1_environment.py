"""Record the interpreter and package versions that produced this run."""
import json
import platform
import sys
from importlib.metadata import version
from forecast import OUT

def main():
    packages = ['numpy', 'pandas', 'scikit-learn', 'joblib', 'openpyxl', 'python-dateutil']
    record = dict(interpreter=sys.executable, python=platform.python_version(),
                  platform=platform.platform(), packages={p: version(p) for p in packages})
    folder = OUT / '01_environment'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'environment.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
