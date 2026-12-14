"""Start the Streamlit app with a separate environment and the verified Mac bundle."""
import os
import subprocess
from peakhour import ROOT, prepare


def main():
    python = prepare(website=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               STREAMLIT_BROWSER_GATHER_USAGE_STATS="false", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    subprocess.run([str(python), "-m", "streamlit", "run", "app/app.py",
                    "--server.address=127.0.0.1", "--browser.serverAddress=localhost",
                    "--server.headless=false", "--server.showEmailPrompt=false"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
