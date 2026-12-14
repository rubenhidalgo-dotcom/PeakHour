#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
if ! command -v python3.12 >/dev/null; then
  echo "Please install Python 3.12 from python.org, then reopen Run.command."
  exit 1
fi
exec python3.12 -X utf8 tools/launch.py
