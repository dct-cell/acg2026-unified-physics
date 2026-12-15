#!/bin/bash
# Local shortcut for the manual backyard. Launch from Finder or a terminal.
set -eu
cd "$(dirname "$0")"
if ! .venv/bin/python -c 'import moderngl,pygame' >/dev/null 2>&1; then
    uv sync --extra play --frozen --python 3.12 --inexact
fi
exec .venv/bin/python -B scripts/play.py "$@"
