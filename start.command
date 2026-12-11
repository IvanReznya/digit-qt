#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv || exit 1
fi
if ! .venv/bin/python -c 'import PySide6, torch, sklearn, joblib, PIL, numpy' 2>/dev/null; then
    .venv/bin/python -m pip install -r requirements.txt || exit 1
fi
exec .venv/bin/python main.py
