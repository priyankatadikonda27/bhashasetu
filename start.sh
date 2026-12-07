#!/bin/bash
# Start BhashaSetu and open it in the browser.
cd "$(dirname "$0")/backend" || exit 1
source .venv/bin/activate
(sleep 3 && open http://127.0.0.1:8000) &
python -m uvicorn app.main:app --reload
