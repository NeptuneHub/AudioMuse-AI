#!/usr/bin/env bash
# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail

cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/base"
git archive "${1:-origin/main}" | tar -x -C "$tmp/base"

# Import each revision in its own interpreter. Worker mode skips schema
# bootstrap and background jobs. Point config reads at an empty socket directory.
export AUDIOMUSE_ROLE=worker POSTGRES_HOST="$tmp" TEMP_DIR="$tmp"
export_spec() (
    local source_dir="$1"
    local output_file="$2"
    cd "$source_dir"
    python - "$output_file" <<'PY'
import json
import logging
import sys

logging.getLogger('tasks.setup_manager').disabled = True
from app import app, swagger

with app.test_request_context('/apispec_1.json'):
    spec = swagger.get_apispecs()
    if not spec.get('paths'):
        sys.exit('Flasgger generated an empty API specification')
    with open(sys.argv[1], 'w', encoding='utf-8') as output:
        json.dump(spec, output)
PY
)

export_spec "$tmp/base" "$tmp/base.json"
export_spec . "$tmp/current.json"
oasdiff breaking "$tmp/base.json" "$tmp/current.json" --fail-on WARN \
    --allow-external-refs=false --severity-levels test/oasdiff-levels.txt
