#!/usr/bin/env bash
# Score data/testp2.json with both members, then average them into runs/prediction.json.
set -euo pipefail
for seed in 42 43; do
  python -m detector.predict --input data/testp2.json --model "runs/seed$seed/model" \
    --out "runs/test-seed$seed" --device cuda
done
python -m detector.ensemble runs/test-seed42 runs/test-seed43 --out runs/prediction.json
