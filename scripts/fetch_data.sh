#!/usr/bin/env bash
# Download the official files from the organisers' release page and check them.
set -euo pipefail
base=https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download
mkdir -p data
curl -fL --retry 3 -o data/train.json  "$base/task1-training-v1/train.json"
curl -fL --retry 3 -o data/testp2.json "$base/task1-phase2-v1/testp2.json"
python - <<'PY'
import hashlib
expected = {
    "data/train.json": "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b",
    "data/testp2.json": "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139",
}
for path, digest in expected.items():
    with open(path, "rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise SystemExit(f"{path}: sha256 differs from the file this system was built on")
    print("ok", path)
PY
