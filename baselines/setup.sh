#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

URL=https://github.com/Delilah1230/octopus_vision
COMMIT=c6d3a7fc93eb657ef7d76df0d63545655847773b

[[ -d octopus_vision/.git ]] || git clone -q "$URL" octopus_vision
git -C octopus_vision checkout -q "$COMMIT"
echo "OCTOPUS ready at $COMMIT"
