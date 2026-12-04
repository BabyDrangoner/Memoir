#!/usr/bin/env bash
# Materialize the exact evaluated tree, including the source files checked at runtime.
set -euo pipefail
cd "$(dirname "$0")"
code_dir="$PWD"
base_commit=0edd4133e2f433eac9b479e470d9850ec0394f2c
expected_tree=f802b4cecd0aeaae0e52dc8706abbc1aaa3647ff
if [[ ! -d kit/Memoir ]]; then
    checkout="$(mktemp -d "$code_dir/kit/.memoir-checkout.XXXXXX")"
    trap 'rm -rf "$checkout"' EXIT
    git -C "$checkout" init -q
    git -C "$checkout" fetch -q --depth 1 https://github.com/BabyDrangoner/Memoir.git "$base_commit"
    git -C "$checkout" checkout -q --detach FETCH_HEAD
    git -C "$checkout" apply --index --unidiff-zero "$code_dir/patches/memoir-to-b2010464.patch"
    test "$(git -C "$checkout" write-tree)" = "$expected_tree"
    mkdir "$checkout/export"
    git -C "$checkout" checkout-index -a --prefix="$checkout/export/"
    mkdir -p "$checkout/export/bert-base-uncased"
    cp kit/bert-base-uncased.json "$checkout/export/bert-base-uncased/config.json"
    mv "$checkout/export" kit/Memoir
fi
python3 - <<'PY'
from pathlib import Path
import hashlib, json
kit = Path('kit')
files = json.loads((kit/'code-files.json').read_bytes())
for name, expected in files.items():
    if hashlib.sha256((kit/name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Changed runtime source: {name}')
print(f'Verified {len(files)} frozen runtime files.')
PY
