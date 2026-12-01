#!/usr/bin/env bash
set -euo pipefail
: "${VIRTUAL_ENV:?Activate a Python 3.12 virtual environment first.}"
case "${1:-}" in
    ""|--upstream) ;;
    *) echo "Usage: $0 [--upstream]" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd)
# Keep Cargo intermediates outside the checkout.
build=$(mktemp -d "${TMPDIR:-/tmp}/bsd-rust.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
export CARGO_TARGET_DIR="$build"
uv pip install --python "$VIRTUAL_ENV/bin/python" "$root/bsd" \
    numpy==2.5.5 scipy==1.18.1 stim==1.16.0 sinter==1.16.0 \
    matplotlib==3.11.2 ldpc==2.4.1 pytest \
    pymatching==2.4.0 chromobius==1.1.1 relay-bp==0.2.2 \
    tesseract-decoder==0.1.1.dev20261117025421
if [[ "${1:-}" != --upstream ]]; then
    "$root/vendor/build_vendors.sh"
fi
