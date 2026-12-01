#!/usr/bin/env bash
set -euo pipefail
: "${VIRTUAL_ENV:?Activate the Python environment before building.}"
vendor=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/bsd-vendors.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
fetch() {
    local name=$1 repo=$2 revision=$3
    git init -q "$work/$name"
    git -C "$work/$name" fetch -q --depth=1 "https://github.com/$repo.git" "$revision"
    git -C "$work/$name" checkout -q --detach FETCH_HEAD
    if [[ -f "$vendor/$name.patch" ]]; then
        git -C "$work/$name" apply "$vendor/$name.patch"
    fi
}
fetch pymatching oscarhiggott/PyMatching 6f63b2b9474ba0fa7e511fe52bffdce858a06984
fetch chromobius quantumlib/chromobius c407dd3c8cbac1ace62dcf39d42b7df364461673
fetch tesseract quantumlib/tesseract-decoder e93559ae8cd6d1679acc9812805ab4f8ed564a9b
fetch relay trmue/relay 72341ef85cd45779e6483c338aef7ba85094eac1
fetch stim-matching quantumlib/Stim 1320ad7eac7de34d2e9c70daa44fbc6d84174450
fetch stim-tesseract quantumlib/Stim bd60b73525fd5a9b30839020eb7554ad369e4337
fetch json nlohmann/json 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03

uv pip install --python "$VIRTUAL_ENV/bin/python" 'cmake==3.31.10' ninja pybind11==2.13.6 \
    pymatching==2.4.0 chromobius==1.1.1 tesseract-decoder==0.1.1.dev20261117025421
for backend in matching tesseract; do
    cmake -S "$vendor" -B "$work/build-$backend" -G Ninja \
        -Dsources="$work" -Dbackend="$backend" -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
    if [[ $backend == matching ]]; then
        cmake --build "$work/build-$backend" --target _cpp_pymatching chromobius
    else
        cmake --build "$work/build-$backend" --target tesseract_decoder
    fi
done
uv pip install --no-deps --config-settings build-args=--locked "$work/relay"
# Replace only the three extension files registered by the upstream wheels.
python - "$work" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os
import shutil
import sys

root = Path(sys.argv[1])
for name, backend in [("pymatching._cpp_pymatching", "matching"),
                      ("chromobius", "matching"), ("tesseract_decoder", "tesseract")]:
    destination = Path(find_spec(name).origin)
    source, = (root / f"build-{backend}" / "modules").glob(name.split(".")[-1] + ".*")
    replacement = destination.with_suffix(".new")
    shutil.copy2(source, replacement)
    os.replace(replacement, destination)
PY
python "$vendor/verify_hooks.py"
