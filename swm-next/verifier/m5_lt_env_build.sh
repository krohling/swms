#!/bin/bash
# Builds the native m5 (macOS arm64) Python environment for LangTable
# simulation: the harness venv's packages (torch, transformers 4.57.1, ...)
# plus TensorFlow 2.18 / tf-agents and pybullet 3.2.7 built from source.
#
#   m5_lt_env_build.sh <dir>     -> <dir>/venv   (log: <dir>/build.log)
#
# <dir> must NOT be under /tmp or /private/tmp: macOS deletes files there
# after a few days and leaves a venv of empty directories (2026-11-29).
# pybullet has no macOS arm64 wheel for py3.12 and its bundled zlib clashes
# with the SDK's stdio.h declaration of fdopen: zutil.h line 128 is blanked.
set -eu
D=${1:?target dir}
case $D in /tmp/*|/private/tmp/*) echo "ABORT: $D is under a temp dir"; exit 1;; esac
HERE=$(cd "$(dirname "$0")/../.." && pwd)
W=$(dirname "$HERE")
SRC_VENV=${SRC_VENV:-$W/swms/.venv}
[ -x "$SRC_VENV/bin/python" ] || { echo "ABORT: no harness venv at $SRC_VENV"; exit 1; }
mkdir -p "$D"; cd "$D"
exec >> build.log 2>&1
date
[ -x venv/bin/python ] || uv venv --python 3.12 venv
uv pip freeze --python "$SRC_VENV/bin/python" \
  | grep -v -E "^-e|file://|^(numpy|protobuf|typing-extensions|wrapt|setuptools|scipy|h5py|six|packaging)==" \
  > harness_req.txt
printf 'typing-extensions>=4.8\npygame>=2.5\nnumpy<2\nscipy<1.14\n' > overrides.txt
if [ ! -d pybullet-3.2.7 ]; then
  URL=$(curl -fsS https://pypi.org/pypi/pybullet/3.2.7/json | venv/bin/python -c \
    "import json,sys; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'][0])")
  curl -fsSL -o pybullet-3.2.7.tar.gz "$URL"
  tar xzf pybullet-3.2.7.tar.gz
  sed -i '' '128s|.*|/* removed: clashes with the macOS SDK stdio.h declaration of fdopen */|' \
    pybullet-3.2.7/examples/ThirdPartyLibs/zlib/zutil.h
fi
nice -n 10 uv pip install --python venv/bin/python --override overrides.txt \
  -r harness_req.txt "numpy<2" "scipy<1.14" h5py ./pybullet-3.2.7 "tensorflow==2.18.0" \
  "tensorflow-probability==0.23.0" "tf-keras==2.18.0" "tf-agents>=0.19.0" \
  "ml-dtypes==0.4.1" "git+https://github.com/JacobB33/language-table.git"
TF_USE_LEGACY_KERAS=1 venv/bin/python -c "
import numpy, torch, transformers, tensorflow as tf, pybullet, h5py
print('ENV_OK', numpy.__version__, torch.__version__, transformers.__version__, tf.__version__)"
date
