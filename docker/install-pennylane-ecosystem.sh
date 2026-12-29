#!/bin/sh
set -eu

pip_group_args=""
if [ "$PENNYLANE_VERSION" = main ]; then
    # Ubuntu 24.04's venv can ship a pip older than --group.
    python -m pip install --no-cache-dir 'pip>=25.1'
    pip_group_args="--group /src/pyproject.toml:ci-ecosystem"
fi

# Resolve PennyLane with the local Lightning wheels, not the published Classic
# package. TestPyPI provides the matching Catalyst nightlies.
# shellcheck disable=SC2086
python -m pip install --force-reinstall --no-cache-dir $pip_group_args \
    --extra-index-url https://test.pypi.org/simple/ \
    pennylane_lightning*.whl \
    "git+https://github.com/PennyLaneAI/pennylane.git@${PENNYLANE_VERSION}"
rm -f pennylane_lightning*.whl
