#!/bin/sh
set -eu

if [ "$PENNYLANE_VERSION" = main ]; then
    export PIP_CONSTRAINT=/src/requirements/ci-dev.txt
fi

# Resolve PennyLane with the local Lightning wheels, not the published Classic
# package. TestPyPI provides the matching Catalyst nightlies.
python -m pip install --force-reinstall --no-cache-dir \
    --extra-index-url https://test.pypi.org/simple/ \
    pennylane_lightning*.whl \
    "git+https://github.com/PennyLaneAI/pennylane.git@${PENNYLANE_VERSION}"
rm -f pennylane_lightning*.whl
