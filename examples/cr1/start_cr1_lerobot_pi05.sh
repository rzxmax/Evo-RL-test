#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OPENPI_ROOT="${CR1_OPENPI_ROOT:-${REPO_ROOT}/../pi05}"
PYTHON_BIN="${PI05_PYTHON:-python}"

for dependency in \
  "${OPENPI_ROOT}/src/openpi/serving/websocket_policy_server.py" \
  "${OPENPI_ROOT}/packages/openpi-client/src/openpi_client/msgpack_numpy.py"; do
  if [[ ! -f "${dependency}" ]]; then
    echo "Missing CR1 protocol file: ${dependency}" >&2
    exit 1
  fi
done

export PYTHONPATH="${REPO_ROOT}/src:${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/serve_lerobot_pi05.py" "$@"
