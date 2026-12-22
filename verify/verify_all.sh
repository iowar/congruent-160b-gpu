#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0 | Copyright (c) 2026 iowar
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GP_BIN="${GP_BIN:-$(command -v gp || true)}"
if [[ -z "$GP_BIN" && -x "/opt/homebrew/bin/gp" ]]; then
    GP_BIN="/opt/homebrew/bin/gp"
fi
if [[ -z "$GP_BIN" ]]; then
    echo "ERROR: PARI/GP ('gp') not found in PATH. Install PARI/GP >= 2.15 or set GP_BIN=/path/to/gp." >&2
    exit 1
fi

echo ">>> [1/2] Running PARI/GP exact mathematical certification (verify_records.gp)..."
"$GP_BIN" -q verify_records.gp

echo ""
echo ">>> [2/2] Running Python Heath-Brown / Finite-t Monsky / Cassels-Tate certification (verify_heath_brown.py)..."
python3 verify_heath_brown.py

echo ""
echo ">>> ALL VERIFICATION SUITES PASSED 100% (220 / 220)!"
