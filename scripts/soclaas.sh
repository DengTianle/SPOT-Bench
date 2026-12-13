#!/usr/bin/env bash
# Run from the repository root, directly or via sbatch.
set -euo pipefail
set +x
umask 077

export SOCLAAS_BASE_URL="https://soclaas-api.comp.nus.edu.sg/v1"
for option in "$@"; do
    if [[ "$option" == --live || "$option" == --check || "$option" == --diagnose || "$option" == --list-models ]]; then
        if [[ -z "${SOCLAAS_API_KEY:-}" ]]; then
            SOCLAAS_API_KEY=$(<"$HOME/.config/soclaas/api_key")
            export SOCLAAS_API_KEY
        fi
        break
    fi
done
exec .spot-env/bin/python -u run_soclaas.py "$@"
