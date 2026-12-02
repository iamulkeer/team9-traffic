#!/bin/bash
# Disk usage of the team folder (180 GB soft limit -> 7 days to clean up; 200 GB hard -> writes fail).
# Run daily (e.g. the first thing in the morning in the JupyterLab terminal):
#   bash tools/disk_report.sh
set -uo pipefail
TEAM_ROOT=${TEAM_ROOT:-/data/teams/team9}
SOFT_GB=${SOFT_GB:-180}
WARN_PCT=${WARN_PCT:-80}
OUT=${OUT:-$TEAM_ROOT/shared/disk_report.log}
mkdir -p "$(dirname "$OUT")"

{
    echo "===== $(date '+%Y-%m-%d %H:%M') ====="
    du -sh "$TEAM_ROOT"/* "$TEAM_ROOT"/.cache 2>/dev/null | sort -rh | head -15
    total_kb=$(du -sk "$TEAM_ROOT" 2>/dev/null | cut -f1)
    total_gb=$((total_kb / 1024 / 1024))
    echo "TOTAL: ${total_gb} GB of ${SOFT_GB} GB soft limit (200 GB hard)"
    if (( total_gb * 100 / SOFT_GB >= WARN_PCT )); then
        echo "WARNING: above ${WARN_PCT}% of the soft limit. Biggest checkpoint folders:"
        du -sh "$TEAM_ROOT"/checkpoints/* 2>/dev/null | sort -rh | head -5
        echo "Free space: delete old checkpoints (keep best.pt + last.pt), run 'pip cache purge'."
    fi
} | tee -a "$OUT"
