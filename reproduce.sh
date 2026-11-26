#!/usr/bin/env bash
# Reproduce the paper's figures and tables: ./reproduce.sh [simulate|analyse|all] (default all)
#
# simulate: plan and run the paper's sweeps into runs/ (about 670 core-hours and 35 GB; resumable,
#           so an interrupted run picks up where it stopped).
# analyse:  summarise the runs and write every figure and table to output/ (a few hours, mostly the
#           England analyses and the reruns of Figures S1 and S2, Tables S1 and S5).
# PROCS sets the number of worker processes (default: all cores).
set -euo pipefail
cd "$(dirname "$0")"
PROCS=${PROCS:-$(nproc)}
STAGE=${1:-all}

VE_SWEEPS="differential-intensity-key differential-intensity-rest differential-intensity-extra
equal-intensity-key equal-intensity-rest activity-weights light-encounters"
ENGLAND_SWEEPS="england-equal-intensity england-activity-weights england-programme"

simulate() {
    for s in calibration-check $VE_SWEEPS $ENGLAND_SWEEPS; do
        [ -f "runs/$s/manifest.csv" ] || python -m ngdiscrepancy.sweep plan "sweeps/${s//-/_}.toml"
        python -m ngdiscrepancy.sweep run "runs/$s" --procs "$PROCS"
    done
}

analyse() {
    # Summaries the figures read
    for s in calibration-check $VE_SWEEPS; do
        python analysis/summarise.py "runs/$s" --procs "$PROCS"
    done
    # England-like programme (england-programme last: Figure 3 reads the equal-intensity summaries)
    for s in $ENGLAND_SWEEPS; do
        python analysis/england.py "runs/$s" --procs "$PROCS"
        python analysis/england_ukhsa_doses.py "runs/$s" --procs "$PROCS"
    done
    for s in england-programme england-equal-intensity; do
        python analysis/england_power.py "runs/$s" --procs "$PROCS"
    done
    python analysis/tableS4.py
    python analysis/tableS5.py runs/england-programme runs/england-equal-intensity runs/england-activity-weights \
        --procs "$PROCS"
    # Figures and the other tables
    python analysis/figure1.py
    python analysis/figure2.py
    python analysis/partner_numbers.py --procs "$PROCS"
    python analysis/figureS1_S2.py
    python analysis/tableS1.py
    python analysis/figureS3.py
    python analysis/figureS4.py
    python analysis/figureS5.py
    python analysis/figureS6.py
}

case "$STAGE" in
    simulate) simulate ;;
    analyse) analyse ;;
    all) simulate; analyse ;;
    *) echo "usage: $0 [simulate|analyse|all]" >&2; exit 1 ;;
esac
