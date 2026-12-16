#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/vendor:$PWD"
"$PYTHON" -c 'import sys; sys.version_info >= (3,14) or sys.exit("Use Python 3.14 or 3.15")'
case "${1:-check}" in
    validate) shift; exec "$PYTHON" -m gnn_research.validation "$@" ;;
    round) shift; export PYTHONPATH="$PWD/public_core:$PYTHONPATH"; exec "$PYTHON" -m gnn_round "$@" ;;
    inference) shift; export PYTHONPATH="$PWD/public_core:$PYTHONPATH"; exec "$PYTHON" -m gnn_round.native "$@" ;;
    study) shift
        case "${1:-}" in
          primary|second) exec "$PYTHON" -m gnn_research.validation "$@" ;;
          *) exec "$PYTHON" -m gnn_execute study "$@" ;;
        esac ;;
    quick|full)
        if [ "$1" = quick ]; then
            "$PYTHON" -m gnn_research.simulation --quick
            operation=quick
        else
            "$PYTHON" -m gnn_research.simulation
            operation=verify
        fi
        for key in primary second; do "$PYTHON" -m gnn_execute study "$operation" "$key"; done
        exit 0 ;;

    simulate|research) exec "$PYTHON" -m gnn_research.simulation ;;
    recover) exec "$PYTHON" -m gnn_research.simulation --quick ;;
    profile) exec "$PYTHON" -m gnn_research.profiling ;;
    check) ;;
    evidence)
        "$PYTHON" -m gnn_research.simulation
        "$PYTHON" scripts/extension.py
        "$PYTHON" -I -S scripts/integration.py
        "$PYTHON" scripts/paper_data.py
        "$PYTHON" scripts/robustness.py
        "$PYTHON" scripts/model_study.py
        "$PYTHON" scripts/acquisition.py
        "$PYTHON" -I -S scripts/report_market.py
        "$PYTHON" scripts/domain_check.py ;;
    model)
        "$PYTHON" scripts/model_study.py
        "$PYTHON" scripts/acquisition.py ;;
    robustness) exec "$PYTHON" scripts/robustness.py ;;
    paper) export PYTHON; exec sh scripts/render.sh ;;
    experiment) shift; exec "$PYTHON" experiment.py "$@" ;;
    *) echo "Expected round, inference, study, full, quick, simulate, recover, profile, check, model, experiment, evidence, robustness, or paper" >&2; exit 2 ;;
esac
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" reference.py --check
