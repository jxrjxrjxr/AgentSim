#!/usr/bin/env bash
# Run from the AgentSim root, for example: bash experiments/sweep.sh E0 1 --list
exec python -m experiments.sweep "$@"
