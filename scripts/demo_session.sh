#!/usr/bin/env bash
# Runs each argument as a shell command, printing "$ <command>" first, exactly as an interactive shell would
# echo it. scripts/record_terminal.py records this script to make the documentation's terminal clips, so the
# prompt lines in a clip are the commands that produced the output under them.
set -euo pipefail
for command in "$@"; do
  printf '$ %s\n' "$command"
  bash -c "$command"
  printf '\n'
done
