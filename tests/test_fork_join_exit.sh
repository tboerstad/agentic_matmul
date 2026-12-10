#!/usr/bin/env bash
# Exit safety of the fork_join pool: a compiled program that returns right
# after a threaded call must not crash. Run from the repo root with the venv
# active: bash tests/test_fork_join_exit.sh
set -euo pipefail
bin=$(mktemp -d)/fork_join_exit
mojo build -I . -o "$bin" tests/fork_join_exit.mojo
fails=0
for _ in $(seq 40); do
    "$bin" > /dev/null 2>&1 || fails=$((fails + 1))
done
if [ "$fails" -ne 0 ]; then
    echo "fork_join exit: $fails of 40 runs crashed"
    exit 1
fi
echo "fork_join exit: 40 runs ok"
