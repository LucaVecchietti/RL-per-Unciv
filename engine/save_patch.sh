#!/usr/bin/env bash
# Aggiorna engine/unciv-rl.patch dalle modifiche locali in unciv/Unciv e verifica che sia riapplicabile.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd)
base=$(tr -d '[:space:]' < engine/BASE_COMMIT)
patch="$root/engine/unciv-rl.patch"
cd unciv/Unciv
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# indice temporaneo: lo stato git del fork non viene toccato; include anche eventuali file nuovi
export GIT_INDEX_FILE="$tmp/work"
git read-tree HEAD
git add -A 2>/dev/null
want=$(git write-tree)
git diff --binary --full-index "$base" "$want" > "$patch"
export GIT_INDEX_FILE="$tmp/check"
git read-tree "$base"
git apply --cached --whitespace=nowarn "$patch"
got=$(git write-tree)
[ "$want" = "$got" ] || { echo "ERRORE: la patch non ricostruisce i sorgenti" >&2; exit 1; }
echo "OK: $(git diff --name-only "$base" "$want" | wc -l) file, patch verificata"
