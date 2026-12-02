#!/usr/bin/env bash
# Linux only. All writable evidence, compilers' temp files and Go cache are private.
set -euo pipefail
umask 077
root=$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)
out=${1:?provide a NEW absolute path for evidence outside the source tree}
[[ $out == /* && "$(realpath -m -- "$out")" != "$root" && "$(realpath -m -- "$out")" != "$root"/* ]]
mkdir -m 700 -- "$out"
cd -- "$root"
test -z "$(git status --porcelain --untracked-files=all)"
git rev-parse HEAD 'HEAD^{tree}' > "$out/revision.txt"
export TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1
export GOCACHE="${B_PRIVATE_GOCACHE:-$out/gocache}" GOPROXY=off GOSUMDB=off GOWORK=off GOTOOLCHAIN=local GOTELEMETRY=off GOENV=off GOMAXPROCS=2
export GOPATH=${GOPATH:?point GOPATH to an existing populated offline dependency cache}
export B_ENCMATVEC_LEDGER_DIR="$out"
go=${GO:-go}
cxx=${CXX:-g++}
mkdir -p -- "$TMPDIR" "$GOCACHE"
common=(-std=c++20 -Wall -Wextra -Werror -Isrc/compiler test/compiler/encmatvec_noise/probe.cpp src/compiler/ir/EncMatvecNoise.cpp -lgmpxx -lgmp)
{ "$cxx" --version; python3 --version; "$go" version; "$go" list -mod=readonly -m github.com/tuneinsight/lattigo/v6; } > "$out/toolchain.txt"
"$cxx" -O2 "${common[@]}" -o "$out/probe"
python3 test/compiler/encmatvec_noise/test_replay.py "$out/probe" --evidence "$out" | tee "$out/replay.log"
"$cxx" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie "${common[@]}" -o "$out/probe-san"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 python3 test/compiler/encmatvec_noise/test_replay.py "$out/probe-san" | tee "$out/sanitizer.log"
unset B_ENCMATVEC_SELECTED
if [[ -n ${B_SELECTED_LOG:-} ]]; then
  digest=${B_SELECTED_SHA256:?supply expected upstream A log digest}
  sha256sum "$B_SELECTED_LOG" > "$out/upstream.log"
  python3 test/compiler/encmatvec_noise/replay_selection.py "$B_SELECTED_LOG" "$digest" "$out/probe" "$out" | tee "$out/selection.log"
  mkdir "$out/san-selection"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 python3 test/compiler/encmatvec_noise/replay_selection.py "$B_SELECTED_LOG" "$digest" "$out/probe-san" "$out/san-selection" > "$out/selection-san.log"
  for file in "$out"/san-selection/*; do cmp "$file" "$out/$(basename "$file")"; done
  export B_ENCMATVEC_SELECTED=1
fi
"$go" test -mod=readonly ./src/backend/ringswitch/epochs -count=1 -v > "$out/epochs.log" 2>&1 || { tail -60 "$out/epochs.log"; exit 1; }
grep -E 'TestEncMatvec|decoded slots|near-cut residues|^PASS$|^ok[[:space:]]' "$out/epochs.log"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(git rev-parse HEAD 'HEAD^{tree}')" = "$(<"$out/revision.txt")"
(cd "$out" && sha256sum revision.txt toolchain.txt *.ledger *.request *.log > SHA256SUMS)
printf 'Same-tree B evidence: %s\n' "$out"
