#!/bin/sh
# The test of a table whose SPIR-V is damaged.
#
#   test/aot/damaged.sh /path/to/bin/mruby
#
# The mruby must have been built with GPU_KERNEL_TABLE naming a table of
# test/aot/program.rb that test/aot/damage.rb has damaged. glslangValidator
# must be on PATH. A damaged record must be reported and passed over, never
# handed to the driver.
#
# Ends with ALL TESTS PASSED, or with SOME TESTS FAILED and status 1.

set -u
mruby=${1:?usage: test/aot/damaged.sh /path/to/bin/mruby}
here=$(cd "$(dirname "$0")" && pwd)
program="$here/program.rb"
out=$(mktemp -d "${TMPDIR:-/tmp}/gpu-kernel-aot-test.XXXXXX")
trap 'rm -rf "$out"' EXIT
pass=0
fail=0
check() { label=$1; status=$2; shift 2; if [ "$status" -eq 0 ]; then pass=$((pass + 1)); echo "PASS $label"; else fail=$((fail + 1)); echo "FAIL $label"; for f in "$@"; do sed 's/^/     | /' "$f"; done; fi; }
results() { grep -v -e '^kernels in the table' -e '^made from the table' -e '^compiled now' "$1"; }

GPU_KERNEL_AOT=off "$mruby" "$program" > "$out/off.txt" 2> "$out/off.err"
check "the program runs with the table switched off" $? "$out/off.txt" "$out/off.err"
made=$(sed -n 's/^compiled now: //p' "$out/off.txt")

"$mruby" "$program" > "$out/auto.txt" 2> "$out/auto.err"
check "the program runs with the damaged table: every kernel is compiled now" $? "$out/auto.txt" "$out/auto.err"
grep -q '^made from the table: 0$' "$out/auto.txt" && grep -q "^compiled now: $made\$" "$out/auto.txt" && ! grep -q '(table)' "$out/auto.txt"
check "no kernel was taken from the damaged table" $? "$out/auto.txt"
[ "$(grep -c 'the table is damaged' "$out/auto.err")" = "$made" ]
check "stderr names each of the $made damaged kernels that the program asked for" $? "$out/auto.err"
results "$out/off.txt" > "$out/off.results"
results "$out/auto.txt" > "$out/auto.results"
[ -s "$out/off.results" ] && cmp -s "$out/off.results" "$out/auto.results"
check "the results are those of the run-time compile" $? "$out/off.results" "$out/auto.results"

GPU_KERNEL_AOT=strict "$mruby" "$program" > "$out/strict.txt" 2> "$out/strict.err"
[ $? -eq 1 ] && grep -q 'the table is damaged' "$out/strict.err" && grep -q 'GPU::CompileError' "$out/strict.err"
check "strict: a damaged kernel raises GPU::CompileError, and the program does not crash" $? "$out/strict.err"

echo
echo "$((pass + fail)) tests, $pass passed, $fail failed"
if [ "$fail" -gt 0 ]; then echo "SOME TESTS FAILED"; exit 1; fi
echo "ALL TESTS PASSED"
