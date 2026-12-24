#!/bin/sh
# The test of the kernels that are compiled when the program is built.
#
#   test/aot/run.sh /path/to/bin/mruby
#
# The mruby must have been built with GPU_KERNEL_PRECOMPILE naming
# test/aot/program.rb and test/aot/scopes.rb, separated by a colon (see
# "Compiling kernels when the program is built" in the README).
# glslangValidator must be on PATH: the test compares the table with the
# run-time compile, and then takes the compiler away.
#
# Ends with ALL TESTS PASSED, or with SOME TESTS FAILED and status 1.

set -u
mruby=${1:?usage: test/aot/run.sh /path/to/bin/mruby}
here=$(cd "$(dirname "$0")" && pwd)
program="$here/program.rb"
out=$(mktemp -d "${TMPDIR:-/tmp}/gpu-kernel-aot-test.XXXXXX")
trap 'rm -rf "$out"' EXIT
pass=0
fail=0

ok() { pass=$((pass + 1)); echo "PASS $1"; }
ng() { fail=$((fail + 1)); echo "FAIL $1"; shift; for f in "$@"; do sed 's/^/     | /' "$f"; done; }
# check <label> <status of the condition> <files to show when it fails>
check() { label=$1; status=$2; shift 2; if [ "$status" -eq 0 ]; then ok "$label"; else ng "$label" "$@"; fi; }

# No GLSL compiler: GLSLANG names a file that is not there, and PATH is empty.
without_glslang() { env GLSLANG=/nonexistent/glslangValidator PATH=/nonexistent "$@"; }
# The results alone: without where each kernel came from, and the counts.
results() { sed -e 's/ (table)$//' -e 's/ (glslang)$//' "$1" | grep -v -e '^kernels in the table' -e '^made from the table' -e '^compiled now'; }

# 1. The run-time compile, with the table switched off: what the program prints.
GPU_KERNEL_AOT=off "$mruby" "$program" > "$out/off.txt" 2> "$out/off.err"
check "the program runs with the table switched off (GPU_KERNEL_AOT=off)" $? "$out/off.txt" "$out/off.err"
grep -q '^made from the table: 0$' "$out/off.txt" && ! grep -q '(table)' "$out/off.txt"
check "off: no kernel came from the table" $? "$out/off.txt"

# 2. The table, with no compiler, and forbidden to compile.
without_glslang GPU_KERNEL_AOT=strict "$mruby" "$program" > "$out/strict.txt" 2> "$out/strict.err"
check "the program runs without a GLSL compiler (GPU_KERNEL_AOT=strict)" $? "$out/strict.txt" "$out/strict.err"
grep -q '^compiled now: 0$' "$out/strict.txt" && ! grep -q '(glslang)' "$out/strict.txt"
check "strict: every kernel came from the table" $? "$out/strict.txt"
made=$(sed -n 's/^compiled now: //p' "$out/off.txt")
grep -q "^made from the table: $made\$" "$out/strict.txt"
check "strict: as many kernels from the table as the run-time compile made ($made)" $? "$out/strict.txt"
results "$out/off.txt" > "$out/off.results"
results "$out/strict.txt" > "$out/strict.results"
[ -s "$out/off.results" ] && cmp -s "$out/off.results" "$out/strict.results"
check "the table gives the same results as the run-time compile" $? "$out/off.results" "$out/strict.results"
grep -q '^fuse float text: \[33.333, ' "$out/strict.txt"
check "a Float that CRuby prints differently (100.0 / 3) is found in the table" $? "$out/strict.txt"

# 3. The same without a mode: nothing is said, and nothing is compiled.
without_glslang "$mruby" "$program" > "$out/auto.txt" 2> "$out/auto.err"
check "the program runs without a GLSL compiler, with no mode set" $? "$out/auto.txt" "$out/auto.err"
[ ! -s "$out/auto.err" ] && cmp -s "$out/auto.txt" "$out/strict.txt"
check "auto: the same output, and nothing on stderr" $? "$out/auto.txt" "$out/auto.err"
without_glslang GPU_CORE_GC_STRESS=1 "$mruby" "$program" > "$out/stress.txt" 2> "$out/stress.err"
[ $? -eq 0 ] && [ ! -s "$out/stress.err" ] && cmp -s "$out/stress.txt" "$out/auto.txt"
check "the same with a GC before every creation of a buffer (GPU_CORE_GC_STRESS=1)" $? "$out/stress.txt" "$out/stress.err"

# 4. Kernels the build step cannot see (program.rb --unseen).
"$mruby" "$program" --unseen > "$out/unseen.txt" 2> "$out/unseen.err"
check "a kernel that is not in the table is compiled when a compiler is there" $? "$out/unseen.txt" "$out/unseen.err"
[ "$(grep -c '^unseen: .* (glslang)$' "$out/unseen.txt")" = 4 ] && grep -q '^compiled now: 0$' "$out/unseen.txt" && [ ! -s "$out/unseen.err" ]
check "auto: it is compiled without a word" $? "$out/unseen.txt" "$out/unseen.err"

GPU_KERNEL_AOT=warn "$mruby" "$program" --unseen > "$out/warn.txt" 2> "$out/warn.err"
check "warn: the program runs" $? "$out/warn.txt" "$out/warn.err"
# Two blocks, a reduction along an axis, and a raw kernel.
now='mruby-gpu-kernel: compiling a kernel now'
[ "$(grep -c "^$now (GPU.kernel, " "$out/warn.err")" = 2 ] && [ "$(grep -c "^$now (GPU.kernel (reduce: sum, axis), " "$out/warn.err")" = 1 ] &&
  [ "$(grep -c "^$now (a kernel, " "$out/warn.err")" = 1 ] && [ "$(grep -c . "$out/warn.err")" = 4 ] && cmp -s "$out/warn.txt" "$out/unseen.txt"
check "warn: stderr names each kernel that was compiled now, and no other" $? "$out/warn.err"

GPU_KERNEL_AOT=strict "$mruby" "$program" --unseen > "$out/refused.txt" 2> "$out/refused.err"
[ $? -ne 0 ] && grep -q 'GPU_KERNEL_AOT=strict does not compile it now' "$out/refused.err" && grep -q 'GPU::CompileError' "$out/refused.err" && grep -q 'program.rb:[0-9]*' "$out/refused.err"
check "strict: a kernel that is not in the table raises GPU::CompileError, with the line" $? "$out/refused.err"

without_glslang "$mruby" "$program" --unseen > "$out/missing.txt" 2> "$out/missing.err"
[ $? -ne 0 ] && grep -q 'was not compiled when the program was built' "$out/missing.err" && grep -q 'GPU_KERNEL_PRECOMPILE' "$out/missing.err" && grep -q 'GPU::CompileError' "$out/missing.err"
check "no compiler: a kernel that is not in the table raises GPU::CompileError, and says what to do" $? "$out/missing.err"

GPU_KERNEL_AOT=sometimes "$mruby" "$program" > "$out/bad.txt" 2> "$out/bad.err"
[ $? -eq 0 ] && grep -q 'GPU_KERNEL_AOT=sometimes is not auto, warn, strict or off' "$out/bad.err" && cmp -s "$out/bad.txt" "$out/strict.txt"
check "a mode that is none is reported, and taken as auto" $? "$out/bad.err"

# 5. What the build step may and may not assume (scopes.rb says, case by case,
# where each kernel must come from).
"$mruby" "$here/scopes.rb" > "$out/scopes.txt" 2> "$out/scopes.err"
[ $? -eq 0 ] && grep -qx 'ALL SCOPE TESTS PASSED' "$out/scopes.txt"
check "scopes.rb: the build step compiled what it could tell, and nothing in place of what it could not" $? "$out/scopes.txt" "$out/scopes.err"

# 6. What the build said: its report names each place that it left to the
# run-time compile, and why. A table that was made elsewhere
# (GPU_KERNEL_TABLE) comes without a report.
aot=$(cd "$(dirname "$mruby")/.." && pwd)/mrbgems/mruby-gpu-kernel/aot
report="$aot/gpu_kernel_aot_report.txt"
# left <program> <the place, as the program has it> <the reason>
left() {
  line=$(grep -nF -- "$2" "$here/$1" | cut -d: -f1)
  [ "$(grep -cF -- "$2" "$here/$1")" = 1 ] &&
    grep -A1 "/$1:$line: " "$report" | grep '^  left to the run-time compile: ' | grep -qF -- "$3" &&
    grep '^[0-9]* place(s) left to the run-time compile: ' "$report" | grep -qE "[ /]$1:$line(,|\$)"
  check "report: $1:$line is left to the run-time compile: $3" $? "$report"
}
if [ -f "$aot/$(basename "$(cat "$aot/table.choice")")" ]; then
  axis='axis: is not an Integer written in the source'
  left program.rb 'GPU.kernel(reduce: :sum, axis: along)' "$axis"
  left program.rb 'image.sum(axis: along)' "$axis"
  left scopes.rb 'grid.sum(**how)' 'what it is called with is not written in the source (axis:, '
  glsl='its GLSL is not a String literal written in the source: it'
  left program.rb 'GPU::RawKernel.new(SCALE.sub(' "$glsl comes from SCALE.sub("
  left scopes.rb 'GPU::RawKernel.new(glsl, ' "$glsl reads the local glsl, "
  left scopes.rb '+= #{seven}.0' "$glsl has #{seven} in it"
  left scopes.rb 'void main() { nothing; }' "refuses its GLSL: ERROR: line 2: 'nothing' : undeclared identifier"
else
  echo "(the table was made elsewhere: there is no report to look at)"
fi

# 7. TMPDIR and GLSLANG are passed straight to exec, never through a shell.
s1="$out/sentinel_tmpdir_cmd"
s2="$out/sentinel_tmpdir_semi"
s3="$out/sentinel_tmpdir_tick"
weird_tmp="$out/dir \"q\" \$(touch $s1); touch $s2; \`touch $s3\`"
mkdir -p "$weird_tmp"
TMPDIR="$weird_tmp" GPU_KERNEL_AOT=off "$mruby" "$program" --unseen > "$out/weird_tmp.txt" 2> "$out/weird_tmp.err"
rc=$?
results "$out/unseen.txt" > "$out/unseen.results"
results "$out/weird_tmp.txt" > "$out/weird_tmp.results"
[ "$rc" -eq 0 ] && grep -q '^made from the table: 0$' "$out/weird_tmp.txt" && cmp -s "$out/unseen.results" "$out/weird_tmp.results"
check "TMPDIR with spaces, quotes and shell syntax still compiles every kernel" $? "$out/weird_tmp.txt" "$out/weird_tmp.err"
[ ! -e "$s1" ] && [ ! -e "$s2" ] && [ ! -e "$s3" ]
check "TMPDIR with shell syntax does not run commands" $?
[ -z "$(ls -A "$weird_tmp")" ]
check "TMPDIR temporary files are removed after compiling" $?

TMPDIR="$weird_tmp" "$mruby" -e 'GPU::Kernel.compile("this is not GLSL", 1, 0)' > "$out/bad_glsl.txt" 2> "$out/bad_glsl.err"
[ $? -ne 0 ] && grep -q 'GPU::CompileError' "$out/bad_glsl.err" && grep -q 'ERROR:' "$out/bad_glsl.err"
check "a compile failure preserves glslangValidator's output (with weird TMPDIR)" $? "$out/bad_glsl.txt" "$out/bad_glsl.err"

real_glslang=$(command -v glslangValidator || true)
if [ -n "$real_glslang" ]; then
  weird_bin="$out/bin \"q\""
  mkdir -p "$weird_bin"
  ln -s "$real_glslang" "$weird_bin/glslang \"v\""
  GLSLANG="$weird_bin/glslang \"v\"" GPU_KERNEL_AOT=off "$mruby" "$program" --unseen > "$out/weird_gl_ok.txt" 2> "$out/weird_gl_ok.err"
  rc=$?
  results "$out/weird_gl_ok.txt" > "$out/weird_gl_ok.results"
  [ "$rc" -eq 0 ] && grep -q '^made from the table: 0$' "$out/weird_gl_ok.txt" && cmp -s "$out/unseen.results" "$out/weird_gl_ok.results"
  check "GLSLANG path with spaces and quotes still runs" $? "$out/weird_gl_ok.txt" "$out/weird_gl_ok.err"
fi

s4="$out/sentinel_gl_quote"
s5="$out/sentinel_gl_cmd"
s6="$out/sentinel_gl_tick"
check_bad_glslang() {
  label=$1; sentinel=$2; val=$3
  GLSLANG="$val" "$mruby" "$program" --unseen > "$out/gl_$label.txt" 2> "$out/gl_$label.err"
  [ $? -ne 0 ] && grep -q 'was not compiled when the program was built' "$out/gl_$label.err" && grep -q 'GPU::CompileError' "$out/gl_$label.err" && grep -qF "$val" "$out/gl_$label.err" && [ ! -e "$sentinel" ]
  check "GLSLANG ($label) is not interpreted by a shell and fails cleanly" $? "$out/gl_$label.txt" "$out/gl_$label.err"
}
check_bad_glslang quote "$s4" "glslangValidator\"; touch $s4; \""
check_bad_glslang cmd   "$s5" "\$(touch $s5)"
check_bad_glslang tick  "$s6" "\`touch $s6\`"

not_exec="$out/not-executable"
: > "$not_exec"
chmod -x "$not_exec"
GLSLANG="$not_exec" "$mruby" "$program" --unseen > "$out/gl_noexec.txt" 2> "$out/gl_noexec.err"
[ $? -ne 0 ] && grep -q 'was not compiled when the program was built' "$out/gl_noexec.err" && grep -q 'GPU::CompileError' "$out/gl_noexec.err"
check "non-executable GLSLANG fails cleanly with the compiler guidance" $? "$out/gl_noexec.txt" "$out/gl_noexec.err"

echo
echo "$((pass + fail)) tests, $pass passed, $fail failed"
if [ "$fail" -gt 0 ]; then echo "SOME TESTS FAILED"; exit 1; fi
echo "ALL TESTS PASSED"
