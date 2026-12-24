#!/bin/sh
# The test of a build without the run-time compile (GPU_KERNEL_AOT_ONLY=1).
#
#   test/aot/aot_only.sh
#   test/aot/aot_only.sh /path/to/bin/mruby
#
# Without an argument: the core alone (src/core/), compiled here with $CC (cc)
# and -DGPU_KERNEL_AOT_ONLY=1. Its objects must refer to nothing that starts a
# process or makes a file: posix_spawnp, waitpid, pipe, environ and the like.
# No GPU, no mruby and no glslangValidator is needed.
#
# With one: the same, and then an mruby that was built with
# GPU_KERNEL_AOT_ONLY=1 and with GPU_KERNEL_PRECOMPILE naming
# test/aot/program.rb and test/aot/aot_only.rb, separated by a colon (see "A
# build without the run-time compile" in the README). The gem's objects in its
# build directory are looked at too, and the two programs are run with PATH
# and GLSLANG empty.
#
# Ends with ALL TESTS PASSED, or with SOME TESTS FAILED and status 1.

set -u
mruby=${1:-}
cc=${CC:-cc}
here=$(cd "$(dirname "$0")" && pwd)
core=$(cd "$here/../../src/core" && pwd)
program="$here/program.rb"
out=$(mktemp -d "${TMPDIR:-/tmp}/gpu-kernel-aot-only-test.XXXXXX")
trap 'rm -rf "$out"' EXIT
pass=0
fail=0

ok() { pass=$((pass + 1)); echo "PASS $1"; }
ng() { fail=$((fail + 1)); echo "FAIL $1"; shift; for f in "$@"; do sed 's/^/     | /' "$f"; done; }
# check <label> <status of the condition> <files to show when it fails>
# No $(...) in the label: $? would be its status, and not the condition's.
check() { label=$1; status=$2; shift 2; if [ "$status" -eq 0 ]; then ok "$label"; else ng "$label" "$@"; fi; }

# The names an object refers to that start a process, wait for one, or make a
# file, one on a line; also a line when nm cannot read the object. The names
# are compared whole (gpu_core_pipeline_create has "pipe" in it), without what
# the system adds to them: the underscore before each name of a Mach-O object,
# and a symbol version (pipe@GLIBC_2.2.5) or variant (fopen$...).
starts='posix_spawn[a-z0-9_]*|v?fork|exec[lv][a-zA-Z]*|system|popen|wait|waitpid|waitid|wait[34]|pipe2?|environ|NSGetEnviron'
writes='mkdtemp|mkstemps?(64)?|tmpfile(64)?|tmpnam|fopen(64)?|open(64)?(_2)?|fwrite|remove|unlink|getpid'
starters() {
  nm -u "$1" > "$out/nm" 2> "$out/nm.err" || { echo "nm -u failed: $(cat "$out/nm.err")"; return; }
  awk 'NF { print $NF }' "$out/nm" | sed -e 's/^_*//' -e 's/[@$].*//' | grep -Ex "$starts|$writes" | sort -u
}

# compile <object> <file of the core> [flags]
compile() {
  object=$1; file=$2; shift 2
  "$cc" -std=gnu99 -O2 -Wall -Werror -I"$core" "$@" -c "$core/$file" -o "$object" 2> "$out/cc.err"
}

# 1. The core alone. The standard build comes first: it shows that the names
# would be found.
compile "$out/standard.o" gpu_kernel_core.c -Wextra
check "the standard build of gpu_kernel_core.c compiles with $cc -Wall -Wextra -Werror" $? "$out/cc.err"
starters "$out/standard.o" > "$out/standard.names"
[ "$(grep -cx -e posix_spawnp -e posix_spawn_file_actions_adddup2 -e waitpid -e pipe -e environ "$out/standard.names")" = 5 ]
check "the standard build refers to posix_spawnp, posix_spawn_file_actions_adddup2, waitpid, pipe and environ" $? "$out/standard.names"

compile "$out/zero.o" gpu_kernel_core.c -DGPU_KERNEL_AOT_ONLY=0 -Wextra && cmp "$out/standard.o" "$out/zero.o" > "$out/cc.err" 2>&1
check "-DGPU_KERNEL_AOT_ONLY=0 gives the same object as no option" $? "$out/cc.err"

compile "$out/gpu_kernel_core.c.o" gpu_kernel_core.c -DGPU_KERNEL_AOT_ONLY=1 -Wextra
check "-DGPU_KERNEL_AOT_ONLY=1: gpu_kernel_core.c compiles with $cc -Wall -Wextra -Werror" $? "$out/cc.err"
for path in "$core"/*.c; do
  file=$(basename "$path")
  [ "$file" = gpu_kernel_core.c ] || compile "$out/$file.o" "$file" -DGPU_KERNEL_AOT_ONLY=1
  starters "$out/$file.o" > "$out/names"
  [ ! -s "$out/names" ]
  check "-DGPU_KERNEL_AOT_ONLY=1: $file refers to nothing that starts a process or makes a file" $? "$out/names" "$out/cc.err"
done

# 2. An mruby that was built so.
if [ -n "$mruby" ]; then
  gem=$(cd "$(dirname "$mruby")/.." && pwd)/mrbgems/mruby-gpu-kernel
  [ -f "$gem/src/core/gpu_kernel_core.o" ]
  check "the build has the core's object, $gem/src/core/gpu_kernel_core.o" $?
  find "$gem" -name '*.o' > "$out/objects"
  while read -r object; do starters "$object" | sed "s|^|$object: |"; done < "$out/objects" > "$out/names"
  objects=$(grep -c . "$out/objects")
  [ "$objects" -gt 0 ] && [ ! -s "$out/names" ]
  check "none of the gem's $objects objects refers to anything that starts a process or makes a file" $? "$out/names"

  # Nothing to start: PATH and GLSLANG are empty.
  alone() { env PATH= GLSLANG= "$@"; }

  # The kernels that are in the table, and those that are not, in every mode.
  for stress in '' 1; do
    with=${stress:+, with GPU_CORE_GC_STRESS=1}
    alone GPU_CORE_GC_STRESS="$stress" "$mruby" "$here/aot_only.rb" > "$out/only.txt" 2> "$out/only.err"
    status=$?
    summary=$(grep ' tests, ' "$out/only.txt" || echo 'it did not end')
    [ "$status" -eq 0 ] && grep -qx 'ALL TESTS PASSED' "$out/only.txt"
    check "aot_only.rb: $summary$with" $? "$out/only.txt" "$out/only.err"
    refused=$(sed -n '/^== refused, aot_mode warn$/,/^== /p' "$out/only.txt" | grep -c '^PASS ')
    lines=$(grep -c '^mruby-gpu-kernel: refusing a kernel (.*GPU_KERNEL_AOT_ONLY=1' "$out/only.err")
    # All but one of the mode's kernels are refused.
    [ "$lines" -gt 0 ] && [ "$lines" -eq $((refused - 1)) ] && [ "$(grep -c . "$out/only.err")" -eq "$lines" ]
    check "aot_only.rb: stderr has a line for each kernel that warn refused, and nothing else$with" $? "$out/only.err"
  done

  # The build's report names the places that aot_only.rb shows to be refused
  # in every mode: an axis that is computed, and GLSL that the program makes.
  report=$gem/aot/gpu_kernel_aot_report.txt
  for place in 'GPU.kernel(reduce: :max, axis: along)' 'image.sum(axis: along) { |x| x * x - 7 }' 'GPU::RawKernel.new(thrice'; do
    line=$(grep -nF -- "$place" "$here/aot_only.rb" | cut -d: -f1)
    grep '^[0-9]* place(s) left to the run-time compile: ' "$report" | grep -qE "[ /]aot_only.rb:$line(,|\$)"
    check "the build's report names aot_only.rb:$line, $place" $? "$report"
  done

  # A program whose kernels are all in the table, with the mode from outside.
  for mode in auto warn strict; do
    alone GPU_KERNEL_AOT=$mode "$mruby" "$program" > "$out/$mode.txt" 2> "$out/$mode.err"
    [ $? -eq 0 ] && [ ! -s "$out/$mode.err" ] && grep -q '^compiled now: 0$' "$out/$mode.txt" &&
      grep -q '^made from the table: [1-9]' "$out/$mode.txt" && ! grep -q '(glslang)' "$out/$mode.txt"
    check "program.rb, GPU_KERNEL_AOT=$mode: every kernel comes from the table, and stderr is empty" $? "$out/$mode.txt" "$out/$mode.err"
  done
  [ -s "$out/auto.txt" ] && cmp -s "$out/auto.txt" "$out/warn.txt" && cmp -s "$out/auto.txt" "$out/strict.txt"
  check "program.rb prints the same in the three modes" $? "$out/auto.txt" "$out/warn.txt" "$out/strict.txt"
  alone GPU_CORE_GC_STRESS=1 "$mruby" "$program" > "$out/stress.txt" 2> "$out/stress.err"
  [ $? -eq 0 ] && [ ! -s "$out/stress.err" ] && cmp -s "$out/stress.txt" "$out/auto.txt"
  check "program.rb prints the same with GPU_CORE_GC_STRESS=1, and stderr is empty" $? "$out/stress.txt" "$out/stress.err"
  alone GPU_KERNEL_AOT=off "$mruby" "$program" > "$out/off.txt" 2> "$out/off.err"
  [ $? -ne 0 ] && grep -q 'GPU::CompileError' "$out/off.err" && grep -q 'GPU_KERNEL_AOT_ONLY=1' "$out/off.err" &&
    grep -q 'GPU_KERNEL_AOT=off does not use them' "$out/off.err" && grep -q 'program.rb:[0-9]' "$out/off.err"
  check "program.rb, GPU_KERNEL_AOT=off: the first kernel raises GPU::CompileError, with the reason and the line" $? "$out/off.txt" "$out/off.err"

  # A kernel that is not in the table, with a compiler in reach: it must not
  # be started, and no file may be written for it.
  mkdir "$out/tmp" "$out/bin"
  printf '#!/bin/sh\n: > "%s"\nexit 1\n' "$out/started" > "$out/bin/glslangValidator"
  chmod +x "$out/bin/glslangValidator"
  for mode in auto warn strict; do
    env PATH="$out/bin:$PATH" GLSLANG="$out/bin/glslangValidator" TMPDIR="$out/tmp" GPU_KERNEL_AOT=$mode \
      "$mruby" "$program" --unseen > "$out/unseen.txt" 2> "$out/unseen.err"
    [ $? -ne 0 ] && grep -q 'GPU::CompileError' "$out/unseen.err" && grep -q 'GPU_KERNEL_AOT_ONLY=1' "$out/unseen.err" &&
      grep -q 'Precompile the kernel into the table (GPU_KERNEL_PRECOMPILE' "$out/unseen.err" && grep -q 'program.rb:[0-9]' "$out/unseen.err"
    check "GPU_KERNEL_AOT=$mode: a kernel that is not in the table raises GPU::CompileError, with what to do and the line" $? "$out/unseen.txt" "$out/unseen.err"
  done
  [ ! -e "$out/started" ] && [ -z "$(ls -A "$out/tmp")" ]
  check "a glslangValidator in reach is not started, and TMPDIR stays empty" $?
fi

echo
echo "$((pass + fail)) tests, $pass passed, $fail failed"
if [ "$fail" -gt 0 ]; then echo "SOME TESTS FAILED"; exit 1; fi
echo "ALL TESTS PASSED"
