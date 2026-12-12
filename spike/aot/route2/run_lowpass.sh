#!/bin/sh
# Route 2's evidence: the Spinel binary runs Example 1's fused kernel from the
# SPIR-V linked into it, with glslang unavailable, and gives the mask that
# mruby gives with the run-time compile.
#
#   run_lowpass.sh <lowpass_mask binary> <mruby with the GPU gems> <out dir> [runs]
#
# It ends with ALL CHECKS PASSED or exits 1.
set -eu
BIN=$1; MRUBY=$2; OUT=$3; RUNS=${4:-20}
HERE=$(cd "$(dirname "$0")" && pwd)
REAL=${GLSLANG:-$(command -v glslangValidator)}
mkdir -p "$OUT"
cd "$OUT"
rm -f mask.f32 mask_mruby.f32
fail() { echo "FAILED: $1"; exit 1; }

echo "== 1. The Spinel binary, no glslang: GLSLANG names a file that is not there, PATH is empty =="
PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator "$BIN" | tee spinel.log || fail "the binary"
grep -q "^low:   2:bb, from the build: true" spinel.log || fail "the kernel did not come from the build"
mv mask.f32 mask_aot.f32

echo "== 2. The same binary with the table switched off (GPU_AOT_IGNORE=1) and glslang =="
GLSLANG="$REAL" GPU_AOT_IGNORE=1 "$BIN" | grep "from the build"
cmp mask.f32 mask_aot.f32 || fail "the masks differ"
echo "mask.f32: identical with and without the table"

echo "== 3. And without both: the error =="
if PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator GPU_AOT_IGNORE=1 "$BIN" > nogl.log 2>&1; then
  fail "the run-time compile worked without glslang"
fi
tail -2 nogl.log

echo "== 4. mruby and the real gems, with the run-time compile =="
GLSLANG="$REAL" "$MRUBY" "$HERE/mask_mruby.rb"
cmp mask_aot.f32 mask_mruby.f32 || fail "the Spinel mask is not mruby's"
echo "mask: identical to mruby's, $(wc -c < mask_aot.f32 | tr -d ' ') bytes, cksum $(cksum < mask_aot.f32 | cut -d' ' -f1)"

echo "== 5. The whole program, $RUNS runs each (seconds for all the runs) =="
# The loop is a script of its own: in dash `time` is /usr/bin/time, which cannot
# run a shell function.
LOOP='i=0; while [ $i -lt "$0" ]; do "$@" > /dev/null; i=$((i + 1)); done'
echo "run-time compile:"; ( time -p sh -c "$LOOP" "$RUNS" env GLSLANG="$REAL" GPU_AOT_IGNORE=1 "$BIN" ) 2>&1 | grep real
echo "table:"; ( time -p sh -c "$LOOP" "$RUNS" env PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator "$BIN" ) 2>&1 | grep real
echo "ALL CHECKS PASSED"
