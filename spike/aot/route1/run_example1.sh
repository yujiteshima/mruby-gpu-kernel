#!/bin/sh
# Route 1's evidence: Example 1 with the kernel compiled at build time and
# glslang unavailable, against Example 1 with the run-time compile.
#
#   run_example1.sh <mruby without the table> <mruby with the table> <example1 dir> <out dir> [runs]
#
# The two mrubys are built with ../build_config.rb, without and with AOT_GEM.
# <example1 dir> is mruby-gpu-examples' example1/; its programs are copied to
# <out dir> and run there, unchanged. [runs] is how many times the first frame
# is timed with each (the default is 10).
#
# It prints what it checked, and ends with ALL CHECKS PASSED or exits 1.
set -eu
BASE=$1; AOT=$2; EX=$3; OUT=$4; RUNS=${5:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
REAL=${GLSLANG:-$(command -v glslangValidator)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cp "$EX"/lowpass_file.rb "$EX"/lowpass_loop.rb "$EX"/make_frames.rb "$OUT"/
cd "$OUT"
rm -rf rt aot glslang-rt glslang-aot
mkdir rt aot
"$BASE" make_frames.rb 4 > /dev/null
cp frames_640x480.yuyv rt/
cp frames_640x480.yuyv aot/
fail() { echo "FAILED: $1"; exit 1; }

echo "== 1. The run-time compile (glslang: $REAL) =="
(cd rt && GLSLANG="$HERE/../tools/glslang_log.sh" GLSLANG_REAL="$REAL" GLSLANG_LOG_DIR="$OUT/glslang-rt" \
   "$BASE" ../lowpass_file.rb && cp lowpass.png file.png) || fail "lowpass_file.rb with the run-time compile"
calls=$(wc -l < glslang-rt/calls.log | tr -d ' ')
echo "lowpass_file.rb ran glslang $calls time(s)"
[ "$calls" = 1 ] || fail "expected one compile"
(cd rt && GLSLANG="$REAL" "$BASE" ../lowpass_loop.rb frames_640x480.yuyv 6 loop_ > loop.log && cp lowpass.png loop.png) \
  || fail "lowpass_loop.rb with the run-time compile"

echo "== 2. With the table, and no glslang: GLSLANG names a file that is not there, PATH is empty =="
if PATH=/nonexistent command -v glslangValidator > /dev/null 2>&1; then fail "glslangValidator is still found"; fi
(cd aot && \
   PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator "$AOT" ../lowpass_file.rb && cp lowpass.png file.png) \
  || fail "lowpass_file.rb with the table"
(cd aot && PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator \
   "$AOT" ../lowpass_loop.rb frames_640x480.yuyv 6 loop_ > loop.log && cp lowpass.png loop.png) || fail "lowpass_loop.rb with the table"
echo "lowpass_file.rb and lowpass_loop.rb ran"

echo "== 3. With the table, glslang is not called even when it is there =="
(cd aot && GLSLANG="$HERE/../tools/glslang_log.sh" GLSLANG_REAL="$REAL" GLSLANG_LOG_DIR="$OUT/glslang-aot" \
   "$AOT" ../lowpass_file.rb) || fail "lowpass_file.rb with the table and the logging glslang"
[ ! -f glslang-aot/calls.log ] || fail "glslang was called"
echo "no call"

echo "== 4. The same results =="
# file.png is lowpass_file.rb's lowpass.png (frame 0); loop.png is the one
# lowpass_loop.rb left (its sixth frame), and loop_out.f32 that frame's
# result before the colormap, as float32.
for f in file.png loop.png loop_out.f32 loop_frame.png; do
  cmp "rt/$f" "aot/$f" || fail "$f differs"
  echo "$f: identical, $(wc -c < "rt/$f" | tr -d ' ') bytes, cksum $(cksum < "rt/$f" | cut -d' ' -f1)"
done

echo "== 5. Without the table and without glslang: the error =="
if (cd rt && PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator "$BASE" ../lowpass_file.rb) > nogl.log 2>&1; then
  fail "the run-time compile worked without glslang"
fi
tail -2 nogl.log
grep -q "must be compiled when the program runs" nogl.log || fail "the error does not say what to do"

echo "== 6. The first frame of lowpass_loop.rb, $RUNS runs each (ms, wall) =="
first() {   # $1 = dir, the rest = the command's environment and the mruby
  dir=$1; shift
  i=0
  while [ $i -lt "$RUNS" ]; do
    (cd "$dir" && env "$@" ../lowpass_loop.rb frames_640x480.yuyv 3) | sed -n 's/^frame   0:.*wall *\([0-9.]*\) ms/\1/p'
    i=$((i + 1))
  done | sort -n > "$dir/first.txt"
  n=$(wc -l < "$dir/first.txt" | tr -d ' ')
  echo "$(sed -n "$(( (n + 1) / 2 ))p" "$dir/first.txt") (min $(head -1 "$dir/first.txt"), max $(tail -1 "$dir/first.txt"))"
}
echo "run-time compile: median $(first rt GLSLANG="$REAL" "$BASE")"
echo "table:            median $(first aot PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator "$AOT")"
echo "ALL CHECKS PASSED"
