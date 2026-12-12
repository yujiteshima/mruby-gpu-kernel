#!/bin/sh
# Both routes on a device that has no Prism and no Spinel (the Raspberry Pi 5).
# Everything stays inside the directory this is run in.
#
# The build machine sends, into that directory:
#   mruby-gpu-kernel/               this branch
#   mruby-gpu-examples/             the branch with example1/
#   mruby-gpu-kernel-precompiled/   the table gem (route1/aot_build.rb made it)
#   precompiled.rb                  the same table as one Ruby file
#   lowpass_mask/                   `spin pack` of route2/lowpass, with its table
#
#   sh mruby-gpu-kernel/spike/aot/tools/pi_run.sh [runs] 2>&1 | tee logs/pi_run.log
#
# It builds mruby 4.0.0 twice (without and with the table gem) and the packed
# Spinel program, runs the checks of both routes, and writes logs/. It removes
# nothing: see the README for what to delete afterwards.
set -eu
# Whatever stops the script early, the log says so on its last line.
trap 'status=$?; [ $status -eq 0 ] || echo "PI RUN FAILED (exit $status)"' EXIT
RUNS=${1:-10}
W=$(pwd)
K=$W/mruby-gpu-kernel
mkdir -p logs
echo "== $(uname -srm), $(nproc) cores, $(date -u +%Y-%m-%dT%H:%MZ) =="
echo "glslangValidator: $(command -v glslangValidator || echo none)"

echo "== mruby 4.0.0, without and with the table gem =="
[ -d mruby ] || git clone -q --depth 1 --branch 4.0.0 https://github.com/mruby/mruby.git mruby
for kind in hook aot; do
  gem=""
  [ $kind = aot ] && gem=$W/mruby-gpu-kernel-precompiled
  start=$(date +%s)
  (cd mruby && MRUBY_CONFIG=$K/spike/aot/build_config.rb AOT_BUILD_DIR=$W/build-$kind AOT_GEM=$gem \
     rake -j4 > "$W/logs/build-$kind.log" 2>&1) || { tail -20 "logs/build-$kind.log"; exit 1; }
  echo "build-$kind: $(( $(date +%s) - start )) s"
done
for kind in hook aot; do
  cp build-$kind/bin/mruby logs/mruby-$kind && strip logs/mruby-$kind
  echo "mruby-$kind: $(wc -c < build-$kind/bin/mruby) bytes, stripped $(wc -c < logs/mruby-$kind); $(size build-$kind/bin/mruby | tail -1 | awk '{print "text " $1 ", data " $2}')"
  rm logs/mruby-$kind
done

echo "== The gem's tests, with glslang =="
(cd "$K" && "$W/build-hook/bin/mruby" test/kernel_test.rb) > logs/kernel_test.log 2>&1 || true
tail -2 logs/kernel_test.log

echo "== Route 1: the hook's test, without glslang =="
PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator build-hook/bin/mruby -r precompiled.rb \
  "$K/spike/aot/route1/hook_test.rb" | tee logs/hook_test.log

echo "== Route 1: Example 1 =="
"$K/spike/aot/route1/run_example1.sh" "$W/build-hook/bin/mruby" "$W/build-aot/bin/mruby" \
  "$W/mruby-gpu-examples/example1" "$W/run-route1" "$RUNS" | tee logs/route1.log

echo "== Route 2: the packed Spinel program, built with cc and make alone =="
start=$(date +%s)
(cd lowpass_mask &&
 # spin pack's Makefile finds Spinel's own mruby.h before the package's
 # stand-in: these four are compiled with the package's include path first.
 for f in gpu_api gpu_buffer gpu_sp gpu_vulkan; do
   cc -O2 -Inative/gpu -c native/gpu/native/$f.c -o native/gpu/native/$f.o
 done &&
 make -j4) > logs/build-spinel.log 2>&1 || { tail -20 logs/build-spinel.log; exit 1; }
echo "lowpass_mask: built in $(( $(date +%s) - start )) s, $(wc -c < lowpass_mask/lowpass_mask) bytes"
"$K/spike/aot/route2/run_lowpass.sh" "$W/lowpass_mask/lowpass_mask" "$W/build-hook/bin/mruby" \
  "$W/run-route2" "$RUNS" | tee logs/route2.log

echo "== glslangValidator alone, on Example 1's kernel, $RUNS runs (seconds for all) =="
i=0; start=$(date +%s%N)
while [ $i -lt "$RUNS" ]; do
  glslangValidator -V run-route1/glslang-rt/call-0.comp -o /dev/null > /dev/null; i=$((i + 1))
done
echo "$(( ($(date +%s%N) - start) / 1000000 )) ms for $RUNS runs"
du -sh . | sed 's/^/disk: /'
echo "PI RUN DONE"
