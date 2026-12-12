#!/bin/sh
# Fetches what the Spinel package takes unchanged from the gems, into
# spinel-gpu/ (git ignores these files):
#
#   native/gpu_vulkan.c gpu_buffer.c gpu_api.c gpu_internal.h gpu_runtime.h
#                     mruby-gpu-runtime 29760f3, src/ and include/
#   gpu/narray.rb     mruby-gpu-narray 38b6be9, mrblib/gpu_narray.rb
#   gpu/kernel.rb     this checkout's mrblib/gpu_kernel.rb
#
# The commits are the ones of the prototype of 2026-12-12
# (~/work/mruby/spinel-gpu-spike). Needs curl and the network.
set -eu
cd "$(dirname "$0")/spinel-gpu"
raw=https://raw.githubusercontent.com/yujiteshima
for f in gpu_vulkan.c gpu_buffer.c gpu_api.c gpu_internal.h; do
  [ -f native/$f ] || curl -sfL $raw/mruby-gpu-runtime/29760f3/src/$f -o native/$f
done
[ -f native/gpu_runtime.h ] || curl -sfL $raw/mruby-gpu-runtime/29760f3/include/gpu_runtime.h -o native/gpu_runtime.h
[ -f gpu/narray.rb ] || curl -sfL $raw/mruby-gpu-narray/38b6be9/mrblib/gpu_narray.rb -o gpu/narray.rb
cp ../../../../mrblib/gpu_kernel.rb gpu/kernel.rb
echo "spinel-gpu is ready"
