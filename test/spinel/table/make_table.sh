#!/bin/sh
# Write native/gpu_kernel_aot_table.c again, from the blocks of the programs
# in test/:
#
#   test/spinel/table/make_table.sh /path/to/bin/mruby
#
# The mruby is any build that has mruby-gpu-kernel: it only traces the
# blocks, which print the same GLSL in mruby as in Spinel (the float
# literals come from the core in both). Where the two do not read the GLSL of a
# raw kernel alike, the table has both. glslangValidator must be on PATH, or
# named with GLSLANG=. The report goes to standard error.
#
# The table holds no path of this machine, and is committed. Its SPIR-V is
# what this machine's glslangValidator made, so the file changes with the
# compiler's version even when the kernels do not.
set -eu
mruby=${1:?usage: test/spinel/table/make_table.sh /path/to/bin/mruby}
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/test"
"$here/../../../tools/aot/gpu-kernel-aot" --mruby "$mruby" --out "$here/native/gpu_kernel_aot_table.c" ./*_test.rb
