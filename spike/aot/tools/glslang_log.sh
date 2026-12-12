#!/bin/sh
# Stands in for glslangValidator (GLSLANG=/path/to/glslang_log.sh) and records
# what a program compiles at run time. For each call it appends the arguments
# to $GLSLANG_LOG_DIR/calls.log and keeps a copy of the GLSL and of the SPIR-V
# as call-<n>.comp and call-<n>.spv. The real compiler is $GLSLANG_REAL, or
# glslangValidator on PATH.
#
# The gem calls it as: <GLSLANG> -V <file.comp> -o <file.spv>
set -u
dir=${GLSLANG_LOG_DIR:?set GLSLANG_LOG_DIR}
mkdir -p "$dir"
n=$(ls "$dir" | grep -c '^call-.*\.comp$')
echo "$*" >> "$dir/calls.log"
cp "$2" "$dir/call-$n.comp"
"${GLSLANG_REAL:-glslangValidator}" "$@"
rc=$?
[ -f "$4" ] && cp "$4" "$dir/call-$n.spv"
exit $rc
