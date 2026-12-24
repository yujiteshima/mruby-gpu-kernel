# A Spinel application with a table: the kernels of this program, compiled
# when it was built (native/gpu_kernel_aot_table.c, which make_table.sh
# writes). Under the strict mode a kernel that is not in the table raises
# instead of being compiled, so each kernel below that runs came from the
# table. mruby runs this program too, built with the same file as
# GPU_KERNEL_TABLE, and must print the same bytes (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def show(label, value)
  puts "#{label}: #{value}"
end

# A float32 result as Integers: each value times `scale`, rounded. The inputs
# are such that every exact result is whole at that scale.
def ints(a, scale)
  a.to_a.map { |v| (v * scale).round }
end

# The same of an image, row by row.
def rows(a)
  a.to_a.map { |row| row.map { |v| v.round } }
end

GPU::Kernel.aot_mode = :strict
hits = GPU::Kernel.aot_hits
misses = GPU::Kernel.aot_misses
show "kernels in the table", GPU::Kernel.precompiled
show "mode", GPU::Kernel.aot_mode.inspect

# Example 1's mask, as example1/lowpass_file.rb of mruby-gpu-examples makes it.
f = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
mask = low.(f.reshape(1, 256), f.reshape(256, 1))
show "ones in the mask", mask.sum.to_i
show "its signature", low.signature(f.reshape(1, 256), f.reshape(256, 1))

a = GPU::SFloat[1, 2, 3, 4]
b = GPU::SFloat[0.5, 1.5, 2.5, 3.5]
show "map", ints(a.map { |x| x * 2.0 + 1.0 }, 1).inspect
show "map of UInt8", GPU::UInt8[1, 2, 250, 255].map { |x| x + 1 }.to_a.inspect
k = GPU.kernel { |x, y| x * y + 1.0 }
show "GPU.kernel", ints(k.call(a, b), 2).inspect
show "precompiled?", k.precompiled?
show "sum", a.sum { |x| x * x }.to_i
show "dot", (a.dot(b) * 2).to_i

# Several arrays from one kernel, of neighbours and of two dtypes.
image = GPU::SFloat.new(2, 3).seq
right, below = GPU.fuse { |x| [x.at(0, 1) - x, x.at(1, 0) - x] }.call(image)
show "GPU.fuse, two arrays", [rows(right), rows(below)].inspect
total, whole = GPU.kernel { |x, y| [x + y, uint8(x * y)] }.call(a, b)
show "GPU.kernel, two arrays", ints(total, 2).inspect
show "the second, #{whole.class}", whole.to_a.inspect

# Reductions along an axis.
show "sum(axis: 0)", ints(image.sum(axis: 0) { |x| x * x }, 1).inspect
show "sum(axis: -1)", ints(image.sum(axis: -1) { |x| x + 1.0 }, 1).inspect
peak = GPU.kernel(reduce: :max, axis: 1) { |x| x * 2.0 - 1.0 }
show "GPU.kernel(reduce: :max, axis: 1)", ints(peak.call(image), 1).inspect

# GLSL that the program holds itself. mruby and Spinel do not read this heredoc
# alike: mruby keeps the indentation of the macro's second line, and Spinel
# takes it off, as both do for every other line. The table has the kernel of
# each.
SCALE = <<~'GLSL'
  #version 450
  #define SCALE(v) \
      ((v) * pc.k + 1.0)
  layout(local_size_x = 4) in;
  layout(set = 0, binding = 0) buffer Src { float src[]; };
  layout(set = 0, binding = 1) buffer Dst { float dst[]; };
  layout(push_constant) uniform PC { float k; } pc;
  void main() { dst[gl_GlobalInvocationID.x] = SCALE(src[gl_GlobalInvocationID.x]); }
GLSL
scaled = GPU::SFloat.zeros(4)
scaler = GPU::RawKernel.new(SCALE, buffers: 2, push_constants: 4)
scaler.call(a, scaled, groups: 1, push: "\x00\x00\x00\x40")     # the float32 2.0
show "GPU::RawKernel", ints(scaled, 1).inspect
show "precompiled?", scaler.precompiled?
twice = GPU.raw_kernel("#version 450\nlayout(local_size_x = 4) in;\n" \
                       "layout(set = 0, binding = 0) buffer Buf { float v[]; };\n" \
                       "void main() { v[gl_GlobalInvocationID.x] *= 2.0; }\n", buffers: 1)
twice.call(scaled, groups: 1)
show "GPU.raw_kernel", ints(scaled, 1).inspect

show "kernels from the table", GPU::Kernel.aot_hits - hits
show "kernels compiled now", GPU::Kernel.aot_misses - misses

# Built with GPU_KERNEL_AOT_ONLY=1, which leaves out the run-time compile, the
# program prints hits_test.rb.aot_only.expected: the same up to here, and then
# another reason for refusing a kernel.
show "aot_only?", GPU::Kernel.aot_only?

# Kernels that the build could not compile: GPU::Kernel.compile of a source
# made when the program runs, a reduction along an axis that a method is given,
# and GLSL that a method makes.
def refused(label)
  yield
  puts "#{label}: compiled"
rescue GPU::CompileError => e
  puts "#{label}: #{e.class}: #{e.message}"
end

def sum_along(arr, axis)
  arr.sum(axis: axis) { |x| x + 7.0 }
end

def written(n)
  <<GLSL
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Buf { float v[]; };
void main() { v[0] = #{n}.0; }
GLSL
end
unseen = GPU.kernel_source { |x| x - 7.0 }
refused("GPU::Kernel.compile") { GPU::Kernel.compile(unseen, 1, 0) }
refused("sum(axis:)") { sum_along(image, 0) }
refused("GPU::RawKernel") { GPU::RawKernel.new(written(1), buffers: 1) }

# Without the run-time compile no other mode compiles them either, and :off,
# which does not use the table, leaves nothing to make a kernel from.
if GPU::Kernel.aot_only?
  [:auto, :warn, :off].each do |mode|
    GPU::Kernel.aot_mode = mode
    refused("#{mode}, GPU::Kernel.compile") { GPU::Kernel.compile(unseen, 1, 0) }
  end
  refused("off, a kernel of the table") { GPU::Kernel.compile(k.glsl, 2, 0) }
  show "kernels refused", GPU::Kernel.aot_misses - misses
end
