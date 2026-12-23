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

show "kernels from the table", GPU::Kernel.aot_hits - hits
show "kernels compiled now", GPU::Kernel.aot_misses - misses

# Built with GPU_KERNEL_AOT_ONLY=1, which leaves out the run-time compile, the
# program prints hits_test.rb.aot_only.expected: the same up to here, and then
# another reason for refusing a kernel.
show "aot_only?", GPU::Kernel.aot_only?

# Kernels that the build did not see: GPU::Kernel.compile of a source made
# when the program runs, and GLSL that is written in the program.
def refused(label)
  yield
  puts "#{label}: compiled"
rescue GPU::CompileError => e
  puts "#{label}: #{e.class}: #{e.message}"
end

WRITTEN = <<GLSL
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Buf { float v[]; };
void main() { v[0] = 1.0; }
GLSL
unseen = GPU.kernel_source { |x| x - 7.0 }
refused("GPU::Kernel.compile") { GPU::Kernel.compile(unseen, 1, 0) }
refused("GPU::RawKernel") { GPU::RawKernel.new(WRITTEN, buffers: 1) }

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
