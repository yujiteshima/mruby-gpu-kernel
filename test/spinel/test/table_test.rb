# A program built without a table of kernels: the core's weak default, with
# no kernels, is what it links. Every kernel is compiled when it is first
# used. ../table/ is an application that has a table, with a program of its
# own.
# mruby runs this program too and must print the same bytes (README.md in
# test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

f = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
row = f.reshape(1, 256)
col = f.reshape(256, 1)
show "kernels in the table", GPU::Kernel.precompiled
show "the table has the mask", GPU::Kernel.precompiled?(low.glsl(row, col))
show "mode", GPU::Kernel.aot_mode
show "aot_only?", GPU::Kernel.aot_only?
hits = GPU::Kernel.aot_hits
misses = GPU::Kernel.aot_misses
mask = low.(row, col)
show "ones in the mask", mask.sum.to_i
show "kernels from the table", GPU::Kernel.aot_hits - hits
show "kernels compiled now", GPU::Kernel.aot_misses - misses
k = low.instance_variable_get(:@kernels)[low.signature(row, col)]
show "precompiled?", k.precompiled?
twice = GPU.kernel { |x| x * 2.0 }
show "twice", twice.call(GPU::SFloat[1, 2]).to_a.map { |v| v.to_i }
show "precompiled?", twice.precompiled?
