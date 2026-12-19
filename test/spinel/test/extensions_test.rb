# Multi-input and multi-output kernels (#32), axis reductions (#33), and
# GPU::RawKernel (#31). mruby runs this program too and must print the same
# bytes (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def ints(a)
  a.to_a.map { |v| v.round }
end

def ints2d(a)
  a.to_a.map { |row| row.map { |v| v.round } }
end

puts "== device limit"
puts GPU::Kernel.max_storage_buffers >= 4

puts "== 3-input GPU.kernel and multi-output"
a = GPU::SFloat[1, 2, 3, 4]
b = GPU::SFloat[10, 20, 30, 40]
c = GPU::SFloat[100, 200, 300, 400]
k3 = GPU.kernel { |x, y, z| x + y + z }
puts k3.inputs
puts k3.outputs
puts k3.out_dtypes.inspect
puts k3.axis.inspect
puts ints(k3.call(a, b, c)).inspect
ua = GPU::UInt8[1, 2, 3, 4]
ub = GPU::UInt8[10, 20, 30, 40]
uc = GPU::UInt8[100, 200, 30, 40]
puts k3.call(ua, ub, uc).class
puts k3.call(ua, ub, uc).to_a.inspect

km = GPU.kernel(dtypes: [GPU::SFloat, GPU::UInt8]) { |x, y| [x + y, y] }
puts km.inputs
puts km.outputs
puts km.out_dtypes.inspect
m0, m1 = km.call(a, ua)
puts m0.class
puts m1.class
puts ints(m0).inspect
puts m1.to_a.inspect

ex_src = GPU.kernel_source { |x, y| [x + y, x - y] }
kex = GPU::Kernel.compile_ex(ex_src, [0, 0], [0, 0], 0, 0)
puts kex.outputs
puts kex.out_dtypes.inspect
puts ints(kex.call(a, b)).inspect

puts "== multi-output GPU.fuse"
fm = GPU.fuse { |x, y| [x + y, y] }
puts fm.outputs
f0, f1 = fm.call(GPU::SFloat[[1, 2], [3, 4]], GPU::UInt16[10, 20])
puts f0.class
puts f1.class
puts ints2d(f0).inspect
puts f1.to_a.inspect
puts error_of { GPU::Kernel.compile_ex(ex_src, "bad", [0]) }
puts error_of { GPU::Kernel.compile_ex(ex_src, [0], "bad") }
puts error_of { GPU::Kernel.compile_fused_ex(ex_src, 1, 1, "bad") }

puts "== axis reductions"
m23 = GPU::SFloat[[1, 2, 3], [4, 5, 6]]
puts ints(m23.sum(axis: 0) { |x| x * 2.0 }).inspect
puts ints(m23.sum(axis: -1) { |x| x + 1.0 }).inspect
puts ints(m23.sum(axis: 0)).inspect
v1d = GPU::SFloat[1, 2, 3]
puts v1d.sum(axis: 0) { |x| x * 2.0 }.round
kax = GPU.kernel(reduce: :max, axis: 1) { |x| x }
puts kax.axis
puts kax.outputs
puts ints(kax.call(m23)).inspect
um23 = GPU::UInt8[[1, 5, 2], [7, 3, 4]]
puts ints(kax.call(um23)).inspect
ax_src = GPU.kernel_source(reduce: :sum, axis: 0) { |x| x * 3.0 }
raw_ax = GPU::Kernel.compile_axis_ex(ax_src, [0], 1, 0, 0)
puts raw_ax.axis
puts raw_ax.call(v1d).round
puts ints(raw_ax.call(m23)).inspect
puts error_of { GPU::Kernel.compile_axis_ex(ax_src, "bad", 1, 0) }
puts error_of { m23.sum(axis: 2) { |x| x } }
puts error_of { m23.sum(axis: 0.5) { |x| x } }
puts error_of { GPU.kernel(axis: 0) { |x| x } }
puts error_of { GPU.kernel(reduce: :sum, axis: 0) { |x| [x, x] } }

puts "== GPU::RawKernel"
raw_src = <<~GLSL
  #version 450
  layout(local_size_x = 256) in;
  layout(set = 0, binding = 0) buffer InBuf  { float src[]; };
  layout(set = 0, binding = 1) buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; float scale; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= pc.n) { return; }
      dst[idx] = src[idx] * pc.scale;
  }
GLSL
raw_out = GPU::SFloat.zeros(4)
r = GPU::RawKernel.new(raw_src, buffers: 2, push_constants: 8)
puts r.glsl == raw_src
puts r.buffers
puts r.push_constants
puts r.precompiled?
# Little-endian uint32(4) + float32(2.0) (contains embedded NUL bytes)
push_4_2 = "\x04\x00\x00\x00\x00\x00\x00\x40"
puts r.call(a, raw_out, groups: 1, push: push_4_2).nil?
puts ints(raw_out).inspect
raw_zero = GPU::SFloat.zeros(4)
puts r.call(a, raw_zero, groups: [0, 1, 1], push: push_4_2).nil?
puts ints(raw_zero).inspect
copy_src = <<~GLSL
  #version 450
  layout(local_size_x = 256) in;
  layout(set = 0, binding = 0) buffer InBuf  { float src[]; };
  layout(set = 0, binding = 1) buffer OutBuf { float dst[]; };
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= 4u) { return; }
      dst[idx] = src[idx] + 1.0;
  }
GLSL
rc = GPU::SFloat[1, 2].rfft
rc_out = GPU::SFloat[0, 0].rfft
rcopy = GPU.raw_kernel(copy_src, buffers: 2)
puts rcopy.push_constants
puts rcopy.call(rc, rc_out, groups: 1).nil?
puts ints(rc_out.real).inspect
puts error_of { GPU::RawKernel.compile(raw_src, 1.5) }
puts error_of { GPU::RawKernel.compile(raw_src, 2, 1.5) }
puts error_of { GPU::RawKernel.allocate.buffers }
puts error_of { r.dup.glsl }
puts error_of { r.clone.push_constants }
puts error_of { r.call(a, groups: 1, push: push_4_2) }
puts error_of { r.call(a, raw_out, groups: [], push: push_4_2) }
puts error_of { r.call(a, raw_out, groups: [1, 1.5], push: push_4_2) }
puts error_of { r.call(a, raw_out, groups: "1", push: push_4_2) }
puts error_of { r.call(a, raw_out, groups: 1, push: 123) }
puts error_of { r.call(a, 123, groups: 1, push: push_4_2) }
