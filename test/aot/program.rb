# A program with every way of making a kernel, for the build step's test
# (test/aot/run.sh). It is built with GPU_KERNEL_PRECOMPILE naming this file,
# and must then run with no GLSL compiler at all, and print the same lines as
# the build that compiles its kernels when it runs.
#
# Each line names a kernel and says where its SPIR-V came from: "table" for
# the table of kernels compiled when the program was built, "glslang" for
# glslangValidator. test/aot/run.sh checks the kernels at the end, which the
# build step cannot see, by hand.

def from(kernel)
  kernel.precompiled? ? "table" : "glslang"
end

def show(name, value, kernel = nil)
  puts "#{name}: #{value.inspect}#{kernel ? " (#{from(kernel)})" : ''}"
end

GAIN = 3
third = 100.0 / 3          # not a number written in the source: see `scaled` below
cutoff = 0.25

def smooth(x)
  x * x * (x * -2 + 3)
end

a = GPU::SFloat.new(4).seq
b = GPU::SFloat.ones(4)
u = GPU::UInt8.cast([1, 2, 3, 4])
wide = GPU::SFloat.new(1, 3).seq
tall = GPU::SFloat.new(2, 1).seq

# GPU.fuse: the signature comes from the shapes written here.
plus = GPU.fuse { |x, y| x + y * 10 }
show "fuse 2:bb", plus.(wide.reshape(1, 3), tall.reshape(2, 1)).to_a
show "fuse 2:bb from", plus.signatures

# A number the block reads from a local and a constant, and a top-level method.
low = GPU.fuse { |x| where(x < cutoff, smooth(x), 1.0) * GAIN }
show "fuse 0:e", low.(GPU::SFloat.new(4).seq.reshape(4)).to_a

# A call the source does not explain: `gain` is not written as a number.
gain = 1.0 / 2
scale = GPU.fuse { |x, g| x * g }
show "fuse candidates", scale.(a, gain).to_a
show "fuse candidates from", scale.signatures

# 100.0 / 3 is 33.3333333333333 in mruby and 33.333333333333336 in CRuby. The
# table is keyed by the GLSL's text, which has the gem's core's literal for
# it, 33.333332, whichever prints the Float: the kernel is found.
odd = GPU.fuse { |x| x + 100.0 / 3 }
show "fuse float text", odd.(GPU::SFloat.new(4).seq.reshape(4)).to_a.map { |v| v.round(3) }

# GPU.kernel, for float32 and, at the call, for uint8.
double = GPU.kernel { |x| x * 2 + 1 }
show "kernel f", double.(a).to_a, double
show "kernel b", double.(u).to_a, double.variant(1)
total = GPU.kernel(reduce: :sum) { |x| x * x }
show "kernel sum", total.(a), total
typed = GPU.kernel(arity: 2, dtypes: [GPU::UInt8, GPU::SFloat]) { |x, y| x + y }
show "kernel bf", typed.(u, a).to_a, typed

# Neighbours. The boundary, the call's or the access's own, is in the GLSL,
# and the shape is not: one kernel serves both arrays.
def around(x)
  x.at(-1, 0) + x.at(1, 0) + x.at(0, -1) + x.at(0, 1)
end
edge = 0.5
slope = GPU.fuse(boundary: :zero, cval: edge) { |x| x.at(0, 1) - x.at(0, -1) }
show "fuse neighbours", slope.(GPU::SFloat.new(2, 3).seq).to_a
show "fuse neighbours, another shape", slope.(GPU::SFloat.new(3, 2).seq).to_a
show "fuse neighbours from", slope.signatures
lap = GPU.kernel(boundary: :wrap) { |x| around(x) - x * 4 }
show "kernel neighbours f", lap.(GPU::SFloat.new(3, 3).seq).to_a, lap
show "kernel neighbours b", lap.(GPU::UInt8.new(2, 2).seq).to_a, lap.variant(1)
show "map neighbours", a.map(boundary: :reflect) { |x| x[index - 2] + x.at(1, boundary: :clamp) }.to_a
show "sum neighbours", a.sum(boundary: :zero) { |x| abs(x.at(1) - x) }

# map, map2, sum and dot.
show "map f", a.map { |x| sqrt(x) + 1 }.to_a.map { |v| v.round(3) }
show "map b", u.map { |x| x * 3 }.to_a
show "map2 ff", a.map2(b) { |x, y| max(x, y) }.to_a
show "sum f", a.sum { |x| x + 1 }
show "dot ff", a.dot(b)
show "dot bb", u.dot(GPU::UInt8.cast([1, 1, 1, 1]))

# Several arrays from one kernel: the block returns an Array, itself or
# through a method, and each array has the dtype of its own expression.
def sobel(x)
  gx = x.at(-1, 1) + x.at(0, 1) * 2 + x.at(1, 1) - x.at(-1, -1) - x.at(0, -1) * 2 - x.at(1, -1)
  gy = x.at(1, -1) + x.at(1, 0) * 2 + x.at(1, 1) - x.at(-1, -1) - x.at(-1, 0) * 2 - x.at(-1, 1)
  [gx, gy]
end

def arrays(results)
  results.map { |r| [r.class, r.to_a] }
end
image = GPU::SFloat.new(3, 4).seq
both = GPU.kernel { |x, y| [x + y, x - y] }
show "kernel outputs", arrays(both.(a, b)), both
show "kernel outputs bb", arrays(both.(u, u)), both.variant(1, 1)
mixed = GPU.kernel(dtypes: [GPU::UInt8, GPU::SFloat]) { |x, g| [uint8(x + g), x * g, int32(x) - 300, uint16(x) + 256] }
show "kernel outputs, mixed dtypes", arrays(mixed.(u, a)), mixed
edges = GPU.kernel(boundary: :reflect) { |x| sobel(x) }
show "kernel outputs, sobel", arrays(edges.(image)), edges
gradient = GPU.fuse { |x| [x.at(0, 1) - x, x.at(1, 0) - x, uint8(x)] }
show "fuse outputs", arrays(gradient.(image))
shifted = GPU.fuse(boundary: :wrap) { |x| sobel(x) }
show "fuse outputs, sobel", arrays(shifted.(image))
apart = GPU.fuse { |x, y, k| rounds = iterate(x, 3) { |v, i| v * k + i }; [rounds, x - y] }
show "fuse outputs, broadcast", arrays(apart.(wide.reshape(1, 3), tall.reshape(2, 1), 0.5))
z = GPU::SComplex.cast([[3, 4], [0, -2]])
parts = GPU.kernel(dtypes: GPU::SComplex) { |x| [x.conj * 2, x.abs, x.real - x.imag] }
show "kernel outputs, complex", arrays(parts.(z)), parts
show "map outputs", arrays(a.map { |x| [x * 3, int32(x)] })
show "map2 outputs", arrays(a.map2(b) { |x, y| [min(x, y), max(x, y)] })

# Reductions along an axis. The kernel says neither the axis nor the number
# of dimensions; an array of one dimension is reduced to a number.
last = -1
show "sum axis 0", image.sum(axis: 0) { |x| x * x }.to_a
show "sum axis -1", image.sum(axis: last) { |x| x + 0.5 }.to_a
show "sum axis 0 of one dimension", a.sum(axis: 0) { |x| x * 2 + 1 }
show "sum axis 1, neighbours", image.sum(axis: 1, boundary: :wrap) { |x| abs(x.at(0, 1) - x) }.to_a
peak = GPU.kernel(reduce: :max, axis: 1) { |x| x * 2 - 1 }
show "kernel max axis 1", peak.(image).to_a, peak
show "kernel max axis 1 b", peak.(GPU::UInt8.new(2, 3).seq).to_a, peak.variant(1)
least = GPU.kernel(reduce: :min, axis: 0) { |x, y| x - y + row }
show "kernel min axis 0", least.(image, GPU::SFloat.new(3, 4).fill(2)).to_a, least
show "kernel min axis 0 of one dimension", least.(a, b)
power = GPU.kernel(reduce: :sum, axis: 0, dtypes: [GPU::SComplex]) { |x| x.real * x.real + x.imag * x.imag }
show "kernel sum axis 0, complex", power.(GPU::SComplex.cast([[[3, 4], [0, 2]], [[1, 0], [0, 1]]])).to_a, power

# GLSL that the program holds itself, in a constant and at the call. A macro
# of two lines, in a heredoc whose indentation is removed, is a line that
# mruby and CRuby do not read alike.
SCALE = <<~GLSL
  #version 450
  layout(local_size_x = 64) in;
  layout(set = 0, binding = 0) buffer InBuf  { float src[]; };
  layout(set = 0, binding = 1) buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; float k; } pc;
  void main() {
      uint i = gl_GlobalInvocationID.x;
      if (i < pc.n) { dst[i] = src[i] * pc.k; }
  }
GLSL
out = GPU::SFloat.new(4)
scaler = GPU::RawKernel.new(SCALE, buffers: 2, push_constants: 8)
scaler.call(a, out, groups: 1, push: [4, 2.5].pack("Ve"))
show "raw kernel, a constant", out.to_a, scaler
marker = GPU.raw_kernel(<<~'GLSL', buffers: 1)
  #version 450
  #define MARK(v) \
      ((v) * 2.0 + 1.0)
  layout(local_size_x = 4) in;
  layout(set = 0, binding = 0) buffer Buf { float v[]; };
  void main() { v[gl_GlobalInvocationID.x] = MARK(v[gl_GlobalInvocationID.x]); }
GLSL
marker.call(out, groups: 1)
show "raw kernel, a heredoc", out.to_a, marker

show "kernels in the table", GPU::Kernel.precompiled
show "made from the table", GPU::Kernel.aot_hits
show "compiled now", GPU::Kernel.aot_misses

# What the build step cannot see. `third` is not written as a number, so the
# block is left to the run-time compile; and a block that is passed on is not
# a block the tool finds. An axis and GLSL that are made when the program runs
# are left to the run-time compile too, and the build's report says so.
if ARGV.include?("--unseen")
  scaled = GPU.kernel { |x| x * third }
  show "unseen: a local that is computed", scaled.(a).to_a.map { |v| v.round(3) }, scaled
  maker = proc { |x| x - 1 }
  passed = GPU.kernel(&maker)
  show "unseen: a block that is passed on", passed.(a).to_a, passed
  along = ARGV.size
  across = GPU.kernel(reduce: :sum, axis: along) { |x| x + 100 }
  show "unseen: an axis that is computed", across.(image).to_a, across
  show "unseen: the same of sum", image.sum(axis: along) { |x| x + 100 }.to_a
  made = GPU::RawKernel.new(SCALE.sub("src[i] * pc.k", "src[i] - pc.k"), buffers: 2, push_constants: 8)
  made.call(a, out, groups: 1, push: [4, 2.5].pack("Ve"))
  show "unseen: GLSL that is made when the program runs", out.to_a, made
end
