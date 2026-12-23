# A program with every way of making a kernel, for the build step's test
# (test/aot/run.sh). It is built with GPU_KERNEL_PRECOMPILE naming this file,
# and must then run with no GLSL compiler at all, and print the same lines as
# the build that compiles its kernels when it runs.
#
# Each line names a kernel and says where its SPIR-V came from: "table" for
# the table of kernels compiled when the program was built, "glslang" for
# glslangValidator. test/aot/run.sh checks the two kernels at the end, which
# the build step cannot see, by hand.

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

show "kernels in the table", GPU::Kernel.precompiled
show "made from the table", GPU::Kernel.aot_hits
show "compiled now", GPU::Kernel.aot_misses

# What the build step cannot see. `third` is not written as a number, so the
# block is left to the run-time compile; and a block that is passed on is not
# a block the tool finds.
if ARGV.include?("--unseen")
  scaled = GPU.kernel { |x| x * third }
  show "unseen: a local that is computed", scaled.(a).to_a.map { |v| v.round(3) }, scaled
  maker = proc { |x| x - 1 }
  passed = GPU.kernel(&maker)
  show "unseen: a block that is passed on", passed.(a).to_a, passed
end
