# GPU::Kernel#call: kernels of one and two arrays from GPU.kernel, map and
# map2, the same kernel called with arrays of other dtypes (it compiles
# itself again, GPU::Kernel#variant), kernels of dtypes:, of row and col, and
# one compiled from GLSL. mruby runs this program too and must print the same
# bytes (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

# A result as Integers: each value times `scale`, rounded. The inputs make
# every exact result whole at that scale, so no rounding falls near .5.
def ints(array, scale)
  array.to_a.flatten.map { |v| (v * scale).round }
end

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

a = GPU::SFloat[1, 2, 3, 4]
b = GPU::SFloat[10, 20, 30, 40]

puts "== one array"
twice = GPU.kernel { |x| x * 2.0 + 1.0 }
show "class", twice.class
show "inputs", twice.inputs
show "reduce", twice.reduce
show "dtypes", twice.dtypes
r = twice.call(a)
show "twice.call(a)", ints(r, 1)
show "its class", r.class
show "its shape", r.shape
show "precompiled?", twice.precompiled?

puts "== two arrays"
k2 = GPU.kernel { |x, y| x * y - x }
show "k2.call(a, b)", ints(k2.call(a, b), 1)
show "k2.inputs", k2.inputs

puts "== map and map2"
show "map", ints(a.map { |x| x * x - 0.5 }, 2)
show "map2", ints(a.map2(b) { |x, y| where(x > 2.0, y, -y) }, 1)
show "map with sqrt", ints(GPU::SFloat[0, 1, 4, 9, 16].map { |x| sqrt(x) + abs(x - 9.0) }, 1)
show "map with iterate", ints(GPU::SFloat[2, 8].map { |x| iterate(x, 3) { |g, i| g * 0.5 + i } }, 8)
# An iterate in an iterate's block, reading the outer block's parameter. In
# map, Spinel compiles it for an array whose class it can tell (README.md in
# test/spinel, "Rules for the programs").
nested = GPU.kernel { |x| iterate(0.0, 2) { |g, i| iterate(g, 3) { |h, j| h + x * j } } }
show "nested iterate", ints(nested.call(GPU::SFloat[1, 2]), 1)
show "nested iterate in map", ints(GPU::SFloat.new(2).seq(1).map { |x| iterate(0.0, 2) { |g, i| iterate(g, 3) { |h, j| h + x * j } } }, 1)

puts "== other dtypes: the kernel compiles itself again"
u8 = GPU::UInt8[1, 2, 250, 255]
r = twice.call(u8)
show "twice.call(UInt8)", ints(r, 1)
show "its class", r.class
show "twice.variant(1).dtypes", twice.variant(1).dtypes
show "the same variant again", twice.variant(1).equal?(twice.variant(1))
r = twice.call(GPU::UInt16[1, 65535])
show "twice.call(UInt16)", ints(r, 1)
r = twice.call(GPU::Int32[-5, 7])
show "twice.call(Int32)", ints(r, 1)
r = k2.call(GPU::Int32[-3, 4], GPU::UInt8[2, 200])
show "k2.call(Int32, UInt8)", ints(r, 1)
show "its class", r.class

puts "== dtypes:"
inc = GPU.kernel(dtypes: [GPU::UInt8]) { |x| x + 1 }
r = inc.call(u8)
show "UInt8 + 1", ints(r, 1)
show "its class", r.class
show "inc.dtypes", inc.dtypes
r = GPU.kernel(dtypes: [GPU::Int32, GPU::Int32]) { |x, y| x * y - 1 }.call(GPU::Int32[3, -4], GPU::Int32[5, 6])
show "Int32 * Int32 - 1", ints(r, 1)
show "its class", r.class

puts "== two dimensions, row and col"
grid = GPU::SFloat.zeros(2, 3)
r = grid.map { |x| x + row * 10.0 + col }
show "row * 10 + col", ints(r, 1)
show "its shape", r.shape

puts "== a kernel compiled from GLSL"
source = GPU.kernel_source { |x| x - 1.0 }
k = GPU::Kernel.compile(source, 1, 0)
show "class", k.class
show "glsl is the source", k.glsl == source
show "call", ints(k.call(a), 1)
show "inputs of a kernel from GLSL", k.inputs
show "precompiled?", k.precompiled?

puts "== a subclass of GPU::Kernel"
# Its initialize runs in neither form for a kernel that compile makes (both
# bindings allocate the object), and in both for new, which makes an object
# without a kernel (README.md in test/spinel, "Rules for the programs").
$initialized = 0
class CountedKernel < GPU::Kernel
  def initialize
    $initialized += 1
  end
end
ck = CountedKernel.compile(source, 1, 0)
show "compile made a", ck.class
show "its call", ints(ck.call(a), 1)
show "initialize ran, after compile", $initialized
empty = CountedKernel.new
show "initialize ran, after new", $initialized
begin
  empty.call(a)
rescue TypeError => e
  show "the object of new", e.message
end
