# What the build step must not get wrong: which variable a name means, and
# what it may not assume. test/aot/run.sh runs this with an mruby that was
# built with GPU_KERNEL_PRECOMPILE naming test/aot/program.rb and this file,
# with a GLSL compiler in reach.
#
# Each case says where its kernel must come from. "table": the build step
# could tell what the kernel is, and compiled it. "glslang": it could not,
# and must have left the kernel alone, not compiled another one in its
# place. A kernel that the build reports as compiled and the program then
# does not find is the failure this file is about: on a device without
# glslang it is an error.

$pass = 0
$fail = 0

def expect(name, from, value)
  hits = GPU::Kernel.aot_hits
  misses = GPU::Kernel.aot_misses
  got = yield
  got = got.to_a if got.respond_to?(:to_a)
  made = GPU::Kernel.aot_misses > misses ? "glslang" : (GPU::Kernel.aot_hits > hits ? "table" : "nothing new")
  if made == from && got == value
    $pass += 1
    puts "PASS #{name}: from #{made}"
  else
    $fail += 1
    puts "FAIL #{name}: from #{made} (expected #{from}), #{got.inspect} (expected #{value.inspect})"
  end
end

a = GPU::SFloat.new(4).seq

# ---- a name is a variable of one scope ----

k = 2.0                          # the only write of a local named k
def scale(arr, k)                # ... but this k is a parameter
  arr.map { |x| x * k }
end
expect("a parameter with the name of a top-level local", "glslang", [0.0, 3.0, 6.0, 9.0]) { scale(a, 3.0) }
expect("the top-level local itself", "table", [0.0, 2.0, 4.0, 6.0]) { a.map { |x| x * k } }

[5.0].each do |k2|
  expect("a block's parameter", "glslang", [5.0, 6.0, 7.0, 8.0]) { a.map { |x| x + k2 } }
end

def first_gain(arr)
  g = 2.0                        # two locals named g, each written once
  arr.map { |x| x + g }
end

def second_gain(arr)
  g = 3.0
  arr.map { |x| x + g }
end
expect("a local of one method", "table", [2.0, 3.0, 4.0, 5.0]) { first_gain(a) }
expect("a local of the same name in another method", "table", [3.0, 4.0, 5.0, 6.0]) { second_gain(a) }

[1].each do
  inner = 1.5                    # a local of a block, read by a block inside it
  expect("a local of an enclosing block", "table", [1.5, 2.5, 3.5, 4.5]) { a.map { |x| x + inner } }
end

twice = 1.0
twice = 4.0                      # written twice: which value the block reads is the program's business
expect("a local that is written twice", "glslang", [0.0, 4.0, 8.0, 12.0]) { a.map { |x| x * twice } }

by = ->(m) { a.map { |x| x * m } }
expect("a lambda's parameter", "glslang", [0.0, 6.0, 12.0, 18.0]) { by.(6.0) }

# ---- a constant is looked up from where it is read ----

GAIN = 3
class Filter
  GAIN = 7                       # the block reads this one, not the top level's
  def self.run(arr)
    arr.map { |x| x * GAIN }
  end
end
expect("a constant read inside a class", "glslang", [0.0, 7.0, 14.0, 21.0]) { Filter.run(a) }

LEVEL = 2.5
def level(arr)
  arr.map { |x| x + LEVEL }      # a method of the top level reads the top level's constants
end
expect("a constant read in a top-level method", "table", [2.5, 3.5, 4.5, 5.5]) { level(a) }

# ---- the tool's own names are not the program's ----

inputs = 4.0
block = 2.0
requests = 1.0
seen = 0.5
expect("locals named as the trace's own variables were", "table", [-1.5, 6.5, 14.5, 22.5]) do
  a.map { |x| x * inputs * block - requests - seen }
end

# ---- what the source does not say is not assumed ----

opts = { reduce: :sum }
total = nil
expect("GPU.kernel(**opts)", "glslang", 42.0) do
  total = GPU.kernel(**opts) { |x| x * x * 3 }
  total.call(a)
end

# A shape that is written is kept when another argument is unknown.
def other_array
  GPU::SFloat.new(1, 3).seq
end
cube = GPU::SFloat.new(2, 2, 3).seq
minus = GPU.fuse { |x, y| x - y }
expect("a known 3-D shape next to an unknown argument", "table", "3:eb") do
  minus.(cube, other_array)
  minus.signatures[0]
end

# A fused object that is passed on: no call is found, so every kind of call.
def apply(fused, arr)
  fused.(arr)
end
expect("a fused object whose call the tool does not see", "table", [1.0, 2.0, 3.0, 4.0]) do
  apply(GPU.fuse { |x| x + 1 }, a)
end

# ---- neighbours, and what is outside the array ----

def slope(arr)                   # an array whose dtype and shape the source does not tell
  arr.map { |x| x.at(1) - x }
end
expect("a neighbour by an offset", "table", [1.0, 1.0, 1.0, 0.0]) { slope(a) }
expect("a neighbour by a coordinate", "table", [3.0, 3.0, 3.0, 2.0]) do
  a.map { |x| x[index + 1] - x + 2 }
end
outside = -1.0
expect("boundary: and cval: of the call", "table", [-1.0, -1.0, 0.0, 1.0]) do
  a.map(boundary: :zero, cval: outside) { |x| x.at(-2) }
end
expect("boundary: of the access", "table", [2.0, 3.0, 0.0, 1.0]) do
  a.map { |x| x.at(2, boundary: :wrap) }
end
mode = :reflect
expect("a boundary: that is not written there", "glslang", [2.0, 1.0, 0.0, 0.0]) do
  a.map(boundary: mode) { |x| x.at(-3) }
end
expect("a boundary: of the access that is not written there", "glslang", [1.0, 0.0, 0.0, 1.0]) do
  a.map { |x| x.at(-2, boundary: mode) }
end

# The offsets say how many dimensions the arrays have.
expect("a fused neighbour in 3-D, in a call the tool does not see", "table", [[[1.0, 0.0], [3.0, 2.0]]]) do
  apply(GPU.fuse(boundary: :wrap) { |x| x.at(0, 0, 1) }, GPU::SFloat.new(1, 2, 2).seq)
end
expect("a neighbour of an argument of a |*v| block", "table", "1:es") do
  f = GPU.fuse(arity: 2) { |*v| v[0].at(1) * v[1] }
  f.(a, 2.0)
  f.signatures[0]
end

# `r[0]` in a map of an Array is ordinary Ruby, and no kernel.
expect("an Array's map that indexes its elements", "nothing new", [1, 3]) { [[1, 2], [3, 4]].map { |r| r[0] } }

# ---- a helper method is copied as it is written ----

def soft(x)
=begin
A smooth step, written out. A comment like this one has to start its line.
=end
  x * x * (x * -2 + 3)
end
expect("a helper method with an =begin comment", "table", [0.0, 1.0, -4.0, -27.0]) { a.map { |x| soft(x) } }

puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL SCOPE TESTS PASSED")
