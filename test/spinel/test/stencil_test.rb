# Neighbours in the blocks of GPU.fuse, GPU.kernel, map, map2 and sum:
# x.at(dr, dc) and x[row + dr, col + dc], the four modes of boundary:, cval:,
# arrays of 1 to 4 dimensions and of every dtype, coordinates that are no
# fixed step away, loops, broadcast arrays, reductions, one shader for every
# shape, the GLSL, and the errors.
# mruby runs this program too and must print the same bytes (README.md in
# test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def ints(a)
  a.to_a.flatten.map { |v| v.round }
end

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

# How many shaders were made so far, from GLSL or from a table.
def made
  GPU::Kernel.aot_hits + GPU::Kernel.aot_misses
end

MODES = [:clamp, :zero, :reflect, :wrap]

puts "== one dimension"
a = GPU::SFloat[0, 1, 4, 9, 16]
show "x.at(1) - x.at(-1)", ints(a.map { |x| x.at(1) - x.at(-1) })
show "x[index + 1] - x[index - 1]", ints(a.map { |x| x[index + 1] - x[index - 1] })
MODES.each do |mode|
  f = GPU.fuse(boundary: mode) { |x, d| x.at(d) }
  show "#{mode} -7, -2, 0, 2, 7", [-7, -2, 0, 2, 7].map { |d| ints(f.call(a, d)) }
end
show "map", ints(a.map(boundary: :wrap) { |x| x.at(1) })
show "GPU.kernel", ints(GPU.kernel(boundary: :reflect) { |x| x.at(-2) }.call(a))
show "one element", MODES.map { |mode| ints(GPU.fuse(boundary: mode) { |x| x.at(3) }.call(GPU::SFloat[5])) }

puts "== boundary: and cval: of one access"
show "four modes, one dispatch", GPU.fuse { |x| MODES.map { |mode| x.at(-2, boundary: mode) } }.call(a).map { |r| ints(r) }
show "at", ints(a.map { |x| x.at(-1, boundary: :zero, cval: 7) + x.at(1, boundary: :reflect) })
show "[]", ints(a.map { |x| x[index - 1, boundary: :wrap] })
show "cval: of the call and of the access",
     ints(GPU.fuse(boundary: :zero, cval: 5) { |x| x.at(-1) * 100 + x.at(-1, cval: 7) * 10 + x.at(-1, boundary: :zero) }.call(a))
show "cval: is an argument", ints(GPU.fuse(boundary: :zero) { |x, c| x.at(-1, cval: c) }.call(a, 3))
show "cval: is an expression", ints(a.map { |x| x.at(1, boundary: :zero, cval: x * 2) })

puts "== two dimensions"
img = GPU::SFloat.cast([[3, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8]])
laplacian = GPU.fuse { |x| x.at(-1, 0) + x.at(1, 0) + x.at(0, -1) + x.at(0, 1) - x * 4 }
show "Laplacian", ints(laplacian.call(img))
show "by coordinates", ints(img.map { |x| x[row - 1, col] + x[row + 1, col] + x[row, col - 1] + x[row, col + 1] - x * 4 })
sobel = GPU.kernel(dtypes: GPU::UInt8) do |x|
  near = ->(dr, dc) { int32(x.at(dr, dc)) }
  [near.call(-1, 1) + near.call(0, 1) * 2 + near.call(1, 1) - near.call(-1, -1) - near.call(0, -1) * 2 - near.call(1, -1),
   near.call(1, -1) + near.call(1, 0) * 2 + near.call(1, 1) - near.call(-1, -1) - near.call(-1, 0) * 2 - near.call(-1, 1)]
end
gx, gy = sobel.call(GPU::UInt8.cast([[3, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8]]))
show "Sobel gx", [gx.class, gx.shape, ints(gx)]
show "Sobel gy", [gy.class, gy.shape, ints(gy)]
MODES.each do |mode|
  f = GPU.fuse(boundary: mode) { |x, dr, dc| x.at(dr, dc) }
  show "#{mode} (-1, 1), (2, -3)", [ints(f.call(img, -1, 1)), ints(f.call(img, 2, -3))]
  show "#{mode} of [1, 1], [2, 1] and [1, 2]",
       [[[1]], [[1], [2]], [[1, 2]]].map { |v| ints(f.call(GPU::SFloat.cast(v), 1, 1)) }
  show "signatures", f.signatures
end

puts "== three and four dimensions"
vol = GPU::SFloat.new(2, 3, 2).seq
show "at", ints(vol.map(boundary: :wrap) { |x| x.at(1, -1, 1) })
show "[]", ints(vol.map(boundary: :wrap) { |x| x[index(0) + 1, index(1) - 1, index(2) + 1] })
show "fuse", ints(GPU.fuse { |x| x.at(1, 0, 0) + x.at(0, 1, 0) + x.at(0, 0, 1) - x * 3 }.call(vol))
show "4-D", ints(GPU.fuse(boundary: :zero, cval: -1) { |x| x.at(0, 1, 0, 1) }.call(GPU::SFloat.new(1, 2, 2, 3).seq))

puts "== dtypes"
[GPU::UInt8, GPU::UInt16, GPU::Int32, GPU::SFloat].each do |klass|
  x = klass.cast([[1, 2, 3], [4, 5, 6], [7, 8, 250]])
  r = GPU.fuse(boundary: :zero, cval: 300) { |v| v.at(1, 1) + v }.call(x)
  show "#{klass}", [r.class, ints(r)]
  show "#{klass} map", ints(x.map(boundary: :wrap) { |v| v.at(-1, -1) })
end
z = GPU::SComplex.cast([[[1, 2], [3, -4]], [[5, 6], [7, -8]]])
r = GPU.fuse(boundary: :zero, cval: GPU.complex(9, -9)) { |c| c.at(0, 1) }.call(z)
show "GPU::SComplex", [r.class, r.shape, ints(r)]
show "GPU::SComplex map", ints(z.map(boundary: :reflect) { |c| c.at(1, 0) - c.at(0, 1) })
show "complex and real", ints(GPU.fuse { |c, m| c.at(1, 1) * m.at(0, 1) }.call(z, GPU::SFloat[10, 100]))

puts "== coordinates"
square = GPU::SFloat.new(3, 3).seq
show "transpose", ints(square.map { |x| x[col, row] })
show "less the first of the row", ints(square.map { |x| x - x[row, 0] })
show "x[row / 2, col / 2]", ints(square.map { |x| x[row / 2, col / 2] })
show "x[-1] and x[7]", MODES.map { |mode| GPU.fuse(boundary: mode) { |x| [x[-1], x[7]] }.call(a).map { |r2| ints(r2)[0] } }
show "gather", ints(GPU.fuse { |x, i| x[row, i] }.call(square, GPU::Int32[2, 0, 9]))
show "from floats", ints(GPU.fuse { |x, y| x[row, int32(y)] }.call(square, GPU::SFloat[2, 1, 0]))

puts "== loops, conditions and several arrays"
box = GPU.fuse(boundary: :reflect) { |x| iterate(0, 3) { |s, i| iterate(s, 3) { |t, j| t + x.at(i - 1, j - 1) } } }
show "box", ints(box.call(square))
show "in map", ints(a.map { |x| iterate(0, 3) { |s, i| s + x.at(i - 1) } })
show "local maximum", ints(a.map { |x| where((x >= x.at(-1)) & (x >= x.at(1)), 1, 0) })
show "map2", ints(a.map2(a, boundary: :zero) { |x, y| x.at(1) * 100 + y.at(-1) })
show "arity: 3", ints(GPU.fuse(arity: 3, boundary: :wrap) { |*v| v[0].at(1) + v[1].at(-1) * v[2] }.call(a, a, 100))
heat = GPU.fuse { |u, k| u + (u.at(-1) - u * 2 + u.at(1)) * k }
rod = GPU::SFloat[0, 16, 0, 0]
3.times { rod = heat.call(rod, 0.25) }
show "three heat steps * 4", ints(rod * 4)
MODES.each do |mode|
  f = GPU.fuse(boundary: mode) { |x, across, down| x * 0 + across.at(1, -1) * 10 + down.at(1, -1) }
  show "broadcast, #{mode}", ints(f.call(square, GPU::SFloat[1, 2, 3], GPU::SFloat.cast([[1], [2], [3]])))
end

puts "== reductions"
show "reduce: :sum", GPU.kernel(reduce: :sum) { |x| abs(x.at(0, 1) - x) + abs(x.at(1, 0) - x) }.call(img).round
show "reduce: :max", GPU.kernel(reduce: :max, boundary: :zero) { |x| x.at(1, 1) - x }.call(img).round
show "sum", img.sum(boundary: :zero, cval: 100) { |x| x.at(0, 1) }.round
show "sum axis: 0", ints(img.sum(axis: 0) { |x| x.at(1, 0) })
show "sum axis: 1, wrap", ints(img.sum(axis: 1, boundary: :wrap) { |x| x.at(1, 0) })
show "reduce: :min, axis: 0", ints(GPU.kernel(reduce: :min, axis: 0) { |x| x.at(0, 1) }.call(img))

puts "== one shader for every shape"
shapes = [[1, 1], [2, 5], [5, 2], [30, 20]]
before = made
f = GPU.fuse(boundary: :wrap) { |x| x.at(2, 1) - x.at(-1, -2) }
k = GPU.kernel(boundary: :wrap) { |x| x.at(2, 1) - x.at(-1, -2) }
same = shapes.map do |shape|
  x = GPU::SFloat.new(shape[0], shape[1]).seq
  ints(f.call(x)) == ints(k.call(x))
end
show "fuse and kernel agree", same
show "shaders of the two", made - before
show "signatures", f.signatures
show "x[row - 1, col] and x.at(-1, 0) are one kernel",
     GPU.kernel { |x| x[row - 1, col] }.equal?(GPU.kernel { |x| x.at(-1, 0) })
show "ndim", [k.ndim, k.variant(1).ndim, GPU.kernel { |x| x + 1 }.ndim]
show "expr", GPU.fuse(boundary: :zero, cval: 9) { |x| x.at(0, 1) + x[row, 3, boundary: :wrap] }.expr
show "no elements", [GPU::SFloat.new(0).map { |x| x.at(1) }.shape, GPU::SFloat.new(0, 3).map { |x| x.at(1, 1) }.shape]

puts "== GLSL"
puts GPU.kernel_source { |x| x.at(1) - x.at(-1) }
puts GPU.kernel_source(boundary: :reflect, dtypes: GPU::UInt8) { |x| int32(x.at(0, 1)) - x[row / 2, 3] }
puts GPU.kernel_source(boundary: :zero, cval: 2.5, reduce: :sum, axis: 0) { |x| iterate(x, 2) { |s, i| s + x.at(i, 0) } }
puts GPU.fuse(boundary: :wrap) { |x, y, d| x.at(-1, d) * y.at(0, 1) }.glsl(img, GPU::SFloat[1, 2, 3, 4], 2)

puts "== errors"
puts error_of { a.map { |x| x.at(1, boundary: :mirror) } }
puts error_of { GPU.fuse(boundary: "wrap") { |x| x } }
puts error_of { GPU.kernel(boundary: nil) { |x| x } }
puts error_of { a.map { |x| x.at(1, cval: 5) } }
puts error_of { a.sum(boundary: :wrap, cval: 5) { |x| x.at(1) } }
puts error_of { a.map { |x| x.at } }
puts error_of { a.map { |x| x.at(0, 0, 0, 0, 1) } }
puts error_of { GPU.fuse { |x| x.at(1) + x.at(0, 1) } }
puts error_of { img.map { |x| x.at(1) } }
puts error_of { k.call(a) }
puts error_of { k.ndim = 5 }
puts error_of { GPU.kernel(reduce: :sum, axis: 0) { |x| x.at(0, 1) }.call(a) }
puts error_of { GPU.fuse { |x| x.at(0, 0, 1) }.call(img) }
puts error_of { GPU.kernel(dtypes: GPU::SComplex) { |c| c.at(0, 0, 0, 1) } }
puts error_of { a.map { |x| (x * 2).at(1) } }
puts error_of { a.map { |x| (x + 1)[index] } }
puts error_of { a.map { |x| x.at(1).at(1) } }
puts error_of { GPU.fuse { |x, k2| x + k2.at(1) }.call(a, 2) }
puts error_of { a.map { |x| x.at("1") } }
puts error_of { a.map { |x| x.at(x) } }
puts error_of { a.map { |x| x[sqrt(index)] } }
puts error_of { a.map { |x| x.at(x > 1) } }
