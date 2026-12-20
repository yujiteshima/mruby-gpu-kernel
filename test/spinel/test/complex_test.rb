# Complex arrays (GPU::SComplex) in GPU.fuse and GPU.kernel traced blocks
# (#36): Example 2 phase-only correlation cross-power spectrum, real/imag/conj/
# abs/angle/complex, complex arithmetic (+, -, *, /, unary -), Smith's division
# edge cases, broadcasting, multi-output, iterate, reductions, and error checks.
# mruby runs this program too and must print the same bytes (README.md in
# test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def ints(a, scale)
  a.to_a.flatten.map { |v| (v * scale).round }
end

def cpairs(c, scale)
  c.to_a.map { |p| [(p[0] * scale).round, (p[1] * scale).round] }
end

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

puts "== Example 2: cross-power spectrum normalization"
z = GPU::SComplex.cast([[3, 4], [5, -12], [0, 2], [-8, 15]])
norm = GPU.fuse { |c| c / (c.abs + 1e-12) }
show "sig", norm.signature(z)
r = norm.call(z)
show "class", r.class
show "shape", r.shape
# Exact magnitudes: 5, 13, 2, 17; scale by 1000
show "norm * 1000", cpairs(r, 1000)

puts "== accessors and unary ops"
show "real", ints(GPU.fuse { |c| c.real }.call(z), 1)
show "imag", ints(GPU.fuse { |c| c.imag }.call(z), 1)
show "conj", cpairs(GPU.fuse { |c| c.conj }.call(z), 1)
show "conjugate", cpairs(GPU.fuse { |c| c.conjugate }.call(z), 1)
show "abs", ints(GPU.fuse { |c| c.abs }.call(z), 1)
show "neg", cpairs(GPU.fuse { |c| -c }.call(z), 1)
ang_in = GPU::SComplex.cast([[1, 0], [0, 1], [-1, 0], [0, -1], [0, 0]])
show "angle * 1000", ints(GPU.fuse { |c| c.angle }.call(ang_in), 1000)

puts "== complex arithmetic (complex, real, integer, scalar)"
a = GPU::SComplex.cast([[1, 2], [3, -4]])
b = GPU::SComplex.cast([[1, 1], [2, -2]])
rf = GPU::SFloat[2, 4]
u8 = GPU::UInt8[2, 3]
show "c + c", cpairs(GPU.fuse { |x, y| x + y }.call(a, b), 1)
show "c - c", cpairs(GPU.fuse { |x, y| x - y }.call(a, b), 1)
show "c * c", cpairs(GPU.fuse { |x, y| x * y }.call(a, b), 1)
show "c / c * 4", cpairs(GPU.fuse { |x, y| x / y }.call(a, b), 4)
show "c * c.conj", cpairs(GPU.fuse { |x| x * x.conj }.call(a), 1)
show "c + r", cpairs(GPU.fuse { |x, y| x + y }.call(a, rf), 1)
show "r - c", cpairs(GPU.fuse { |x, y| x - y }.call(rf, a), 1)
show "c * u8", cpairs(GPU.fuse { |x, y| x * y }.call(a, u8), 1)
show "r / c * 4", cpairs(GPU.fuse { |x, y| x / y }.call(rf, b), 4)
show "c / 2.0 * 2", cpairs(GPU.fuse { |x, s| x / s }.call(a, 2.0), 2)
show "2 / c * 4", cpairs(GPU.fuse { |s, x| s / x }.call(2, b), 4)

puts "== Smith's division edge cases"
big_num = GPU::SComplex.cast([[1e20, 2e20], [1e-20, 2e-20]])
big_den = GPU::SComplex.cast([[1e20, -1e20], [1e-20, -1e-20]])
show "big/small div * 2", cpairs(GPU.fuse { |x, y| x / y }.call(big_num, big_den), 2)
zero_num = GPU::SComplex.cast([[1.0, 2.0], [-1.0, 0.0], [0.0, 0.0]])
zero_den = GPU::SComplex.cast([[0.0, 0.0], [0.0, -0.0], [-0.0, -0.0]])
qz = GPU.fuse { |x, y| x / y }.call(zero_num, zero_den).to_a
qz_tags = qz.map do |p|
  p.map { |v| v.nan? ? "nan" : (v.infinite? ? (v > 0 ? "+inf" : "-inf") : "fin") }
end
show "div by 0+0i", qz_tags

puts "== broadcasting, complex(), multi-output, iterate, reductions"
c2d = GPU::SComplex.cast([[[1, 2], [3, -4]], [[5, 6], [7, -8]]])
mask = GPU::SFloat[1, -1]
fb = GPU.fuse { |c, m| c * m }
show "broadcast sig", fb.signature(c2d, mask)
rb = fb.call(c2d, mask)
show "broadcast shape", rb.shape
show "broadcast values", ints(rb, 1)

built = GPU.fuse { |re, im| complex(re, im) }.call(GPU::SFloat[1, 2], GPU::SFloat[3, -4])
show "complex(re, im) class", built.class
show "complex(re, im)", cpairs(built, 1)

k_multi = GPU.kernel { |c| [c.conj, c.abs, uint8(c.real)] }
mc, ma, mu = k_multi.call(GPU::SComplex.cast([[3, 4], [5, 12], [0, 7]]))
show "multi classes", [mc.class, ma.class, mu.class]
show "multi conj", cpairs(mc, 1)
show "multi abs", ints(ma, 1)
show "multi u8", mu.to_a

k_poly = GPU.kernel { |x| x * 2 }
sf = k_poly.call(GPU::SFloat.new(2, 2).seq)
cx = k_poly.call(a)
show "poly classes", [sf.class, cx.class]
show "poly shapes", [sf.shape, cx.shape]
show "poly cx", cpairs(cx, 1)

k_iter = GPU.kernel(dtypes: [GPU::SComplex]) { |c| iterate(complex(0, 0), 3) { |acc, i| acc * acc + c } }
show "iterate complex", cpairs(k_iter.call(GPU::SComplex.cast([[0, 0], [0, 1], [1, 0]])), 1)

show "reduce sum abs", GPU.kernel(reduce: :sum) { |c| c.abs }.call(z).round
c_ax = GPU::SComplex.cast([[[3, 4], [0, 2]], [[5, 12], [0, 0]]])
show "reduce max axis:1 abs", ints(GPU.kernel(reduce: :max, axis: 1) { |c| c.abs }.call(c_ax), 1)

puts "== complex errors"
puts error_of { GPU.fuse { |c| where(c < 1, c, 0) }.call(a) }
puts error_of { GPU.fuse { |c| sin(c) }.call(a) }
puts error_of { GPU.fuse { |c| float(c) }.call(a) }
puts error_of { GPU.fuse { |c| complex(c, 1.0) }.call(a) }
puts error_of { GPU.kernel(reduce: :sum) { |c| c }.call(a) }
puts error_of { GPU.kernel(reduce: :sum, axis: 0) { |c| c }.call(c_ax) }
puts error_of { GPU.kernel(reduce: :sum, axis: 1) { |c| c.abs }.call(a) }
puts error_of { GPU.fuse { |r, c| r + c }.call(GPU::SFloat.zeros(1, 1, 2, 2), a) }
