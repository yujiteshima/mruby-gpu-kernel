# The GLSL that the tracer prints, which the table of kernels compiled when
# the program was built is keyed by, and whose literals are in the key of
# the kernel cache: it must be the same bytes in both forms. Literals of
# Floats (the core prints them, gpu_kn_float_literal), the kernel's
# vocabulary, where, iterate nested in iterate, dtypes, reductions, row and
# col, and GPU.fuse for several kinds of call. mruby runs this program too
# and must print the same bytes (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def section(title, glsl)
  puts "== #{title}"
  puts glsl
end

puts "== float literals"
[0.01, 1.0, 0.0, -0.0, 2.5, 255.0, 0.1, 0.0001, 1.0e-5, -1.5e-7, 16777217.0, 1.0e15, 1.0e20,
 100.0 / 3, 1.0 / 3, 1.0 / 255, 3.5e38, 1.0e-46, 1.0 + 3.0 * 2.0**-24, 2.0**87].each do |f|
  puts GPU::Kernel.float_literal(f)
end
puts GPU::Kernel.float_literal(1.0 / 0)
puts GPU::Kernel.float_literal(-1.0 / 0)
puts GPU::Kernel.float_literal(0.0 / 0)
puts GPU::Kernel.float_literal(2)
puts GPU::Kernel.float_literal(-7)

section "literals in a block", GPU.kernel_source { |x| x * (100.0 / 3) + 1.0e-5 - (x + 1.0 / 0) * 1.0e20 }
section "the vocabulary",
        GPU.kernel_source { |x| sqrt(abs(x)) + sin(x) * cos(x) + exp(x * 0.5) - log(x + 2.0) + min(x, 1.0) + max(x, 0.0) + floor(x) }
section "where and comparisons", GPU.kernel_source { |x, y| where((x > y) & (x < y * 2.0) | !(x == 0.0), x - y, y * 0.25) }
section "iterate", GPU.kernel_source { |x| iterate(x, 20) { |g, i| (g + x / g) * 0.5 } }
section "iterate in iterate", GPU.kernel_source { |x| iterate(0.0, 3) { |g, i| iterate(g, 2) { |h, j| h + x * (i + j) } } }
section "UInt8", GPU.kernel_source(dtypes: [GPU::UInt8]) { |x| x + 1 }
section "UInt16 and Int32", GPU.kernel_source(dtypes: [GPU::UInt16, GPU::Int32]) { |x, y| x * 3 - y }
section "conversions", GPU.kernel_source { |x| float(uint8(x * 255.0)) / 255.0 + float(int32(x)) }
section "sum", GPU.kernel_source(reduce: :sum) { |x| x * x }
section "min of two", GPU.kernel_source(reduce: :min) { |x, y| x - y }
section "row and col", GPU.kernel_source { |x| x + row * 10.0 + col }

f = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
row = GPU::SFloat.zeros(1, 256)
col = GPU::SFloat.zeros(256, 1)
section "GPU.fuse, Example 1 (#{f.signature(row, col)})", f.glsl(row, col)
g = GPU.fuse { |x, y, z| x * y + z }
a = GPU::SFloat.zeros(2, 3)
section "three arrays (#{g.signature(a, a, a)})", g.glsl(a, a, a)
section "an array and numbers (#{g.signature(a, 2, 0.5)})", g.glsl(a, 2, 0.5)
section "broadcast (#{g.signature(GPU::SFloat.zeros(3), a, GPU::SFloat.zeros(2, 1))})",
        g.glsl(GPU::SFloat.zeros(3), a, GPU::SFloat.zeros(2, 1))
section "UInt8 and Int32 (#{g.signature(GPU::UInt8.zeros(4), GPU::Int32.zeros(4), 3)})",
        g.glsl(GPU::UInt8.zeros(4), GPU::Int32.zeros(4), 3)
h = GPU.fuse { |x| x + index(0) * 0.5 }
section "index (#{h.signature(GPU::SFloat.zeros(4))})", h.glsl(GPU::SFloat.zeros(4))
