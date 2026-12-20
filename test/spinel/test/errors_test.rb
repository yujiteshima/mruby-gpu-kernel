# Every error that the bindings raise, and those of the core that they pass
# on: class and message. mruby runs this program too and must print the same
# bytes, so the two bindings raise the same errors (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

a = GPU::SFloat[1, 2]
c = GPU::SFloat[1, 2].rfft
source = GPU.kernel_source { |x| x + 1.0 }
k = GPU::Kernel.compile(source, 1, 0)

puts "== GPU::Kernel.compile: the arguments, read as mruby reads them"
puts error_of { GPU::Kernel.compile(nil, 1, 0) }
puts error_of { GPU::Kernel.compile(:glsl, 1, 0) }
puts error_of { GPU::Kernel.compile(source, nil, 0) }
puts error_of { GPU::Kernel.compile(source, "1", 0) }
puts error_of { GPU::Kernel.compile(source, 2**64, 0) }
puts error_of { GPU::Kernel.compile(source, 1.0 / 0, 0) }
puts error_of { GPU::Kernel.compile(source, 1.5, 0).inputs }
puts error_of { GPU::Kernel.compile(source, 1, 0, nil) }

puts "== GPU::Kernel.compile: what the core checks"
puts error_of { GPU::Kernel.compile(source, 3, 0) }
puts error_of { GPU::Kernel.compile(source, 0, 0) }
puts error_of { GPU::Kernel.compile(source, 1, 9) }
puts error_of { GPU::Kernel.compile(source, 1, 0, 99, 0) }
puts error_of { GPU::Kernel.compile(source, 1, 0, 0, -1) }
puts error_of { GPU::Kernel.compile_fused(source, 0, 0) }
puts error_of { GPU::Kernel.compile_fused(source, 17, 1) }
puts error_of { GPU::Kernel.compile_fused(source, 1, 0) }
puts error_of { GPU::Kernel.compile_fused(nil, 1, 1) }

puts "== a compile error"
begin
  GPU::Kernel.compile("#version 450\nvoid main() { x; }\n", 1, 0)
  puts "nothing raised"
rescue StandardError => e
  # The message is glslangValidator's output, which names a temporary file.
  puts e.class
  puts e.message.include?("'x' : undeclared identifier")
end

puts "== GPU::Kernel#call"
puts error_of { k.call }
puts error_of { k.call(a, a) }
puts error_of { k.call(1) }
puts error_of { k.call(nil) }
puts error_of { k.call("a") }
puts error_of { k.call(c) }
puts error_of { k.call(a.dup) }
k2 = GPU.kernel { |x, y| x + y }
puts error_of { k2.call(a, GPU::SFloat[1, 2, 3]) }
puts error_of { k2.call(a, GPU::SFloat.zeros(2, 1)) }
puts error_of { k2.call(GPU::SFloat.zeros(2, 2), c) }
puts error_of { k2.call(a, 2.0) }
puts error_of { k.call(GPU::UInt8[1, 2]) }
plus_one = GPU.fuse { |x| x + 1.0 }
plus_one.call(a)
fused_kernel = plus_one.instance_variable_get(:@kernels)[plus_one.signature(a)]
puts error_of { fused_kernel.call(a) }

puts "== a GPU::Kernel without a kernel"
puts error_of { GPU::Kernel.new.call(a) }
puts error_of { GPU::Kernel.allocate.call(a) }
puts error_of { GPU::Kernel.new.precompiled? }
puts error_of { k.dup.call(a) }
puts error_of { k.clone.call(a) }
puts error_of { k.dup.precompiled? }
puts k.dup.glsl == source
puts error_of { k.call(a).to_a.size }

puts "== class methods"
puts error_of { GPU::Kernel.float_literal("1") }
puts error_of { GPU::Kernel.float_literal(nil) }
puts error_of { GPU::Kernel.float_literal(:one) }
puts error_of { GPU::Kernel.float_literal(2**64) }
puts error_of { GPU::Kernel.precompiled?(nil) }
puts error_of { GPU::Kernel.precompiled?(1) }
puts error_of { GPU::Kernel.aot_mode = :bad }
puts error_of { GPU::Kernel.aot_mode = 1 }
puts error_of { GPU::Kernel.aot_mode = nil }
puts error_of { GPU::Kernel.aot_mode = "nope" }
puts error_of { GPU::Kernel.aot_mode = "warn" }
puts GPU::Kernel.aot_mode.inspect
puts error_of { GPU::Kernel.aot_mode = :auto }
puts GPU::Kernel.aot_mode.inspect

puts "== GPU.kernel and the tracer"
puts error_of { GPU.kernel(reduce: :avg) { |x| x } }
puts error_of { GPU.kernel { |x, y, z| x } }
puts error_of { GPU.kernel(dtypes: [String]) { |x| x } }
puts error_of { GPU.kernel(dtypes: [GPU::SComplex]) { |x| where(x < 1.0, x, 0) } }
puts error_of { GPU.kernel(dtypes: [GPU::SComplex]) { |x| float(x) } }
puts error_of { GPU.kernel(dtypes: [GPU::SComplex]) { |x| sin(x) } }
puts error_of { GPU.kernel(reduce: :sum) { |x| x }.call(c) }
puts error_of { GPU.kernel { |x| x > 1.0 } }
puts error_of { GPU.kernel { |x| iterate(x, 2.5) { |g, i| g } } }
puts error_of { GPU.kernel { |x| iterate(x, -1) { |g, i| g } } }
puts error_of { a.map { |x| "x" } }

puts "== GPU::Fused#call"
f = GPU.fuse { |x, y| x + y }
puts error_of { GPU::Fused.allocate.call(a, a) }
puts error_of { GPU::Fused.allocate.signature(a) }
puts error_of { f.call(a) }
puts error_of { f.call(a, a, a) }
puts error_of { f.call(a, "x") }
puts error_of { f.call(a, nil) }
puts error_of { f.call(GPU::SFloat.zeros(1, 1, 2, 2), c) }
puts error_of { f.call(a, 2**64) }
puts error_of { f.call(a, a.dup) }
puts error_of { f.call(a, GPU::SFloat[1, 2, 3]) }
puts error_of { f.call(GPU::SFloat.zeros(2, 3), GPU::SFloat.zeros(3, 2)) }
puts error_of { f.call(1, 2.0).to_a }
puts error_of { f.signature(a, nil) }
puts error_of { GPU.fuse { |x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16| x0 } }

puts "== GPU::Fused#signature_for"
puts error_of { f.signature_for(1) }
puts error_of { f.signature_for(["q", [2]], 1) }
puts error_of { f.signature_for(["ff", [2]], 1) }
puts error_of { f.signature_for(["f", []], 1) }
puts error_of { f.signature_for(["f", [1, 2, 3, 4, 5]], 1) }
puts error_of { f.signature_for(["f", 2], 1) }
puts error_of { f.signature_for(["f"], 1) }
puts error_of { f.signature_for("f", 1) }
puts error_of { f.signature_for(nil, 1) }
puts error_of { f.signature_for(["f", [-1]], 1) }
puts error_of { f.signature_for(["f", [2, 2.0]], 1) }
puts error_of { f.signature_for(["f", [4294967296]], 1) }
puts error_of { f.signature_for(["f", [65536, 65536]], 1) }
puts error_of { f.signature_for(["c", [1, 2, 3, 4]], 1) }
puts error_of { f.signature_for(["f", [2, 3]], ["f", [4, 3]]) }
puts error_of { f.signature_for(2**64, 1) }
puts f.signature_for(["f", [2, 3]], 1.5)
puts f.signature_for(["b", [256, 1]], ["w", [1, 256]])
puts f.signature_for(["c", [2, 3]], ["f", [3]])
