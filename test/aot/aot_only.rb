# The program of a build without the run-time compile (GPU_KERNEL_AOT_ONLY=1).
# test/aot/aot_only.sh runs it, with an mruby that was built with
# GPU_KERNEL_PRECOMPILE naming this file, and with no GLSL compiler in reach.
#
# First it makes kernels in the ways the build step can see. Each must come
# from the table, and give the values that are written here. Then it makes
# kernels that are not in the table. Each must raise GPU::CompileError with a
# message that says what kind of build this is, and count as a miss: first
# the kinds that the build step compiles none of (the README names them), and
# then, in each of the four modes, kernels it cannot see. It does not see a
# block that is passed on (`&unseen`), a call it cannot follow
# (`fused.send(:call, ...)`), and GLSL that the program holds itself.

$pass = 0
$fail = 0

def check(name, ok, got)
  if ok
    $pass += 1
    puts "PASS #{name}"
  else
    $fail += 1
    puts "FAIL #{name}: #{got}"
  end
end

# [kernels that came from the table, kernels that did not] in the block.
def made
  hits = GPU::Kernel.aot_hits
  misses = GPU::Kernel.aot_misses
  yield
  [GPU::Kernel.aot_hits - hits, GPU::Kernel.aot_misses - misses]
end

def plain(value)
  return value.map { |v| plain(v) } if value.is_a?(Array)
  value.respond_to?(:to_a) ? value.to_a : value
end

# The block makes `kernels` kernels, all from the table, and gives `value`.
def from_table(name, value, kernels = 1)
  got = nil
  counts = made { got = plain(yield) }
  check(name, counts == [kernels, 0] && got == value, "#{got.inspect}, [hits, misses] #{counts.inspect}")
end

# The block asks for a kernel that this build cannot give. The message has
# `kernel`, which names it, and `advice`, which says what to do.
def refused(name, kernel, advice)
  message = "nothing was raised"
  counts = made do
    begin
      yield
    rescue GPU::CompileError => e
      message = e.message
    end
  end
  parts = [kernel, "GPU_KERNEL_AOT_ONLY=1", "without the run-time GLSL compile (glslangValidator)", advice]
  check(name, counts == [0, 1] && parts.all? { |part| message.include?(part) },
        "#{message.inspect}, [hits, misses] #{counts.inspect}")
end

check("GPU::Kernel.aot_only? is true", GPU::Kernel.aot_only? == true, GPU::Kernel.aot_only?.inspect)
check("the program was built with a table", GPU::Kernel.precompiled > 0, GPU::Kernel.precompiled)

a = GPU::SFloat.new(4).seq                       # 0, 1, 2, 3
b = GPU::SFloat.ones(4)
u = GPU::UInt8.cast([1, 2, 3, 250])
image = GPU::SFloat.new(3, 3).seq
z = GPU::SComplex.cast([[3, 4], [0, -2]])
w = GPU::SComplex.cast([[1, 0], [0, 2]])

puts "== GPU.fuse"
plus = GPU.fuse { |x, y| x + y * 10 }
from_table("two arrays that are broadcast", [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]]) do
  plus.(GPU::SFloat.new(1, 3).seq, GPU::SFloat.new(2, 1).seq)
end
line = GPU.fuse { |x, y, k| x * k + y }
from_table("two arrays and a number", [1.0, 3.5, 6.0, 8.5]) { line.(a, b, 2.5) }

puts "== complex arrays"
cross = GPU.fuse { |x, y| x * y.conj / (x * y.conj).abs }
from_table("GPU.fuse: a cross-power spectrum, times 1000", [[600, 800], [-1000, 0]]) do
  cross.(z, w).to_a.map { |v| [(v[0] * 1000).round, (v[1] * 1000).round] }
end
from_table("GPU.kernel", [[6.0, -8.0], [0.0, 4.0]]) { GPU.kernel(dtypes: [GPU::SComplex]) { |c| c.conj * 2 }.call(z) }
from_table("GPU.kernel(reduce: :sum)", 5.0) do
  GPU.kernel(reduce: :sum, dtypes: [GPU::SComplex]) { |c| c.real + c.imag }.call(z)
end

puts "== neighbours"
laplacian = GPU.fuse(boundary: :wrap) { |x| x.at(-1, 0) + x.at(1, 0) + x.at(0, -1) + x.at(0, 1) - x * 4 }
from_table("GPU.fuse", [[12.0, 9.0, 6.0], [3.0, 0.0, -3.0], [-6.0, -9.0, -12.0]]) { laplacian.(image) }
from_table("GPU.kernel", [71.0, 2.0, 13.0, 27.0]) do
  GPU.kernel(boundary: :zero, cval: 7) { |x| x.at(-1) * 10 + x.at(1) }.call(a)
end
from_table("map", [1.0, -1.0, -2.0, -2.0]) { a.map(boundary: :reflect) { |x| x[index - 2] - x } }
from_table("sum", 3.0) { a.sum { |x| abs(x.at(1) - x) } }

puts "== GPU.kernel, map and map2"
from_table("one array", [1.0, 3.0, 5.0, 7.0]) { GPU.kernel { |x| x * 2 + 1 }.call(a) }
from_table("three arrays", [0.0, 2.0, 6.0, 12.0]) { GPU.kernel { |x, y, v| (x + y) * v }.call(a, b, a) }
from_table("the kernel of the call's dtypes, besides the one for float32", [1.0, 3.0, 5.0, 253.0], 2) do
  GPU.kernel { |x, y| x + y }.call(u, a)
end
from_table("map of UInt8", [11, 12, 13, 4]) { u.map { |x| x + 10 } }
from_table("map2", [3.0, 3.0, 6.0, 9.0]) { a.map2(b) { |x, y| max(x, y) * 3 } }

puts "== reductions"
from_table("sum { }", 14.0) { a.sum { |x| x * x } }
from_table("reduce: :sum of two arrays", 6.0) { GPU.kernel(reduce: :sum) { |x, y| x * y + 0 }.call(a, b) }
from_table("reduce: :min", -4.0) { GPU.kernel(reduce: :min) { |x| x * x - x * 4 }.call(a) }
from_table("reduce: :max", 1.0) { GPU.kernel(reduce: :max) { |x| x * -2 + 1 }.call(a) }
from_table("dot", 6.0) { a.dot(b) }

puts "== GLSL that is in the table"
glsl = GPU.kernel_source { |x| x * 2 + 1 }
from_table("GPU::Kernel.compile", [1.0, 3.0, 5.0, 7.0]) { GPU::Kernel.compile(glsl, 1, 0).call(a) }
from_table("GPU::RawKernel", [1.0, 3.0, 5.0, 7.0]) do
  out = GPU::SFloat.new(4)
  GPU::RawKernel.new(glsl, buffers: 2, push_constants: 4).call(a, out, groups: 1, push: [4].pack("V"))
  out
end
check("precompiled? of the GLSL is true", GPU::Kernel.precompiled?(glsl) == true, GPU::Kernel.precompiled?(glsl).inspect)

# ---- what this build cannot give ----

puts "== refused: what the build step leaves to the run-time compile"
precompile = "Precompile the kernel into the table"
refused("GPU.fuse with two outputs", "(GPU.fuse (0:e", precompile) { GPU.fuse { |x| [x * 2 + 1, uint8(x)] }.call(a) }
refused("GPU.kernel with two outputs", "(GPU.kernel, ", precompile) { GPU.kernel { |x, y| [x + y, max(x, y)] }.call(a, b) }
refused("GPU.kernel(reduce:, axis:)", "(GPU.kernel (reduce: max, axis), ", precompile) do
  GPU.kernel(reduce: :max, axis: 0) { |x| x * x }.call(image)
end
refused("sum(axis:) { }", "(GPU.kernel (reduce: sum, axis), ", precompile) { image.sum(axis: 1) { |x| x * x } }

unseen = proc { |x| x * 7 - 1 }
unseen_too = proc { |x, y| x - y * 7 }
hand_written = <<GLSL
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Buf { float v[]; };
void main() { v[0] = 1.0; }
GLSL
started_as = GPU::Kernel.aot_mode
[:auto, :warn, :strict, :off].each do |mode|
  puts "== refused, aot_mode #{mode}"
  GPU::Kernel.aot_mode = mode
  advice = mode == :off ? "Set the mode to auto, warn or strict" : precompile
  refused("GPU.kernel", "(GPU.kernel, ", advice) { GPU.kernel(&unseen) }
  refused("GPU.fuse", "(GPU.fuse (0:es), ", advice) { GPU.fuse(&unseen_too).send(:call, a, 2.0) }
  refused("map", "(GPU.kernel, ", advice) { a.map(&unseen) }
  refused("sum { }", "(GPU.kernel (reduce: sum), ", advice) { a.sum(&unseen) }
  refused("GPU::Kernel.compile", "(GPU.kernel, ", advice) { GPU::Kernel.compile(GPU.kernel_source(&unseen), 1, 0) }
  refused("GPU::RawKernel", "(a kernel, #{hand_written.bytesize} bytes", advice) { GPU::RawKernel.new(hand_written, buffers: 1) }
  # Of what the build did see, a signature and a dtype that it did not.
  refused("another signature of a fused object", "(GPU.fuse (0:ee), ", advice) { plus.send(:call, a, b) }
  refused("another dtype of a map", "(GPU.kernel, ", advice) { [GPU::Int32.cast([1, 2])].each { |v| v.map { |x| x * 2 + 1 } } }
  if mode == :off
    refused("a kernel that is in the table", "(GPU.kernel, ", advice) { GPU::Kernel.compile(glsl, 1, 0) }
  else
    from_table("a kernel that is in the table", [1.0, 3.0, 5.0, 7.0]) { GPU::Kernel.compile(glsl, 1, 0).call(a) }
  end
end
GPU::Kernel.aot_mode = started_as

puts "== after all of them"
from_table("a kernel from the table", [-2.0, 1.0, 4.0, 7.0]) { a.map { |x| x * 3 - 2 } }
from_table("a kernel that was made before", [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]], 0) do
  plus.(GPU::SFloat.new(1, 3).seq, GPU::SFloat.new(2, 1).seq)
end

puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
