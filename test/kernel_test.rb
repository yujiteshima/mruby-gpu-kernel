# mruby-gpu-kernel -- known-value tests. Needs a Vulkan device and
# glslangValidator on PATH.
# Run: mruby test/kernel_test.rb
# test/aot/run.sh tests the kernels that are compiled when the program is
# built, with an mruby that has a table of them.

$pass = 0
$fail = 0

def ok(label)
  $pass += 1
  puts "PASS #{label}"
end

def ng(label, detail)
  $fail += 1
  puts "FAIL #{label}: #{detail}"
end

def assert_ary(label, expected, actual, eps = 1e-3)
  unless actual.is_a?(Array)
    return ng(label, "expected Array, got #{actual.class}")
  end
  if expected.size != actual.size
    return ng(label, "size #{expected.size} != #{actual.size}")
  end
  expected.each_index do |i|
    if (expected[i] - actual[i]).abs > eps
      return ng(label, "index #{i}: expected #{expected[i]}, got #{actual[i]}")
    end
  end
  ok(label)
end

def assert_near(label, expected, actual, eps = 1e-3)
  if (expected - actual).abs <= eps
    ok(label)
  else
    ng(label, "expected #{expected}, got #{actual}")
  end
end

def assert_true(label, cond, detail = "false")
  cond ? ok(label) : ng(label, detail)
end

def assert_raise_with(label, klass, *fragments)
  begin
    yield
  rescue => e
    return ng(label, "expected #{klass}, got #{e.class}: #{e.message}") unless e.is_a?(klass)
    missing = fragments.reject { |f| e.message.include?(f) }
    return missing.empty? ? ok(label) : ng(label, "#{missing.inspect} not in: #{e.message}")
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

# How many dispatches the block records, and their labels.
def dispatches
  GPU.profile { yield }.dispatches.map { |d| d[:label] }
end

def assert_raise(label, klass)
  begin
    yield
  rescue => e
    return e.is_a?(klass) ? ok(label) : ng(label, "expected #{klass}, got #{e.class}: #{e.message}")
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

puts "device: #{GPU.info[:device]} (#{GPU.info[:backend]})"
puts

# ---- values ----
assert_ary("map { x * 2 + 1 }", [1.0, 3.0, 5.0, 7.0],
           GPU::SFloat[0, 1, 2, 3].map { |x| x * 2 + 1 }.to_a)
assert_ary("map agrees with the operator chain",
           (GPU::SFloat.new(64).seq * 2 + 1).to_a,
           GPU::SFloat.new(64).seq.map { |x| x * 2 + 1 }.to_a)
assert_ary("map { sqrt(x) }", [1.0, 2.0, 3.0, 4.0],
           GPU::SFloat[1, 4, 9, 16].map { |x| sqrt(x) }.to_a)
assert_ary("map { x * 2 + sin(x) }",
           [0.0, 1.0, 2.0, 3.0].map { |x| x * 2 + Math.sin(x) },
           GPU::SFloat[0, 1, 2, 3].map { |x| x * 2 + sin(x) }.to_a)
assert_ary("map { min(abs(x), 2) }", [2.0, 2.0, 1.0, 0.0],
           GPU::SFloat[-2, 2, 1, 0].map { |x| min(abs(x), 2) }.to_a)
assert_ary("map { clamp(x, -1, 1) }", [-1.0, -1.0, 0.0, 1.0, 1.0],
           GPU::SFloat[-9, -1, 0, 1, 9].map { |x| clamp(x, -1, 1) }.to_a)
assert_ary("map { -x }", [-1.0, 2.0, -3.0],
           GPU::SFloat[1, -2, 3].map { |x| -x }.to_a)
assert_ary("block that ignores x", [7.0, 7.0],
           GPU::SFloat[1, 2].map { 7 }.to_a)
assert_ary("nested calls", [3.0, 3.0, 3.0],
           GPU::SFloat[1, 2, 3].map { |x| max(min(x, 3), 3) }.to_a)
# n not a multiple of the 256-wide workgroup: exercises the tail guard.
assert_near("map over 1000 elements", 1000.0,
            GPU::SFloat.new(1000).fill(3.0).map { |x| x / 3 }.sum)

# ---- the generated shader is public surface ----
assert_true("kernel_source emits the traced expression",
            GPU.kernel_source { |x| x * 2 }.include?("b[idx] = (x * 2.0);"),
            GPU.kernel_source { |x| x * 2 })
assert_true("a kernel keeps its GLSL source",
            GPU.kernel { |x| x * 2 }.glsl.include?("#version 450"))
assert_true("identical kernels are compiled once",
            GPU.kernel { |x| x + 1 }.equal?(GPU.kernel { |x| x + 1 }),
            "got two distinct kernel objects")
assert_true("a kernel is reusable",
            GPU.kernel { |x| x + 1 }.call(GPU::SFloat[1, 2]).to_a == [2.0, 3.0])

# ---- the traced tree ----
tree = GPU::Expr.wrap(
  GPU::KernelContext.new.instance_exec(GPU::Expr.new(:var, ["x"])) { |x| x * 2 + 1 }
)
assert_true("tracing builds an expression tree", tree.inspect == "(+ (* x 2) 1)",
            tree.inspect)

# ---- errors ----
assert_raise("2 * x inside a kernel -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| 2 * x }
end
assert_raise("non-numeric inside a kernel -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| x * "nope" }
end
assert_raise("unknown function -> NoMethodError", NoMethodError) do
  GPU::SFloat[1, 2].map { |x| wobble(x) }
end
assert_raise("Kernel#call on a non-array -> TypeError", TypeError) do
  GPU.kernel { |x| x }.call([1, 2, 3])
end
assert_raise("no block -> ArgumentError", ArgumentError) do
  GPU.kernel
end

# ---- two inputs ----
assert_ary("map2 { x * y + 1 }", [11.0, 41.0, 91.0],
           GPU::SFloat[1, 2, 3].map2(GPU::SFloat[10, 20, 30]) { |x, y| x * y + 1 }.to_a)
assert_ary("kernel { |x, y| } takes two arrays (arity from the block)", [-9.0, -18.0, -27.0],
           GPU.kernel { |x, y| x - y }.call(GPU::SFloat[1, 2, 3], GPU::SFloat[10, 20, 30]).to_a)
assert_ary("kernel(arity: 2) stated explicitly", [11.0, 22.0],
           GPU.kernel(arity: 2) { |x, y| x + y }.call(GPU::SFloat[1, 2], GPU::SFloat[10, 20]).to_a)
assert_true("two-input source loads y from the second buffer",
            GPU.kernel_source { |x, y| x + y }.include?("float y = b[idx];") &&
            GPU.kernel_source { |x, y| x + y }.include?("c[idx] = (x + y);"))
assert_raise("map2 with mismatched sizes -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2, 3].map2(GPU::SFloat[1, 2]) { |x, y| x + y }
end
assert_raise("map2 with mismatched sizes -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat[1, 2, 3].map2(GPU::SFloat[1, 2]) { |x, y| x + y }
end
assert_raise("GLSL that does not compile -> GPU::CompileError", GPU::CompileError) do
  GPU::Kernel.compile("this is not GLSL", 1, 0)
end
assert_raise("and GPU::CompileError is a GPU::Error", GPU::Error) do
  GPU::Kernel.compile("this is not GLSL", 1, 0)
end
assert_raise("two-input kernel called with one array -> ArgumentError", ArgumentError) do
  GPU.kernel { |x, y| x + y }.call(GPU::SFloat[1, 2])
end
assert_raise("one-input kernel called with two arrays -> ArgumentError", ArgumentError) do
  GPU.kernel { |x| x }.call(GPU::SFloat[1, 2], GPU::SFloat[1, 2])
end

# ---- reductions: the expression and the sum in one dispatch ----
assert_near("sum { x * 2 + 1 } over 1000 elements", 1_000_000.0,
            GPU::SFloat.new(1000).seq.sum { |x| x * 2 + 1 })
assert_near("sum without a block still works", 3.0, GPU::SFloat[1, 2].sum)
# Without a block, sum hands its arguments to mruby-gpu-narray's sum, such as
# the axis: that mruby-gpu-narray#16 asks for. A stand-in for that sum, on one
# array, records what it gets, so this holds whatever narray's sum takes.
recorder = GPU::SFloat[1, 2]
def recorder.sum_without_block(*args, **kw)
  [args, kw]
end
passed = begin
  [recorder.sum(1, axis: 0), recorder.sum]
rescue ArgumentError => e
  "ArgumentError: #{e.message}"
end
assert_true("sum without a block passes its arguments on",
            passed == [[[1], {axis: 0}], [[], {}]], passed.inspect)
assert_raise_with("sum with a block and a positional arg -> ArgumentError", ArgumentError,
                  "axis: keyword") do
  GPU::SFloat[1, 2].sum(0) { |x| x }
end
assert_raise_with("sum with a block and an unknown keyword -> ArgumentError", ArgumentError,
                  "unknown keyword") do
  GPU::SFloat[1, 2].sum(keepdims: true) { |x| x }
end
assert_near("dot product", 32.0, GPU::SFloat[1, 2, 3].dot(GPU::SFloat[4, 5, 6]))
assert_near("kernel(reduce: :sum) { |x, y| } is the dot product", 32.0,
            GPU.kernel(reduce: :sum) { |x, y| x * y }.call(GPU::SFloat[1, 2, 3], GPU::SFloat[4, 5, 6]))
assert_near("reduce: :max", 5.0,
            GPU.kernel(reduce: :max) { |x| abs(x) }.call(GPU::SFloat[-5, 3, 2]))
assert_near("reduce: :min", -5.0,
            GPU.kernel(reduce: :min) { |x| x }.call(GPU::SFloat[-5, 3, 2]))
# 1000 elements = 4 workgroups, so the host really combines several partials.
assert_near("reduce: :max across workgroups", 999.0,
            GPU.kernel(reduce: :max) { |x| x }.call(GPU::SFloat.new(1000).seq))
assert_near("sum of an empty array is 0", 0.0, GPU::SFloat.new(0).sum { |x| x })
assert_true("reduce source has the shared-memory tree",
            GPU.kernel_source(reduce: :sum) { |x| x }.include?("shared float sdata[256];"))
assert_raise("unknown reduction -> ArgumentError", ArgumentError) do
  GPU.kernel(reduce: :product) { |x| x }
end

# ---- control flow: where, & | !, iterate ----
assert_ary("where(x > 0, x, 0) is relu", [0.0, 0.0, 0.0, 1.0, 2.0],
           GPU::SFloat[-2, -1, 0, 1, 2].map { |x| where(x > 0, x, 0) }.to_a)
assert_ary("select is where", [0.0, 1.0],
           GPU::SFloat[-1, 1].map { |x| select(x > 0, 1, 0) }.to_a)
assert_ary("(a) & (b)", [0.0, 1.0, 1.0, 1.0, 0.0],
           GPU::SFloat[0, 1, 2, 3, 4].map { |x| where((x >= 1) & (x <= 3), 1, 0) }.to_a)
assert_ary("(a) | (b) and !", [0.0, 1.0, 2.0, -1.0, 4.0],
           GPU::SFloat[0, 1, 2, 3, 4].map { |x| where(!(x > 2) | (x == 4), x, -1) }.to_a)
assert_ary("== and !=", [100.0, 2.0, 100.0],
           GPU::SFloat[1, 2, 3].map { |x| where(x != 2, 100, x) }.to_a)
assert_true("where becomes GLSL's ternary",
            GPU.kernel_source { |x| where(x > 0, x, 0) }.include?("((x > 0.0) ? x : 0.0)"))
assert_ary("iterate: Newton's method matches sqrt(x)",
           GPU::SFloat[1, 4, 9, 2, 100].map { |x| sqrt(x) }.to_a,
           GPU::SFloat[1, 4, 9, 2, 100].map { |x| iterate(x, 20) { |g, i| (g + x / g) * 0.5 } }.to_a)
assert_ary("iterate: i counts from 0", [0.0 + 1 + 2 + 3] * 2,
           GPU::SFloat[0, 0].map { |x| iterate(0, 4) { |acc, i| acc + i } }.to_a)
assert_ary("nested iterate", [18.0, 18.0],
           GPU::SFloat[0, 0].map { |x|
             iterate(0, 3) { |acc, i| acc + iterate(0, 4) { |acc2, j| acc2 + i * j } }
           }.to_a)
assert_ary("a loop result used twice is one loop", [16.0, 32.0],
           GPU::SFloat[1, 2].map { |x| s = iterate(x, 3) { |a2, i| a2 * 2 }; s + s }.to_a)
assert_true("iterate emits a real GLSL for loop",
            GPU.kernel_source { |x| iterate(x, 5) { |acc, i| acc * 2 } }.include?("for (int i2 = 0; i2 < 5; i2++) {"),
            GPU.kernel_source { |x| iterate(x, 5) { |acc, i| acc * 2 } })
assert_ary("a Ruby loop with a known count is unrolled", [8.0, 16.0],
           GPU::SFloat[1, 2].map { |x| y = x; 3.times { y = y * 2 }; y }.to_a)
assert_true("...and leaves no loop in the shader",
            !GPU.kernel_source { |x| y = x; 3.times { y = y * 2 }; y }.include?("for ("))
assert_true("tracing shows the loop node",
            GPU::KernelContext.new.instance_exec(GPU::Expr.new(:var, ["x"])) { |x|
              iterate(x, 2) { |acc, i| acc + 1 }
            }.inspect == "(iterate x 2 (+ acc 1))")

# ---- control-flow errors are Ruby errors, not glslang's ----
assert_raise("a condition in arithmetic -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| (x > 1) + 1 }
end
assert_raise("where with a number as the condition -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| where(x, 1, 0) }
end
assert_raise("& on numbers -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| where(x & x, 1, 0) }
end
assert_raise("iterate count must be an Integer (got Float) -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| iterate(x, 2.5) { |acc, i| acc } }
end
assert_raise("iterate count must be known at trace time (got x) -> TypeError", TypeError) do
  GPU::SFloat[1, 2].map { |x| iterate(0, x) { |acc, i| acc } }
end
assert_raise("negative iterate count -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2].map { |x| iterate(0, -1) { |acc, i| acc } }
end
assert_raise("loop variable escaping its block -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2].map { |x| leaked = nil; iterate(0, 2) { |acc, i| leaked = i; acc }; leaked }
end

# ---- GPU.fuse: whole arrays, one dispatch ----
hyp = GPU.fuse { |x, y| sqrt(x * x + y * y) }
assert_true("GPU.fuse returns a GPU::Fused", hyp.is_a?(GPU::Fused), hyp.class.inspect)
assert_true("its arity is the block's", hyp.arity == 2, hyp.arity.inspect)
assert_true("it keeps the traced expression",
            hyp.expr.inspect == "(sqrt (+ (* x x) (* y y)))", hyp.expr.inspect)
a3 = GPU::SFloat[3, 6, 5]
b3 = GPU::SFloat[4, 8, 12]
assert_ary("fuse { |x, y| } over two arrays", [5.0, 10.0, 13.0], hyp.call(a3, b3).to_a)
assert_true("the result is a GPU::SFloat of the arrays' shape",
            hyp.call(a3, b3).class == GPU::SFloat && hyp.call(a3, b3).shape == [3])
assert_ary("fuse agrees with the operator chain",
           (GPU::SFloat.new(1000).seq * 2 + 1).to_a,
           GPU.fuse { |x| x * 2 + 1 }.call(GPU::SFloat.new(1000).seq).to_a)
assert_ary("three arrays", [7.0, 16.0, 27.0],
           GPU.fuse { |x, y, z| x * y + z }.call(GPU::SFloat[1, 2, 3], GPU::SFloat[4, 5, 6],
                                                 GPU::SFloat[3, 6, 9]).to_a)
assert_ary("four arrays: the fourth is w", [10.0, 20.0],
           GPU.fuse { |x, y, z, w| x + y + z + w }.call(GPU::SFloat[1, 2], GPU::SFloat[2, 4],
                                                        GPU::SFloat[3, 6], GPU::SFloat[4, 8]).to_a)
assert_ary("arity: for a block that takes any number", [6.0, 12.0],
           GPU.fuse(arity: 3) { |*v| v[0] + v[1] + v[2] }.call(GPU::SFloat[1, 2], GPU::SFloat[2, 4],
                                                               GPU::SFloat[3, 6]).to_a)
assert_ary("where, & and iterate work as in map", [0.0, 8.0, 16.0, 0.0],
           GPU.fuse { |x| where((x > 0) & (x < 3), iterate(x, 3) { |acc, i| acc * 2 }, 0) }
             .call(GPU::SFloat[0, 1, 2, 3]).to_a)

# scalars: as arguments, and captured
axpy = GPU.fuse { |a, x, y| a * x + y }
assert_ary("a scalar argument", [10.0, 20.0, 22.0], axpy.call(2, a3, b3).to_a)
assert_ary("a Float scalar argument", [5.5, 11.0, 14.5], axpy.call(0.5, a3, b3).to_a)
assert_ary("two scalar arguments", [7.0, 13.0, 11.0], axpy.call(2, a3, 1).to_a)
assert_true("a scalar's value is a push constant: one shader for every value",
            axpy.glsl(0.5, a3, b3) == axpy.glsl(-7.5, a3, b3) &&
            axpy.glsl(0.5, a3, b3).include?("float x = pc.s0;") &&
            axpy.glsl(2, a3, b3) == axpy.glsl(-7, a3, b3) &&
            axpy.glsl(2, a3, b3).include?("int x = pc.s0;"), axpy.glsl(2, a3, b3))
assert_true("a scalar and an array in the same place are two kernels of one fused object",
            axpy.signature(0.5, a3, b3) == "0:see" && axpy.signature(a3, a3, b3) == "0:eee" &&
            axpy.signature(2, a3, b3) == "0:see:iff" &&
            axpy.signatures.sort == ["0:see", "0:see:iff", "0:ses:ifi"], axpy.signatures.inspect)
cutoff = 4.5
above = GPU.fuse { |x| where(x > cutoff, 1, 0) }
cutoff = 100
assert_ary("a captured local is read when GPU.fuse traces, not at the call",
           [0.0, 1.0, 1.0], above.call(a3).to_a)

# broadcasting in one dimension: [1] stretches
assert_ary("[3] with [1]", [5.0, 7.2111, 6.4031], hyp.call(a3, GPU::SFloat[4]).to_a)
assert_ary("[1] with [3]", [5.0, 8.5440, 12.3693], hyp.call(GPU::SFloat[3], b3).to_a)
assert_true("an array of the result's size is read by its index, a stretched one by strides",
            hyp.signature(a3, b3) == "0:ee" && hyp.signature(a3, GPU::SFloat[4]) == "1:eb" &&
            hyp.glsl(a3, GPU::SFloat[4]).include?("float x = in0[idx];") &&
            hyp.glsl(a3, GPU::SFloat[4]).include?("float y = in1[c0 * pc.st1_0];"),
            hyp.glsl(a3, GPU::SFloat[4]))
assert_true("the shader does not depend on the shapes",
            hyp.glsl(a3, b3) == hyp.glsl(GPU::SFloat.new(1000).seq, GPU::SFloat.new(1000).seq))
assert_true("an empty array gives an empty array",
            hyp.call(GPU::SFloat.new(0), GPU::SFloat.new(0)).to_a == [] &&
            hyp.call(GPU::SFloat.new(0), GPU::SFloat[1]).to_a == [])

# one dispatch, however long the expression
assert_true("the operator chain is one dispatch per operator",
            dispatches { (a3 * a3 + b3 * b3).to_a }.size == 3,
            dispatches { (a3 * a3 + b3 * b3).to_a }.inspect)
assert_true("the fused expression is one dispatch",
            dispatches { hyp.call(a3, b3).to_a } == ["fuse"],
            dispatches { hyp.call(a3, b3).to_a }.inspect)
assert_true("...with scalars and a stretched array too",
            dispatches { axpy.call(2, a3, GPU::SFloat[1]).to_a } == ["fuse"])
assert_true("a fused call joins the deferred batch",
            begin
              GPU.sync
              r = hyp.call(a3, b3)
              queued = GPU.pending
              r.to_a
              queued == 1 && GPU.pending == 0
            end)
assert_true("two fused objects with the same GLSL share one compiled kernel",
            begin
              f1 = GPU.fuse { |x| x * 3 }
              f2 = GPU.fuse { |x| x * 3 }
              f1.call(a3); f2.call(a3)
              f1.instance_variable_get(:@kernels)["0:e"].equal?(f2.instance_variable_get(:@kernels)["0:e"])
            end)

# errors
assert_raise_with("shapes that do not broadcast -> GPU::ShapeError with the shapes",
                  GPU::ShapeError, "[3]", "[2]") { hyp.call(a3, GPU::SFloat[1, 2]) }
assert_raise("GPU::ShapeError is an ArgumentError", ArgumentError) { hyp.call(a3, GPU::SFloat[1, 2]) }
assert_raise_with("a Ruby Array argument -> TypeError", TypeError, "Array", "argument 2") do
  hyp.call(a3, [1, 2, 3])
end
assert_raise("a String argument -> TypeError", TypeError) { hyp.call("x", a3) }
assert_raise("nil -> TypeError", TypeError) { hyp.call(a3, nil) }
assert_raise("a GPU::SComplex with sqrt in GPU.fuse -> TypeError", TypeError) do
  hyp.call(GPU::SFloat[1, 2, 3, 4], GPU::SFloat[1, 2, 3, 4].rfft)
end
assert_raise_with("a GPU::SComplex with mismatched shape in GPU.fuse -> GPU::ShapeError",
                  GPU::ShapeError, "[3]", "[4]") do
  hyp.call(a3, GPU::SFloat[1, 2, 3, 4].rfft)
end
assert_raise("numbers only -> ArgumentError: the result would have no shape", ArgumentError) do
  hyp.call(1, 2)
end
assert_raise("too few arguments -> ArgumentError", ArgumentError) { hyp.call(a3) }
assert_raise("too many arguments -> ArgumentError", ArgumentError) { hyp.call(a3, b3, a3) }
assert_raise("GPU.fuse without a block -> ArgumentError", ArgumentError) { GPU.fuse }
assert_raise("a block without parameters -> ArgumentError", ArgumentError) { GPU.fuse { 1 } }
assert_raise("a block of any arity without arity: -> ArgumentError", ArgumentError) do
  GPU.fuse { |*v| v[0] }
end
assert_raise_with("more than 16 arguments -> ArgumentError", ArgumentError, "16") do
  GPU.fuse(arity: 17) { |*v| v[0] }.call(a3, *([1] * 16))
end
assert_ary("16 arguments: one array and 15 numbers", [18.0, 21.0, 20.0],
           GPU.fuse(arity: 16) { |*v| v.inject { |s, x| s + x } }.call(a3, *([1] * 15)).to_a)
assert_raise("2 * x inside a fused block -> TypeError", TypeError) { GPU.fuse { |x| 2 * x } }
assert_raise("a fused kernel is not a GPU::Kernel to call -> TypeError", TypeError) do
  GPU.fuse { |x| x * 5 }.specialize("0:e").call(a3)
end

assert_raise_with("GPU.fuse(arity: 17) fails when it is created", ArgumentError, "16") do
  GPU.fuse(arity: 17) { |*v| v[0] }
end

# a traced expression belongs to the block that traced it
diff = GPU.fuse { |x, y| x - y }
assert_raise_with("another block's expression in GPU.fuse -> ArgumentError", ArgumentError, "another block") do
  GPU.fuse { |s, a, b| diff.expr * s }
end
assert_raise("another block's expression in map -> ArgumentError", ArgumentError) do
  a3.map { |x| diff.expr + x }
end
assert_raise("...also deep inside the block's own expression", ArgumentError) do
  GPU.fuse { |x| where(x > 0, iterate(x, 2) { |acc, i| acc + diff.expr }, 0) }
end
assert_ary("a Ruby method that builds the expression is the way to reuse one", [18.0, 36.0],
           begin
             minus = lambda { |p, q| p - q }
             GPU.fuse { |s, a, b| minus.call(a, b) * s }.call(2.0, GPU::SFloat[10, 20], GPU::SFloat[1, 2]).to_a
           end)

# Finding a call's kernel can run Ruby: #specialize, and the default of the
# Hash in @kernels, which a subclass may give one. That Ruby can call another
# GPU::Fused, which plans a call of its own. The call plans again after the
# lookup, so it dispatches its own arguments, and not the other call's,
# which may be gone (under GPU_CORE_GC_STRESS=1 they were, and the dispatch
# read freed memory).
class LazyFused < GPU::Fused
  def initialize(*args)
    super
    @kernels = Hash.new { |h, sig| h[sig] = specialize(sig) }
  end
end
class WarmFused < GPU::Fused
  OTHER = GPU.fuse { |x| x * 100 }
  attr_reader :warmed
  def initialize(*args)
    super
    @kernels = Hash.new do |h, sig|
      @warmed = OTHER.call(GPU::SFloat[7, 8, 9, 10]).to_a
      h[sig] = specialize(sig)
    end
  end
end
assert_ary("a GPU::Fused whose @kernels has a default", [2.0, 3.0, 4.0, 5.0],
           LazyFused.new(GPU.fuse { |x| x + 1 }.expr, 1).call(GPU::SFloat[1, 2, 3, 4]).to_a)
warm = WarmFused.new(GPU.fuse { |x| x + 1 }.expr, 1)
assert_ary("a default that calls another GPU::Fused first: the call is still its own",
           [2.0, 3.0, 4.0, 5.0], warm.call(GPU::SFloat[1, 2, 3, 4]).to_a)
assert_ary("...and so is the other one", [700.0, 800.0, 900.0, 1000.0], warm.warmed)
assert_ary("...and the next call, which finds the kernel", [2.0, 3.0, 4.0, 5.0],
           warm.call(GPU::SFloat[1, 2, 3, 4]).to_a)

# Infinity and NaN have no GLSL literal. Only storing them is checked: what
# arithmetic does with them is the device's (x + Infinity is 0.0 on Metal).
inf = Float::INFINITY
nan = 0.0 / 0.0
assert_true("a captured Float::INFINITY compiles, in map",
            a3.map { |x| where(x > 4, inf, x) }.to_a == [3.0, inf, inf] &&
            a3.map { |x| where(x > 4, -inf, x) }.to_a == [3.0, -inf, -inf],
            GPU.kernel_source { |x| where(x > 4, inf, x) })
assert_true("...and in GPU.fuse", GPU.fuse { |x| where(x > 4, inf, x) }.call(a3).to_a == [3.0, inf, inf])
assert_true("a captured NaN compiles, in map and in GPU.fuse",
            begin
              r = a3.map { |x| where(x > 4, nan, x) }.to_a
              q = GPU.fuse { |x| where(x > 4, nan, x) }.call(a3).to_a
              r[0] == 3.0 && r[1].nan? && r[2].nan? && q[0] == 3.0 && q[1].nan? && q[2].nan?
            end)

# one shape, different dtypes: each array is read as its own dtype, so the
# values are right and nothing outside the buffers is read. (A kernel that
# read every input as float32 read a UInt8 of the same shape past its end.)
f64 = GPU::SFloat.new(64).fill(1)
b64 = GPU::UInt8.new(64).fill(1)
w64 = GPU::UInt16.new(64).fill(1)
assert_true("SFloat map2 UInt8 of one shape { y } is the UInt8's values",
            begin
              r = f64.map2(b64) { |x, y| y }
              r.class == GPU::UInt8 && r.shape == [64] && r.to_a == [1] * 64
            end)
assert_true("UInt8 map2 SFloat { x + y } is an SFloat [64] of 2.0",
            begin
              r = b64.map2(f64) { |x, y| x + y }
              r.class == GPU::SFloat && r.shape == [64] && r.to_a == [2.0] * 64
            end)
assert_true("SFloat map2 UInt16 { y }",
            begin
              r = f64.map2(w64) { |x, y| y }
              r.class == GPU::UInt16 && r.to_a == [1] * 64
            end)
assert_near("SFloat.dot(UInt8) is 64", 64.0, f64.dot(b64))
assert_near("UInt8.dot(SFloat) is 64", 64.0, b64.dot(f64))
assert_true("a two-input GPU.kernel compiled for SFloat, called with an Int32",
            GPU.kernel { |x, y| x + y }.call(f64, GPU::Int32.new(64).fill(1)).to_a == [2.0] * 64)
assert_true("map over a UInt8, and sum { } over a UInt16",
            b64.map { |x| x }.to_a == [1] * 64 && w64.sum { |x| x } == 64.0)
assert_true("65,536 elements, with other arrays around the short one: only its own bytes are read",
            begin
              around = []
              4.times { around << GPU::SFloat.new(65536).fill(12345.0) }
              short = GPU::UInt8.new(65536).fill(7)
              4.times { around << GPU::SFloat.new(65536).fill(12345.0) }
              r = GPU::SFloat.new(65536).fill(0.0).map2(short) { |x, y| y }
              q = GPU::SFloat.new(65536).fill(0.0).map2(short) { |x, y| x + y }
              r.class == GPU::UInt8 && r.size == 65536 && r.to_a.uniq == [7] &&
                q.class == GPU::SFloat && q.to_a.uniq == [7.0]
            end)
assert_raise("a kernel compiled from GLSL for float32 refuses a UInt8 -> TypeError", TypeError) do
  GPU::Kernel.compile(GPU.kernel_source { |x, y| x + y }, 2, 0).call(f64, b64)
end
# On main these ran and returned garbage: a kernel counted elements as
# bytes / 4 and wrote a one-dimensional float32 result into the input's class.
assert_near("Int32.dot(Int32) is 14", 14.0, GPU::Int32[1, 2, 3].dot(GPU::Int32[1, 2, 3]))
assert_near("sum { } over a UInt8 is 10", 10.0, GPU::UInt8[1, 2, 3, 4].sum { |x| x })
assert_true("map over an Int32 is an Int32 of the values",
            begin
              r = GPU::Int32[1, 2, 3, 4].map { |x| x * 2 }
              r.class == GPU::Int32 && r.shape == [4] && r.to_a == [2, 4, 6, 8]
            end)
assert_true("map over a UInt8 of 8 elements keeps its 8 elements",
            begin
              r = GPU::UInt8[1, 2, 3, 4, 5, 6, 7, 8].map { |x| x + 1 }
              r.class == GPU::UInt8 && r.shape == [8] && r.to_a == [2, 3, 4, 5, 6, 7, 8, 9]
            end)
assert_raise_with("map2 of [1, 3] with [3, 1] -> GPU::ShapeError: broadcasting is GPU.fuse's",
                  GPU::ShapeError, "[1, 3]", "[3, 1]") do
  GPU::SFloat[[1, 2, 3]].map2(GPU::SFloat[[1], [2], [3]]) { |x, y| x + y }
end
assert_near("dot of two SFloat still works", 64.0, f64.dot(GPU::SFloat.new(64).fill(1)))
assert_raise("dot needs one shape, as in NumPy: [3] with [1, 3] -> GPU::ShapeError", GPU::ShapeError) do
  GPU::SFloat[1, 2, 3].dot(GPU::SFloat[[1, 2, 3]])
end

# ---- GPU.fuse in two dimensions ----
# A two-dimensional array reads back nested, so to_a is flattened here.
flat = lambda { |na| na.to_a.flatten }
rows = 5
cols = 7
tall = GPU::SFloat.new(rows).seq.reshape(rows, 1)        # [N, 1]
wide = GPU::SFloat.new(cols).seq.reshape(1, cols)        # [1, M]
grid = GPU::SFloat.new(rows * cols).seq.reshape(rows, cols)
plus = GPU.fuse { |x, y| x * 100 + y }

r = plus.call(tall, wide)
assert_true("[N, 1] with [1, M] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...with every pair", (0...rows * cols).map { |i| (i / cols) * 100.0 + i % cols }, flat.call(r))
r = plus.call(wide, tall)
assert_true("[1, M] with [N, 1] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...with every pair", (0...rows * cols).map { |i| (i % cols) * 100.0 + i / cols }, flat.call(r))
r = plus.call(grid, GPU::SFloat.new(cols).seq)
assert_true("[N, M] with [M] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...the row repeats", (0...rows * cols).map { |i| i * 100.0 + i % cols }, flat.call(r))
r = plus.call(GPU::SFloat.new(cols).seq, grid)
assert_ary("[M] with [N, M]", (0...rows * cols).map { |i| (i % cols) * 100.0 + i }, flat.call(r))
r = plus.call(grid, tall)
assert_ary("[N, M] with [N, 1]", (0...rows * cols).map { |i| i * 100.0 + i / cols }, flat.call(r))
r = plus.call(grid, 0.5)
assert_true("[N, M] with a scalar keeps the shape", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...and the values", (0...rows * cols).map { |i| i * 100.0 + 0.5 }, flat.call(r))
r = plus.call(grid, grid)
assert_true("[N, M] with [N, M]", r.shape == [rows, cols] && plus.signature(grid, grid) == "0:ee")
r = plus.call(GPU::SFloat.new(cols).seq, GPU::SFloat.new(cols).seq.reshape(1, cols))
assert_true("[M] with [1, M] -> [1, M], and nothing is stretched",
            r.shape == [1, cols] && plus.signature(wide, GPU::SFloat.new(cols).seq) == "0:ee",
            r.shape.inspect)
r = GPU.fuse { |x, y, z| x + y * 10 + z * 100 }.call(grid, tall, wide)
assert_ary("three shapes in one call",
           (0...rows * cols).map { |i| i + (i / cols) * 10.0 + (i % cols) * 100.0 }, flat.call(r))
cube = GPU::SFloat.new(2 * 3 * 4).seq.reshape(2, 3, 4)
r = plus.call(cube, GPU::SFloat.new(3).seq.reshape(3, 1))
assert_true("[2, 3, 4] with [3, 1] -> [2, 3, 4]", r.shape == [2, 3, 4], r.shape.inspect)
assert_ary("...the middle axis", (0...24).map { |i| i * 100.0 + (i / 4) % 3 }, flat.call(r))
assert_true("one shader for [N, 1] with [1, M], whatever N and M are",
            plus.signature(tall, wide) == "2:bb" &&
            plus.glsl(tall, wide) == plus.glsl(GPU::SFloat.new(300).seq.reshape(300, 1),
                                             GPU::SFloat.new(2).seq.reshape(1, 2)))
assert_true("broadcasting is still one dispatch",
            dispatches { plus.call(tall, wide).to_a } == ["fuse"])
assert_raise_with("[N, M] with [N] -> GPU::ShapeError with the shapes",
                  GPU::ShapeError, "[5, 7]", "[5]") { plus.call(grid, GPU::SFloat.new(rows).seq) }
assert_raise_with("[N, 1] with [M, K] -> GPU::ShapeError", GPU::ShapeError, "[5, 1]", "[7, 5]") do
  plus.call(tall, GPU::SFloat.new(rows * cols).seq.reshape(cols, rows))
end
assert_raise_with("map2 compares shapes, not sizes: [5, 7] with [7, 5] -> GPU::ShapeError",
                  GPU::ShapeError, "[5, 7]", "[7, 5]") do
  grid.map2(grid.reshape(cols, rows)) { |x, y| x + y }
end
assert_raise("...and so does a two-input GPU.kernel: [35] with [5, 7]", GPU::ShapeError) do
  GPU.kernel { |x, y| x + y }.call(GPU::SFloat.new(rows * cols).seq, grid)
end
assert_true("map keeps the shape of a two-dimensional array",
            grid.map { |x| x * 2 }.shape == [rows, cols] &&
            grid.map2(grid) { |x, y| x + y }.shape == [rows, cols])

# Example 1's low-pass mask: np.where(fx * fx + fy * fy < 0.01, 1.0, 0.0),
# with fx = fftfreq(256) as [1, 256] and fy = fftfreq(256) as [256, 1].
n = 256
fftfreq = GPU.fuse { |k, n| where(k < n / 2, k, k - n) / n }.call(GPU::SFloat.new(n).seq, n)
fx = fftfreq.reshape(1, n)
fy = fftfreq.reshape(n, 1)
lowpass = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
mask = nil
labels = dispatches { mask = lowpass.call(fx, fy); mask.to_a }
assert_true("the mask of Example 1 is built in one dispatch", labels == ["fuse"], labels.inspect)
assert_true("the mask is [256, 256]", mask.shape == [n, n], mask.shape.inspect)
freq = (0...n).map { |k| (k < n / 2 ? k : k - n) / n.to_f }
host = []
freq.each { |v| freq.each { |u| host << (u * u + v * v < 0.01 ? 1.0 : 0.0) } }
assert_ary("the mask agrees with the host, element by element", host, flat.call(mask), 0.0)
assert_near("the mask passes 2053 of 65536 frequencies", host.inject(0.0) { |s, v| s + v }, mask.sum)

# ---- integer dtypes: the result has the dtype of the block's expression ----
def assert_array(label, klass, expected, actual)
  if actual.class != klass
    ng(label, "expected a #{klass}, got #{actual.class}")
  elsif actual.to_a != expected
    ng(label, "expected #{expected.inspect}, got #{actual.to_a.inspect}")
  else
    ok(label)
  end
end

u8 = GPU::UInt8[250, 10, 3, 200, 7]
u16 = GPU::UInt16[65535, 1, 2, 3, 1000]
i32 = GPU::Int32[-7, 7, 100000, 0, -1]
f32 = GPU::SFloat[0.5, 2, 3, 4, 5]

assert_array("UInt8 map { x + 10 } is a UInt8, and wraps around", GPU::UInt8,
             [4, 20, 13, 210, 17], u8.map { |x| x + 10 })
assert_array("UInt16 map { x + 1 } wraps at 65536", GPU::UInt16,
             [0, 2, 3, 4, 1001], u16.map { |x| x + 1 })
assert_array("Int32 map { x * 3 - 1 }", GPU::Int32,
             [-22, 20, 299999, -1, -4], i32.map { |x| x * 3 - 1 })
assert_array("integer / rounds toward negative infinity, as Integer#/ does", GPU::Int32,
             [-4, 3, 50000, 0, -1], i32.map { |x| x / 2 })
assert_array("integer / 0 is 0", GPU::Int32, [0, 0, 0, 0, 0], i32.map { |x| x / (x - x) })
assert_array("-x and abs stay integers", GPU::Int32, [14, 0, 0, 0, 2], i32.map { |x| abs(x) + (-x) })
assert_array("min, max and clamp stay integers", GPU::UInt8,
             [100, 20, 20, 100, 20], u8.map { |x| clamp(max(min(x, 200), 5), 20, 100) })
assert_array("an integer array with a Float is an SFloat", GPU::SFloat,
             [125.0, 5.0, 1.5, 100.0, 3.5], u8.map { |x| x * 0.5 })
assert_array("sqrt of an integer is a float", GPU::SFloat, [0.0, 1.0, 2.0], GPU::Int32[0, 1, 4].map { |x| sqrt(x) })
assert_array("a threshold of a UInt8 image is a UInt8", GPU::UInt8,
             [255, 0, 0, 255, 0], u8.map { |x| where(x > 100, 255, 0) })
assert_array("a block of numbers alone has the array's dtype", GPU::UInt8, [7, 7, 7, 7, 7], u8.map { 7 })
assert_array("...and Integer / Integer is then an integer division", GPU::UInt8,
             [3, 3, 3, 3, 3], u8.map { |x| where(x > 0, 7, 0) / 2 })
assert_array("...where over floats it is a float division, as before", GPU::SFloat,
             [3.5, 3.5, 3.5, 3.5, 3.5], f32.map { |x| where(x > 0, 7, 0) / 2 })
assert_array("intermediate values have 32 bits: only the store wraps", GPU::UInt8,
             [130, 10, 6, 105, 8], u8.map { |x| (x + 10) / 2 })
assert_array("uint8() wraps in the middle", GPU::UInt8, [2, 10, 6, 105, 8], u8.map { |x| uint8(x + 10) / 2 })
assert_array("uint8() of a float truncates and saturates; NaN is 0", GPU::UInt8,
             [0, 255, 12, 0], GPU::SFloat[-5.5, 300.7, 12.9, 0.0 / 0.0].map { |x| uint8(x) })
assert_array("uint16() and int32() of a float", GPU::UInt16, [0, 65535, 12], GPU::SFloat[-5.5, 70000, 12.9].map { |x| uint16(x) })
assert_array("int32() saturates", GPU::Int32, [-2147483648, 2147483647, -12],
             GPU::SFloat[-1e20, 1e20, -12.9].map { |x| int32(x) })
assert_array("float() of an integer", GPU::SFloat, [125.0, 5.0, 1.5, 100.0, 3.5], u8.map { |x| float(x) / 2 })
assert_array("int32() widens a UInt8", GPU::Int32, [1000, 40, 12, 800, 28], u8.map { |x| int32(x) * 4 })
assert_array("iterate over integers", GPU::Int32, [-52, 60, 800004, 4, -4],
             i32.map { |x| iterate(x, 3) { |acc, i| acc * 2 + i } })
assert_array("a UInt8 result that is not a multiple of four elements, over several workgroups",
             GPU::UInt8, (0...1027).map { |i| (i * 3) % 256 }, GPU::UInt8.new(1027).seq.map { |x| x * 3 })
assert_array("a UInt16 result with an odd count", GPU::UInt16,
             (0...1027).map { |i| i * 100 % 65536 }, GPU::UInt16.new(1027).seq.map { |x| x * 100 })

# two inputs: mruby-gpu-narray's promotion
assert_array("UInt8 with UInt16 is a UInt16", GPU::UInt16, [249, 11, 5, 203, 1007], u8.map2(u16) { |x, y| x + y })
assert_array("UInt16 with Int32 is an Int32", GPU::Int32, [65528, 8, 100002, 3, 999], u16.map2(i32) { |x, y| x + y })
assert_array("UInt8 with SFloat is an SFloat", GPU::SFloat, [125.0, 20.0, 9.0, 800.0, 35.0], u8.map2(f32) { |x, y| x * y })
assert_array("SFloat with Int32 is an SFloat", GPU::SFloat, [-3.5, 14.0, 300000.0, 0.0, -5.0], f32.map2(i32) { |x, y| x * y })
assert_array("the condition's dtype does not count: where(float > .., uint8, uint8)", GPU::UInt8,
             [0, 10, 3, 200, 7], f32.map2(u8) { |x, y| where(x > 1, y, 0) })
assert_true("a UInt8 is read from packed words, and a threshold is written as one",
            GPU.kernel_source(dtypes: GPU::UInt8) { |x| where(x > 100, 255, 0) }
              .include?("int x = int((a[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xffu);") &&
            GPU.kernel_source(dtypes: GPU::UInt8) { |x| where(x > 100, 255, 0) }
              .include?("return ((x > 100) ? 255 : 0);"),
            GPU.kernel_source(dtypes: GPU::UInt8) { |x| where(x > 100, 255, 0) })
assert_true("an SFloat kernel is the shader it was before",
            GPU.kernel_source { |x| where(x > 100, 255, 0) }.include?("b[idx] = ((x > 100.0) ? 255.0 : 0.0);"))

# one kernel object, every dtype
twice = GPU.kernel { |x| x * 2 }
assert_array("a kernel compiled for SFloat ...", GPU::SFloat, [1.0, 4.0, 6.0, 8.0, 10.0], twice.call(f32))
assert_array("... compiles itself again for a UInt8", GPU::UInt8, [244, 20, 6, 144, 14], twice.call(u8))
assert_array("... and for an Int32", GPU::Int32, [-14, 14, 200000, 0, -2], twice.call(i32))
assert_true("each variant is compiled once",
            twice.variant(1).equal?(twice.variant(1)) && twice.variant(1).dtypes == [1] && twice.dtypes == [0])
assert_array("GPU.kernel(dtypes:) compiles for that dtype at once", GPU::UInt16,
             [65534, 0, 1, 2, 999], GPU.kernel(dtypes: GPU::UInt16) { |x| x - 1 }.call(u16))
assert_true("GPU.kernel(dtypes: [a, b]) for two inputs",
            GPU.kernel(dtypes: [GPU::UInt8, GPU::Int32]) { |x, y| x + y }.dtypes == [1, 3])
assert_raise("dtypes: with the wrong number of classes -> ArgumentError", ArgumentError) do
  GPU.kernel(dtypes: [GPU::UInt8, GPU::UInt8]) { |x| x }
end
assert_raise("dtypes: with something that is not an array class -> TypeError", TypeError) do
  GPU.kernel(dtypes: Integer) { |x| x }
end
assert_raise("a kernel compiled from GLSL has no block to compile for a UInt8 -> TypeError", TypeError) do
  GPU::Kernel.compile(GPU.kernel_source { |x| x }, 1, 0).call(u8)
end
assert_raise("an Integer outside 32 bits among integers -> RangeError", RangeError) do
  i32.map { |x| x + 3_000_000_000 }
end
assert_array("...but it is fine among floats", GPU::SFloat, [3e9], GPU::SFloat[0].map { |x| x + 3_000_000_000 })

# reductions are float32, whatever the input
assert_near("sum { } over a UInt8 is a Float", 940.0, u8.sum { |x| x * 2 })
assert_true("sum without a block is still mruby-gpu-narray's exact Integer", u8.sum == 470, u8.sum.inspect)
assert_near("reduce: :max over an Int32", 100000.0, GPU.kernel(reduce: :max) { |x| x }.call(i32))
assert_near("reduce: :min over an Int32", -7.0, GPU.kernel(reduce: :min) { |x| x }.call(i32))
assert_near("dot of two Int32", 32.0, GPU::Int32[1, 2, 3].dot(GPU::Int32[4, 5, 6]))
assert_near("dot of a UInt8 and an SFloat", 6.5, GPU::UInt8[1, 2, 3].dot(GPU::SFloat[0.5, 1.5, 1]))

# ---- the element's index ----
# (index, row and col are methods of the block's context: a local variable of
# the same name outside the block would hide them.)
assert_array("index is the position, a float among floats", GPU::SFloat,
             [0.5, 3.0, 5.0, 7.0, 9.0], f32.map { |x| x + index })
assert_array("...and an integer among integers", GPU::Int32, [-7, 8, 100002, 3, 3], i32.map { |x| x + index })
assert_array("index alone has the array's dtype", GPU::UInt16, [0, 1, 2, 3, 4], u16.map { index })
assert_array("index past one workgroup", GPU::Int32, (0...1000).to_a, GPU::Int32.new(1000).fill(0).map { index })
assert_array("index in a condition", GPU::UInt8, [250, 10, 0, 0, 0], u8.map { |x| where(index < 2, x, 0) })
assert_array("index in map2", GPU::Int32, [0, 11, 22], GPU::Int32[0, 1, 2].map2(GPU::Int32[0, 10, 20]) { |x, y| y + index })
assert_near("index in a reduction", 0.0 + 1 + 2 + 3 + 4, f32.sum { index })
assert_array("row and col of a one-dimensional array are its index and 0", GPU::Int32,
             [0, 10, 20], GPU::Int32[0, 0, 0].map { row * 10 + col })

image = GPU::SFloat.new(3, 4).fill(0)
assert_array("row and col of [3, 4]", GPU::SFloat,
             [[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]],
             image.map { |x| x + row * 10 + col })
bytes = GPU::UInt8.new(5, 7).seq
assert_array("a two-dimensional UInt8 keeps its shape and its dtype", GPU::UInt8,
             (0...5).map { |r| (0...7).map { |c| 255 - (r * 7 + c) } }, bytes.map { |x| -x + 255 })
assert_array("row and col of a UInt8 [5, 7]", GPU::UInt8,
             (0...5).map { |r| (0...7).map { |c| r * 16 + c } }, bytes.map { row * 16 + col })
assert_array("a checkerboard from row and col", GPU::UInt8,
             (0...5).map { |r| (0...7).map { |c| (r + c) % 2 == 0 ? 255 : 0 } },
             bytes.map { where((row + col) / 2 * 2 == row + col, 255, 0) })
cube = GPU::Int32.new(2, 3, 2).fill(0)
assert_array("index(d) in three dimensions", GPU::Int32,
             [[[0, 1], [10, 11], [20, 21]], [[100, 101], [110, 111], [120, 121]]],
             cube.map { index(0) * 100 + index(1) * 10 + index(2) })
assert_array("index(3) of four dimensions", GPU::Int32, [[[[0, 1, 2]], [[0, 1, 2]]]],
             GPU::Int32.new(1, 2, 1, 3).fill(0).map { index(3) })
assert_array("a dimension the array does not have is 0", GPU::Int32,
             [[0, 1], [10, 11]], GPU::Int32.new(2, 2).fill(0).map { index(0) * 10 + index(1) + index(2) * 1000 })
assert_true("one shader for every shape: the shape is push constants",
            GPU.kernel { row + col }.equal?(GPU.kernel { row + col }) &&
            GPU.kernel_source { row + col }.include?("uint c1 = (idx / pc.s1) % pc.e1;"),
            GPU.kernel_source { row + col })
assert_true("a block that does not ask for a coordinate gets no shape",
            GPU.kernel_source { |x| x + index }.include?("{ uint n; } pc;"))
assert_raise("index(4) -> ArgumentError", ArgumentError) { image.map { index(4) } }
assert_raise("index(-1) -> ArgumentError", ArgumentError) { image.map { index(-1) } }

# ---- GPU.fuse with integer dtypes and the index ----
sum2 = GPU.fuse { |x, y| x + y }
assert_array("fuse: UInt8 with an Integer is a UInt8", GPU::UInt8, [4, 20, 13, 210, 17], sum2.call(u8, 10))
assert_array("fuse: UInt8 with a Float is an SFloat", GPU::SFloat, [250.5, 10.5, 3.5, 200.5, 7.5], sum2.call(u8, 0.5))
assert_array("fuse: an Integer first", GPU::UInt8, [4, 20, 13, 210, 17], sum2.call(10, u8))
assert_array("fuse: UInt8 with UInt16", GPU::UInt16, [249, 11, 5, 203, 1007], sum2.call(u8, u16))
assert_array("fuse: Int32 with SFloat", GPU::SFloat, [-6.5, 9.0, 100003.0, 4.0, 4.0], sum2.call(i32, f32))
assert_array("fuse: UInt8 [1, 3] with UInt8 [2, 1]", GPU::UInt8, [[11, 12, 13], [21, 22, 23]],
             sum2.call(GPU::UInt8[[1, 2, 3]], GPU::UInt8[[10], [20]]))
assert_array("fuse: UInt16 [2, 3] with Int32 [3]", GPU::Int32, [[-1, 0, 1], [2, 3, 4]],
             sum2.call(GPU::UInt16[[0, 1, 2], [3, 4, 5]], GPU::Int32[-1, -1, -1]))
assert_array("fuse: a stretched UInt8 with an SFloat", GPU::SFloat, [[1.5, 2.5], [1.5, 2.5]],
             sum2.call(GPU::UInt8[1, 2], GPU::SFloat[[0.5, 0.5], [0.5, 0.5]]))
assert_true("the signature names the dtypes when one is not float32",
            sum2.signature(u8, 10) == "0:es:bi" && sum2.signature(u8, 0.5) == "0:es:bf" &&
            sum2.signature(u16, i32) == "0:ee:wi" && sum2.signature(f32, 2) == "0:es:fi" &&
            sum2.signature(f32, 2.0) == "0:es" &&
            sum2.signature(GPU::UInt8[[1, 2, 3]], GPU::UInt8[[10], [20]]) == "2:bb:bb",
            [sum2.signature(u8, 10), sum2.signature(u16, i32), sum2.signature(f32, 2)].inspect)
assert_true("among integers an Integer is an int in the shader, and its value a push constant",
            sum2.glsl(u8, 10).include?("int y = pc.s1;") && sum2.glsl(u8, 10) == sum2.glsl(u8, -3))
assert_raise("fuse: an Integer outside 32 bits among integers -> RangeError", RangeError) do
  sum2.call(i32, 3_000_000_000)
end
assert_array("fuse: uint8() gives a UInt8 from floats", GPU::UInt8, [0, 3, 4, 6, 7],
             GPU.fuse { |x, gain| uint8(x * gain) }.call(f32, 1.5))
assert_true("fuse: an integer result is one dispatch", dispatches { sum2.call(u8, u16).to_a } == ["fuse"])
# A GPU::SComplex of shape S is a float32 buffer of shape S + [2]; kernels see
# logical shape S and complex elements (vec2 in GLSL).
spectrum = GPU::SFloat[1, 2, 3, 4].rfft
assert_true("map over a GPU::SComplex keeps GPU::SComplex and logical shape",
            begin
              r = spectrum.map { |x| x * 2 }
              r.class == GPU::SComplex && r.shape == spectrum.shape && r.to_a == (spectrum * 2).to_a
            end)
assert_raise_with("map2 with SFloat of physical shape S+[2] vs SComplex of shape S -> GPU::ShapeError",
                  GPU::ShapeError, "[4, 2]", "[4]") do
  GPU::SFloat.new(*spectrum.shape, 2).fill(1).map2(spectrum) { |x, y| x + y }
end
assert_true("map2 of two GPU::SComplex produces GPU::SComplex",
            begin
              r = spectrum.map2(spectrum) { |x, y| x + y }
              r.class == GPU::SComplex && r.to_a == (spectrum + spectrum).to_a
            end)
assert_true("GPU.kernel called with a GPU::SComplex compiles complex variant",
            begin
              r = GPU.kernel { |x| x }.call(spectrum)
              r.class == GPU::SComplex && r.shape == spectrum.shape && r.to_a == spectrum.to_a
            end)
# mruby-gpu-narray's own GPU::SComplex#sum refuses before a kernel is reached.
assert_raise_with("sum { } over a GPU::SComplex -> NoMethodError, from mruby-gpu-narray",
                  NoMethodError, "GPU::SComplex") { spectrum.sum { |x| x } }
assert_raise("...and a complex-valued reduction kernel called with one -> TypeError", TypeError) do
  GPU.kernel(reduce: :sum) { |x| x }.call(spectrum)
end
assert_raise("dot with a GPU::SComplex -> TypeError", TypeError) { spectrum.dot(spectrum) }
assert_true("the parts of a GPU::SComplex are GPU::SFloat, and those a block takes",
            spectrum.magnitude.map { |x| x * 2 }.class == GPU::SFloat &&
            spectrum.real.map { |x| x * 2 }.to_a == spectrum.real.to_a.map { |v| v * 2 })
assert_raise_with("fuse: mismatched SFloat and SComplex shapes -> GPU::ShapeError",
                  GPU::ShapeError, "[5]", "[4]") do
  sum2.call(f32, GPU::SFloat[1, 2, 3, 4].rfft)
end

place = GPU.fuse { |x| x + row * 10 + col }
assert_array("fuse: row and col", GPU::SFloat,
             [[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]], place.call(image))
assert_array("fuse: row and col among integers", GPU::UInt8, [[0, 1], [10, 11]], place.call(GPU::UInt8[[0, 0], [0, 0]]))
assert_true("fuse: a block that reads a coordinate has the rank in its signature",
            place.signature(image) == "2:e" && place.signature(f32) == "1:e", place.signature(image))
assert_array("fuse: row and col are the result's, when arrays are stretched", GPU::Int32,
             [[0, 1, 2], [10, 11, 12]],
             GPU.fuse { |x, y| x + y + row * 10 + col }.call(GPU::Int32[[0, 0, 0]], GPU::Int32[[0], [0]]))
assert_array("fuse: index is the position in the result", GPU::Int32, [[0, 1, 2], [3, 4, 5]],
             GPU.fuse { |x, y| x + y + index }.call(GPU::Int32[[0, 0, 0]], GPU::Int32[[0], [0]]))
assert_array("fuse: a dimension the result does not have is 0", GPU::Int32, [0, 1, 2],
             GPU.fuse { |x| x + index(0) + index(2) * 100 }.call(GPU::Int32[0, 0, 0]))

# ---- the review of #21 ----

# Two blocks that print the same GLSL for GPU::SFloat arrays are two kernels:
# for other dtypes they print different GLSL. Each pair in both orders.
ku8 = GPU::UInt8[100, 200]
ki32 = GPU::Int32[7, -7]
[["x * 2 and float(x) * 2",
  proc { |x| x * 2 }, [GPU::UInt8, [200, 144]], proc { |x| float(x) * 2 }, [GPU::SFloat, [200.0, 400.0]], ku8],
 ["x / 2 and x / 2.0",
  proc { |x| x / 2 }, [GPU::Int32, [3, -4]], proc { |x| x / 2.0 }, [GPU::SFloat, [3.5, -3.5]], ki32],
 ["x + 3 and x + 3.0",
  proc { |x| x + 3 }, [GPU::Int32, [10, -4]], proc { |x| x + 3.0 }, [GPU::SFloat, [10.0, -4.0]], ki32],
 ["x + index and x + float(index)",
  proc { |x| x + index }, [GPU::Int32, [7, -6]], proc { |x| x + float(index) }, [GPU::SFloat, [7.0, -6.0]], ki32]
].each do |name, b1, want1, b2, want2, input|
  [[b1, want1, b2, want2], [b2, want2, b1, want1]].each_with_index do |(first, wf, second, ws), order|
    kf = GPU.kernel(&first)          # compiled for GPU::SFloat first, as in the review
    ks = GPU.kernel(&second)
    rf = kf.call(input)
    rs = ks.call(input)
    assert_true("#{name} are two kernels (order #{order + 1})",
                !kf.equal?(ks) && rf.class == wf[0] && rf.to_a == wf[1] && rs.class == ws[0] && rs.to_a == ws[1],
                "#{rf.class} #{rf.to_a.inspect}, #{rs.class} #{rs.to_a.inspect}")
  end
end
assert_array("map after a kernel with the same float32 shader", GPU::SFloat, [500.0, 1000.0],
             (GPU.kernel { |x| x * 5 }; ku8.map { |x| float(x) * 5 }))
i16 = GPU::Int32[65536]
GPU::Int32[1].dot(GPU::Int32[1])
assert_near("a reduction kernel written like dot is not dot's", 4294967296.0,
            GPU.kernel(reduce: :sum) { |x, y| float(x) * float(y) }.call(i16, i16), 1.0)
assert_near("...nor x * y after it: it wraps, as a block does", 0.0,
            GPU.kernel(reduce: :sum) { |x, y| x * y }.call(i16, i16), 0.0)
assert_true("the same block twice is still one kernel",
            GPU.kernel { |x| x * 2 + 1 }.equal?(GPU.kernel { |x| x * 2 + 1 }))
assert_true("two loops that differ only in where the round is used are two kernels",
            !GPU.kernel { |x| iterate(x, 2) { |acc, i| iterate(acc, 2) { |b, j| b + i } } }
               .equal?(GPU.kernel { |x| iterate(x, 2) { |acc, i| iterate(acc, 2) { |b, j| b + j } } }))

# Integers wrap around at 32 bits, as mruby-gpu-narray's do. (Metal takes a
# signed overflow for undefined; the shader computes in uints.)
imin = -2147483648
wa = GPU::Int32[-1, imin]
assert_array("Int32 + wraps like narray's", GPU::Int32, (wa + imin).to_a, wa.map { |x| x + imin })
assert_array("Int32 + wraps: the values", GPU::Int32, [2147483647, 0], wa.map { |x| x + imin })
assert_array("Int32 - wraps", GPU::Int32, [2147483647, 2147483646],
             GPU::Int32[imin, 2147483647].map { |x| x - 1 })
wm = GPU::Int32[imin]
[2, 256, 65536, 3, -1, 7, imin, 2147483647].each do |d|
  assert_array("Int32 minimum / #{d} is narray's", GPU::Int32, (wm / d).to_a, wm.map { |x| x / d })
end
assert_array("Int32 minimum / 2", GPU::Int32, [-1073741824], wm.map { |x| x / 2 })
assert_array("Int32 minimum / itself", GPU::Int32, [1], wm.map { |x| x / imin })
assert_array("-x of the Int32 minimum is itself", GPU::Int32, [imin, -5], GPU::Int32[imin, 5].map { |x| -x })
assert_array("(x * 2) / 2 wraps in the middle", GPU::Int32, [-1073741824],
             GPU::Int32[1073741824].map { |x| (x * 2) / 2 })
assert_array("x + 1 > x is false at the Int32 maximum", GPU::Int32, [0, 1],
             GPU::Int32[2147483647, 5].map { |x| where(x + 1 > x, 1, 0) })
assert_array("UInt16 x * x / 3 wraps at 32 bits before the division", GPU::UInt16, [23389],
             GPU::UInt16[46341].map { |x| x * x / 3 })
assert_array("fuse: a number passed at call time wraps too", GPU::Int32, [2147483647, 0],
             GPU.fuse { |x, s| x + s }.call(wa, imin))
assert_array("fuse: Int32 minimum / a number passed at call time", GPU::Int32, [-1073741824],
             GPU.fuse { |x, s| x / s }.call(wm, 2))
assert_array("map2: Int32 * wraps", GPU::Int32, [0, -2],
             GPU::Int32[65536, 2147483647].map2(GPU::Int32[65536, 2]) { |x, y| x * y })
# A division by zero inside a division: no path of floor_div divides by zero.
assert_array("x / uint16(127 / (y * 0)) is x / 0, which is 0", GPU::Int32, [0, 0, 0, 0],
             GPU::Int32[-1946184566, imin, 7, 100].map2(GPU::UInt8[229, 1, 128, 0]) { |x, y| x / uint16(GPU::Expr.wrap(127) / (y * index(1))) })
assert_array("x / (y / 3) with y = 0", GPU::Int32, [0, 0],
             GPU::Int32[imin, 9].map2(GPU::Int32[0, 0]) { |x, y| x / (y / 3) })

# A number without a dtype takes the type of what it meets; an operation on
# such numbers alone is computed in the first array's type, wherever it is.
img8 = GPU::UInt8[[10, 10, 10, 10]]
assert_array("UInt8: x * 0.5 + col / 2 divides integers", GPU::SFloat, [[5.0, 5.0, 6.0, 6.0]],
             img8.map { |x| x * 0.5 + col / 2 })
assert_array("UInt8: where(x > 0, 7, 0) / 2 + x * 0.0 is 3", GPU::SFloat, [[3.0, 3.0, 3.0, 3.0]],
             img8.map { |x| where(x > 0, 7, 0) / 2 + x * 0.0 })
assert_array("UInt8: x * 0.5 + col keeps a single number a float", GPU::SFloat, [[5.0, 6.0, 7.0, 8.0]],
             img8.map { |x| x * 0.5 + col })
assert_near("UInt8: sum { index / 2 } divides integers", 2.0, GPU::UInt8.new(4).fill(0).sum { index / 2 }, 0.0)
assert_array("UInt8: float(index / 2) divides integers", GPU::SFloat, [0.0, 0.0, 1.0, 1.0],
             GPU::UInt8.new(4).fill(0).map { |x| float(index / 2) + x })
assert_array("fuse: x * 0.5 + a / b with Integers a and b over a UInt8", GPU::SFloat, [8.0],
             GPU.fuse { |x, a, b| x * 0.5 + a / b }.call(GPU::UInt8[10], 7, 2))
assert_array("SFloat: int32((index - 7) / 2) divides floats, then truncates", GPU::Int32, [-3, -3, -2, -2],
             GPU::SFloat.new(4).fill(0).map { |x| int32((index - 7) / 2) })
assert_array("SFloat: int32(x) + index / 2 divides floats, and an integer takes it truncated",
             GPU::Int32, [5, 5, 6, 6], GPU::SFloat.new(4).fill(5).map { |x| int32(x) + index / 2 })
assert_array("SFloat: a float too large for an integer is saturated, as int32() does", GPU::Int32,
             [0, 2147483647], GPU::SFloat.new(2).fill(5).map { |x| int32(x) * 0 + index * 65536 * 65536 })
assert_array("SFloat: int32(x) + index stays an integer", GPU::Int32, [5, 6, 7, 8],
             GPU::SFloat.new(4).fill(5).map { |x| int32(x) + index })
assert_array("Int32: x + (index < 2) compares integers", GPU::Int32, [1, 1, 0, 0],
             GPU::Int32.new(4).fill(0).map { |x| x + where(index / 2 < 1, 1, 0) })

# Reductions: the block's value becomes a float, then it is summed. dot is
# float(x) * float(y), so a product of integers does not wrap.
u65 = GPU::UInt16[65535, 65535]
assert_near("UInt16 dot does not wrap at 32 bits", 8589672450.0, u65.dot(u65), 4096.0)
i65 = GPU::Int32[65536, 3]
assert_near("Int32 dot does not wrap at 32 bits", 4294967305.0, i65.dot(i65), 1024.0)
assert_near("Int32 dot is the dot with an SFloat", i65.dot(GPU::SFloat[65536, 3]), i65.dot(i65), 0.0)
assert_near("Int32 dot of small values is exact", 14.0, GPU::Int32[1, 2, 3].dot(GPU::Int32[1, 2, 3]), 0.0)
assert_near("sum { x * x } over an Int32 wraps as the block does in map", 9.0, i65.sum { |x| x * x }, 0.0)
assert_near("sum { float(x) * float(x) } does not", 4294967305.0, i65.sum { |x| float(x) * float(x) }, 1024.0)

# GPU.fuse: an Integer argument is the Integer written in the block.
sf7 = GPU::SFloat[7.0, 200.0]
assert_array("fuse: int32(x) / s with an Integer s among SFloat arrays", GPU::Int32, [3, 100],
             GPU.fuse { |x, s| int32(x) / s }.call(sf7, 2))
assert_array("fuse: ...and with a Float s", GPU::SFloat, [3.5, 100.0],
             GPU.fuse { |x, s| int32(x) / s }.call(sf7, 2.0))
assert_array("fuse: uint8(x) + s with an Integer s", GPU::UInt8, [107, 44],
             GPU.fuse { |x, s| uint8(x) + s }.call(sf7, 100))
assert_array("fuse: x / s with an Integer s among SFloat arrays is a float division", GPU::SFloat, [3.5, 100.0],
             GPU.fuse { |x, s| x / s }.call(sf7, 2))
assert_array("fuse: a / b with two Integers over an SFloat is 3.5", GPU::SFloat, [10.5, 203.5],
             GPU.fuse { |x, a, b| x + a / b }.call(sf7, 7, 2))
assert_raise_with("fuse: an Integer outside 32 bits among SFloat arrays -> RangeError", RangeError, "argument 2") do
  GPU.fuse { |x, s| x + s }.call(sf7, 2**40)
end
assert_array("fuse: ...as a Float it is fine", GPU::SFloat, [1099511627776.0, 1099511627776.0],
             GPU.fuse { |x, s| x * 0 + s }.call(sf7, (2**40).to_f))

# -(-7) must not print as GLSL's "--".
assert_array("-float(-7) compiles", GPU::SFloat, [10.0], GPU::SFloat[3.0].map { |x| -float(-7) + x })
assert_array("-int32(-5) compiles", GPU::Int32, [8], GPU::Int32[3].map { |x| -int32(-5) + x })
minus = -2.5
assert_array("minus a negative captured local compiles", GPU::SFloat, [5.5],
             GPU::SFloat[3.0].map { |x| x + (-GPU::Expr.wrap(minus)) })
assert_array("-(-x)", GPU::Int32, [3], GPU::Int32[3].map { |x| -(-x) })

# Any other Numeric is a float.
class Third < Numeric
  def to_f; 0.25; end
end
assert_array("a Numeric that is neither Integer nor Float is its to_f", GPU::SFloat, [2.0],
             GPU::SFloat[8.0].map { |x| x * Third.new })
if Object.respond_to?(:const_defined?) && Object.const_defined?(:Rational)
  assert_array("a Rational is a float", GPU::SFloat, [2.0], GPU::SFloat[8.0].map { |x| x * Rational(1, 4) })
  assert_array("a Rational with an integer array gives an SFloat", GPU::SFloat, [2.0],
               GPU::Int32[8].map { |x| x * Rational(1, 4) })
end

# ---- kernels compiled when the program was built ----
# The table itself is tested by test/aot/run.sh, with a build that has one.
# Here: what is the same with and without a table.

# GPU::Fused#signature_for is #signature's rule for arguments that are
# described instead of given. The build step relies on the two agreeing.
def described(arg)
  return arg unless arg.is_a?(GPU::NArray)
  ["fbwi"[GPU.dtype_code(arg)], arg.shape]
end

sig2 = GPU.fuse { |x, y| x + y }
sig_place = GPU.fuse { |x, y| x + y + col }
sig_calls = [
  [GPU::SFloat.new(1, 3).seq, GPU::SFloat.new(2, 1).seq],
  [GPU::SFloat.new(2, 3).seq, GPU::SFloat.new(2, 3).seq],
  [GPU::SFloat.new(2, 3).seq, GPU::SFloat.new(3).seq],
  [GPU::SFloat.new(3).seq, GPU::SFloat.new(2, 3).seq],
  [GPU::SFloat.new(1, 1).seq, GPU::SFloat.new(1).seq],
  [GPU::SFloat.new(4).seq, 0.5],
  [GPU::SFloat.new(4).seq, 2],
  [3, GPU::UInt8.cast([[1, 2], [3, 4]])],
  [GPU::UInt16.cast([1, 2, 3]), GPU::Int32.cast([[1], [2]])],
  [GPU::UInt8.new(2, 1, 3), GPU::SFloat.new(4, 1)],
]
[sig2, sig_place].each_with_index do |fused, n|
  wrong = sig_calls.reject do |args|
    fused.signature(*args) == fused.signature_for(*args.map { |a| described(a) })
  end
  assert_true("signature_for agrees with signature (#{n == 0 ? 'no index' : 'a block that reads col'})",
              wrong.empty?,
              wrong.map { |args| args.map { |a| described(a) }.inspect }.join("; "))
end
assert_true("signature_for needs no arrays",
            sig2.signature_for(["f", [1, 256]], ["f", [256, 1]]) == "2:bb" &&
            sig2.signature_for(["b", [3]], 2) == "0:es:bi" &&
            sig_place.signature_for(["f", [4, 4]], 0.5) == "2:es",
            sig2.signature_for(["f", [1, 256]], ["f", [256, 1]]))
assert_raise_with("signature_for: shapes that do not broadcast -> GPU::ShapeError, as in a call",
                  GPU::ShapeError, "[3]", "[2]") { sig2.signature_for(["f", [3]], ["f", [2]]) }
assert_raise_with("signature_for: numbers alone -> ArgumentError", ArgumentError, "at least one array") do
  sig2.signature_for(1.0, 2)
end
assert_raise_with("signature_for: an unknown dtype letter -> ArgumentError", ArgumentError, "argument 2") do
  sig2.signature_for(["f", [3]], ["x", [3]])
end
assert_raise_with("signature_for: a shape that is none -> ArgumentError", ArgumentError, "argument 1") do
  sig2.signature_for(["f", [3, -1]], 1.0)
end
assert_raise("signature_for: more dimensions than an array has -> ArgumentError", ArgumentError) do
  sig2.signature_for(["f", [1, 2, 3, 4, 5]], 1.0)
end
assert_raise("signature_for: an array given instead of described -> ArgumentError", ArgumentError) do
  sig2.signature_for(GPU::SFloat[1, 2], 1.0)
end
assert_raise_with("signature_for checks the number of arguments", ArgumentError, "2 argument(s)") do
  sig2.signature_for(["f", [3]])
end

# This is the test of a build that compiles kernels when the program runs. One
# that does not (GPU_KERNEL_AOT_ONLY=1) has its own, test/aot/aot_only.sh.
assert_true("aot_only? is false", GPU::Kernel.aot_only? == false, GPU::Kernel.aot_only?.inspect)

# The mode: what happens to a kernel that is not in the table.
aot_mode = GPU::Kernel.aot_mode
assert_true("aot_mode is one of the four modes", [:auto, :warn, :strict, :off].include?(aot_mode),
            aot_mode.inspect)
assert_true("the table's size is an Integer", GPU::Kernel.precompiled.is_a?(Integer) &&
            GPU::Kernel.precompiled >= 0, GPU::Kernel.precompiled.inspect)
assert_raise_with("aot_mode= refuses a name that is no mode", ArgumentError, ":sometimes") do
  GPU::Kernel.aot_mode = :sometimes
end
assert_true("aot_mode is unchanged by a refused value", GPU::Kernel.aot_mode == aot_mode)

# A kernel that no table can hold: the build step does not read this file.
GPU::Kernel.aot_mode = :strict
aot_misses = GPU::Kernel.aot_misses
assert_raise_with("strict: a kernel that is not in the table is not compiled",
                  GPU::CompileError, "GPU_KERNEL_AOT=strict", "GPU.kernel") do
  GPU.kernel { |x| x * 1234.5 + 6 }
end
assert_raise_with("strict: the same for GPU.fuse, and the message names the signature",
                  GPU::CompileError, "GPU.fuse (0:es)") do
  GPU.fuse { |x, y| x * 1234.5 + y }.call(GPU::SFloat[1.0], 2.0)
end
assert_true("strict: both were counted as misses", GPU::Kernel.aot_misses == aot_misses + 2,
            "#{GPU::Kernel.aot_misses} after #{aot_misses}")
GPU::Kernel.aot_mode = "off"
assert_true("aot_mode= takes a String too", GPU::Kernel.aot_mode == :off)
GPU::Kernel.aot_mode = :auto
aot_hits = GPU::Kernel.aot_hits
late = GPU.kernel { |x| x * 1234.5 + 6 }
assert_array("auto: the kernel that strict refused is compiled now", GPU::SFloat, [1240.5],
             late.call(GPU::SFloat[1.0]))
assert_true("it says that glslang made it", late.precompiled? == false &&
            GPU::Kernel.precompiled?(late.glsl) == false &&
            GPU::Kernel.aot_misses == aot_misses + 3 && GPU::Kernel.aot_hits == aot_hits,
            [late.precompiled?, GPU::Kernel.aot_misses, GPU::Kernel.aot_hits].inspect)
GPU::Kernel.aot_mode = aot_mode

# ---- float literals ----
# The core prints a Float into the GLSL (gpu_kn_float_literal), so the text,
# which is in the GLSL and in what the kernel cache is keyed by, is the same
# in both forms of the gem: the float32 nearest to the Float, with all its
# digits when it is a whole number below 1e15, and otherwise as the shortest
# decimal that reads back as it. The text depends on the float32 alone.
[
  [0.01, "0.01"], [1.0, "1.0"], [0.0, "0.0"], [-0.0, "-0.0"], [2.5, "2.5"], [255.0, "255.0"],
  [0.1, "0.1"], [0.0001, "0.0001"], [1.0e-5, "1.0e-05"], [-1.5e-7, "-1.5e-07"],
  [16777217.0, "16777216.0"], [4294967295.0, "4294967296.0"], [123456789.123, "123456792.0"],
  [1099511627776.0, "1099511627776.0"], [1.0e15, "999999986991104.0"], [1.0e16, "1.0e+16"],
  [100.0 / 3, "33.333332"], [1.0 / 3, "0.33333334"], [1.0 / 255, "0.003921569"],
  [3.5e38, "uintBitsToFloat(0x7F800000u)"], [-1.0 / 0, "uintBitsToFloat(0xFF800000u)"],
  [0.0 / 0, "uintBitsToFloat(0x7FC00000u)"], [1.0e-46, "0.0"], [2, "2.0"]
].each do |value, text|
  assert_true("the literal of #{value.inspect} is #{text}", GPU::Kernel.float_literal(value) == text,
              GPU::Kernel.float_literal(value).inspect)
end
# At a power of two the float32 values below are closer together than those
# above, and the nearest decimal of a length can miss where the one on the
# other side of the float32 reads back: the nearest of 8 digits to 2**87 is
# 1.5474250e+26, which does not read back as it, and 1.5474251e+26 does.
[[2.0**87, "1.5474251e+26"], [2.0**90, "1.2379401e+27"], [2.0**-96, "1.2621775e-29"]].each do |value, text|
  [[value, text], [-value, "-" + text]].each do |v, t|
    assert_true("the literal of #{v.inspect} is the shortest, #{t}", GPU::Kernel.float_literal(v) == t,
                GPU::Kernel.float_literal(v).inspect)
  end
end
assert_true("two Floats with one float32 have one text (16777217.0 and 16777216.0)",
            GPU::Kernel.float_literal(16777217.0) == GPU::Kernel.float_literal(16777216.0),
            [GPU::Kernel.float_literal(16777217.0), GPU::Kernel.float_literal(16777216.0)].inspect)
assert_true("...and share one cached kernel (0.1 and 0.1000000001)",
            GPU.kernel { |x| x * 0.1 }.equal?(GPU.kernel { |x| x * 0.1000000001 }),
            "got two distinct kernel objects")
assert_true("a block's GLSL has the core's literal (100.0 / 3 -> 33.333332)",
            GPU.kernel_source { |x| x + 100.0 / 3 }.include?("b[idx] = (x + 33.333332);"),
            GPU.kernel_source { |x| x + 100.0 / 3 })
assert_true("and so has the traced tree",
            GPU::KernelContext.new.instance_exec(GPU::Expr.new(:var, ["x"])) { |x| x * (1.0 / 3) }
              .inspect == "(* x 0.33333334)")
assert_array("the kernel computes with that float32", GPU::SFloat,
             GPU::SFloat[34.333332, 35.333332].to_a, GPU::SFloat[1, 2].map { |x| x + 100.0 / 3 })
assert_raise("float_literal takes a number", TypeError) { GPU::Kernel.float_literal(nil) }

# The float32 with the bits 0x15ae43fd: its shortest decimal, 7.038531e-26,
# reads back as it straight into a float32, but glslang reads a literal into a
# double and then rounds, and gets 0x15ae43fe. One more digit reads back as it
# both ways.
float_bits = lambda { |f| [f].pack("e").unpack("V")[0] }
near_middle = [0x15ae43fd].pack("V").unpack("e")[0]
assert_true("a literal reads back as its float32 through a double too (0x15ae43fd)",
            GPU::Kernel.float_literal(near_middle) == "7.0385307e-26",
            GPU::Kernel.float_literal(near_middle))
assert_true("and the kernel computes with that float32",
            float_bits.(GPU::SFloat[1].map { |x| x * 0.0 + near_middle }.to_a[0]) == 0x15ae43fd,
            "0x%08x" % float_bits.(GPU::SFloat[1].map { |x| x * 0.0 + near_middle }.to_a[0]))
# 1 + 3 * 2**-24 is halfway between two float32 values, and is rounded to the
# even one, 0x3f800002, as GPU::SFloat stores it. A kernel computes with the
# same float32.
halfway = 1.0 + 3.0 * 2.0**-24
assert_true("a Float halfway between two float32 values is the even one (1.0000002)",
            GPU::Kernel.float_literal(halfway) == "1.0000002", GPU::Kernel.float_literal(halfway))
[["map", lambda { GPU::SFloat[0].map { |x| x + halfway } }],
 ["GPU.fuse", lambda { GPU.fuse { |x| x + halfway }.(GPU::SFloat[0]) }]].each do |how, run|
  got = float_bits.(run.call.to_a[0])
  assert_true("#{how} computes with the float32 that GPU::SFloat stores for the Float",
              got == float_bits.(GPU::SFloat[halfway].to_a[0]), "0x%08x" % got)
end

# ---- GPU::RawKernel (hand-written GLSL, for trusted code only) ----
raw_scale_src = <<~GLSL
  #version 450
  layout(local_size_x = 256) in;
  layout(set = 0, binding = 0) buffer InBuf { float src[]; };
  layout(set = 0, binding = 1) buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; float scale; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= pc.n) { return; }
      dst[idx] = src[idx] * pc.scale + 1.0;
  }
GLSL

raw_scale = GPU::RawKernel.new(raw_scale_src, buffers: 2, push_constants: 8)
assert_true("GPU::RawKernel exposes glsl, buffers, push_constants, precompiled?",
            raw_scale.is_a?(GPU::RawKernel) &&
            raw_scale.glsl == raw_scale_src &&
            raw_scale.buffers == 2 &&
            raw_scale.push_constants == 8 &&
            raw_scale.precompiled? == false)

# Non-multiple of 256 workgroup size (1000 elements -> 4 workgroups).
raw_in = GPU::SFloat.new(1000).seq
raw_out = GPU::SFloat.new(1000).fill(-1.0)
GPU.sync
raw_ret = raw_scale.call(raw_in, raw_out, groups: (raw_in.size + 255) / 256,
                         push: [raw_in.size, 2.5].pack("Ve"))
assert_true("RawKernel#call returns nil and joins deferred batch",
            raw_ret.nil? && GPU.pending == 1)
assert_near("RawKernel 1D dispatch with push constants over 1000 elements (tail guard)",
            1000.0 * (999.0 * 2.5 / 2.0 + 1.0), raw_out.sum, 1.0)
assert_true("RawKernel dispatch is labeled \"raw\" in GPU.profile",
            dispatches { raw_scale.call(raw_in, raw_out, groups: 4, push: [1000, 1.0].pack("Ve")); raw_out.to_a } == ["raw"])

# GPU.raw_kernel helper, multiple inputs and multiple outputs in one dispatch.
raw_multi_src = <<~GLSL
  #version 450
  layout(local_size_x = 64) in;
  layout(set = 0, binding = 0) buffer BufA { float a[]; };
  layout(set = 0, binding = 1) buffer BufB { float b[]; };
  layout(set = 0, binding = 2) buffer BufSum { float s[]; };
  layout(set = 0, binding = 3) buffer BufDiff { float d[]; };
  layout(push_constant) uniform PC { uint n; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= pc.n) { return; }
      s[idx] = a[idx] + b[idx];
      d[idx] = a[idx] - b[idx];
  }
GLSL
raw_multi = GPU.raw_kernel(raw_multi_src, buffers: 4, push_constants: 4)
ma = GPU::SFloat[10, 20, 30, 40]
mb = GPU::SFloat[1, 2, 3, 4]
ms = GPU::SFloat.new(4).fill(0)
md = GPU::SFloat.new(4).fill(0)
raw_multi.call(ma, mb, ms, md, groups: 1, push: [4].pack("V"))
assert_ary("RawKernel multi-output sum", [11.0, 22.0, 33.0, 44.0], ms.to_a)
assert_ary("RawKernel multi-output diff", [9.0, 18.0, 27.0, 36.0], md.to_a)

# Neighbor stencil (something the tracer cannot express) with no push constants? Use push constants for n.
raw_stencil_src = <<~GLSL
  #version 450
  layout(local_size_x = 64) in;
  layout(set = 0, binding = 0) buffer InBuf { float src[]; };
  layout(set = 0, binding = 1) buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= pc.n) { return; }
      float lo = idx > 0u ? src[idx - 1u] : src[idx];
      float hi = idx + 1u < pc.n ? src[idx + 1u] : src[idx];
      dst[idx] = lo + src[idx] + hi;
  }
GLSL
raw_stencil = GPU::RawKernel.new(raw_stencil_src, buffers: 2, push_constants: 4)
st_in = GPU::SFloat[1, 2, 4, 8, 16]
st_out = GPU::SFloat.new(5).fill(0)
raw_stencil.call(st_in, st_out, groups: 1, push: [5].pack("V"))
assert_ary("RawKernel 3-tap neighbor stencil", [4.0, 7.0, 14.0, 28.0, 40.0], st_out.to_a)

# Single buffer, in-place mutation, no push constants.
raw_inplace_src = <<~GLSL
  #version 450
  layout(local_size_x = 4) in;
  layout(set = 0, binding = 0) buffer Data { int d[]; };
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      d[idx] = d[idx] * 10 + int(idx);
  }
GLSL
raw_inplace = GPU::RawKernel.new(raw_inplace_src, buffers: 1)
assert_true("RawKernel push_constants defaults to 0", raw_inplace.push_constants == 0)
ri = GPU::Int32[1, 2, 3, 4]
raw_inplace.call(ri, groups: 1)
assert_true("RawKernel single-buffer in-place Int32", ri.to_a == [10, 21, 32, 43], ri.to_a.inspect)
raw_inplace.call(ri, groups: [1], push: "")
assert_true("RawKernel accepts empty push String when push_constants is 0",
            ri.to_a == [100, 211, 322, 433], ri.to_a.inspect)

# GPU::SComplex buffer is accepted (float32 interleaved real/imag pairs).
raw_cplx_src = <<~GLSL
  #version 450
  layout(local_size_x = 4) in;
  layout(set = 0, binding = 0) buffer Buf { float v[]; };
  layout(set = 0, binding = 1) buffer Out { float o[]; };
  layout(push_constant) uniform PC { uint n; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx >= pc.n) { return; }
      float re = v[idx * 2u] * 2.0;
      float im = v[idx * 2u + 1u] * -1.0;
      v[idx * 2u] = re;
      v[idx * 2u + 1u] = im;
      o[idx * 2u] = re;
      o[idx * 2u + 1u] = im;
  }
GLSL
rc = GPU::SFloat[1, 2, 3, 4].rfft
rc_before_re = rc.real.to_a
rc_before_mag = rc.magnitude.to_a
rc_copy = GPU::SFloat.new(rc.size * 2).fill(0.0)
GPU::RawKernel.new(raw_cplx_src, buffers: 2, push_constants: 4)
  .call(rc, rc_copy, groups: 1, push: [rc.size].pack("V"))
assert_ary("RawKernel accepts GPU::SComplex (real part)",
           rc_before_re.map { |v| v * 2.0 }, rc.real.to_a)
assert_ary("RawKernel accepts GPU::SComplex (interleaved output matches scaled real/imag)",
           rc_before_re.map { |v| v * 2.0 },
           (0...rc.size).map { |i| rc_copy.to_a[i * 2] })
assert_ary("RawKernel accepts GPU::SComplex (magnitude of flipped/scaled pairs)",
           rc_before_mag.each_with_index.map { |m, i|
             re0 = rc_before_re[i]
             im0_sq = [m * m - re0 * re0, 0.0].max
             Math.sqrt(4.0 * re0 * re0 + im0_sq)
           },
           rc.magnitude.to_a)

# 2D dispatch with non-multiple-of-workgroup dimensions.
raw_2d_src = <<~GLSL
  #version 450
  layout(local_size_x = 8, local_size_y = 4) in;
  layout(set = 0, binding = 0) buffer Out { float out2d[]; };
  layout(push_constant) uniform PC { uint h; uint w; } pc;
  void main() {
      uint x = gl_GlobalInvocationID.x;
      uint y = gl_GlobalInvocationID.y;
      if (x >= pc.w || y >= pc.h) { return; }
      out2d[y * pc.w + x] = float(y * 100u + x);
  }
GLSL
h2 = 11
w2 = 13
out2d = GPU::SFloat.new(h2, w2).fill(-1.0)
GPU::RawKernel.new(raw_2d_src, buffers: 1, push_constants: 8)
  .call(out2d, groups: [(w2 + 7) / 8, (h2 + 3) / 4], push: [h2, w2].pack("VV"))
want2d = (0...h2).map { |y| (0...w2).map { |x| (y * 100 + x).to_f } }
assert_ary("RawKernel 2D dispatch over [11, 13]", want2d.flatten, out2d.to_a.flatten)

# 3D dispatch.
raw_3d_src = <<~GLSL
  #version 450
  layout(local_size_x = 2, local_size_y = 2, local_size_z = 2) in;
  layout(set = 0, binding = 0) buffer Out { int out3d[]; };
  void main() {
      uint x = gl_GlobalInvocationID.x;
      uint y = gl_GlobalInvocationID.y;
      uint z = gl_GlobalInvocationID.z;
      out3d[(z * 4u + y) * 4u + x] = int(z * 100u + y * 10u + x);
  }
GLSL
out3d = GPU::Int32.new(4, 4, 4).fill(-1)
GPU::RawKernel.new(raw_3d_src, buffers: 1).call(out3d, groups: [2, 2, 2])
want3d = (0...4).map { |z| (0...4).map { |y| (0...4).map { |x| z * 100 + y * 10 + x } } }
assert_true("RawKernel 3D dispatch over [4, 4, 4]", out3d.to_a == want3d, out3d.to_a.inspect)

# Zero in any group dimension is a validated no-op (not turned into 1 in y or z).
sentinel = GPU::Int32[7, 8, 9, 10]
GPU.sync
raw_inplace.call(sentinel, groups: 0)
raw_inplace.call(sentinel, groups: [1, 0])
raw_inplace.call(sentinel, groups: [1, 1, 0])
assert_true("RawKernel zero workgroup count queues nothing and leaves buffer intact",
            GPU.pending == 0 && sentinel.to_a == [7, 8, 9, 10],
            "pending=#{GPU.pending}, data=#{sentinel.to_a.inspect}")

# Compile errors and invalid construction arguments.
assert_raise("RawKernel invalid GLSL -> GPU::CompileError", GPU::CompileError) do
  GPU::RawKernel.new("not valid glsl", buffers: 1)
end
assert_raise("RawKernel invalid GLSL is a GPU::Error", GPU::Error) do
  GPU::RawKernel.new("#version 450\nvoid main() { bogus; }\n", buffers: 1)
end
assert_raise("RawKernel missing buffers: -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src)
end
assert_raise("RawKernel buffers: 0 -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 0)
end
assert_raise("RawKernel buffers: -1 -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: -1)
end
assert_raise("RawKernel buffers: exceeding device limit -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 100_000_000)
end
assert_raise("RawKernel buffers: Float -> TypeError", TypeError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1.5)
end
assert_raise("RawKernel push_constants: negative -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1, push_constants: -4)
end
assert_raise("RawKernel push_constants: not multiple of 4 -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1, push_constants: 6)
end
assert_raise("RawKernel push_constants: exceeding device limit -> ArgumentError", ArgumentError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1, push_constants: 1_048_576)
end
assert_raise("RawKernel push_constants: Float -> TypeError", TypeError) do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1, push_constants: 4.0)
end
assert_raise("RawKernel non-String source -> TypeError", TypeError) do
  GPU::RawKernel.new(123, buffers: 1)
end

# Invalid call arguments.
assert_raise("RawKernel#call missing groups: -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri)
end
assert_raise("RawKernel#call wrong buffer count -> ArgumentError", ArgumentError) do
  raw_scale.call(raw_in, groups: 1, push: [4, 1.0].pack("Ve"))
end
assert_raise("RawKernel#call non-GPU::NArray -> TypeError", TypeError) do
  raw_inplace.call([1, 2, 3, 4], groups: 1)
end
assert_raise("RawKernel#call groups: [] -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: [])
end
assert_raise("RawKernel#call groups: 4 elements -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: [1, 1, 1, 1])
end
assert_raise("RawKernel#call groups: negative -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: -1)
end
assert_raise("RawKernel#call groups: negative y -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: [1, -1])
end
assert_raise("RawKernel#call groups: Float -> TypeError", TypeError) do
  raw_inplace.call(ri, groups: 1.5)
end
assert_raise("RawKernel#call groups: Float element -> TypeError", TypeError) do
  raw_inplace.call(ri, groups: [1, 1.5])
end
assert_raise("RawKernel#call groups: String -> TypeError", TypeError) do
  raw_inplace.call(ri, groups: "1")
end
assert_raise("RawKernel#call groups: > UINT32_MAX -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: 2**32)
end
assert_raise("RawKernel#call push: unexpected when push_constants is 0 -> ArgumentError", ArgumentError) do
  raw_inplace.call(ri, groups: 1, push: [1].pack("V"))
end
assert_raise("RawKernel#call push: missing when push_constants > 0 -> ArgumentError", ArgumentError) do
  raw_scale.call(raw_in, raw_out, groups: 1)
end
assert_raise("RawKernel#call push: wrong byte size -> ArgumentError", ArgumentError) do
  raw_scale.call(raw_in, raw_out, groups: 1, push: [1].pack("V"))
end
assert_raise("RawKernel#call push: non-String -> TypeError", TypeError) do
  raw_scale.call(raw_in, raw_out, groups: 1, push: 123)
end
assert_raise("RawKernel.allocate.call -> TypeError", TypeError) do
  GPU::RawKernel.allocate.call(ri, groups: 1)
end

# Strict AOT mode refuses unprecompiled raw shaders.
saved_aot_mode = GPU::Kernel.aot_mode
raw_aot_misses = GPU::Kernel.aot_misses
GPU::Kernel.aot_mode = :strict
assert_raise_with("strict: unprecompiled RawKernel is refused", GPU::CompileError, "GPU_KERNEL_AOT=strict") do
  GPU::RawKernel.new(raw_inplace_src, buffers: 1)
end
assert_true("strict: RawKernel miss was counted", GPU::Kernel.aot_misses == raw_aot_misses + 1)
GPU::Kernel.aot_mode = saved_aot_mode

# GC / cleanup while a dispatch is still pending in the deferred batch.
gc_out = GPU::SFloat.new(16).fill(0.0)
gc_in = GPU::SFloat.new(16).seq
GPU.sync
(lambda do
  tmp_raw = GPU::RawKernel.new(raw_scale_src, buffers: 2, push_constants: 8)
  tmp_raw.call(gc_in, gc_out, groups: 1, push: [16, 3.0].pack("Ve"))
end).call
GC.start if Object.const_defined?(:GC)
assert_ary("RawKernel collected while dispatch is pending still executes correctly",
           (0...16).map { |i| i * 3.0 + 1.0 }, gc_out.to_a)

# Repeated create/drop triggers cleanup without error.
5.times do |k|
  src = <<~GLSL
    #version 450
    layout(local_size_x = 4) in;
    layout(set = 0, binding = 0) buffer Buf { int d[]; };
    void main() { d[gl_GlobalInvocationID.x] = #{k + 1}; }
  GLSL
  rk = GPU::RawKernel.new(src, buffers: 1)
  buf = GPU::Int32.new(4).fill(0)
  rk.call(buf, groups: 1)
  buf.to_a
end
GC.start if Object.const_defined?(:GC)
ok("RawKernel repeated compile/dispatch/GC cleanup")

# ---- three or more inputs and multiple outputs (ElementwiseKernel) ----
max_bufs = GPU::Kernel.max_storage_buffers
assert_true("GPU::Kernel.max_storage_buffers is at least Vulkan's guaranteed 4",
            max_bufs.is_a?(Integer) && max_bufs >= 4, max_bufs.inspect)

# 3, 4, and 5 inputs on GPU.kernel
k3 = GPU.kernel { |a, b, c| a * b + c }
assert_true("3-input kernel metadata",
            k3.inputs == 3 && k3.outputs == 1 && k3.dtypes == [0, 0, 0] && k3.out_dtypes == [0])
assert_true("3-input kernel uses in0/in1/in2 and result",
            k3.glsl.include?("float x = in0[idx];") &&
            k3.glsl.include?("float y = in1[idx];") &&
            k3.glsl.include?("float z = in2[idx];") &&
            k3.glsl.include?("result[idx] = ((x * y) + z);"), k3.glsl)
assert_ary("3-input GPU.kernel",
           [11.0, 22.0, 33.0, 44.0],
           k3.call(GPU::SFloat[1, 2, 3, 4], GPU::SFloat[10, 10, 10, 10], GPU::SFloat[1, 2, 3, 4]).to_a)
assert_true("3-input GPU.kernel is one dispatch",
            dispatches {
              k3.call(GPU::SFloat[1, 2], GPU::SFloat[3, 4], GPU::SFloat[5, 6]).to_a
            } == ["kernel"])

if max_bufs >= 5
  k4 = GPU.kernel { |a, b, c, d| (a + b) * (c - d) }
  assert_true("4-input kernel metadata", k4.inputs == 4 && k4.outputs == 1)
  assert_ary("4-input GPU.kernel (2D shape preserved)",
             [12.0, 32.0, 60.0, 96.0],
             k4.call(GPU::SFloat[[1, 2], [3, 4]],
                     GPU::SFloat[[2, 2], [2, 2]],
                     GPU::SFloat[[5, 10], [15, 20]],
                     GPU::SFloat[[1, 2], [3, 4]]).to_a.flatten)
  assert_true("4-input 2D output shape",
              k4.call(GPU::SFloat[[1, 2], [3, 4]], GPU::SFloat[[2, 2], [2, 2]],
                      GPU::SFloat[[5, 10], [15, 20]], GPU::SFloat[[1, 2], [3, 4]]).shape == [2, 2])
end

if max_bufs >= 6
  k5 = GPU.kernel(arity: 5) { |*v| v[0] + v[1] * 10 + v[2] * 100 + v[3] * 1000 + v[4] * 10000 }
  assert_true("5-input kernel metadata", k5.inputs == 5 && k5.outputs == 1)
  assert_ary("5-input GPU.kernel with explicit arity:",
             [54321.0, 65432.0],
             k5.call(GPU::SFloat[1, 2], GPU::SFloat[2, 3], GPU::SFloat[3, 4],
                     GPU::SFloat[4, 5], GPU::SFloat[5, 6]).to_a)
  k5_int = GPU.kernel(dtypes: [GPU::UInt8, GPU::UInt16, GPU::Int32, GPU::UInt8, GPU::Int32]) { |a, b, c, d, e|
    a + b + c + d + e
  }
  assert_array("5-input kernel with mixed integer dtypes promotes to Int32", GPU::Int32,
               [11111, -1],
               k5_int.call(GPU::UInt8[1, 1], GPU::UInt16[10, 2], GPU::Int32[100, -10],
                           GPU::UInt8[1000 % 256, 3], GPU::Int32[11000 - (1000 % 256), 3]))
  assert_near("5-input reduction (reduce: :sum)",
              15.0 * 3,
              GPU.kernel(reduce: :sum) { |a, b, c, d, e| a + b + c + d + e }
                .call(GPU::SFloat[1, 1, 1], GPU::SFloat[2, 2, 2], GPU::SFloat[3, 3, 3],
                      GPU::SFloat[4, 4, 4], GPU::SFloat[5, 5, 5]))
end

# 3-input integer variant re-compilation on the fly
assert_array("3-input GPU.kernel compiled for SFloat creates integer variant", GPU::Int32,
             [11, 22, 33],
             k3.call(GPU::UInt8[1, 2, 3], GPU::UInt16[10, 10, 10], GPU::Int32[1, 2, 3]))
assert_true("3-input integer variant is cached",
            k3.variant(1, 2, 3).equal?(k3.variant(1, 2, 3)) &&
            k3.variant(1, 2, 3).dtypes == [1, 2, 3] &&
            k3.variant(1, 2, 3).out_dtypes == [3])

# 3, 4, and 5 inputs with GPU.fuse (including broadcasting and scalars)
if max_bufs >= 5
  f4 = GPU.fuse { |a, b, c, d| a * b + c - d }
  r_f4 = f4.call(GPU::SFloat[[1, 2, 3]], GPU::SFloat[[10], [20]], 2.0, GPU::SFloat[0, 1, 2])
  assert_true("fuse 4 args (3 arrays + scalar) broadcast shape", r_f4.shape == [2, 3])
  assert_ary("fuse 4 args values", [12.0, 21.0, 30.0, 22.0, 41.0, 60.0], r_f4.to_a.flatten)
  assert_true("fuse 4 args is one dispatch",
              dispatches {
                f4.call(GPU::SFloat[[1, 2, 3]], GPU::SFloat[[10], [20]], 2.0, GPU::SFloat[0, 1, 2]).to_a
              } == ["fuse"])
end
if max_bufs >= 6
  f5 = GPU.fuse { |a, b, c, d, e| a + b + c + d + e }
  assert_ary("fuse 5 arrays broadcast",
             [11111.0, 11112.0, 11121.0, 11122.0],
             f5.call(GPU::SFloat[[1, 2]], GPU::SFloat[[10], [20]], GPU::SFloat[100],
                     GPU::SFloat[1000], GPU::SFloat[10000]).to_a.flatten)
end

# Multiple outputs: 1-element Array, 2 outputs, 3 outputs
k_one_ary = GPU.kernel { |x| [x + 1] }
one_res = k_one_ary.call(GPU::SFloat[1, 2, 3])
assert_true("block returning 1-element Array returns a 1-element Array",
            one_res.is_a?(Array) && one_res.size == 1 && one_res[0].to_a == [2.0, 3.0, 4.0])
assert_true("single output x + 1 and [x + 1] have distinct cache entries",
            !GPU.kernel { |x| x + 1 }.equal?(GPU.kernel { |x| [x + 1] }))

k_two_out = GPU.kernel { |x, y| [x + y, x - y] }
assert_true("2-input 2-output metadata",
            k_two_out.inputs == 2 && k_two_out.outputs == 2 && k_two_out.out_dtypes == [0, 0])
o_sum, o_diff = k_two_out.call(GPU::SFloat[10, 20, 30], GPU::SFloat[1, 2, 3])
assert_ary("2-output first result", [11.0, 22.0, 33.0], o_sum.to_a)
assert_ary("2-output second result", [9.0, 18.0, 27.0], o_diff.to_a)
assert_true("2-output GPU.kernel is one dispatch",
            dispatches {
              s, d = k_two_out.call(GPU::SFloat[10, 20], GPU::SFloat[1, 2])
              s.to_a; d.to_a
            } == ["kernel"])
assert_true("identical multi-output kernels share cache entry",
            GPU.kernel { |x, y| [x + y, x - y] }.equal?(k_two_out))

# map and map2 returning multiple outputs
ms, md = GPU::SFloat[1, 2, 3].map { |x| [x * 2, x * x] }
assert_ary("map multi-output [0]", [2.0, 4.0, 6.0], ms.to_a)
assert_ary("map multi-output [1]", [1.0, 4.0, 9.0], md.to_a)
m2s, m2p = GPU::SFloat[2, 3].map2(GPU::SFloat[4, 5]) { |x, y| [x + y, x * y] }
assert_ary("map2 multi-output [0]", [6.0, 8.0], m2s.to_a)
assert_ary("map2 multi-output [1]", [8.0, 15.0], m2p.to_a)

# Shared iterate loop emitted once across multiple outputs
k_shared_loop = GPU.kernel { |x|
  s = iterate(x, 3) { |acc, i| acc * 2 }
  [s + 1, s - 1]
}
assert_true("shared iterate loop emitted once across outputs",
            k_shared_loop.glsl.split("for (int ").size == 2, k_shared_loop.glsl)
lo1, lo2 = k_shared_loop.call(GPU::SFloat[1, 2])
assert_ary("shared loop output 0", [9.0, 17.0], lo1.to_a)
assert_ary("shared loop output 1", [7.0, 15.0], lo2.to_a)

# 2 distinct loops vs 1 shared loop have distinct cache keys
k_two_loops = GPU.kernel { |x|
  s1 = iterate(x, 3) { |acc, i| acc * 2 }
  s2 = iterate(x, 3) { |acc, i| acc * 2 }
  [s1 + 1, s2 - 1]
}
assert_true("shared vs duplicate loops have distinct cache keys",
            !k_shared_loop.equal?(k_two_loops))

# 3 inputs, 3 outputs (with mixed dtypes, 2D shape, index/row/col)
if max_bufs >= 6
  k3x3 = GPU.kernel { |a, b, c| [a + b, b * c, uint8(a + c)] }
  assert_true("3-input 3-output metadata", k3x3.inputs == 3 && k3x3.outputs == 3)
  r0, r1, r2 = k3x3.call(GPU::SFloat[1, 2, 3, 4, 5],
                         GPU::SFloat[10, 20, 30, 40, 50],
                         GPU::SFloat[2, 3, 4, 5, 6])
  assert_array("3x3 output 0 (SFloat)", GPU::SFloat, [11.0, 22.0, 33.0, 44.0, 55.0], r0)
  assert_array("3x3 output 1 (SFloat)", GPU::SFloat, [20.0, 60.0, 120.0, 200.0, 300.0], r1)
  assert_array("3x3 output 2 (UInt8)", GPU::UInt8, [3, 5, 7, 9, 11], r2)
  assert_true("3x3 is one dispatch",
              dispatches {
                a0, a1, a2 = k3x3.call(GPU::SFloat[1, 2], GPU::SFloat[3, 4], GPU::SFloat[5, 6])
                a0.to_a; a1.to_a; a2.to_a
              } == ["kernel"])

  # 3x3 with integer variant + row/col
  k_rc = GPU.kernel { |a, b, c| [a + row * 10, b + col, uint8(c)] }
  rc0, rc1, rc2 = k_rc.call(GPU::Int32[[1, 2], [3, 4]],
                            GPU::UInt16[[10, 10], [20, 20]],
                            GPU::SFloat[[0.5, 255.9], [-1.0, 42.1]])
  assert_array("3x3 mixed dtypes + row/col out 0 (Int32)", GPU::Int32, [[1, 2], [13, 14]], rc0)
  assert_array("3x3 mixed dtypes + row/col out 1 (UInt16)", GPU::UInt16, [[10, 11], [20, 21]], rc1)
  assert_array("3x3 mixed dtypes + row/col out 2 (UInt8)", GPU::UInt8, [[0, 255], [0, 42]], rc2)
end

# Mixed packed/unpacked outputs across word boundaries and tail elements
if max_bufs >= 5
  k_all_types = GPU.kernel { |x| [uint8(x), uint16(x * 10), int32(x * 100), x * 0.5] }
  [1, 2, 3, 4, 5, 1027].each do |len|
    src = GPU::SFloat.new(len).seq
    ou8, ou16, oi32, of32 = k_all_types.call(src)
    assert_true("mixed 4-output packing n=#{len} dtypes/sizes",
                ou8.class == GPU::UInt8 && ou16.class == GPU::UInt16 &&
                oi32.class == GPU::Int32 && of32.class == GPU::SFloat &&
                ou8.shape == [len] && ou16.shape == [len] &&
                oi32.shape == [len] && of32.shape == [len] &&
                ou8.to_a == (0...len).map { |i| [i, 255].min } &&
                ou16.to_a == (0...len).map { |i| [i * 10, 65535].min } &&
                oi32.to_a == (0...len).map { |i| i * 100 } &&
                of32.to_a == (0...len).map { |i| i * 0.5 })
  end
end

# per == 2 path (UInt16 + SFloat, no UInt8)
k_u16_f32 = GPU.kernel { |x| [uint16(x * 3), x + 0.5] }
p16, pf32 = k_u16_f32.call(GPU::SFloat.new(1027).seq)
assert_true("mixed 2-output (UInt16 + SFloat, per=2) n=1027",
            p16.class == GPU::UInt16 && pf32.class == GPU::SFloat &&
            p16.to_a == (0...1027).map { |i| i * 3 } &&
            pf32.to_a == (0...1027).map { |i| i + 0.5 })

# Empty input arrays produce empty output arrays
eo0, eo1 = k_two_out.call(GPU::SFloat.new(0), GPU::SFloat.new(0))
assert_true("multi-output kernel on empty arrays returns empty arrays",
            eo0.shape == [0] && eo1.shape == [0] && eo0.to_a == [] && eo1.to_a == [])

# Multi-output GPU.fuse with broadcasting, scalars, mixed dtypes, single dispatch
if max_bufs >= 5
  f_multi = GPU.fuse { |a, b, s| [a + b, uint8(b * s)] }
  assert_true("GPU::Fused#outputs", f_multi.outputs == 2)
  fo0, fo1 = f_multi.call(GPU::SFloat[[1, 2, 3]], GPU::SFloat[[10], [20]], 2.5)
  assert_true("fuse multi-output shapes and classes",
              fo0.class == GPU::SFloat && fo0.shape == [2, 3] &&
              fo1.class == GPU::UInt8 && fo1.shape == [2, 3])
  assert_ary("fuse multi-output [0]", [11.0, 12.0, 13.0, 21.0, 22.0, 23.0], fo0.to_a.flatten)
  assert_true("fuse multi-output [1]", fo1.to_a == [[25, 25, 25], [50, 50, 50]], fo1.to_a.inspect)
  assert_true("fuse multi-output is one dispatch",
              dispatches {
                a0, a1 = f_multi.call(GPU::SFloat[[1, 2]], GPU::SFloat[[3], [4]], 2.0)
                a0.to_a; a1.to_a
              } == ["fuse"])
  fo_u8_0, fo_f_1 = GPU.fuse { |a, b| [a, b] }.call(GPU::UInt8[1, 2, 3], GPU::SFloat[[10], [20]])
  assert_true("fuse multi-output with packed broadcast input",
              fo_u8_0.class == GPU::UInt8 && fo_u8_0.to_a == [[1, 2, 3], [1, 2, 3]] &&
              fo_f_1.class == GPU::SFloat && fo_f_1.to_a == [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
end

# Re-entrancy: variant calling another kernel, and WarmFused with multiple outputs
class ReentrantKernel < GPU::Kernel
  OTHER = GPU.kernel { |x| x * 100 }
  attr_reader :side
  def variant(*codes)
    @side = OTHER.call(GPU::SFloat[1, 2, 3]).to_a
    super
  end
end
rk_multi = GPU.kernel { |a, b, c| [a + b, b + c] }
rk_sub = ReentrantKernel.compile_ex(rk_multi.glsl, [0, 0, 0], [0, 0], 0, 0)
rk_sub.instance_variable_set(:@inputs, 3)
rk_sub.instance_variable_set(:@tree, rk_multi.instance_variable_get(:@tree))
rk_sub.instance_variable_set(:@multi_output, true)
ro0, ro1 = rk_sub.call(GPU::Int32[1, 2], GPU::Int32[10, 20], GPU::Int32[100, 200])
assert_true("re-entrant #variant on 3-in 2-out kernel preserves inputs and outputs",
            ro0.class == GPU::Int32 && ro0.to_a == [11, 22] &&
            ro1.class == GPU::Int32 && ro1.to_a == [110, 220] &&
            rk_sub.side == [100.0, 200.0, 300.0])

warm_multi = WarmFused.new(GPU.fuse { |x, y| [x + y, x - y] }.expr, 2)
wm0, wm1 = warm_multi.call(GPU::SFloat[10, 20], GPU::SFloat[1, 2])
assert_true("multi-output WarmFused preserves call across re-entrant default hash",
            wm0.to_a == [11.0, 22.0] && wm1.to_a == [9.0, 18.0] &&
            warm_multi.warmed == [700.0, 800.0, 900.0, 1000.0])

# Error cases for multi-input / multi-output
assert_raise_with("3-input shape mismatch -> GPU::ShapeError", GPU::ShapeError, "[3]", "[2]") do
  k3.call(GPU::SFloat[1, 2, 3], GPU::SFloat[1, 2, 3], GPU::SFloat[1, 2])
end
assert_raise("3-input wrong arg count -> ArgumentError", ArgumentError) do
  k3.call(GPU::SFloat[1, 2], GPU::SFloat[1, 2])
end
assert_raise("3-input dtypes: wrong count -> ArgumentError", ArgumentError) do
  GPU.kernel(dtypes: [GPU::UInt8, GPU::UInt8]) { |a, b, c| a + b + c }
end
assert_raise("empty output array in GPU.kernel -> ArgumentError", ArgumentError) do
  GPU.kernel { |x| [] }
end
assert_raise("empty output array in GPU.kernel_source -> ArgumentError", ArgumentError) do
  GPU.kernel_source { |x| [] }
end
assert_raise("empty output array in GPU.fuse -> ArgumentError", ArgumentError) do
  GPU.fuse { |x| [] }
end
assert_raise("empty output array in map -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2].map { |x| [] }
end
assert_raise("reduce: with multiple outputs -> ArgumentError", ArgumentError) do
  GPU.kernel(reduce: :sum) { |x| [x, x] }
end
assert_raise("sum with block returning Array -> ArgumentError", ArgumentError) do
  GPU::SFloat[1, 2].sum { |x| [x, x] }
end
assert_raise("condition inside output array -> TypeError", TypeError) do
  GPU.kernel { |x, y| [x + y, x > y] }
end
assert_raise("nested array inside output array -> TypeError", TypeError) do
  GPU.kernel { |x, y| [x + y, [x - y]] }
end
assert_raise("non-numeric inside output array -> TypeError", TypeError) do
  GPU.kernel { |x| [x, "nope"] }
end
assert_raise_with("another block's expr inside output array -> ArgumentError", ArgumentError, "another block") do
  GPU.kernel { |x, y| [x + y, diff.expr] }
end
assert_true("SComplex as 3rd input in 3-input GPU.kernel promotes to GPU::SComplex",
            begin
              r = k3.call(GPU::SFloat[1, 2, 3, 4], GPU::SFloat[1, 2, 3, 4], spectrum)
              r.class == GPU::SComplex && r.shape == [4] &&
                r.to_a == (GPU::SFloat[1, 2, 3, 4] * GPU::SFloat[1, 2, 3, 4] + spectrum).to_a
            end)
assert_raise("arity: 0 -> ArgumentError", ArgumentError) do
  GPU.kernel(arity: 0) { 1 }
end
assert_raise("arity: -1 -> ArgumentError", ArgumentError) do
  GPU.kernel(arity: -1) { 1 }
end

# Exceeding max_storage_buffers raises a clear ArgumentError
if max_bufs <= 256
  assert_raise_with("GPU.kernel inputs + output > max_storage_buffers -> ArgumentError",
                    ArgumentError, "storage buffers") do
    GPU.kernel(arity: max_bufs) { |*v| v[0] }
  end
  assert_raise_with("GPU.kernel input + outputs > max_storage_buffers -> ArgumentError",
                    ArgumentError, "storage buffers") do
    GPU.kernel { |x| Array.new(max_bufs) { x } }
  end
  assert_raise_with("GPU.fuse arrays + outputs > max_storage_buffers -> ArgumentError",
                    ArgumentError, "storage buffers") do
    GPU.fuse { |x| Array.new(max_bufs) { x } }.call(GPU::SFloat[1, 2])
  end
else
  # On software drivers (e.g. lavapipe) reporting huge limits, test the check directly
  # with compile_ex when feasible without allocating gigabytes.
  puts "INFO skipping live max_storage_buffers=#{max_bufs} exhaustion test (>256)"
end

# GC / cleanup while multi-output dispatches are still pending
GPU.sync
gc_outs = nil
(lambda do
  tmp_k = GPU.kernel { |a, b, c| [a + b + c, a * b * c, uint8(a + c)] }
  tmp_a = GPU::SFloat.new(16).seq
  tmp_b = GPU::SFloat.new(16).fill(2.0)
  tmp_c = GPU::SFloat.new(16).fill(3.0)
  gc_outs = tmp_k.call(tmp_a, tmp_b, tmp_c)
end).call
GC.start if Object.const_defined?(:GC)
assert_true("multi-output kernel & inputs collected while dispatch is pending",
            gc_outs[0].to_a == (0...16).map { |i| i + 5.0 } &&
            gc_outs[1].to_a == (0...16).map { |i| i * 6.0 } &&
            gc_outs[2].to_a == (0...16).map { |i| i + 3 })

GPU.sync
gc_fouts = nil
(lambda do
  tmp_f = GPU.fuse { |a, b, s| [a + b, b * s] }
  gc_fouts = tmp_f.call(GPU::SFloat[[1, 2]], GPU::SFloat[[10], [20]], 3.0)
end).call
GC.start if Object.const_defined?(:GC)
assert_true("multi-output GPU.fuse collected while dispatch is pending",
            gc_fouts[0].to_a == [[11.0, 12.0], [21.0, 22.0]] &&
            gc_fouts[1].to_a == [[30.0, 30.0], [60.0, 60.0]])

# ---- reductions along an axis (like cupy.ReductionKernel's axis) ----
m23 = GPU::SFloat[[3, 1, 4], [1, 5, 9]]
assert_ary("2-D sum(axis: 0) { |x| x }", [4.0, 6.0, 13.0], m23.sum(axis: 0) { |x| x }.to_a)
assert_true("2-D sum(axis: 0) shape and class",
            m23.sum(axis: 0) { |x| x }.class == GPU::SFloat &&
            m23.sum(axis: 0) { |x| x }.shape == [3])
assert_ary("2-D sum(axis: 1) { |x| x * 2 }", [16.0, 30.0], m23.sum(axis: 1) { |x| x * 2 }.to_a)
assert_true("2-D sum(axis: 1) shape", m23.sum(axis: 1) { |x| x * 2 }.shape == [2])
assert_ary("2-D sum(axis: -1) wraps to axis 1", [8.0, 15.0], m23.sum(axis: -1) { |x| x }.to_a)
assert_ary("2-D sum(axis: -2) wraps to axis 0", [4.0, 6.0, 13.0], m23.sum(axis: -2) { |x| x }.to_a)
assert_near("2-D sum(axis: nil) reduces the whole array", 23.0, m23.sum(axis: nil) { |x| x })
assert_true("2-D sum(axis: 0) { ... } is a single dispatch",
            dispatches { m23.sum(axis: 0) { |x| x * x }.to_a } == ["kernel"])

# 1-D with axis: 0 or -1 returns a scalar Float (matching NumPy / narray#39).
v1d = GPU::SFloat.new(1000).seq
r1d_0 = v1d.sum(axis: 0) { |x| x * 2 + 1 }
r1d_m1 = v1d.sum(axis: -1) { |x| x * 2 + 1 }
assert_true("1-D sum(axis: 0) returns Float", r1d_0.is_a?(Float) && (r1d_0 - 1_000_000.0).abs < 1.0)
assert_true("1-D sum(axis: -1) returns Float", r1d_m1.is_a?(Float) && (r1d_m1 - 1_000_000.0).abs < 1.0)
assert_near("1-D sum(axis: 0) on empty array is 0.0", 0.0, GPU::SFloat.new(0).sum(axis: 0) { |x| x })

# GPU.kernel(reduce:, axis:) for :sum, :min, :max, metadata, caching, reuse across ranks
k_ax0 = GPU.kernel(reduce: :sum, axis: 0) { |x| x * x }
assert_true("GPU.kernel(reduce: :sum, axis: 0) metadata",
            k_ax0.reduce == :sum && k_ax0.axis == 0 && k_ax0.inputs == 1 &&
            k_ax0.outputs == 1 && k_ax0.out_dtypes == [0])
assert_true("axis kernel GLSL is readable and has no shared memory",
            k_ax0.glsl.include?("// generated by GPU.kernel (reduce: sum, axis)") &&
            !k_ax0.glsl.include?("shared float sdata"))
assert_true("axis: nil kernel has axis == nil",
            GPU.kernel(reduce: :sum) { |x| x * x }.axis.nil? &&
            GPU.kernel { |x| x * x }.axis.nil?)
assert_true("axis kernel cache separates nil, 0, and 1 and shares identical ones",
            k_ax0.equal?(GPU.kernel(reduce: :sum, axis: 0) { |x| x * x }) &&
            !k_ax0.equal?(GPU.kernel(reduce: :sum, axis: 1) { |x| x * x }) &&
            !k_ax0.equal?(GPU.kernel(reduce: :sum) { |x| x * x }))
assert_ary("GPU.kernel(reduce: :sum, axis: 0) on 2-D", [10.0, 26.0, 97.0], k_ax0.call(m23).to_a)
assert_near("GPU.kernel(reduce: :sum, axis: 0) on 1-D returns scalar Float",
            14.0, k_ax0.call(GPU::SFloat[1, 2, 3]))
assert_true("GPU.kernel(reduce: :max, axis: -1) metadata and value",
            begin
              kmax = GPU.kernel(reduce: :max, axis: -1) { |x| x }
              r = kmax.call(GPU::SFloat[[-3, 1, 4], [1, -5, 9]])
              kmax.axis == -1 && r.class == GPU::SFloat && r.shape == [2] && r.to_a == [4.0, 9.0]
            end)
assert_ary("GPU.kernel(reduce: :min, axis: 0)",
           [-3.0, -5.0, 4.0],
           GPU.kernel(reduce: :min, axis: 0) { |x| x }.call(GPU::SFloat[[-3, 1, 4], [1, -5, 9]]).to_a)
assert_ary("GPU.kernel(reduce: :max, axis: 1) with abs()",
           [4.0, 9.0],
           GPU.kernel(reduce: :max, axis: 1) { |x| abs(x) }.call(GPU::SFloat[[-3, 1, -4], [1, -5, -9]]).to_a)
assert_true("GPU.kernel_source(reduce:, axis:) emits axis shader",
            GPU.kernel_source(reduce: :min, axis: 1) { |x| x }.include?("reduce: min, axis"))

# 3-D and 4-D arrays, non-power-of-two extents, extent == 1 along reduced axis
t3 = GPU::SFloat.new(2 * 3 * 5).seq.reshape(2, 3, 5)
want3_0 = (0...3).map { |j| (0...5).map { |k| (0...2).inject(0.0) { |s, i| s + (i * 15 + j * 5 + k) } } }
want3_1 = (0...2).map { |i| (0...5).map { |k| (0...3).inject(0.0) { |s, j| s + (i * 15 + j * 5 + k) } } }
want3_2 = (0...2).map { |i| (0...3).map { |j| (0...5).inject(0.0) { |s, k| s + (i * 15 + j * 5 + k) } } }
r3_0 = t3.sum(axis: 0) { |x| x }
r3_1 = t3.sum(axis: 1) { |x| x }
r3_2 = t3.sum(axis: -1) { |x| x }
assert_true("3-D sum(axis: 0) shape and values", r3_0.shape == [3, 5] && r3_0.to_a == want3_0)
assert_true("3-D sum(axis: 1) shape and values", r3_1.shape == [2, 5] && r3_1.to_a == want3_1)
assert_true("3-D sum(axis: -1) shape and values", r3_2.shape == [2, 3] && r3_2.to_a == want3_2)
assert_true("3-D max(axis: 1)",
            GPU.kernel(reduce: :max, axis: 1) { |x| x }.call(t3).to_a ==
            (0...2).map { |i| (0...5).map { |k| (i * 15 + 2 * 5 + k).to_f } })

t4 = GPU::SFloat.new(2 * 3 * 2 * 4).seq.reshape(2, 3, 2, 4)
r4_2 = t4.sum(axis: 2) { |x| x }
want4_2 = (0...2).map { |a| (0...3).map { |b| (0...4).map { |d| ((a * 24 + b * 8 + d) + (a * 24 + b * 8 + 4 + d)).to_f } } }
assert_true("4-D sum(axis: 2) shape and values", r4_2.shape == [2, 3, 4] && r4_2.to_a == want4_2)

# Single-element reduced axis (extent == 1)
assert_true("extent == 1 along axis 0 ([1, 3] -> [3])",
            begin
              r = GPU::SFloat[[5, 6, 7]].sum(axis: 0) { |x| x * 2 }
              r.shape == [3] && r.to_a == [10.0, 12.0, 14.0]
            end)
assert_true("extent == 1 along axis 1 ([3, 1] -> [3])",
            begin
              r = GPU::SFloat[[5], [6], [7]].sum(axis: 1) { |x| x * 2 }
              r.shape == [3] && r.to_a == [10.0, 12.0, 14.0]
            end)
assert_true("[1, 1] along axis 0 and 1 -> [1]",
            begin
              a11 = GPU::SFloat[[42]]
              r0 = a11.sum(axis: 0) { |x| x }
              r1 = a11.sum(axis: 1) { |x| x }
              r0.shape == [1] && r0.to_a == [42.0] && r1.shape == [1] && r1.to_a == [42.0]
            end)

# Non-power-of-two large axis (> 256 elements) and > 256 outputs.
# Sums reach ~2.7e7 (> 2**24), so check relative float32 accuracy (1e-5).
big_np2 = GPU::SFloat.new(300 * 301).seq.reshape(300, 301)
want_big_1 = (0...300).map { |r| r * 301 * 301.0 + 301 * 300 / 2.0 }
got_big_1 = big_np2.sum(axis: 1) { |x| x }
got_big_1_a = got_big_1.to_a
assert_true("non-power-of-two [300, 301] sum(axis: 1) shape", got_big_1.shape == [300])
bad_big = want_big_1.each_index.find { |i| (want_big_1[i] - got_big_1_a[i]).abs > want_big_1[i] * 1e-5 }
assert_true("non-power-of-two [300, 301] sum(axis: 1) values",
            bad_big.nil?,
            bad_big ? "index #{bad_big}: expected #{want_big_1[bad_big]}, got #{got_big_1_a[bad_big]}" : "")

# Coordinates (row, col, index(d)) and iterate inside axis reduction
assert_ary("axis reduction using row and col",
           [3.0, 33.0],
           GPU::SFloat.new(2, 3).fill(1).sum(axis: 1) { |x| x * (row * 10 + col) }.to_a)
assert_ary("axis reduction using iterate",
           [1.0 * 4 + 2.0 * 4, 3.0 * 4 + 4.0 * 4],
           GPU::SFloat[[1, 2], [3, 4]].sum(axis: 1) { |x| iterate(x, 2) { |acc, i| acc * 2 } }.to_a)

# Integer dtypes (UInt8, UInt16, Int32) and dynamic #variant on axis kernels
u8_2d = GPU::UInt8[[1, 2, 3], [4, 5, 6]]
u16_2d = GPU::UInt16[[10, 20, 30], [40, 50, 60]]
i32_2d = GPU::Int32[[-3, 2, 65536], [5, -10, 1]]
assert_array("UInt8 sum(axis: 0) returns GPU::SFloat", GPU::SFloat, [5.0, 7.0, 9.0],
             u8_2d.sum(axis: 0) { |x| x })
assert_array("UInt8 sum(axis: 1) over non-aligned tail", GPU::SFloat, [6.0, 15.0],
             u8_2d.sum(axis: 1) { |x| x })
assert_array("UInt16 sum(axis: 1)", GPU::SFloat, [60.0, 150.0],
             u16_2d.sum(axis: 1) { |x| x })
assert_array("Int32 sum(axis: 0) wraps in block before float sum", GPU::SFloat, [34.0, 104.0, 1.0],
             i32_2d.sum(axis: 0) { |x| x * x })
assert_near("Int32 sum(axis: 0) with float() does not wrap", 4294967297.0,
            i32_2d.sum(axis: 0) { |x| float(x) * float(x) }.to_a[2], 1024.0)
assert_array("SFloat axis kernel called on UInt8 creates axis variant", GPU::SFloat, [5.0, 7.0, 9.0],
             GPU.kernel(reduce: :sum, axis: 0) { |x| x }.call(u8_2d))
assert_true("axis kernel variant preserves axis and is cached",
            begin
              ka = GPU.kernel(reduce: :sum, axis: 0) { |x| x }
              v = ka.variant(1)
              v.equal?(ka.variant(1)) && v.axis == 0 && v.dtypes == [1]
            end)
assert_near("SFloat axis kernel called on 1-D UInt8 returns scalar Float", 21.0,
            GPU.kernel(reduce: :sum, axis: 0) { |x| x }.call(GPU::UInt8[1, 2, 3, 4, 5, 6]))
assert_array("UInt8 packed non-multiple-of-4 [5, 7] sum(axis: 1)", GPU::SFloat,
             (0...5).map { |r| (0...7).inject(0.0) { |s, c| s + (r * 7 + c) } },
             GPU::UInt8.new(5, 7).seq.sum(axis: 1) { |x| x })

# Multi-input (2 and 3 inputs) axis reductions
assert_ary("2-input reduce: :sum, axis: 1 (row dot products)",
           [14.0, 32.0],
           GPU.kernel(reduce: :sum, axis: 1) { |x, y| x * y }
             .call(GPU::SFloat[[1, 2, 3], [4, 5, 6]],
                   GPU::SFloat[[1, 2, 3], [1, 2, 3]]).to_a)
assert_array("2-input reduce: :sum, axis: 0 with mixed dtypes", GPU::SFloat,
             [170.0, 290.0, 450.0],
             GPU.kernel(reduce: :sum, axis: 0) { |x, y| x * y }.call(u8_2d, u16_2d))
if GPU::Kernel.max_storage_buffers >= 4
  assert_ary("3-input reduce: :sum, axis: 0",
             [222.0, 444.0, 666.0],
             GPU.kernel(reduce: :sum, axis: 0) { |a, b, c| a + b + c }
               .call(GPU::SFloat[[1, 2, 3], [1, 2, 3]],
                     GPU::SFloat[[10, 20, 30], [10, 20, 30]],
                     GPU::SFloat[[100, 200, 300], [100, 200, 300]]).to_a)
end

# Empty axes and empty arrays
empty_03 = GPU::SFloat.new(0, 3)
assert_true("[0, 3] sum(axis: 0) gives [0.0, 0.0, 0.0]",
            empty_03.sum(axis: 0) { |x| x }.shape == [3] &&
            empty_03.sum(axis: 0) { |x| x }.to_a == [0.0, 0.0, 0.0])
assert_true("[0, 3] sum(axis: 1) gives empty [0]",
            empty_03.sum(axis: 1) { |x| x }.shape == [0] &&
            empty_03.sum(axis: 1) { |x| x }.to_a == [])
assert_raise("min along empty axis -> GPU::ShapeError", GPU::ShapeError) do
  GPU.kernel(reduce: :min, axis: 0) { |x| x }.call(empty_03)
end
assert_raise("max along empty axis -> GPU::ShapeError", GPU::ShapeError) do
  GPU.kernel(reduce: :max, axis: 0) { |x| x }.call(empty_03)
end
assert_true("[0, 3] min(axis: 1) gives empty [0]",
            GPU.kernel(reduce: :min, axis: 1) { |x| x }.call(empty_03).shape == [0])

# Direct raw GLSL compile_axis_ex fallback on 1-D array
raw_axis_src = GPU.kernel_source(reduce: :sum, axis: 0) { |x| x * 3 }
raw_axis_k = GPU::Kernel.compile_axis_ex(raw_axis_src, [0], 1, 0, 0)
assert_near("compile_axis_ex raw kernel on 1-D returns scalar Float",
            18.0, raw_axis_k.call(GPU::SFloat[1, 2, 3]))
assert_ary("compile_axis_ex raw kernel on 2-D returns GPU::SFloat",
           [15.0, 21.0, 27.0], raw_axis_k.call(GPU::SFloat[[1, 2, 3], [4, 5, 6]]).to_a)

# Error cases for axis reductions
assert_raise("sum(axis: 2) on 2-D -> IndexError", IndexError) { m23.sum(axis: 2) { |x| x } }
assert_raise("sum(axis: -3) on 2-D -> IndexError", IndexError) { m23.sum(axis: -3) { |x| x } }
assert_raise("sum(axis: 1) on 1-D -> IndexError", IndexError) { v1d.sum(axis: 1) { |x| x } }
assert_raise("sum(axis: -2) on 1-D -> IndexError", IndexError) { v1d.sum(axis: -2) { |x| x } }
assert_raise("sum(axis: 2**100) -> IndexError", IndexError) { m23.sum(axis: 2**100) { |x| x } }
assert_raise("GPU.kernel(reduce: :sum, axis: 2) on 2-D -> IndexError", IndexError) do
  GPU.kernel(reduce: :sum, axis: 2) { |x| x }.call(m23)
end
assert_raise("GPU.kernel(reduce: :sum, axis: -3) on 2-D -> IndexError", IndexError) do
  GPU.kernel(reduce: :sum, axis: -3) { |x| x }.call(m23)
end
assert_raise("GPU.kernel(reduce: :sum, axis: 2**100) -> IndexError", IndexError) do
  GPU.kernel(reduce: :sum, axis: 2**100) { |x| x }
end
assert_raise("sum(axis: 0.5) -> TypeError", TypeError) { m23.sum(axis: 0.5) { |x| x } }
assert_raise("sum(axis: '0') -> TypeError", TypeError) { m23.sum(axis: "0") { |x| x } }
assert_raise("sum(axis: [0]) -> TypeError", TypeError) { m23.sum(axis: [0]) { |x| x } }
assert_raise("GPU.kernel(reduce: :sum, axis: 0.5) -> TypeError", TypeError) do
  GPU.kernel(reduce: :sum, axis: 0.5) { |x| x }
end
assert_raise("GPU.kernel(axis: 0) without reduce: -> ArgumentError", ArgumentError) do
  GPU.kernel(axis: 0) { |x| x }
end
assert_raise("GPU.kernel_source(axis: 0) without reduce: -> ArgumentError", ArgumentError) do
  GPU.kernel_source(axis: 0) { |x| x }
end
assert_raise("GPU.kernel(reduce: :sum, axis: 0) with array output -> ArgumentError", ArgumentError) do
  GPU.kernel(reduce: :sum, axis: 0) { |x| [x, x] }
end
assert_raise("sum(axis: 0) with block returning array -> ArgumentError", ArgumentError) do
  m23.sum(axis: 0) { |x| [x, x] }
end
assert_raise("2-input axis reduction shape mismatch -> GPU::ShapeError", GPU::ShapeError) do
  GPU.kernel(reduce: :sum, axis: 0) { |x, y| x + y }.call(m23, GPU::SFloat[[1, 2], [3, 4], [5, 6]])
end

# GC / cleanup while axis reduction dispatch is pending
GPU.sync
gc_axis_out = nil
(lambda do
  tmp_ak = GPU.kernel(reduce: :sum, axis: 1) { |x| x * 2 + 1 }
  tmp_in = GPU::SFloat[[1, 2, 3], [4, 5, 6]]
  gc_axis_out = tmp_ak.call(tmp_in)
end).call
GC.start if Object.const_defined?(:GC)
assert_ary("axis reduction collected while dispatch is pending", [15.0, 33.0], gc_axis_out.to_a)

# ---- complex arrays (GPU::SComplex) in GPU.fuse and GPU.kernel (#36) ----
def assert_complex_ary(label, expected, actual, eps = 1e-4)
  return ng(label, "expected GPU::SComplex, got #{actual.class}") unless actual.is_a?(GPU::SComplex)
  got = actual.to_a.flatten
  exp = expected.flatten
  return ng(label, "size #{exp.size} != #{got.size}") if exp.size != got.size
  exp.each_index do |i|
    if (exp[i] - got[i]).abs > eps
      return ng(label, "index #{i}: expected #{exp[i]}, got #{got[i]}")
    end
  end
  ok(label)
end

def float_signbit(f)
  [f].pack("e").unpack1("V") >> 31
end

def test_complex_arrays
# Example 2: phase-only correlation cross-power spectrum in a single dispatch
poc_img1 = Array.new(16) { Array.new(16, 0.0) }
(4...8).each { |r| (5...9).each { |c| poc_img1[r][c] = 1.0 } }
poc_img2 = Array.new(16) { |r| Array.new(16) { |c| poc_img1[(r - 3) % 16][(c - 5) % 16] } }
poc_fa = GPU::SFloat.cast(poc_img1).fft2
poc_fb = GPU::SFloat.cast(poc_img2).fft2
poc_cross = poc_fa * poc_fb.conj
poc_ref = poc_cross / (poc_cross.abs + 1e-12)

f_cross_norm = GPU.fuse { |c| c / (c.abs + 1e-12) }
assert_true("Example 2 fuse signature is 0:e:c",
            f_cross_norm.signature(poc_cross) == "0:e:c", f_cross_norm.signature(poc_cross))
assert_true("Example 2 fuse GLSL uses vec2 and complex helpers",
            f_cross_norm.glsl(poc_cross).include?("vec2 in0[];") &&
            f_cross_norm.glsl(poc_cross).include?("complex_abs") &&
            f_cross_norm.glsl(poc_cross).include?("complex_div_real"))
poc_fused1 = nil
assert_true("Example 2 cross / (cross.abs + 1e-12) runs in 1 dispatch",
            dispatches { poc_fused1 = f_cross_norm.call(poc_cross); poc_fused1.to_a } == ["fuse"])
assert_complex_ary("Example 2 fused cross / (cross.abs + 1e-12) matches mruby-gpu-narray",
                   poc_ref.to_a, poc_fused1, 1e-6)

# Full fused cross-power spectrum: c = fa * fb.conj; c / (c.abs + 1e-12)
f_poc_full = GPU.fuse { |x, y| c = x * y.conj; c / (c.abs + 1e-12) }
poc_fused2 = nil
assert_true("Example 2 fused fa * fb.conj / (abs + 1e-12) runs in 1 dispatch",
            dispatches { poc_fused2 = f_poc_full.call(poc_fa, poc_fb); poc_fused2.to_a } == ["fuse"])
assert_complex_ary("Example 2 full fused cross-power spectrum matches mruby-gpu-narray",
                   poc_ref.to_a, poc_fused2, 1e-6)
poc_corr = poc_fused2.ifft2.real.to_a
poc_best_val = -1.0e30
poc_peak = [0, 0]
poc_corr.each_with_index do |row_a, r|
  row_a.each_with_index do |val, c|
    if val > poc_best_val
      poc_best_val = val
      poc_peak = [r, c]
    end
  end
end
assert_true("Example 2 phase-only correlation finds shift (13, 11) for (+3, +5) roll",
            poc_peak == [13, 11], poc_peak.inspect)

# Basic complex accessors & unary ops: real, imag, conj, conjugate, abs, angle, -z
cz = GPU::SComplex.cast([[1, 2], [3, -4], [-5, 12], [0, -2]])
cw = GPU::SComplex.cast([[1, 1], [2, -2], [0, 2], [4, 0]])
cr = GPU::SFloat[2, 4, -2, 0.5]
cu8 = GPU::UInt8[2, 4, 3, 5]
ci32 = GPU::Int32[-2, 3, 4, -5]

assert_array("fuse c.real -> SFloat", GPU::SFloat, [1.0, 3.0, -5.0, 0.0],
             GPU.fuse { |c| c.real }.call(cz))
assert_array("fuse real(c) -> SFloat", GPU::SFloat, [1.0, 3.0, -5.0, 0.0],
             GPU.fuse { |c| real(c) }.call(cz))
assert_array("fuse c.imag -> SFloat", GPU::SFloat, [2.0, -4.0, 12.0, -2.0],
             GPU.fuse { |c| c.imag }.call(cz))
assert_array("fuse imag(c) -> SFloat", GPU::SFloat, [2.0, -4.0, 12.0, -2.0],
             GPU.fuse { |c| imag(c) }.call(cz))
assert_complex_ary("fuse c.conj", [[1.0, -2.0], [3.0, 4.0], [-5.0, -12.0], [0.0, 2.0]],
                   GPU.fuse { |c| c.conj }.call(cz))
assert_complex_ary("fuse c.conjugate", [[1.0, -2.0], [3.0, 4.0], [-5.0, -12.0], [0.0, 2.0]],
                   GPU.fuse { |c| c.conjugate }.call(cz))
assert_complex_ary("fuse conj(c) and conjugate(c)",
                   GPU.fuse { |c| conj(c) }.call(cz).to_a,
                   GPU.fuse { |c| conjugate(c) }.call(cz))
c_abs_m = GPU.fuse { |c| c.abs }.call(cz)
c_abs_f = GPU.fuse { |c| abs(c) }.call(cz)
assert_true("fuse c.abs and abs(c) return GPU::SFloat of logical shape",
            c_abs_m.class == GPU::SFloat && c_abs_m.shape == [4] &&
            c_abs_f.class == GPU::SFloat && c_abs_f.shape == [4])
assert_ary("fuse c.abs -> SFloat values",
           [Math.sqrt(5.0), 5.0, 13.0, 2.0], c_abs_m.to_a, 1e-5)
assert_ary("fuse abs(c) -> SFloat values (same as c.abs)",
           [Math.sqrt(5.0), 5.0, 13.0, 2.0], c_abs_f.to_a, 1e-5)
assert_array("fuse c.real * c.real + c.imag * c.imag -> SFloat", GPU::SFloat,
             [5.0, 25.0, 169.0, 4.0],
             GPU.fuse { |c| c.real * c.real + c.imag * c.imag }.call(cz))
assert_complex_ary("fuse -c", [[-1.0, -2.0], [-3.0, 4.0], [5.0, -12.0], [0.0, 2.0]],
                   GPU.fuse { |c| -c }.call(cz))
c_ang = GPU::SComplex.cast([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [0, 0]])
assert_ary("fuse c.angle matches atan2(im, re)",
           [0.0, Math::PI / 2, Math::PI, -Math::PI / 2, Math::PI / 4, 0.0],
           GPU.fuse { |c| c.angle }.call(c_ang).to_a, 1e-5)
assert_ary("fuse angle(c) matches c.angle",
           GPU.fuse { |c| c.angle }.call(c_ang).to_a,
           GPU.fuse { |c| angle(c) }.call(c_ang).to_a, 1e-6)

# Complex binary +, -, *, / across all operand combinations
assert_complex_ary("fuse complex + complex", (cz + cw).to_a, GPU.fuse { |a, b| a + b }.call(cz, cw))
assert_complex_ary("fuse complex - complex", (cz - cw).to_a, GPU.fuse { |a, b| a - b }.call(cz, cw))
assert_complex_ary("fuse complex * complex", (cz * cw).to_a, GPU.fuse { |a, b| a * b }.call(cz, cw))
assert_complex_ary("fuse complex / complex", (cz / cw).to_a, GPU.fuse { |a, b| a / b }.call(cz, cw))

assert_complex_ary("fuse complex + real array", (cz + cr).to_a, GPU.fuse { |a, b| a + b }.call(cz, cr))
assert_complex_ary("fuse real array + complex", (cr + cz).to_a, GPU.fuse { |a, b| a + b }.call(cr, cz))
assert_complex_ary("fuse complex - real array", (cz - cr).to_a, GPU.fuse { |a, b| a - b }.call(cz, cr))
assert_complex_ary("fuse real array - complex", (cr - cz).to_a, GPU.fuse { |a, b| a - b }.call(cr, cz))
assert_complex_ary("fuse complex * real array", (cz * cr).to_a, GPU.fuse { |a, b| a * b }.call(cz, cr))
assert_complex_ary("fuse real array * complex", (cr * cz).to_a, GPU.fuse { |a, b| a * b }.call(cr, cz))
assert_complex_ary("fuse complex / real array", (cz / cr).to_a, GPU.fuse { |a, b| a / b }.call(cz, cr))
assert_complex_ary("fuse real array / complex", (cr / cw).to_a, GPU.fuse { |a, b| a / b }.call(cr, cw))

# Mixed integer real array + complex array
assert_complex_ary("fuse complex + UInt8", (cz + cu8).to_a, GPU.fuse { |a, b| a + b }.call(cz, cu8))
assert_complex_ary("fuse UInt8 * complex", (cu8 * cz).to_a, GPU.fuse { |a, b| a * b }.call(cu8, cz))
assert_complex_ary("fuse Int32 - complex", (ci32 - cz).to_a, GPU.fuse { |a, b| a - b }.call(ci32, cz))
assert_complex_ary("fuse UInt8 / complex", (cu8 / cw).to_a, GPU.fuse { |a, b| a / b }.call(cu8, cw))
assert_complex_ary("fuse complex / Int32", (cz / ci32).to_a, GPU.fuse { |a, b| a / b }.call(cz, ci32))

# Complex with Float and Integer scalars (both inline constants and GPU.fuse push-constant args)
assert_complex_ary("fuse complex + Float scalar", (cz + 1.5).to_a, GPU.fuse { |c, s| c + s }.call(cz, 1.5))
assert_complex_ary("fuse Float scalar + complex", (cz + 1.5).to_a, GPU.fuse { |s, c| s + c }.call(1.5, cz))
assert_complex_ary("fuse complex - Integer scalar", (cz - 2).to_a, GPU.fuse { |c, s| c - s }.call(cz, 2))
assert_complex_ary("fuse Integer scalar - complex",
                   (GPU::SFloat.new(4).fill(2.0) - cz).to_a, GPU.fuse { |s, c| s - c }.call(2, cz))
assert_complex_ary("fuse complex * Float scalar", (cz * 2.5).to_a, GPU.fuse { |c, s| c * s }.call(cz, 2.5))
assert_complex_ary("fuse Float scalar * complex", (cz * 2.5).to_a, GPU.fuse { |s, c| s * c }.call(2.5, cz))
assert_complex_ary("fuse complex / Float scalar", (cz / 2.0).to_a, GPU.fuse { |c, s| c / s }.call(cz, 2.0))
assert_complex_ary("fuse Float scalar / complex",
                   (GPU::SFloat.new(4).fill(2.0) / cw).to_a, GPU.fuse { |s, c| s / c }.call(2.0, cw))
assert_complex_ary("fuse Integer scalar / complex",
                   (GPU::SFloat.new(4).fill(2.0) / cw).to_a, GPU.fuse { |s, c| s / c }.call(2, cw))

# No FMA contraction: z * z.conj has exact 0.0 imaginary part
zz_conj = GPU.fuse { |c| c * c.conj }.call(GPU::SComplex.cast([[1.3, -2.7], [3.14159, 2.71828]])).to_a
assert_true("z * z.conj has exact 0.0 imaginary part (no FMA contraction)",
            zz_conj[0][1] == 0.0 && zz_conj[1][1] == 0.0, zz_conj.inspect)

# Signed zero semantics matching complex.comp / NumPy
cz_nz = GPU::SComplex.cast([[1.0, -0.0], [1.0, 0.0]])
assert_true("z + real turns -0.0 imag into +0.0",
            GPU.fuse { |c, s| c + s }.call(cz_nz, 1.0).to_a.map { |p| float_signbit(p[1]) } == [0, 0])
assert_true("z - real preserves -0.0 imag",
            GPU.fuse { |c, s| c - s }.call(cz_nz, 1.0).to_a.map { |p| float_signbit(p[1]) } == [1, 0])
assert_true("real - z produces +0.0 imag for both +0.0 and -0.0",
            GPU.fuse { |s, c| s - c }.call(1.0, cz_nz).to_a.map { |p| float_signbit(p[1]) } == [0, 0])

# Smith's division & hypot with large/small magnitudes (1e20, 1e-20, 3e30, 3e-30) and 0+0i divisor
cz_ext = GPU::SComplex.cast([[1e20, 2e20], [1e-20, 2e-20], [3e30, 4e30], [3e-30, -4e-30]])
cw_ext = GPU::SComplex.cast([[1e20, -1e20], [1e-20, -1e-20], [3e30, 4e30], [3e-30, -4e-30]])
q_ext = GPU.fuse { |a, b| a / b }.call(cz_ext, cw_ext).to_a
assert_true("Smith's division avoids overflow/underflow at 1e20 and 1e-20",
            (q_ext[0][0] - (-0.5)).abs < 1e-5 && (q_ext[0][1] - 1.5).abs < 1e-5 &&
            (q_ext[1][0] - (-0.5)).abs < 1e-5 && (q_ext[1][1] - 1.5).abs < 1e-5 &&
            (q_ext[2][0] - 1.0).abs < 1e-5 && q_ext[2][1].abs < 1e-5 &&
            (q_ext[3][0] - 1.0).abs < 1e-5 && q_ext[3][1].abs < 1e-5, q_ext.inspect)
rdiv_ext = GPU.fuse { |s, b| s / b }.call(1.0, cw_ext).to_a
assert_true("real / complex Smith's division at 1e20 and 1e-20",
            (rdiv_ext[0][0] / 5e-21 - 1.0).abs < 1e-5 && (rdiv_ext[0][1] / 5e-21 - 1.0).abs < 1e-5 &&
            (rdiv_ext[1][0] / 5e19 - 1.0).abs < 1e-5 && (rdiv_ext[1][1] / 5e19 - 1.0).abs < 1e-5,
            rdiv_ext.inspect)
abs_ext = GPU.fuse { |c| c.abs }.call(cz_ext).to_a
assert_true("complex_abs avoids overflow/underflow at 3e30 and 3e-30",
            (abs_ext[2] / 5e30 - 1.0).abs < 1e-5 && (abs_ext[3] / 5e-30 - 1.0).abs < 1e-5,
            abs_ext.inspect)

cz_zero_num = GPU::SComplex.cast([[1.0, 2.0], [-1.0, 0.0], [0.0, 0.0]])
cz_zero_den = GPU::SComplex.cast([[0.0, 0.0], [0.0, -0.0], [-0.0, -0.0]])
q_zero = GPU.fuse { |a, b| a / b }.call(cz_zero_num, cz_zero_den).to_a
assert_true("complex / (0+0i) matches NumPy (inf/nan per part, ignoring zero signs)",
            q_zero[0].map(&:to_s) == ["Infinity", "Infinity"] &&
            q_zero[1].map(&:to_s) == ["-Infinity", "NaN"] &&
            q_zero[2].map(&:to_s) == ["NaN", "NaN"], q_zero.inspect)
q_zero_r = GPU.fuse { |a, s| a / s }.call(cz_zero_num, -0.0).to_a
assert_true("complex / -0.0 matches NumPy",
            q_zero_r[0].map(&:to_s) == ["Infinity", "Infinity"] &&
            q_zero_r[1].map(&:to_s) == ["-Infinity", "NaN"] &&
            q_zero_r[2].map(&:to_s) == ["NaN", "NaN"], q_zero_r.inspect)
inf_f = 1.0 / 0.0
nan_f = 0.0 / 0.0
assert_true("complex_abs(Inf, NaN) -> Inf, complex_abs(1, NaN) -> NaN",
            GPU.fuse { |c| c.abs }.call(GPU::SComplex.cast([[inf_f, nan_f], [nan_f, -inf_f], [1.0, nan_f]])).to_a.map(&:to_s) ==
            ["Infinity", "Infinity", "NaN"])

# Constructing complex values inside traced blocks: complex(re, im), complex(re), GPU.complex(re, im)
c_built = GPU.fuse { |r, i| complex(r, i) }.call(GPU::SFloat[1, 2, 3], GPU::SFloat[4, -5, 6])
assert_complex_ary("real-to-complex via complex(re, im)", [[1.0, 4.0], [2.0, -5.0], [3.0, 6.0]], c_built)
assert_complex_ary("real-to-complex via GPU.complex(re, im)", [[1.0, 4.0], [2.0, -5.0], [3.0, 6.0]],
                   GPU.fuse { |r, i| GPU.complex(r, i) }.call(GPU::SFloat[1, 2, 3], GPU::SFloat[4, -5, 6]))
assert_complex_ary("1-arg complex(re) promotes real to (re, 0)", [[1.0, 0.0], [2.0, 0.0]],
                   GPU::SFloat[1, 2].map { |x| complex(x) })
assert_complex_ary("1-arg complex(z) is idempotent on complex", cz.to_a, cz.map { |c| complex(c) })
assert_complex_ary("complex literal in block: complex(1, 2) / z",
                   (GPU::SComplex.cast([[1, 2]] * 4) / cw).to_a,
                   GPU.fuse { |c| complex(1.0, 2.0) / c }.call(cw))

# Multi-output mixing complex, real, and packed integer
c_mo_in = GPU::SComplex.cast([[3, 4], [5, 12], [8, 15], [0, 7], [6, 8]])
mo_re, mo_im = GPU.fuse { |c| [c.real, c.imag] }.call(c_mo_in)
assert_array("multi-output [c.real, c.imag] [0]", GPU::SFloat, [3.0, 5.0, 8.0, 0.0, 6.0], mo_re)
assert_array("multi-output [c.real, c.imag] [1]", GPU::SFloat, [4.0, 12.0, 15.0, 7.0, 8.0], mo_im)
mo_conj, mo_abs, mo_u8 = GPU.kernel { |c| [c.conj, c.abs, uint8(c.real)] }.call(c_mo_in)
assert_complex_ary("multi-output [c.conj, c.abs, uint8(c.real)] [0]",
                   [[3.0, -4.0], [5.0, -12.0], [8.0, -15.0], [0.0, -7.0], [6.0, -8.0]], mo_conj)
assert_array("multi-output [c.conj, c.abs, uint8(c.real)] [1]", GPU::SFloat,
             [5.0, 13.0, 17.0, 7.0, 10.0], mo_abs)
assert_array("multi-output [c.conj, c.abs, uint8(c.real)] [2]", GPU::UInt8,
             [3, 5, 8, 0, 6], mo_u8)

# 1D, 2D, 3D complex arrays, broadcasting, and empty complex arrays
c2d = GPU::SComplex.cast([[[1, 2], [3, -4], [5, 6]], [[7, -8], [9, 10], [11, -12]]])
assert_true("2D complex map preserves [2, 3] shape",
            c2d.map { |c| c.conj }.shape == [2, 3] &&
            c2d.map { |c| c.conj }.to_a == c2d.conj.to_a)
assert_true("2D complex broadcast with 1D real mask [2, 3] * [3]",
            begin
              m = GPU::SFloat[1, 0, -1]
              f_mask = GPU.fuse { |c, mask| c * mask }
              r = f_mask.call(c2d, m)
              f_mask.signature(c2d, m) == "2:eb:cf" && r.class == GPU::SComplex &&
                r.shape == [2, 3] && r.to_a == (c2d * m).to_a
            end)
c3d_a = GPU::SComplex.cast([[[[1, 0], [0, 1], [1, 1]]], [[[2, 0], [0, 2], [2, -2]]]])
c3d_b = GPU::SComplex.cast([[[1, 0]], [[0, 1]], [[-1, 0]], [[1, -1]]])
r3d = GPU.fuse { |x, y| x * y }.call(c3d_a, c3d_b)
assert_true("3D complex broadcast [2, 1, 3] * [4, 1] -> [2, 4, 3]",
            r3d.class == GPU::SComplex && r3d.shape == [2, 4, 3] && r3d.to_a == (c3d_a * c3d_b).to_a)
r4d_real = GPU::SFloat.new(2, 1, 2, 2).fill(10.0)
c1d_2 = GPU::SComplex.cast([[3, 4], [5, 12]])
r4d_out = GPU.fuse { |r, c| r + c.abs }.call(r4d_real, c1d_2)
assert_true("4D real + 1D complex with real output -> 4D SFloat",
            r4d_out.class == GPU::SFloat && r4d_out.shape == [2, 1, 2, 2] &&
            r4d_out.to_a == [[[[15.0, 23.0], [15.0, 23.0]]], [[[15.0, 23.0], [15.0, 23.0]]]])
c_empty = GPU::SComplex.frombuffer("")
assert_true("empty complex array in map and fuse",
            c_empty.map { |c| c.conj }.class == GPU::SComplex &&
            c_empty.map { |c| c.conj }.shape == [0] &&
            c_empty.map { |c| c.abs }.class == GPU::SFloat &&
            c_empty.map { |c| c.abs }.shape == [0] &&
            GPU.fuse { |c, s| c * s }.call(c_empty, 2.0).shape == [0])

# Reusable GPU.kernel: dtypes: GPU::SComplex, dynamic #variant, cache isolation vs SFloat(S + [2])
k_c_explicit = GPU.kernel(dtypes: GPU::SComplex) { |c| c / (c.abs + 1e-12) }
assert_true("GPU.kernel(dtypes: GPU::SComplex) metadata",
            k_c_explicit.dtypes == [4] && k_c_explicit.out_dtypes == [4])
assert_complex_ary("GPU.kernel(dtypes: GPU::SComplex) result",
                   (cz / (cz.abs + 1e-12)).to_a, k_c_explicit.call(cz), 1e-5)

k_poly = GPU.kernel { |x| x * 2 }
sf_4x2 = GPU::SFloat.new(4, 2).seq
r_sf = k_poly.call(sf_4x2)
r_cx = k_poly.call(cz)
assert_true("GPU.kernel distinguishes SFloat[4, 2] from SComplex[4]",
            r_sf.class == GPU::SFloat && r_sf.shape == [4, 2] &&
            r_cx.class == GPU::SComplex && r_cx.shape == [4] &&
            r_cx.to_a == (cz * 2).to_a &&
            k_poly.variant(4).equal?(k_poly.variant(4)) &&
            k_poly.variant(4).dtypes == [4] && k_poly.variant(4).out_dtypes == [4])
f_poly = GPU.fuse { |x| x * 2 }
assert_true("GPU.fuse distinguishes SFloat[4, 2] (0:e) from SComplex[4] (0:e:c)",
            f_poly.signature(sf_4x2) == "0:e" && f_poly.signature(cz) == "0:e:c" &&
            f_poly.call(sf_4x2).class == GPU::SFloat && f_poly.call(sf_4x2).shape == [4, 2] &&
            f_poly.call(cz).class == GPU::SComplex && f_poly.call(cz).shape == [4])

# Control flow (where, ==, !=, iterate) and logical coordinates (row, col, index) on complex
cz_w = GPU::SComplex.cast([[0, 0], [3, 4], [-5, 12]])
assert_complex_ary("where(z == 0, 0, z / z.abs)",
                   [[0.0, 0.0], [0.6, 0.8], [-5.0 / 13.0, 12.0 / 13.0]],
                   GPU.fuse { |c| where(c == 0, 0, c / c.abs) }.call(cz_w))
assert_complex_ary("where(z != 0, z, complex(1, 0))",
                   [[1.0, 0.0], [3.0, 4.0], [-5.0, 12.0]],
                   GPU.fuse { |c| where(c != 0, c, complex(1, 0)) }.call(cz_w))
assert_array("row and col on 2D [2, 3] complex array use logical shape [2, 3]", GPU::SFloat,
             [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]],
             GPU.kernel(dtypes: GPU::SComplex) { |c| c.real * 0 + row * 10 + col }.call(c2d))
assert_complex_ary("complex iterate loop (z = z*z + c, 3 rounds)",
                   [[0.0, 0.0], [0.0, -1.0], [5.0, 0.0]],
                   GPU.kernel(dtypes: GPU::SComplex) { |c|
                     iterate(complex(0, 0), 3) { |acc, i| acc * acc + c }
                   }.call(GPU::SComplex.cast([[0, 0], [0, 1], [1, 0]])))

# Real-valued reductions over complex inputs
c_red2d = GPU::SComplex.cast([[[3, 4], [0, 2]], [[5, 12], [0, 0]]])
assert_near("GPU.kernel(reduce: :sum) { |c| c.abs }", 20.0,
            GPU.kernel(reduce: :sum) { |c| c.abs }.call(c_red2d))
assert_ary("GPU.kernel(reduce: :max, axis: 1) { |c| c.abs }", [5.0, 13.0],
           GPU.kernel(reduce: :max, axis: 1) { |c| c.abs }.call(c_red2d).to_a)
assert_ary("GPU.kernel(reduce: :sum, axis: 0) { |c| power }", [194.0, 4.0],
           GPU.kernel(reduce: :sum, axis: 0) { |c| c.real * c.real + c.imag * c.imag }.call(c_red2d).to_a)
assert_near("GPU.kernel(reduce: :sum, axis: 0) on 1D SComplex returns Float", 52.0,
            GPU.kernel(reduce: :sum, axis: 0) { |c| c.abs }.call(c_mo_in))

# GC / cleanup while complex dispatch is pending
GPU.sync
gc_cx_out = nil
(lambda do
  tmp_cf = GPU.fuse { |c| c / (c.abs + 1e-12) }
  tmp_cz = GPU::SComplex.cast([[3, 4], [5, 12], [8, 15], [7, 24]])
  gc_cx_out = tmp_cf.call(tmp_cz)
end).call
GC.start if Object.const_defined?(:GC)
assert_complex_ary("complex fused kernel & input collected while dispatch pending",
                   [[0.6, 0.8], [5.0 / 13.0, 12.0 / 13.0], [8.0 / 17.0, 15.0 / 17.0], [7.0 / 25.0, 24.0 / 25.0]],
                   gc_cx_out, 1e-5)

# Complex error cases
assert_raise("complex < 1 -> TypeError", TypeError) do
  GPU.fuse { |c| where(c < 1, c, 0) }.call(cz)
end
assert_raise("complex > 1 -> TypeError", TypeError) do
  GPU.fuse { |c| where(c > 1, c, 0) }.call(cz)
end
assert_raise("complex <= 1 -> TypeError", TypeError) do
  GPU.fuse { |c| where(c <= 1, c, 0) }.call(cz)
end
assert_raise("complex >= 1 -> TypeError", TypeError) do
  GPU.fuse { |c| where(c >= 1, c, 0) }.call(cz)
end
assert_raise("complex & 1 -> TypeError", TypeError) do
  GPU.fuse { |c| c & 1 }.call(cz)
end
assert_raise("complex | 1 -> TypeError", TypeError) do
  GPU.fuse { |c| c | 1 }.call(cz)
end
assert_raise("!complex -> TypeError", TypeError) do
  GPU.fuse { |c| !c }.call(cz)
end
assert_raise("sin(complex) -> TypeError", TypeError) do
  GPU.fuse { |c| sin(c) }.call(cz)
end
assert_raise("sqrt(complex) -> TypeError", TypeError) do
  GPU.fuse { |c| sqrt(c) }.call(cz)
end
assert_raise("min(complex, 1) -> TypeError", TypeError) do
  GPU.fuse { |c| min(c, 1) }.call(cz)
end
assert_raise("float(complex) -> TypeError", TypeError) do
  GPU.fuse { |c| float(c) }.call(cz)
end
assert_raise("uint8(complex) -> TypeError", TypeError) do
  GPU.fuse { |c| uint8(c) }.call(cz)
end
assert_raise("int32(complex) -> TypeError", TypeError) do
  GPU.fuse { |c| int32(c) }.call(cz)
end
assert_raise("complex(c, 1.0) with complex arg -> TypeError", TypeError) do
  GPU.fuse { |c| complex(c, 1.0) }.call(cz)
end
assert_raise("reduce: :sum returning complex -> TypeError", TypeError) do
  GPU.kernel(reduce: :sum) { |c| c * 2 }.call(cz)
end
assert_raise("reduce: :sum axis: 0 returning complex -> TypeError", TypeError) do
  GPU.kernel(reduce: :sum, axis: 0) { |c| c * 2 }.call(c_red2d)
end
assert_raise("axis: 1 on 1D SComplex -> IndexError", IndexError) do
  GPU.kernel(reduce: :sum, axis: 1) { |c| c.abs }.call(cz)
end
assert_raise_with("4D complex output in GPU.fuse -> GPU::ShapeError", GPU::ShapeError, "1 to 3 dimensions") do
  GPU.fuse { |r, c| r + c }.call(r4d_real, c1d_2)
end
assert_raise_with("4D complex output in map -> GPU::ShapeError", GPU::ShapeError, "1 to 3 dimensions") do
  r4d_real.map { |x| complex(x, 0) }
end
assert_raise("signature_for 4D complex -> ArgumentError", ArgumentError) do
  GPU.fuse { |c| c }.signature_for(["c", [1, 2, 3, 4]])
end
assert_true("signature_for 2D complex + 1D real -> 2:eb:cf",
            GPU.fuse { |c, m| c * m }.signature_for(["c", [2, 3]], ["f", [3]]) == "2:eb:cf")
end

test_complex_arrays

# ---- neighbours: x.at(dr, dc) and x[row + dr, col + dc] ----
#
# In methods, as the tests above: a local of the program named row, col or
# index would hide the block's own.

BOUNDARIES = [:clamp, :zero, :reflect, :wrap]

# Where the coordinate c is read in a dimension of n elements, by the
# definition of each mode; nil for outside.
def reference_place(c, n, boundary)
  case boundary
  when :clamp   then c < 0 ? 0 : (c >= n ? n - 1 : c)
  when :zero    then c >= 0 && c < n ? c : nil
  when :reflect then ((0...n).to_a + (0...n).to_a.reverse)[c % (2 * n)]
  when :wrap    then c % n
  end
end

# x.at(*offsets) for each element of an array, worked out on the host.
def reference_at(flat, shape, offsets, boundary, cval = 0)
  places = (0...shape.size).map do |d|
    (0...shape[d]).map { |c| reference_place(c + offsets[d], shape[d], boundary) }
  end
  (0...flat.size).map do |i|
    place = 0
    step = 1
    (shape.size - 1).downto(0) do |d|
      c = places[d][i % shape[d]]
      i = i / shape[d]
      place = place.nil? || c.nil? ? nil : place + c * step
      step *= shape[d]
    end
    place.nil? ? cval : flat[place]
  end
end

# Values that tell the elements of a small array from one another.
def distinct(n)
  (0...n).map { |i| (i * 37 + 11) % 251 }
end

def test_neighbours_1d
  a = GPU::SFloat[0, 1, 4, 9, 16]
  assert_ary("1-D: x.at(1) - x.at(-1)", [1.0, 4.0, 8.0, 12.0, 7.0], a.map { |x| x.at(1) - x.at(-1) }.to_a)
  assert_ary("1-D: x[index + 1] - x[index - 1]", [1.0, 4.0, 8.0, 12.0, 7.0],
             a.map { |x| x[index + 1] - x[index - 1] }.to_a)
  assert_ary("1-D: x[index(0) + 1], and x[index], which is x", [1.0, 4.0, 9.0, 16.0, 16.0],
             a.map { |x| x[index(0) + 1] + x[index] - x }.to_a)
  # More than one workgroup, with neighbours in the next one.
  assert_ary("1-D: a second difference over 1000 elements", [1.0] + [2.0] * 998 + [-1997.0],
             GPU::SFloat.new(1000).seq.map { |x| x * x }.map { |x| x.at(1) - x * 2 + x.at(-1) }.to_a)

  # The modes, written out. SciPy calls them nearest, constant, reflect, wrap.
  abcd = GPU::SFloat[1, 2, 3, 4]
  left = { clamp: [1, 1, 1, 2], zero: [0, 0, 1, 2], reflect: [2, 1, 1, 2], wrap: [3, 4, 1, 2] }
  right = { clamp: [3, 4, 4, 4], zero: [3, 4, 0, 0], reflect: [3, 4, 4, 3], wrap: [3, 4, 1, 2] }
  BOUNDARIES.each do |mode|
    assert_ary("1-D #{mode}: two to the left", left[mode], abcd.map(boundary: mode) { |x| x.at(-2) }.to_a)
    assert_ary("1-D #{mode}: two to the right", right[mode], abcd.map(boundary: mode) { |x| x.at(2) }.to_a)
  end
  assert_ary("1-D: :clamp is the default", left[:clamp], abcd.map { |x| x.at(-2) }.to_a)

  # Offsets of many times the array, as an argument and written in the block.
  flat = distinct(4)
  x4 = GPU::SFloat.cast(flat)
  BOUNDARIES.each do |mode|
    f = GPU.fuse(boundary: mode) { |x, d| x.at(d) }
    ends = [2147483647, -2147483647, -2147483648]
    wrong = ((-13..13).to_a + ends).reject { |d| f.call(x4, d).to_a == reference_at(flat, [4], [d], mode) }
    assert_true("1-D #{mode}: offsets -13 to 13, and the ends of int32", wrong.empty?, "wrong at #{wrong.inspect}")
    wrong = ends.reject do |d|
      x4.map(boundary: mode) { |x| x.at(d) }.to_a == reference_at(flat, [4], [d], mode)
    end
    assert_true("1-D #{mode}: the ends of int32, written in the block", wrong.empty?, "wrong at #{wrong.inspect}")
  end
end

def test_neighbours_2d
  # Every corner and edge, from one shader for each mode.
  shapes = [[1, 1], [1, 4], [4, 1], [2, 2], [3, 5]]
  BOUNDARIES.each do |mode|
    f = GPU.fuse(boundary: mode) { |x, dr, dc| x.at(dr, dc) }
    shapes.each do |shape|
      flat = distinct(shape[0] * shape[1])
      x = GPU::SFloat.cast(flat).reshape(*shape)
      wrong = []
      (-3..3).each do |dr|
        (-3..3).each do |dc|
          wrong << [dr, dc] unless f.call(x, dr, dc).to_a.flatten == reference_at(flat, shape, [dr, dc], mode)
        end
      end
      assert_true("2-D #{mode}: 49 offsets over #{shape.inspect}", wrong.empty?, "wrong at #{wrong.inspect}")
    end
    assert_true("2-D #{mode}: one signature for every shape", f.signatures == ["2:ess:fii"], f.signatures.inspect)
  end

  # A 5-point Laplacian and Sobel's gradients of an image of several
  # workgroups, against the same sums on the host.
  h = 33
  w = 41
  flat = distinct(h * w)
  img = GPU::SFloat.cast(flat).reshape(h, w)
  around = {}
  (-1..1).each { |dr| (-1..1).each { |dc| around[[dr, dc]] = reference_at(flat, [h, w], [dr, dc], :clamp) } }
  up, down, left, right = around[[-1, 0]], around[[1, 0]], around[[0, -1]], around[[0, 1]]
  want = (0...h * w).map { |i| up[i] + down[i] + left[i] + right[i] - 4 * flat[i] }
  laplacian = GPU.fuse { |x| x.at(-1, 0) + x.at(1, 0) + x.at(0, -1) + x.at(0, 1) - x * 4 }
  got = nil
  used = dispatches { got = laplacian.call(img) }
  assert_true("a 5-point Laplacian by GPU.fuse", got.to_a.flatten == want)
  assert_true("...is one dispatch, and has the array's shape", used == ["fuse"] && got.shape == [h, w],
              [used, got.shape].inspect)
  used = dispatches do
    got = img.map { |x| x[row - 1, col] + x[row + 1, col] + x[row, col - 1] + x[row, col + 1] - x * 4 }
  end
  assert_true("a 5-point Laplacian by map and coordinates", got.to_a.flatten == want)
  assert_true("...is one dispatch, and has the array's shape", used == ["kernel"] && got.shape == [h, w],
              [used, got.shape].inspect)

  nw, ne, sw, se = around[[-1, -1]], around[[-1, 1]], around[[1, -1]], around[[1, 1]]
  gx = (0...h * w).map { |i| ne[i] + 2 * right[i] + se[i] - nw[i] - 2 * left[i] - sw[i] }
  gy = (0...h * w).map { |i| sw[i] + 2 * down[i] + se[i] - nw[i] - 2 * up[i] - ne[i] }
  sobel = GPU.fuse do |x|
    [x.at(-1, 1) + x.at(0, 1) * 2 + x.at(1, 1) - x.at(-1, -1) - x.at(0, -1) * 2 - x.at(1, -1),
     x.at(1, -1) + x.at(1, 0) * 2 + x.at(1, 1) - x.at(-1, -1) - x.at(-1, 0) * 2 - x.at(-1, 1)]
  end
  used = dispatches { got = sobel.call(img) }
  assert_true("Sobel: eight neighbours and two results are one dispatch", used == ["fuse"], used.inspect)
  assert_true("Sobel: gx", got[0].to_a.flatten == gx)
  assert_true("Sobel: gy", got[1].to_a.flatten == gy)

  # The same from bytes: in int32, and with a third result of another dtype.
  k = GPU.kernel(dtypes: GPU::UInt8) do |x|
    near = ->(dr, dc) { int32(x.at(dr, dc)) }
    dx = near.(-1, 1) + near.(0, 1) * 2 + near.(1, 1) - near.(-1, -1) - near.(0, -1) * 2 - near.(1, -1)
    dy = near.(1, -1) + near.(1, 0) * 2 + near.(1, 1) - near.(-1, -1) - near.(-1, 0) * 2 - near.(-1, 1)
    [dx, dy, uint8(min(abs(dx) + abs(dy), 255))]
  end
  bytes = GPU::UInt8.cast(flat).reshape(h, w)
  used = dispatches { got = k.call(bytes) }
  assert_true("Sobel of a UInt8 image: one dispatch, for Int32, Int32 and UInt8",
              used == ["kernel"] && got.map { |g| g.class } == [GPU::Int32, GPU::Int32, GPU::UInt8],
              [used, got.map { |g| g.class }].inspect)
  size = (0...h * w).map { |i| [gx[i].abs + gy[i].abs, 255].min }
  assert_true("Sobel of a UInt8 image: the values", got.map { |g| g.to_a.flatten } == [gx, gy, size])
end

def test_neighbours_3d_4d
  shape = [3, 4, 5]
  flat = distinct(60)
  vol = GPU::SFloat.cast(flat).reshape(*shape)
  steps = [[1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 1, -2], [4, -5, 7]]
  BOUNDARIES.each do |mode|
    f = GPU.fuse(boundary: mode) { |x, a, b, c| x.at(a, b, c) }
    wrong = steps.reject { |o| f.call(vol, *o).to_a.flatten == reference_at(flat, shape, o, mode) }
    assert_true("3-D #{mode}: GPU.fuse", wrong.empty?, "wrong at #{wrong.inspect}")
    want = reference_at(flat, shape, [1, 0, -1], mode)
    got = [vol.map(boundary: mode) { |x| x.at(1, 0, -1) },
           vol.map(boundary: mode) { |x| x[index(0) + 1, index(1), index(2) - 1] }]
    assert_true("3-D #{mode}: map, by offsets and by coordinates", got.all? { |g| g.to_a.flatten == want })
  end
  want = flat.map { |v| -6 * v }
  steps[0, 3].each do |o|
    [o, o.map { |v| -v }].each do |face|
      reference_at(flat, shape, face, :clamp).each_with_index { |v, i| want[i] += v }
    end
  end
  heat = GPU.fuse do |x|
    x.at(1, 0, 0) + x.at(-1, 0, 0) + x.at(0, 1, 0) + x.at(0, -1, 0) + x.at(0, 0, 1) + x.at(0, 0, -1) - x * 6
  end
  got = nil
  used = dispatches { got = heat.call(vol) }
  assert_true("a 7-point Laplacian of a volume", got.to_a.flatten == want && got.shape == shape)
  assert_true("...is one dispatch", used == ["fuse"], used.inspect)

  shape = [2, 3, 2, 3]
  flat = distinct(36)
  a4 = GPU::SFloat.cast(flat).reshape(*shape)
  BOUNDARIES.each do |mode|
    want = reference_at(flat, shape, [1, -1, 1, 2], mode)
    got = [GPU.fuse(boundary: mode) { |x| x.at(1, -1, 1, 2) }.call(a4),
           a4.map(boundary: mode) { |x| x.at(1, -1, 1, 2) }]
    assert_true("4-D #{mode}: GPU.fuse and map", got.all? { |g| g.to_a.flatten == want })
  end
end

def test_neighbour_dtypes
  # A row of 5 bytes or halfwords is no whole number of words. cval: is
  # converted to the array's dtype: 300 is 44 as a UInt8.
  shape = [3, 5]
  flat = distinct(15)
  [[GPU::UInt8, flat, 300, 44],
   [GPU::UInt16, flat.map { |v| v * 257 }, 65537, 1],
   [GPU::Int32, flat.map { |v| v * 1000003 - 99999999 }, -7, -7],
   [GPU::SFloat, flat.map { |v| v + 0.5 }, 1.5, 1.5]].each do |klass, values, cval, stored|
    x = klass.cast(values).reshape(*shape)
    BOUNDARIES.each do |mode|
      given = mode == :zero ? cval : nil
      want = reference_at(values, shape, [-1, 2], mode, stored)
      got = [x.map(boundary: mode, cval: given) { |v| v.at(-1, 2) },
             GPU.fuse(boundary: mode, cval: given) { |v| v.at(-1, 2) }.call(x)]
      assert_true("#{klass} #{mode}: map and GPU.fuse",
                  got.all? { |g| g.class == klass && g.to_a.flatten == want }, got.map { |g| g.to_a }.inspect)
    end
  end
  u8 = GPU::UInt8[1, 2]
  { 300 => 44, -1 => 255, 2.7 => 2, 300.0 => 255, -4.0 => 0, 0.0 / 0.0 => 0 }.each do |cval, stored|
    got = u8.map { |x| x.at(-1, boundary: :zero, cval: cval) }
    assert_array("UInt8: cval: #{cval} is #{stored}, as fill(#{cval}) is", GPU::UInt8, [stored, 1], got)
    assert_array("...fill(#{cval})", GPU::UInt8, [stored], GPU::UInt8.new(1).fill(cval))
  end
  assert_array("UInt8: a neighbour is a UInt8, and its sum wraps around", GPU::UInt8, [44, 200],
               GPU::UInt8[200, 100].map { |x| x + x.at(1) })
  assert_array("...unless it is converted first", GPU::Int32, [300, 200],
               GPU::UInt8[200, 100].map { |x| int32(x) + x.at(1) })
  assert_true("SFloat: an infinite cval:",
              GPU::SFloat[2, 5].map(boundary: :zero, cval: -Float::INFINITY) { |x| x.at(1) }.to_a ==
              [5.0, -Float::INFINITY])

  # Complex arrays have 1 to 3 dimensions.
  re = distinct(12)
  im = re.map { |v| 100 - v }
  [[12], [3, 4], [2, 3, 2]].each do |cshape|
    z = GPU::SFloat.cast(re).reshape(*cshape)
                    .map2(GPU::SFloat.cast(im).reshape(*cshape)) { |a, b| complex(a, b) }
    o = [-1, 1, 1][0, cshape.size]
    BOUNDARIES.each do |mode|
      cval = mode == :zero ? GPU.complex(3, -2) : nil
      want_re = reference_at(re, cshape, o, mode, 3)
      want_im = reference_at(im, cshape, o, mode, -2)
      want = (0...12).map { |i| [want_re[i], want_im[i]] }.flatten
      got = [z.map(boundary: mode, cval: cval) { |c| c.at(*o) },
             GPU.fuse(boundary: mode, cval: cval) { |c| c.at(*o) }.call(z)]
      assert_true("GPU::SComplex #{cshape.size}-D #{mode}: map and GPU.fuse",
                  got.all? { |g| g.class == GPU::SComplex && g.shape == cshape && g.to_a.flatten == want },
                  got.map { |g| g.to_a }.inspect)
    end
  end
  z = GPU::SComplex.cast([[1, 2], [3, 4], [5, -6]])
  assert_array("GPU::SComplex: a difference of neighbours", GPU::SComplex, [[2.0, 2.0], [4.0, -8.0], [2.0, -10.0]],
               z.map { |c| c.at(1) - c.at(-1) })
  assert_array("GPU::SComplex: the parts of a neighbour, and a real cval:", GPU::SFloat, [7.0, -1.0, 5.0],
               GPU.fuse { |c| d = c.at(1, boundary: :zero, cval: 5); d.real + d.imag }.call(z))
  assert_array("GPU::SComplex and GPU::SFloat: a neighbour of each", GPU::SComplex,
               [[3.0, 4.0], [5.0, -6.0], [50.0, -60.0]],
               GPU.fuse { |c, x| c.at(1) * x.at(-1) }.call(z, GPU::SFloat[1, 10, 100]))
end

def test_neighbour_boundaries
  a = GPU::SFloat[1, 2, 3, 4]
  # An access can have a mode of its own, whatever the call's is.
  each_mode = GPU.fuse { |x| BOUNDARIES.map { |mode| x.at(-2, boundary: mode) } }
  got = nil
  used = dispatches { got = each_mode.call(a) }
  assert_true("the four modes of one neighbour in one dispatch",
              used == ["fuse"] && got.map { |g| g.to_a } == [[1, 1, 1, 2], [0, 0, 1, 2], [2, 1, 1, 2], [3, 4, 1, 2]],
              got.map { |g| g.to_a }.inspect)
  assert_ary("an access's own boundary: comes before the call's", [47.0, 11.0, 22.0, 33.0],
             GPU.fuse(boundary: :wrap) { |x| x.at(-1) * 10 + x.at(-1, boundary: :zero, cval: 7) }.call(a).to_a)
  assert_ary("...and does not take the call's cval:, which one with cval: alone replaces", [570.0, 111.0, 222.0, 333.0],
             GPU.fuse(boundary: :zero, cval: 5) { |x|
               x.at(-1) * 100 + x.at(-1, cval: 7) * 10 + x.at(-1, boundary: :zero)
             }.call(a).to_a)
  assert_ary("x[...] takes them too", [9.0, 1.0, 2.0, 3.0],
             a.map { |x| x[index - 1, boundary: :zero, cval: 9] }.to_a)
  assert_ary("cval: is an argument of GPU.fuse", [2.5, 1.0, 2.0, 3.0],
             GPU.fuse { |x, c| x.at(-1, boundary: :zero, cval: c) }.call(a, 2.5).to_a)
  assert_ary("cval: is an expression of the element", [10.0, 1.0, 2.0, 3.0],
             a.map { |x| x.at(-1, boundary: :zero, cval: x * 10) }.to_a)
  assert_ary("GPU.kernel, map2 and sum take them as GPU.fuse does", [4.0, 1.0, 2.0, 3.0],
             GPU.kernel(boundary: :wrap) { |x| x.at(-1) }.call(a).to_a)
  assert_ary("...map2", [14.0, 21.0, 32.0, 43.0],
             a.map2(a, boundary: :wrap) { |x, y| x * 10 + y.at(-1) }.to_a)
  assert_near("...sum", 9.0 + 10, a.sum(boundary: :zero, cval: 10) { |x| x.at(1) })
  assert_true("...and GPU.kernel_source",
              GPU.kernel_source(boundary: :wrap) { |x| x.at(1) }.include?("at_wrap(idx, 1, pc.n)") &&
              GPU.kernel_source { |x| x.at(1) }.include?("at_clamp(idx, 1, pc.n)"))
end

def test_neighbour_coordinates
  img = GPU::SFloat.new(3, 4).seq
  a = GPU::SFloat[1, 2, 3, 4]

  # Coordinates written from the element's own are offsets: the same kernel.
  assert_true("x[row - 1, col] is x.at(-1, 0)",
              GPU.kernel { |x| x[row - 1, col] }.equal?(GPU.kernel { |x| x.at(-1, 0) }))
  assert_true("x[index(0), col + 1 + 1] is x.at(0, 2)",
              GPU.kernel { |x| x[index(0), col + 1 + 1] }.equal?(GPU.kernel { |x| x.at(0, 2) }))
  assert_true("x[row + i - 1, col] is x.at(i - 1, 0), in a loop",
              GPU.kernel { |x| iterate(0, 3) { |s, i| s + x[row + i - 1, col] } }
                 .equal?(GPU.kernel { |x| iterate(0, 3) { |s, i| s + x.at(i - 1, 0) } }))
  assert_true("x[index + 1] is x.at(1)", GPU.kernel_source { |x| x[index + 1] } == GPU.kernel_source { |x| x.at(1) })

  # Any other is a place in the array, and one below 0 is outside it.
  { clamp: [1, 4], zero: [0, 0], reflect: [1, 3], wrap: [4, 2] }.each do |mode, (first, last)|
    got = GPU.fuse(boundary: mode) { |x| [x[-1], x[5]] }.call(a).map { |g| g.to_a }
    assert_true("#{mode}: x[-1] and x[5] of four elements", got == [[first] * 4, [last] * 4], got.inspect)
  end
  assert_ary("an array read backwards", [4.0, 3.0, 2.0, 1.0], a.map { |x| x[index * -1 + 3] }.to_a)
  assert_ary("a transpose of a square", [0.0, 3.0, 6.0, 1.0, 4.0, 7.0, 2.0, 5.0, 8.0],
             GPU::SFloat.new(3, 3).seq.map { |x| x[col, row] }.to_a.flatten)
  assert_ary("one coordinate fixed: a row less its first element", [0.0, 1.0, 2.0, 3.0] * 3,
             img.map { |x| x - x[row, 0] }.to_a.flatten)
  assert_ary("both fixed: the last element less each", (0...12).map { |v| 11.0 - v },
             img.map { |x| x[2, 3] - x }.to_a.flatten)
  # Coordinates are whole numbers: row / 2 is a whole row over floats too.
  assert_ary("x[row / 2, col / 2] enlarges two times", [0, 0, 1, 1, 0, 0, 1, 1, 4, 4, 5, 5],
             img.map { |x| x[row / 2, col / 2] }.to_a.flatten)
  assert_ary("...and a float inside a coordinate is a float", [1.0, 1.0, 1.0, 2.0],
             a.map { |x| x[int32(index / 2 * 0.75)] }.to_a)
  # From another array.
  assert_ary("an Int32 array of coordinates", [4.0, 2.0, 1.0, 1.0],
             GPU::Int32[3, 1, -5, 0].map2(a) { |i, x| x[i] }.to_a)
  assert_ary("...broadcast along the rows, and of floats", [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10],
             GPU.fuse { |x, y| x[row, int32(y)] }.call(img, GPU::SFloat[9, 0, 1, 2]).to_a.flatten)
end

def test_neighbour_blocks
  img = GPU::SFloat.new(3, 4).seq
  flat = (0...12).to_a

  # Loops.
  want = [0] * 12
  (-1..1).each do |dr|
    (-1..1).each { |dc| reference_at(flat, [3, 4], [dr, dc], :reflect).each_with_index { |v, i| want[i] += v } }
  end
  box = GPU.fuse(boundary: :reflect) do |x|
    iterate(0, 3) { |s, i| iterate(s, 3) { |t, j| t + x.at(i - 1, j - 1) } }
  end
  got = nil
  used = dispatches { got = box.call(img) }
  assert_ary("a 3 x 3 box in two loops", want, got.to_a.flatten)
  assert_true("...is one dispatch", used == ["fuse"], used.inspect)
  got = img.map(boundary: :reflect) do |x|
    [-1, 0, 1].map { |dr| [-1, 0, 1].map { |dc| x.at(dr, dc) } }.flatten.inject { |s, v| s + v }
  end
  assert_ary("...and unrolled by Ruby", want, got.to_a.flatten)
  assert_ary("a neighbour in a loop and after it", [9.0, 12.0, 12.0],
             GPU::SFloat[1, 3, 4].map { |x| iterate(0, 2) { |s, i| s + x.at(1) } + x.at(1) }.to_a)
  assert_ary("...before it and in it", [9.0, 12.0, 12.0],
             GPU::SFloat[1, 3, 4].map { |x| x.at(1) + iterate(0, 2) { |s, i| s + x.at(1) } }.to_a)
  assert_ary("the neighbour of a loop's result", [4.0, 4.0, 4.0, 4.0],
             GPU::SFloat[1, 2, 3, 4].map { |x| x.at(iterate(0, 3) { |n, i| n + i }) }.to_a)
  # A loop of whole numbers is one in an offset, and one of floats among them.
  got = GPU::SFloat[1, 2, 3, 4].map do |x|
    n = iterate(0, 2) { |s, i| s + (i + 1) / 2 }
    x.at(n + 1) + n
  end
  assert_ary("a loop in an offset and out of it", [4.5, 5.5, 5.5, 5.5], got.to_a)

  # Conditions, numbers and several arrays.
  assert_ary("where: a local maximum", [0.0, 1.0, 0.0, 0.0, 1.0],
             GPU::SFloat[1, 5, 2, 3, 9].map { |x| where((x >= x.at(-1)) & (x >= x.at(1)), 1, 0) }.to_a)
  step = GPU.fuse { |u, k| u + (u.at(-1) - u * 2 + u.at(1)) * k }
  rod = step.call(GPU::SFloat[0, 4, 0, 0], 0.25)
  assert_ary("a heat step, with its coefficient as an argument", [1.0, 2.0, 1.0, 0.0], rod.to_a)
  assert_ary("...and the next", [1.25, 1.5, 1.0, 0.25], step.call(rod, 0.25).to_a)
  assert_ary("map2: a neighbour of each", reference_at(flat, [3, 4], [0, 1], :wrap).map { |v| v + 10 },
             img.map2(GPU::SFloat.new(3, 4).fill(10), boundary: :wrap) { |x, y| x.at(0, 1) + y.at(1, 0) }.to_a.flatten)
  assert_ary("four arguments, with arity:", [14.0, 4.0, 21.0],
             GPU.fuse(arity: 4, boundary: :zero) { |*v| v[0].at(1) * v[3] + v[1].at(-1) + v[2] }
                .call(GPU::SFloat[0, 2, 1], GPU::SFloat[1, 20, 0], GPU::SFloat[4, -2, 1], 5).to_a)
  assert_ary("four arrays of GPU.kernel", [14.0, 4.0, 21.0],
             GPU.kernel(boundary: :zero) { |a, b, c, d| a.at(1) * d.at(0) + b.at(-1) + c }
                .call(GPU::SFloat[0, 2, 1], GPU::SFloat[1, 20, 0], GPU::SFloat[4, -2, 1], GPU::SFloat[5, 5, 5]).to_a)

  # A broadcast array has the neighbours it would have if it were written out
  # in full.
  across = GPU::SFloat[1, 2, 3, 4]
  down = GPU::SFloat.cast([[1], [2], [3]])
  BOUNDARIES.each do |mode|
    f = GPU.fuse(boundary: mode, cval: mode == :zero ? 9 : nil) { |x, a, d| x * 0 + a.at(1, -1) * 10 + d.at(1, -1) }
    p = reference_at([1, 2, 3, 4] * 3, [3, 4], [1, -1], mode, 9)
    q = reference_at([1] * 4 + [2] * 4 + [3] * 4, [3, 4], [1, -1], mode, 9)
    assert_ary("#{mode}: neighbours of broadcast arrays", (0...12).map { |i| p[i] * 10 + q[i] },
               f.call(img, across, down).to_a.flatten)
  end
  assert_true("no elements, no neighbours",
              GPU::SFloat.new(0).map { |x| x.at(1) }.to_a == [] &&
              GPU::SFloat.new(0, 3).map { |x| x.at(1, 1) }.shape == [0, 3] &&
              GPU.fuse(boundary: :wrap) { |x| x.at(1, 1) }.call(GPU::SFloat.new(3, 0)).shape == [3, 0])
end

def test_neighbour_reductions
  img = GPU::SFloat.new(3, 4).seq
  variation = GPU.kernel(reduce: :sum) { |x| abs(x.at(0, 1) - x) + abs(x.at(1, 0) - x) }
  got = nil
  used = dispatches { got = variation.call(img) }
  assert_near("reduce: :sum of a stencil", 9.0 + 32, got)
  assert_true("...is one dispatch", used == ["kernel"], used.inspect)
  assert_near("reduce: :max", 4.0, GPU.kernel(reduce: :max) { |x| x.at(1, 0) - x }.call(img))
  assert_near("reduce: :min over several workgroups", -999.0,
              GPU.kernel(reduce: :min, boundary: :wrap) { |x| x.at(1) - x }.call(GPU::SFloat.new(1000).seq))
  assert_near("reduce: of a UInt8", 5.0 + 5, GPU.kernel(reduce: :sum) { |x| x.at(1) }.call(GPU::UInt8[1, 5]))
  assert_near("sum { } with boundary:", 66.0, img.sum(boundary: :wrap) { |x| x.at(1, 1) })
  assert_near("sum { } with boundary: and cval:", 354.0, img.sum(boundary: :zero, cval: 100) { |x| x.at(0, 1) })
  assert_ary("sum(axis: 0) { }", [20.0, 23.0, 26.0, 29.0], img.sum(axis: 0) { |x| x.at(1, 0) }.to_a)
  assert_ary("sum(axis: 1) { }", [6.0 + 300, 18.0 + 300, 30.0 + 300],
             img.sum(axis: 1, boundary: :zero, cval: 300) { |x| x.at(0, 1) }.to_a)
  assert_ary("reduce: :max with axis: 1", [3.0, 7.0, 11.0],
             GPU.kernel(reduce: :max, axis: 1) { |x| x.at(0, 1) }.call(img).to_a)
  assert_near("axis: 0 of one dimension is a number", 12.5,
              GPU.kernel(reduce: :sum, axis: 0) { |x| x.at(1) }.call(GPU::SFloat[1, 2, 3.5, 3.5]))

  shape = [3, 4, 5]
  flat = distinct(60)
  moved = reference_at(flat, shape, [1, -1, 2], :reflect)
  want = (0...3).map { |i| (0...5).map { |k| (0...4).inject(0) { |s, j| s + moved[(i * 4 + j) * 5 + k] } } }
  got = GPU::SFloat.cast(flat).reshape(*shape).sum(axis: 1, boundary: :reflect) { |x| x.at(1, -1, 2) }
  assert_true("sum(axis: 1) { } of a volume", got.to_a == want, got.to_a.inspect)
end

def test_neighbour_shaders
  # The shape is push constants: however many shapes a stencil is called with,
  # glslangValidator (or the table of precompiled kernels) is asked once.
  compiled = -> { GPU::Kernel.aot_hits + GPU::Kernel.aot_misses }
  shapes = [[1, 1], [1, 7], [7, 1], [2, 3], [20, 30]]
  before = compiled.call
  f = GPU.fuse { |x| x.at(-1, 1) * 3 - x.at(1, 0) }
  k = GPU.kernel { |x| x.at(-1, 1) * 3 - x.at(1, 0) }
  wrong = shapes.reject do |shape|
    flat = distinct(shape[0] * shape[1])
    p = reference_at(flat, shape, [-1, 1], :clamp)
    q = reference_at(flat, shape, [1, 0], :clamp)
    want = (0...flat.size).map { |i| p[i] * 3 - q[i] }
    x = GPU::SFloat.cast(flat).reshape(*shape)
    [f.call(x), k.call(x), x.map { |v| v[row - 1, col + 1] * 3 - v[row + 1, col] }].all? { |r| r.to_a.flatten == want }
  end
  assert_true("five shapes, by GPU.fuse, GPU.kernel and map", wrong.empty?, "wrong at #{wrong.inspect}")
  assert_true("...from one shader of GPU.fuse and one of GPU.kernel", compiled.call - before == 2,
              "#{compiled.call - before} compiled")
  n = compiled.call
  each_length = GPU.fuse(boundary: :reflect) { |x| x.at(3) - x.at(-3) }
  (1..6).each { |len| each_length.call(GPU::SFloat.new(len).seq) }
  assert_true("...and one for six lengths of one dimension", compiled.call - n == 1, "#{compiled.call - n} compiled")

  # A row, a column and an element that several terms use are found once.
  box = GPU.kernel_source { |x| (-1..1).map { |dr| (-1..1).map { |dc| x.at(dr, dc) } }.flatten.inject { |s, v| s + v } }
  main = box[box.index("void main")..-1]
  assert_true("a 3 x 3 stencil loads nine elements and finds two rows and two columns",
              main.split("a[").size - 1 == 9 && main.split("at_clamp(").size - 1 == 4, main)
  twice = GPU.kernel_source { |x| (x.at(1) - x) * (x.at(1) - x) }
  assert_true("a neighbour used twice is loaded once", twice.split("a[").size - 1 == 3, twice)   # its declaration too

  # The number of dimensions belongs to the block.
  k = GPU.kernel { |x| x.at(1, 0) }
  assert_true("Kernel#ndim: the dimensions of the block's neighbours",
              k.ndim == 2 && k.variant(1).ndim == 2 && GPU.kernel { |x| x + row }.ndim.nil?,
              [k.ndim, k.variant(1).ndim].inspect)
  assert_raise_with("Kernel#ndim= takes the dimensions an array can have", ArgumentError, "0 to 4", "got 5") { k.ndim = 5 }
  assert_true("an expression with neighbours can be inspected",
              GPU.fuse(boundary: :zero, cval: 9) { |x| x.at(0, 1) + x[row, 3, boundary: :wrap] }.expr.inspect ==
              "(+ (at x 0 1 :zero 9) (at x 0 [3] :wrap))",
              GPU.fuse(boundary: :zero, cval: 9) { |x| x.at(0, 1) + x[row, 3, boundary: :wrap] }.expr.inspect)
end

def test_neighbour_errors
  a = GPU::SFloat[1, 2, 3, 4]
  img = GPU::SFloat.new(3, 4).seq

  # Modes.
  modes = [":mirror", ":clamp, :zero, :reflect or :wrap"]
  assert_raise_with("an unknown boundary: in x.at -> ArgumentError", ArgumentError, *modes) do
    a.map { |x| x.at(1, boundary: :mirror) }
  end
  assert_raise_with("...in x[...]", ArgumentError, *modes) { a.map { |x| x[index + 1, boundary: :mirror] } }
  assert_raise_with("...of GPU.fuse", ArgumentError, *modes) { GPU.fuse(boundary: :mirror) { |x| x } }
  assert_raise_with("...of GPU.kernel", ArgumentError, *modes) { GPU.kernel(boundary: :mirror) { |x| x } }
  assert_raise_with("...of GPU.kernel_source", ArgumentError, *modes) { GPU.kernel_source(boundary: :mirror) { |x| x } }
  assert_raise_with("...of map", ArgumentError, *modes) { a.map(boundary: :mirror) { |x| x } }
  assert_raise_with("...of map2", ArgumentError, *modes) { a.map2(a, boundary: :mirror) { |x, y| x } }
  assert_raise_with("...of sum", ArgumentError, *modes) { a.sum(boundary: :mirror) { |x| x } }
  assert_raise_with("a String is no mode", ArgumentError, "\"wrap\"") { GPU.fuse(boundary: "wrap") { |x| x } }
  assert_raise_with("nor is nil", ArgumentError, "nil") { GPU.kernel(boundary: nil) { |x| x } }
  assert_raise_with("cval: with the default boundary: -> ArgumentError", ArgumentError, "cval:", ":zero", ":clamp") do
    a.map { |x| x.at(1, cval: 5) }
  end
  assert_raise_with("cval: with boundary: :wrap -> ArgumentError", ArgumentError, "cval:", ":zero", ":wrap") do
    GPU.fuse(boundary: :wrap, cval: 5) { |x| x.at(1) }
  end
  assert_raise("cval: is a number", TypeError) { a.map { |x| x.at(1, boundary: :zero, cval: "0") } }

  # Dimensions.
  assert_raise_with("x.at() -> ArgumentError", ArgumentError, "1 to 4", "got 0") { a.map { |x| x.at } }
  assert_raise_with("five offsets -> ArgumentError", ArgumentError, "1 to 4", "got 5") { a.map { |x| x.at(0, 0, 0, 0, 1) } }
  assert_raise_with("one offset for [3, 4] in map -> GPU::ShapeError", GPU::ShapeError, "1 dimension", "[3, 4]") do
    img.map { |x| x.at(1) }
  end
  assert_raise_with("two for [4] in map -> GPU::ShapeError", GPU::ShapeError, "2 dimensions", "[4]") do
    a.map { |x| x[row, col + 1] }
  end
  assert_raise_with("three for [3, 4] in GPU.fuse -> GPU::ShapeError", GPU::ShapeError, "3 dimensions", "has 2") do
    GPU.fuse { |x| x.at(0, 0, 1) }.call(img)
  end
  assert_raise("two for [4] in sum -> GPU::ShapeError", GPU::ShapeError) { a.sum { |x| x.at(0, 1) } }
  assert_raise("two for [4] with axis: -> GPU::ShapeError", GPU::ShapeError) do
    GPU.kernel(reduce: :sum, axis: 0) { |x| x.at(0, 1) }.call(a)
  end
  assert_raise_with("one and two in one block -> ArgumentError", ArgumentError, "in 1 and in 2 dimensions") do
    GPU.fuse { |x| x.at(1) + x.at(0, 1) }
  end
  assert_raise_with("...in two results of one", ArgumentError, "in 2 and in 3 dimensions") do
    GPU.kernel { |x| [x.at(0, 0, 1), x.at(0, 1)] }
  end
  c4 = GPU::SFloat.new(2, 1, 2, 2).seq
  assert_raise_with("a 4-D neighbour of a complex array -> GPU::ShapeError", GPU::ShapeError, "4 dimensions", "1 to 3") do
    GPU.kernel(dtypes: GPU::SComplex) { |c| c.at(0, 0, 0, 1) }
  end
  assert_raise_with("...in GPU.fuse", GPU::ShapeError, "1 to 3") do
    GPU.fuse { |c, x| c.at(0, 0, 0, 1) * x }.call(GPU::SComplex.cast([[1, 2], [3, 4]]), c4)
  end

  # What has neighbours.
  derived = ["computed expression", "input"]
  assert_raise_with("a neighbour of x * 2 -> TypeError", TypeError, "(* x 2)", *derived) { a.map { |x| (x * 2).at(1) } }
  assert_raise_with("(x + 1)[index] -> TypeError", TypeError, "(+ x 1)", *derived) { a.map { |x| (x + 1)[index] } }
  assert_raise_with("a neighbour of a neighbour -> TypeError", TypeError, "(at x 1 :clamp)", *derived) do
    a.map { |x| x.at(1).at(1) }
  end
  assert_raise_with("a neighbour of the index -> TypeError", TypeError, *derived) { a.map { index.at(1) } }
  assert_raise_with("...of a loop's value", TypeError, *derived) { a.map { |x| iterate(x, 2) { |v, i| v.at(1) } } }
  assert_raise_with("...of a number in GPU.fuse", TypeError, "number", "only an array has neighbours") do
    GPU.fuse { |x, k| x + k.at(1) }.call(a, 2.0)
  end

  # Offsets and coordinates.
  assert_raise_with("a Float offset -> TypeError", TypeError, "Integer", "0.5") { a.map { |x| x.at(0.5) } }
  assert_raise_with("a String offset -> TypeError", TypeError, "Integer") { a.map { |x| x.at("1") } }
  assert_raise_with("nil is no offset", TypeError, "Integer") { a.map { |x| x[nil] } }
  assert_raise_with("a float expression -> TypeError", TypeError, "a float", "int32()") { a.map { |x| x.at(x) } }
  assert_raise_with("...as a coordinate", TypeError, "a float", "int32()") { a.map { |x| x[sqrt(index)] } }
  assert_raise_with("a complex one -> TypeError", TypeError, "complex") do
    GPU::SComplex.cast([[1, 2]]).map { |c| c.at(c) }
  end
  assert_raise_with("a condition -> TypeError", TypeError, "condition") { a.map { |x| x.at(x > 1) } }
  assert_raise("an offset beyond 32 bits -> RangeError", RangeError) { a.map { |x| x.at(3_000_000_000) } }

  assert_ary("the arrays are as before", [1.0, 2.0, 3.0, 4.0], a.map { |x| x.at(0) }.to_a)
end

test_neighbours_1d
test_neighbours_2d
test_neighbours_3d_4d
test_neighbour_dtypes
test_neighbour_boundaries
test_neighbour_coordinates
test_neighbour_blocks
test_neighbour_reductions
test_neighbour_shaders
test_neighbour_errors

# ---- summary ----
puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
