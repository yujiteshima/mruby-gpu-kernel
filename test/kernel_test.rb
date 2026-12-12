# mruby-gpu-kernel -- known-value tests. Needs a Vulkan device and
# glslangValidator on PATH.
# Run: mruby test/kernel_test.rb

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
assert_true("tracing builds an expression tree", tree.inspect == "(+ (* x 2.0) 1.0)",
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
            }.inspect == "(iterate x 2 (+ acc 1.0))")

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
            axpy.glsl(2, a3, b3) == axpy.glsl(-7.5, a3, b3) &&
            axpy.glsl(2, a3, b3).include?("float x = pc.s0;"), axpy.glsl(2, a3, b3))
assert_true("a scalar and an array in the same place are two kernels of one fused object",
            axpy.signature(2, a3, b3) == "0:see" && axpy.signature(a3, a3, b3) == "0:eee" &&
            axpy.signatures.sort == ["0:see", "0:ses"], axpy.signatures.inspect)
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
assert_raise("a GPU::SComplex -> TypeError (SFloat only for now)", TypeError) do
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

# one shape, different dtypes: the shader reads float32, so the shorter buffer
# must never be read past its end
f64 = GPU::SFloat.new(64).fill(1)
assert_raise_with("SFloat map2 UInt8 of one shape -> TypeError", TypeError, "GPU::UInt8", "argument 2") do
  f64.map2(GPU::UInt8.new(64).fill(1)) { |x, y| y }
end
assert_raise("UInt8 map2 SFloat -> TypeError", TypeError) do
  GPU::UInt8.new(64).fill(1).map2(f64) { |x, y| x + y }
end
assert_raise("SFloat map2 UInt16 -> TypeError", TypeError) do
  f64.map2(GPU::UInt16.new(64).fill(1)) { |x, y| y }
end
assert_raise("SFloat.dot(UInt8) -> TypeError", TypeError) { f64.dot(GPU::UInt8.new(64).fill(1)) }
assert_raise("UInt8.dot(SFloat) -> TypeError", TypeError) { GPU::UInt8.new(64).fill(1).dot(f64) }
assert_raise("a two-input GPU.kernel with an Int32 -> TypeError", TypeError) do
  GPU.kernel { |x, y| x + y }.call(f64, GPU::Int32.new(64).fill(1))
end
assert_raise("map over a UInt8 -> TypeError", TypeError) { GPU::UInt8.new(64).fill(1).map { |x| x } }
assert_raise("sum { } over a UInt16 -> TypeError", TypeError) { GPU::UInt16.new(64).fill(1).sum { |x| x } }
assert_raise("65,536 elements, with other arrays around the short one -> TypeError", TypeError) do
  around = []
  4.times { around << GPU::SFloat.new(65536).fill(12345.0) }
  short = GPU::UInt8.new(65536).fill(0)
  4.times { around << GPU::SFloat.new(65536).fill(12345.0) }
  GPU::SFloat.new(65536).fill(0.0).map2(short) { |x, y| y }
end
# Before this, these ran and returned garbage: a kernel counted elements as
# bytes / 4 and wrote a one-dimensional float32 result into the input's class.
assert_raise("Int32.dot(Int32) -> TypeError", TypeError) { GPU::Int32[1, 2, 3].dot(GPU::Int32[1, 2, 3]) }
assert_raise("sum { } over a UInt8 -> TypeError", TypeError) { GPU::UInt8[1, 2, 3, 4].sum { |x| x } }
assert_raise("map over an Int32 -> TypeError", TypeError) { GPU::Int32[1, 2, 3, 4].map { |x| x * 2 } }
assert_raise("map over a UInt8 of 8 elements -> TypeError", TypeError) do
  GPU::UInt8[1, 2, 3, 4, 5, 6, 7, 8].map { |x| x + 1 }
end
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
col = GPU::SFloat.new(rows).seq.reshape(rows, 1)        # [N, 1]
row = GPU::SFloat.new(cols).seq.reshape(1, cols)        # [1, M]
grid = GPU::SFloat.new(rows * cols).seq.reshape(rows, cols)
plus = GPU.fuse { |x, y| x * 100 + y }

r = plus.call(col, row)
assert_true("[N, 1] with [1, M] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...with every pair", (0...rows * cols).map { |i| (i / cols) * 100.0 + i % cols }, flat.call(r))
r = plus.call(row, col)
assert_true("[1, M] with [N, 1] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...with every pair", (0...rows * cols).map { |i| (i % cols) * 100.0 + i / cols }, flat.call(r))
r = plus.call(grid, GPU::SFloat.new(cols).seq)
assert_true("[N, M] with [M] -> [N, M]", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...the row repeats", (0...rows * cols).map { |i| i * 100.0 + i % cols }, flat.call(r))
r = plus.call(GPU::SFloat.new(cols).seq, grid)
assert_ary("[M] with [N, M]", (0...rows * cols).map { |i| (i % cols) * 100.0 + i }, flat.call(r))
r = plus.call(grid, col)
assert_ary("[N, M] with [N, 1]", (0...rows * cols).map { |i| i * 100.0 + i / cols }, flat.call(r))
r = plus.call(grid, 0.5)
assert_true("[N, M] with a scalar keeps the shape", r.shape == [rows, cols], r.shape.inspect)
assert_ary("...and the values", (0...rows * cols).map { |i| i * 100.0 + 0.5 }, flat.call(r))
r = plus.call(grid, grid)
assert_true("[N, M] with [N, M]", r.shape == [rows, cols] && plus.signature(grid, grid) == "0:ee")
r = plus.call(GPU::SFloat.new(cols).seq, GPU::SFloat.new(cols).seq.reshape(1, cols))
assert_true("[M] with [1, M] -> [1, M], and nothing is stretched",
            r.shape == [1, cols] && plus.signature(row, GPU::SFloat.new(cols).seq) == "0:ee",
            r.shape.inspect)
r = GPU.fuse { |x, y, z| x + y * 10 + z * 100 }.call(grid, col, row)
assert_ary("three shapes in one call",
           (0...rows * cols).map { |i| i + (i / cols) * 10.0 + (i % cols) * 100.0 }, flat.call(r))
cube = GPU::SFloat.new(2 * 3 * 4).seq.reshape(2, 3, 4)
r = plus.call(cube, GPU::SFloat.new(3).seq.reshape(3, 1))
assert_true("[2, 3, 4] with [3, 1] -> [2, 3, 4]", r.shape == [2, 3, 4], r.shape.inspect)
assert_ary("...the middle axis", (0...24).map { |i| i * 100.0 + (i / 4) % 3 }, flat.call(r))
assert_true("one shader for [N, 1] with [1, M], whatever N and M are",
            plus.signature(col, row) == "2:bb" &&
            plus.glsl(col, row) == plus.glsl(GPU::SFloat.new(300).seq.reshape(300, 1),
                                             GPU::SFloat.new(2).seq.reshape(1, 2)))
assert_true("broadcasting is still one dispatch",
            dispatches { plus.call(col, row).to_a } == ["fuse"])
assert_raise_with("[N, M] with [N] -> GPU::ShapeError with the shapes",
                  GPU::ShapeError, "[5, 7]", "[5]") { plus.call(grid, GPU::SFloat.new(rows).seq) }
assert_raise_with("[N, 1] with [M, K] -> GPU::ShapeError", GPU::ShapeError, "[5, 1]", "[7, 5]") do
  plus.call(col, GPU::SFloat.new(rows * cols).seq.reshape(cols, rows))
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

# ---- summary ----
puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
