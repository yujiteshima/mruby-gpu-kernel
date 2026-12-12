# Blocks the build tool is tried on. This is not a program to run: it is here
# for what aot_build.rb says about each block (README.md, "Tracing it").

CUTOFF = 0.25
radius = 0.01
gain = 3

def falloff(d2, r2)
  GPU::Expr.wrap(d2) / r2
end

a = GPU::SFloat.new(256).seq
b = GPU::UInt8.new(4, 4)

# 1. A local that is written once, as a number: it becomes a constant.
disc = GPU.fuse { |x, y| where(x * x + y * y < radius, 1.0, 0.0) }
disc.(a.reshape(1, 256), a.reshape(256, 1))

# 2. A constant and a method of the top level: both are copied into the trace.
soft = GPU.fuse { |x| where(x < CUTOFF, 1.0, falloff(x, CUTOFF)) }
soft.(a)

# 3. Arguments whose shapes the source does not show: candidates.
scale = GPU.fuse { |x, k| x * k }
scale.(a, 2.5)
scale.(b, gain)

# 4. A float that CRuby and mruby may print differently.
tiny = GPU.fuse { |x| x * 1.0e-5 + 1e20 + 0.1 + 100.0 / 3 }
tiny.(a.reshape(256))

# 5. The position in the result, and a loop.
ramp = GPU.fuse { |x| iterate(x, 3) { |acc, i| acc * 0.5 + col } }
ramp.(a.reshape(16, 16))

# 6. A local that changes: refused.
level = 1.0
level = level * 2 if ARGV[0]
gate = GPU.fuse { |x| where(x > level, x, 0.0) }
gate.(a)

# 7. An argument count the source does not give: refused.
any = GPU.fuse(arity: ARGV.size) { |*v| v[0] }
