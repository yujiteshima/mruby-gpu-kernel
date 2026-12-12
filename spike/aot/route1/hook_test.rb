# What the hook in GPU.fused_kernel does, with glslang unavailable:
#
#   ruby aot_build.rb --out out /path/to/example1/lowpass.rb
#   PATH=/nonexistent GLSLANG=/nonexistent/glslangValidator mruby -r out/precompiled.rb hook_test.rb
#
# out/precompiled.rb holds Example 1's kernel, signature 2:bb. The last line
# is ALL TESTS PASSED when every check passed.

$failed = 0
def check(what, ok)
  puts "#{ok ? 'PASS' : 'FAIL'} #{what}"
  $failed += 1 unless ok
end

check "the table has one kernel", GPU.precompiled.size == 1

f = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }

# A call the build step compiled for: it runs, without glslang.
mask = low.(f.reshape(1, 256), f.reshape(256, 1))
check "2:bb comes from the table", low.signatures == ["2:bb"] && mask.shape == [256, 256]
check "and gives the mask (2061 of 65536 kept)", mask.sum == 2061.0

# A call it did not compile for falls back to the run-time compile, which
# says what is missing.
begin
  low.(f, f)
  check "0:ee is not in the table and needs glslang", false
rescue GPU::CompileError => e
  check "0:ee is not in the table and needs glslang",
        e.message.include?("must be compiled when the program runs")
end

# Another block is not served by this block's SPIR-V: the key is the GLSL.
other = GPU.fuse { |x, y| where(x * x + y * y < 0.02, 1.0, 0.0) }
begin
  other.(f.reshape(1, 256), f.reshape(256, 1))
  check "another block with the same signature is not in the table", false
rescue GPU::CompileError
  check "another block with the same signature is not in the table", true
end

# What is not SPIR-V is refused when it is used.
GPU.precompile(other.glsl(f.reshape(1, 256), f.reshape(256, 1)), "not SPIR-V at all, but long enough")
begin
  other.(f.reshape(1, 256), f.reshape(256, 1))
  check "bytes that are not SPIR-V are refused", false
rescue ArgumentError => e
  check "bytes that are not SPIR-V are refused", e.message.include?("not SPIR-V")
end

puts $failed == 0 ? "ALL TESTS PASSED" : "#{$failed} FAILED"
