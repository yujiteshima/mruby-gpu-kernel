# GPU.fuse as Example 1 uses it (mruby-gpu-examples, example1/lowpass.rb):
# one kernel for a mask over two broadcast frequency arrays, its signature,
# its GLSL, and the mask it computes.
require "gpu_kernel" if RUBY_ENGINE == "spinel"

f = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) } # one kernel
row = f.reshape(1, 256)
col = f.reshape(256, 1)
puts low.signature(row, col)
puts low.glsl(row, col)
mask = low.(row, col)
puts mask.class
puts mask.shape.inspect
puts mask.sum.to_i
puts low.signatures.inspect
