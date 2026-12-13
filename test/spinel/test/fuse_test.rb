# GPU.fuse as Example 1 uses it (mruby-gpu-examples, example1/lowpass.rb):
# one kernel for a mask over two broadcast frequency arrays, its signature,
# its GLSL, and the mask it computes. Then a subclass of GPU::Fused whose
# @kernels has a default that calls another GPU::Fused first.
require "gpu_kernel" if RUBY_ENGINE == "spinel"

# Finding a call's kernel runs the default of @kernels here, and that Ruby
# plans a call of its own. The call plans again after the lookup, so each
# call dispatches its own arguments.
class WarmFused < GPU::Fused
  def initialize(tree, arity, other)
    super(tree, arity)
    @warmed = []
    @kernels = Hash.new do |h, sig|
      @warmed = other.call(GPU::SFloat[7, 8, 9, 10]).to_a
      h[sig] = specialize(sig)
    end
  end

  attr_reader :warmed
end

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

warm = WarmFused.new(GPU.fuse { |x| x + 1 }.expr, 1, GPU.fuse { |x| x * 100 })
a = GPU::SFloat[1, 2, 3, 4]
puts warm.call(a).to_a.map { |v| v.to_i }.inspect   # its own: a + 1
puts warm.warmed.map { |v| v.to_i }.inspect         # the other call's
puts warm.call(a).to_a.map { |v| v.to_i }.inspect   # the kernel is in @kernels now
puts warm.signatures.inspect
