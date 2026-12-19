# Arrays and kernels that nothing holds, while the GPU works: 1,500 rounds of
# GPU.fuse, map and a reduction over temporaries, with a collection every 64
# rounds, kernels compiled from GLSL and dropped, and every result checked.
# Run with GPU_CORE_GC_STRESS=1 as well, which collects before every creation
# of a buffer: an array or a kernel in use that nothing reaches is then freed
# at once. mruby runs this program too and must print the same bytes
# (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

low = GPU.fuse { |x, y| where(x * x + y * y < 2.0, 1.0, 0.0) }
scale = GPU.fuse { |x, s| x * s + 1.0 }
bad = 0
i = 0
while i < 1500
  n = 64 + i % 7
  x = GPU::SFloat.new(n).seq
  # x * 2 + 1, then the mask of the values within sqrt(2) of 0 after a shift.
  y = scale.(x, 2.0)
  m = low.(GPU::SFloat.new(1, n).seq - 1.0, GPU::SFloat.zeros(3, 1))
  s = y.map { |v| v - 1.0 }.sum { |v| v * 0.5 }
  # (2 * 0 + ... + 2 * (n - 1)) / 2 = n * (n - 1) / 2; the mask has 3 rows of
  # the values -1, 0, 1 under 2.0: 3 * 3 ones.
  bad += 1 unless s.to_i == n * (n - 1) / 2 && m.sum.to_i == 9 && m.shape == [3, n]
  GC.start if i % 64 == 0
  i += 1
end
puts "rounds with a wrong result: #{bad}"

# Kernels compiled and dropped: their pipelines are given back when they are
# collected.
sources = (1..6).map { |j| GPU.kernel_source { |x| x * j + 0.5 } }
results = []
j = 0
while j < 40
  k = GPU::Kernel.compile(sources[j % 6], 1, 0)
  results << k.call(GPU::SFloat[2]).to_a[0]
  GC.start if j % 8 == 0
  j += 1
end
expected = (0...40).map { |jj| 2 * (jj % 6 + 1) + 0.5 }
puts "kernels compiled and dropped, results right: #{results == expected}"

# GPU::Fused objects made and dropped. Their kernel is compiled once: GPU.fuse
# keeps the kernels it compiles by their source, and the 50 objects come to
# the same GLSL.
dropped = 0
j = 0
while j < 50
  f = GPU.fuse { |x| x - 1.0 }
  dropped += 1 if f.(GPU::SFloat[j]).to_a[0] == j - 1
  j += 1
end
GC.start
puts "fused objects made and dropped: #{dropped}"
