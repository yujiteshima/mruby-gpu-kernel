# The fused kernel of Example 1, as a Spinel binary.
#
#   lowpass_mask [gain]     # writes mask.f32: the mask, float32 [256, 256]
#
# The two lines marked (*) are Example 1's, as they are in lowpass.rb, with
# the mask taken out of the last one. The rest of Example 1 (the camera, fft2,
# the colormap, the PNG) is C in the gems that the Spinel package does not
# have. `scale` is a second kernel, here to show an argument whose kind the
# source does not tell: `gain` is a Float only to a type checker.

require "gpu"

f   = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) } # one kernel (*)
mask = low.(f.reshape(1, 256), f.reshape(256, 1))               # (*)

gain = ARGV.size > 0 ? ARGV[0].to_f : 2.0
scale = GPU.fuse { |x, k| x * k }
scaled = scale.(mask, gain)

puts "engine: #{RUBY_ENGINE}, device: #{GPU.info[:device]}"
puts "kernels linked into this program: #{GPU.precompiled_count}"
puts "low:   #{low.signature(f.reshape(1, 256), f.reshape(256, 1))}, " \
     "from the build: #{low.precompiled?(f.reshape(1, 256), f.reshape(256, 1))}"
puts "scale: #{scale.signature(mask, gain)}, from the build: #{scale.precompiled?(mask, gain)}"
kept = 0
mask.to_a.each { |v| kept += 1 if v == 1.0 }
puts "mask: shape #{mask.shape.inspect}, #{kept} of #{mask.size} frequencies kept"
puts "scaled: sum #{scaled.to_a.sum}"
mask.save("mask.f32")
