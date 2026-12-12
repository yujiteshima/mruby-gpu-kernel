# The mask of Example 1 from mruby and the real gems, to compare with the
# Spinel binary's mask.f32:
#
#   mruby mask_mruby.rb     # writes mask_mruby.f32, float32 [256, 256]

f   = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
mask = low.(f.reshape(1, 256), f.reshape(256, 1))
File.open("mask_mruby.f32", "wb") do |file|
  mask.to_a.each { |row| file.write(row.pack("e*")) }
end
puts "mruby: signature #{low.signature(f.reshape(1, 256), f.reshape(256, 1))}, shape #{mask.shape.inspect}"
