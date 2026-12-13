#!/usr/bin/env ruby
# Damage a table of kernels, for test/aot/damaged.sh:
#
#   ruby test/aot/damage.rb table.c damaged.c
#
# Every record keeps its GLSL, so every kernel is still found, and gets
# SPIR-V that is none, in one of four ways in turn. A table like this is what
# a truncated or badly edited file is; a driver given such bytes may crash.

source, target = ARGV
abort "usage: damage.rb table.c damaged.c" unless source && target
count = 0
text = File.read(source).gsub(/^static const uint32_t (spirv_\d+)\[(\d+)\] = \{\n(.*?)^\};\n/m) do
  name = Regexp.last_match(1)
  words = Regexp.last_match(3).scan(/0x\h{8}/).map { |w| w.to_i(16) }
  case count % 4
  when 0 then words[0] = 0x07230204                       # not the magic number
  when 1 then words = words[0, 8]                         # cut off inside an instruction
  when 2 then words[5] &= 0x0000ffff                      # an instruction of no words
  when 3 then words[5] |= 0xffff0000                      # an instruction longer than the module
  end
  count += 1
  rows = words.each_slice(8).map { |row| "  " + row.map { |w| format("0x%08x", w) }.join(", ") + ",\n" }
  "static const uint32_t #{name}[#{words.size}] = {\n#{rows.join}};\n"
end
abort "damage.rb: no SPIR-V found in #{source}" if count.zero?
File.write(target, text)
puts "damaged #{count} kernel(s)"
