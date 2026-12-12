#!/usr/bin/env ruby
# Route 1: compile the GPU.fuse blocks of mruby programs at build time.
#
#   ruby aot_build.rb [options] program.rb ...
#
#   --out DIR            where to write (the default is ./aot_out):
#                          precompiled.rb                  GPU.precompile(glsl, spirv) for each kernel
#                          mruby-gpu-kernel-precompiled/   the same as an mrbgem, for conf.gem
#                          report.txt                      what was found, and how
#                          kernel-<n>.comp, .spv           each kernel, to look at
#   --tracer mruby=PATH  trace with that mruby (it must have mruby-gpu-kernel)
#                        instead of CRuby; the GLSL is then printed by the
#                        interpreter that will look it up
#   --signatures A,B     these signatures for every call, instead of the ones
#                        the tool works out
#   --max-rank N         when a call's shapes are not known, the highest rank
#                        to compile for (the default is 2)
#   --dtypes f,b,w,i     when an array's dtype is not known, the dtypes to
#                        compile for (the default is f, float32)
#
# Needs Ruby with Prism and glslangValidator (or GLSLANG=), on the build
# machine only.

require_relative "../lib/aot"
require "optparse"

options = { out: "aot_out", tracer: "cruby", max_rank: 2, dtypes: ["f"], given: nil }
OptionParser.new do |o|
  o.on("--out DIR") { |v| options[:out] = v }
  o.on("--tracer T") { |v| options[:tracer] = v.sub(/\Amruby=/, "") }
  o.on("--signatures LIST") { |v| options[:given] = v.split(",") }
  o.on("--max-rank N", Integer) { |v| options[:max_rank] = v }
  o.on("--dtypes LIST") { |v| options[:dtypes] = v.split(",") }
end.parse!
abort "usage: aot_build.rb [options] program.rb ..." if ARGV.empty?

blocks = AOT.find(ARGV, given: options[:given], max_rank: options[:max_rank], dtypes: options[:dtypes])
kernels = AOT.compile(AOT.trace(blocks, tracer: options[:tracer]))
note = "spike/aot/route1/aot_build.rb from #{ARGV.map { |p| File.basename(p) }.join(', ')}"

out = options[:out]
FileUtils.mkdir_p(out)
File.write(File.join(out, "precompiled.rb"), AOT.emit_ruby(kernels, note))
AOT.emit_gem(File.join(out, "mruby-gpu-kernel-precompiled"), kernels, note)
AOT.table(kernels).each_with_index do |k, i|
  File.binwrite(File.join(out, "kernel-#{i}.comp"), k.glsl)
  File.binwrite(File.join(out, "kernel-#{i}.spv"), k.spirv)
end
report = AOT.report(blocks, kernels, tracer: options[:tracer])
File.write(File.join(out, "report.txt"), report)
puts report
