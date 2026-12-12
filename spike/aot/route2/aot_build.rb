#!/usr/bin/env ruby
# Route 2: compile the GPU.fuse blocks of a Spinel program at build time.
#
#   ruby aot_build.rb [options] <application directory>
#
# The application is a spin package with bin/*.rb and a dependency on the gpu
# package (spinel-gpu/). For each program this
#
#   1. runs `spinel --emit-types` on it, with the flags `spin flags` gives,
#   2. finds the GPU.fuse blocks and their calls with Prism, as route 1 does,
#      and takes from Spinel's types what the source does not say about an
#      argument: a Float, an Integer, or an array of which class,
#   3. traces the blocks and compiles the GLSL,
#   4. writes <application>/native/precompiled.c, which `spin build` then
#      compiles and links: [package] sources = ["native/*.c"] in spin.toml.
#
#   --tracer T        cruby (the default) or spinel: compile the trace with
#                     Spinel and run it, so that the GLSL is printed by the
#                     engine that will look it up
#   --no-types        do not use Spinel's types (to see what they add)
#   --max-rank N, --dtypes LIST, --signatures LIST    as in route 1
#
# Needs spinel and spin on PATH, Ruby with Prism, and glslangValidator (or
# GLSLANG=): on the build machine only.

require_relative "../lib/aot"
require "optparse"
require "shellwords"

options = { tracer: "cruby", max_rank: 2, dtypes: ["f"], given: nil, types: true }
OptionParser.new do |o|
  o.on("--tracer T") { |v| options[:tracer] = v }
  o.on("--no-types") { options[:types] = false }
  o.on("--signatures LIST") { |v| options[:given] = v.split(",") }
  o.on("--max-rank N", Integer) { |v| options[:max_rank] = v }
  o.on("--dtypes LIST") { |v| options[:dtypes] = v.split(",") }
end.parse!
app = File.expand_path(ARGV[0] || abort("usage: aot_build.rb [options] <application directory>"))
programs = Dir[File.join(app, "bin", "*.rb")].sort
abort "#{app}/bin has no programs" if programs.empty?
out = File.join(app, "aot_out")
FileUtils.mkdir_p(out)
FileUtils.mkdir_p(File.join(app, "native"))

# The -I roots of the application's packages. The --link flags are for the
# linker, and --emit-types links nothing.
flags = Dir.chdir(app) { AOT.run(["spin", "flags"]) }.shellsplit
includes = flags.each_cons(2).select { |a, _| a == "-I" }.map(&:last)
gpu = includes.find { |dir| File.exist?(File.join(dir, "gpu", "kernel.rb")) } ||
      abort("no package on the search path has gpu/kernel.rb")

blocks = []
programs.each do |program|
  types = nil
  if options[:types]
    json = File.join(out, File.basename(program, ".rb") + ".types.json")
    AOT.run(["spinel", *includes.flat_map { |i| ["-I", i] }, "--emit-types", "-o", json, program])
    types = AOT::SpinelTypes.new(json)
  end
  found = AOT.find([program], given: options[:given], max_rank: options[:max_rank],
                              dtypes: options[:dtypes], types: types)
  found.each { |b| b.id += blocks.size }
  blocks.concat(found)
end
kernels = AOT.compile(AOT.trace(blocks, tracer: options[:tracer], include: gpu))
note = "spike/aot/route2/aot_build.rb from #{programs.map { |p| File.basename(p) }.join(', ')}"
File.write(File.join(app, "native", "precompiled.c"), AOT.emit_c(kernels, note))
report = AOT.report(blocks, kernels, tracer: options[:tracer])
File.write(File.join(out, "report.txt"), report)
puts report
