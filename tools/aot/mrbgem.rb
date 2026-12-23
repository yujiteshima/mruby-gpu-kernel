# The table of kernels, as part of the mruby build. mrbgem.rake loads this.
#
# The gem is always built with exactly one table (src/core/gpu_kernel_aot.h):
#
#   the empty one       src/core/gpu_kernel_aot_default.c, the core's weak
#                       default; nothing was asked for
#   one made here       GPU_KERNEL_PRECOMPILE names the programs, or the
#                       build_config.rb says `precompile 'program.rb'`
#   one made elsewhere  GPU_KERNEL_TABLE names the C file, or the
#                       build_config.rb says `kernel_table 'table.c'`
#
# Making a table needs an mruby that has this gem, to trace the blocks: the
# text of a kernel has to be what the program prints on the device. In a
# build for the machine that builds, that is the mruby being built. But that
# mruby is linked with the table, so it cannot make it. The tracer is
# therefore a second executable, linked from the same objects with the empty
# table in place of the one that is being made. In a cross build the tracer is
# the host build's mruby. GPU_KERNEL_TRACER names another one.

require 'digest'
require 'rbconfig'

module GPUKernelAOTBuild
  module_function

  # An environment variable that is set and not empty. `VAR= rake` sets it to
  # "", which is true in Ruby, and File.expand_path("") is the current
  # directory.
  def env(name)
    value = ENV[name]
    value.nil? || value.strip.empty? ? nil : value
  end

  def setup(spec)
    dir = "#{spec.build_dir}/aot"
    core = "#{spec.dir}/src/core"
    state = { spec: spec, dir: dir, empty: "#{core}/gpu_kernel_aot_default.c" }
    state[:source] = state[:empty]
    header = "#{core}/gpu_kernel_aot.h"

    # The table's object, whichever table it is. It is made again when another
    # table is chosen, although that table's file may be the older one: the
    # choice is written to a file, which changes only when the choice does.
    choice = "#{dir}/table.choice"
    object = spec.objfile("#{dir}/table")
    state[:object] = object
    Rake::FileTask.define_task object => [state[:empty], header, choice] do |t|
      spec.cc.run t.name, state[:source], [], [core]
    end
    written(choice, "gpu_kernel_aot_choice:#{spec.build.name}") { state[:source] }
    spec.objs << object

    # The core's object, with the run-time compile or without it
    # (GPU_KERNEL_AOT_ONLY). mruby makes an object again when its source, a
    # header, mrbgem.rake or the build_config.rb changes, and a variable is
    # none of them: a build directory would keep the object of the build
    # before, which starts processes. So this object also depends on what the
    # compiler is told about GPU_KERNEL_AOT_ONLY, wherever that is said.
    only = "#{dir}/core.aot_only"
    source = "#{core}/gpu_kernel_core.c"
    Rake::FileTask.define_task spec.objfile("#{spec.build_dir}/src/core/gpu_kernel_core") =>
                               [source, *Dir["#{core}/*.h"], "#{spec.dir}/mrbgem.rake", MRUBY_CONFIG, only] do |t|
      spec.cc.run t.name, source
    end
    written(only, "gpu_kernel_aot_only:#{spec.build.name}") do
      "#{spec.cc.command} #{spec.cc.all_flags}".scan(/\S*GPU_KERNEL_AOT_ONLY\S*/).join(' ')
    end

    # The empty table again, under a name of its own, for the tracer.
    state[:empty_object] = spec.objfile("#{dir}/table_empty")
    Rake::FileTask.define_task state[:empty_object] => [state[:empty], header] do |t|
      spec.cc.run t.name, state[:empty], [], [core]
    end

    spec.define_singleton_method(:precompile) do |*programs|
      if GPUKernelAOTBuild.env('GPU_KERNEL_PRECOMPILE') || GPUKernelAOTBuild.env('GPU_KERNEL_TABLE')
        next   # the environment has the last word
      end
      GPUKernelAOTBuild.precompile(state, programs.flatten)
    end
    spec.define_singleton_method(:kernel_table) do |path|
      if GPUKernelAOTBuild.env('GPU_KERNEL_PRECOMPILE') || GPUKernelAOTBuild.env('GPU_KERNEL_TABLE')
        next
      end
      GPUKernelAOTBuild.given(state, path)
    end

    programs = env('GPU_KERNEL_PRECOMPILE')
    table = env('GPU_KERNEL_TABLE')
    if programs && table
      fail 'mruby-gpu-kernel: GPU_KERNEL_PRECOMPILE and GPU_KERNEL_TABLE are both set; ' \
           'name the programs, or a table that is already made'
    end
    precompile(state, programs.split(File::PATH_SEPARATOR)) if programs
    given(state, table) if table
  end

  # A file that holds the block's text, for what has to be made again when the
  # text is another one: the file is written only then. `task` asks for the
  # text in every build, after the whole build_config.rb was read.
  def written(file, task)
    Rake::FileTask.define_task file => task
    Rake::Task.define_task task do |t|
      def t.timestamp; Time.at(0) end
      text = yield
      unless File.exist?(file) && File.read(file) == text
        FileUtils.mkdir_p File.dirname(file)
        File.write(file, text)
      end
    end
  end

  # Make `source` the gem's table.
  def use(state, source)
    state[:source] = source
    Rake::Task[state[:object]].enhance([source])
  end

  # A table that was made elsewhere, for a build machine that cannot make it
  # (no Ruby with Prism).
  def given(state, path)
    source = File.expand_path(path)
    fail "mruby-gpu-kernel: the table #{source} is not a file" unless File.file?(source)
    use(state, source)
  end

  # A table made here, from these programs.
  def precompile(state, programs)
    spec = state[:spec]
    programs = programs.map { |p| File.expand_path(p) }
    missing = programs.reject { |p| File.file?(p) }
    fail "mruby-gpu-kernel: no such program to precompile: #{missing.join(', ')}" unless missing.empty?

    # Named after the programs: another list of programs is another table.
    name = Digest::SHA256.hexdigest(programs.join("\n"))[0, 12]
    source = "#{state[:dir]}/gpu_kernel_aot_table_#{name}.c"
    report = "#{state[:dir]}/gpu_kernel_aot_report.txt"
    tool = "#{spec.dir}/tools/aot/gpu-kernel-aot"
    # What the table depends on: the programs, the tool, and the gem's own
    # code, which decides the GLSL and the signatures.
    # And the settings: they are no files, so they are written to one, which
    # changes only when a setting does. Without it a build with another
    # GPU_KERNEL_DTYPES would keep the table of the build before.
    ruby = env('GPU_KERNEL_RUBY') || RbConfig.ruby
    dtypes = env('GPU_KERNEL_DTYPES')
    settings = "#{state[:dir]}/table.settings"
    text = "ruby #{ruby}\ndtypes #{dtypes}\nglslang #{env('GLSLANG')}\ntracer #{env('GPU_KERNEL_TRACER')}\n"
    unless File.exist?(settings) && File.read(settings) == text
      FileUtils.mkdir_p state[:dir]
      File.write(settings, text)
    end
    inputs = programs + Dir["#{spec.dir}/tools/aot/*"] + Dir["#{spec.dir}/mrblib/*.rb"] +
             Dir["#{spec.dir}/src/*.{c,h}"] + Dir["#{spec.dir}/src/core/*.{c,h}"] +
             [MRUBY_CONFIG, settings]
    Rake::FileTask.define_task source => inputs do |t|
      tracer = GPUKernelAOTBuild.tracer(state)
      FileUtils.mkdir_p File.dirname(t.name)
      command = [ruby, tool, '--mruby', tracer, '--out', t.name, '--report', report]
      command += ['--dtypes', dtypes] if dtypes
      command += programs
      puts "PRECOMPILE #{programs.join(' ')}"
      unless system(*command)
        FileUtils.rm_f t.name
        fail 'mruby-gpu-kernel: the kernels could not be compiled when the program was built ' \
             '(the message is above). The build step needs Ruby 3.3 or later (Prism) and ' \
             'glslangValidator; on a machine without them, make the table elsewhere and name ' \
             'it with GPU_KERNEL_TABLE.'
      end
      puts File.read(report)
    end
    use(state, source)
  end

  # The settings of a build that decide how a Float or an Integer is held,
  # and so how it is printed.
  def number_settings(build)
    defines = [build.defines, build.cc.defines].flatten.map(&:to_s)
    wanted = /\AMRB_(USE_FLOAT32|NO_FLOAT|INT16|INT32|INT64|WORD_BOXING|NAN_BOXING|NO_BOXING|WORDBOX_NO_FLOAT_TRUNCATE)\b/
    found = defines.select { |d| d =~ wanted }.sort.uniq
    found.empty? ? ['(the defaults)'] : found
  end

  # The mruby that traces the blocks.
  def tracer(state)
    named = env('GPU_KERNEL_TRACER')
    return File.expand_path(named) if named

    spec = state[:spec]
    build = spec.build
    if build.kind_of?(MRuby::CrossBuild)
      host = MRuby.targets['host']
      exe = host && host.exefile("#{host.build_dir}/bin/mruby")
      unless exe && host.gems.any? { |g| g.name == spec.name } && Rake::Task.task_defined?(exe)
        fail 'mruby-gpu-kernel: a cross build needs an mruby of the build machine that has ' \
             'mruby-gpu-kernel, to trace the kernels: add the gem and mruby-bin-mruby to the ' \
             'host build, or name one with GPU_KERNEL_TRACER'
      end
      # The table is keyed by text that holds the block's numbers, and these
      # settings change how a number is held, and so which number the text
      # holds (a Float held in 32 bits is another Float).
      theirs = number_settings(host)
      ours = number_settings(build)
      unless theirs == ours
        fail "mruby-gpu-kernel: the host build (#{theirs.join(' ')}) and the build " \
             "#{build.name} (#{ours.join(' ')}) do not hold numbers alike, so the host's mruby " \
             'would print kernels that the device does not look for; name an mruby that is ' \
             'configured as the device\'s with GPU_KERNEL_TRACER'
      end
      Rake::Task[exe].invoke
      return exe
    end

    bin = build.gems.find { |g| g.name == 'mruby-bin-mruby' }
    unless bin
      fail 'mruby-gpu-kernel: this build has no mruby-bin-mruby to trace the kernels with: ' \
           'add it, or name an mruby that has mruby-gpu-kernel with GPU_KERNEL_TRACER'
    end
    # Everything libmruby is made of, with the empty table for the one that
    # is being made, and the objects of bin/mruby itself.
    library = build.libmruby_objs.flatten - [state[:object]] + [state[:empty_object]]
    program = Dir["#{bin.dir}/tools/mruby/*.{c,cpp,cxx,cc}"].map do |f|
      build.objfile(f.pathmap("#{bin.build_dir}/tools/mruby/%n"))
    end
    (library + program).each { |o| Rake::Task[o].invoke }
    archive = build.libfile("#{state[:dir]}/libmruby-tracer")
    exe = build.exefile("#{state[:dir]}/mruby-tracer")
    FileUtils.rm_f archive    # the archiver adds to an archive that is there
    build.archiver.run archive, library
    build.linker.run exe, program + [archive], *build.gems.linker_attrs(bin)
    exe
  end
end
