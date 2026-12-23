MRuby::Gem::Specification.new('mruby-gpu-kernel') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.3.0'
  spec.summary = 'Trace a Ruby block into a Vulkan compute shader for mruby-gpu-narray'

  # Resolved from mgem-list when no source is given (lib/mruby/gem.rb:
  # default_gem_params falls back to { mgem: <name> }).
  spec.add_dependency 'mruby-gpu-narray'

  # The GPU is reached only through mruby-gpu-runtime's C API (gpu_runtime.h),
  # so this gem names it as a dependency of its own, although
  # mruby-gpu-narray already brings it. The include path and the Vulkan loader,
  # the one link dependency, come with it. It is not on mgem-list yet; name the
  # branch, because mruby clones "master" when none is given and the repository
  # has only "main".
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'

  # The core: plain C in src/core/ (gpu_kernel_core.h), with no mruby header
  # (mruby-gpu-runtime's docs/spinel.md), on the runtime's core. The binding
  # for mruby is src/gpu_kernel.c. mruby compiles only src/*.c by itself, so
  # the core's files are added here, all but the table's weak default, which
  # tools/aot/mrbgem.rb compiles as the table when no other is asked for: the
  # gem has exactly one table object. src/core/ also holds a copy of the
  # runtime's gpu_core.h, which the core includes from beside it; the runtime
  # exports its own src/core/ too, and .github/workflows/header-copies.yml
  # checks that the two are the same.
  spec.cc.include_paths << File.join(dir, 'src/core')
  core = Dir.glob(File.join(dir, 'src/core/*.c')) - [File.join(dir, 'src/core/gpu_kernel_aot_default.c')]
  spec.objs += core.map do |f|
    objfile(f.relative_path_from(dir).pathmap("#{build_dir}/%X"))
  end

  # The table of kernels that were compiled when the program was built
  # (src/core/gpu_kernel_aot.h). It is empty unless GPU_KERNEL_PRECOMPILE names
  # programs, GPU_KERNEL_TABLE names a table, or the build_config.rb says
  #
  #   conf.gem '...mruby-gpu-kernel' do |g|
  #     g.precompile 'app/main.rb'        # or g.kernel_table 'kernels.c'
  #   end
  #
  # See "Compiling kernels when the program is built" in the README.
  load File.join(spec.dir, 'tools', 'aot', 'mrbgem.rb')

  # GPU_KERNEL_AOT_ONLY=1 leaves the run-time compile out of the core, for a
  # program that must not start another one (iOS, a sandbox, a small device):
  # the core then refers to no posix_spawnp, waitpid, pipe or environ, and a
  # kernel that is not in the table raises GPU::CompileError. Every value but
  # an empty one and 0 is on. The variable is for all the builds of a
  # build_config.rb; for one of them, that build says
  #
  #   conf.gem '...mruby-gpu-kernel' do |g|
  #     g.cc.flags << '-DGPU_KERNEL_AOT_ONLY=1'
  #   end
  #
  # See "A build without the run-time compile" in the README.
  aot_only = GPUKernelAOTBuild.env('GPU_KERNEL_AOT_ONLY')
  spec.cc.flags << '-DGPU_KERNEL_AOT_ONLY=1' if aot_only && aot_only.strip != '0'

  GPUKernelAOTBuild.setup(spec)
end
