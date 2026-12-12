MRuby::Gem::Specification.new('mruby-gpu-kernel') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.2.0'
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

  # The table of kernels that were compiled when the program was built
  # (include/gpu_kernel_aot.h). It is empty unless GPU_KERNEL_PRECOMPILE names
  # programs, GPU_KERNEL_TABLE names a table, or the build_config.rb says
  #
  #   conf.gem '...mruby-gpu-kernel' do |g|
  #     g.precompile 'app/main.rb'        # or g.kernel_table 'kernels.c'
  #   end
  #
  # See "Compiling kernels when the program is built" in the README.
  load File.join(spec.dir, 'tools', 'aot', 'mrbgem.rb')
  GPUKernelAOTBuild.setup(spec)
end
