# The mruby build of the spike: mruby-gpu-examples' build_config.rb (mruby's
# default gems and the five GPU gems), and optionally a gem that
# spike/aot/route1/aot_build.rb generated, which holds precompiled kernels.
#
#   MRUBY_CONFIG=/path/to/spike/aot/build_config.rb rake
#
#   MRUBY_GPU_GEMS   a directory of local checkouts of the GPU gems, under their
#                    repository names; a gem that is not there comes from
#                    GitHub's main branch. This gem is always this checkout.
#   AOT_GEM          the generated gem's directory; without it the build has
#                    no precompiled kernels, as today
#   AOT_BUILD_DIR    where to build (the default is mruby's build/host)
#
# mruby writes build_config.rb.lock next to this file. git ignores it.

MRuby::Build.new do |conf|
  macos = RUBY_PLATFORM.include?('darwin')
  conf.toolchain macos ? :clang : :gcc
  conf.build_dir = ENV['AOT_BUILD_DIR'] if ENV['AOT_BUILD_DIR']
  conf.gembox 'default'

  if macos
    conf.cc.include_paths     << '/opt/homebrew/include'
    conf.linker.library_paths << '/opt/homebrew/lib'
  end

  local = ENV['MRUBY_GPU_GEMS']
  %w[runtime narray kernel camera image].each do |name|
    gem = "mruby-gpu-#{name}"
    dir = local && File.join(File.expand_path(local), gem)
    if name == 'kernel'
      conf.gem File.expand_path('../..', __dir__)
    elsif dir && File.directory?(dir)
      conf.gem dir
    else
      conf.gem github: "yujiteshima/#{gem}", branch: 'main'
    end
  end

  # An empty AOT_GEM means none: File.expand_path('') is the current directory.
  aot = ENV['AOT_GEM'].to_s
  conf.gem File.expand_path(aot) unless aot.empty?
end
