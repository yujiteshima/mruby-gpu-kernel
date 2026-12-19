# What only the binding for Spinel has: the core's functions in
# GPU::KNative, GPU::Kernel.wrap, #handle and #adopt, and the finalizer that
# gives a kernel's pipeline back (README.md, "The Spinel form"). Spinel
# only: mruby has no handles, so this program is not a twin.
require "gpu_kernel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def ints(a)
  a.to_a.map { |v| v.round }
end

# The pipelines that the device holds for live handles. The runtime shares
# one pipeline between kernels of the same SPIR-V, so the kernels below have
# sources of their own.
def pipelines
  GPU::Native.gpu_core_pipeline_count
end

# Kernels held in a local of a method, which nothing reaches once it has
# returned. (A local of the program's top level is not used for this:
# Spinel may keep what it held after it is set to nil.)
def hold_kernels(sources, a, start)
  kept = sources.map { |source| GPU::Kernel.compile(source, 1, 0) }
  puts "pipelines while #{kept.size} kernels are held, beyond those before: #{pipelines - start}"
  puts "the last of them: #{ints(kept[kept.size - 1].call(a)).inspect}"
  nil
end

# Kernels that nothing holds: each compiled, called once and dropped.
def drop_kernels(sources, a)
  i = 0
  while i < sources.size
    k = GPU::Kernel.compile(sources[i], 1, 0)
    k.call(a).to_a
    i += 1
  end
  nil
end

# GPU::Fused objects that nothing holds, each with the kernel of its first
# call in it.
def drop_fused(count, a)
  i = 0
  while i < count
    f = GPU.fuse { |x| x * 3.0 - i }
    f.(a).to_a
    i += 1
  end
  nil
end

puts "== the version of gpu_kernel_core.h"
puts GPU::KNative.gpu_kn_api_version == GPU::KNative::GPU_KN_API_VERSION
puts GPU::KNative.gpu_kn_check_core

puts "== a kernel of a pipeline that the core made"
src = GPU.kernel_source { |x| x * 2.0 + 1.0 }
handle = GPU::KNative.gpu_kn_compile(src, src.bytesize, 1, GPU::KNative::GPU_KN_REDUCE_NONE, 0, 0, 0)
k = GPU::Kernel.wrap(GPU::Kernel, handle, src)
puts k.class
puts k.glsl == src
puts GPU::KNative.gpu_kn_inputs(k.handle)
puts GPU::KNative.gpu_kn_reduce(k.handle)
puts GPU::KNative.gpu_kn_out_dtype(k.handle)
puts GPU::KNative.gpu_kn_precompiled(k.handle)
puts ints(k.call(GPU::SFloat[1, 2, 3])).inspect
sum_src = GPU.kernel_source(reduce: :sum) { |x| x * x }
s = GPU::Kernel.wrap(GPU::Kernel, GPU::KNative.gpu_kn_compile(sum_src, sum_src.bytesize, 1, GPU::KNative::GPU_KN_REDUCE_SUM, 0, 0, 0), sum_src)
puts GPU::KNative.gpu_kn_reduce(s.handle)
puts s.call(GPU::SFloat[1, 2, 3]).to_i

puts "== a failure of the core, raised as the binding raises it"
puts GPU::KNative.gpu_kn_compile(src, src.bytesize, 3, 0, 0, 0, 0).nil?
puts error_of { GPU::Kernel.raise_compile_failure }
bad = "#version 450\nlayout(local_size_x = 1) in;\nvoid main() { x = 1.0; }\n"
puts GPU::KNative.gpu_kn_compile(bad, bad.bytesize, 1, 0, 0, 0, 0).nil?
puts GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_COMPILE
puts GPU::KNative.gpu_kn_compile_message.include?("'x' : undeclared identifier")
puts error_of { GPU::Kernel.raise_compile_failure }.start_with?("GPU::CompileError: ")

puts "== strings that the core gives back"
puts GPU::KNative.gpu_kn_float_text(0.1)
puts GPU::KNative.gpu_kn_float_text(3.0)
puts GPU::KNative.gpu_kn_aot_bad_setting.inspect     # NULL: GPU_KERNEL_AOT is not set
GPU::KNative.gpu_kn_args_reset
GPU::KNative.gpu_kn_args_add_shape(1, 2, 4, 8, 0, 0)
GPU::KNative.gpu_kn_args_add_float(0.5)
puts GPU::KNative.gpu_kn_fuse_plan(0)
puts GPU::KNative.gpu_kn_fuse_signature

puts "== a kernel takes one pipeline, and a copy has none"
puts error_of { k.adopt(k.handle) }
puts error_of { k.dup.handle }
puts error_of { k.clone.call(GPU::SFloat[1]) }
puts error_of { GPU::Kernel.allocate.precompiled? }
puts k.dup.glsl == src
# The copies are collected, and the kernel they were copied from still has
# its pipeline: a copy has no finalizer to give it back.
GC.start
puts ints(k.call(GPU::SFloat[4])).inspect

puts "== the finalizer of adopt gives the pipeline back"
a = GPU::SFloat[1, 2]
sources = (1..40).map { |j| GPU.kernel_source { |x| x * j + 0.5 } }
GC.start
start = pipelines
hold_kernels(sources, a, start)
GC.start
puts "after they were dropped: #{pipelines - start}"
drop_kernels(sources, a)
GC.start
puts "after 40 were compiled, called and dropped one by one: #{pipelines - start}"
# GPU.fuse keeps each kernel it compiles, by its source, for every GPU::Fused
# that comes to the same GLSL (GPU.fused_kernel in the shared Ruby, in both
# forms): a GPU::Fused that is dropped leaves its kernel there.
drop_fused(20, a)
GC.start
puts "after 20 GPU::Fused of 20 sources were called and dropped: #{pipelines - start}"
buffers = GPU.memory[:buffers]
drop_kernels(sources, a)
GC.start
puts "arrays alive after the results of 40 calls were dropped, beyond those before: #{GPU.memory[:buffers] - buffers}"

def raw_source(tag)
  "#version 450\n" \
  "layout(local_size_x = 1) in;\n" \
  "layout(set = 0, binding = 0) buffer B0 { float x[]; };\n" \
  "void main() { x[0] = #{tag}.0; }\n"
end

def hold_raw(src, before)
  rk = GPU::RawKernel.wrap(GPU::RawKernel, GPU::KNative.gpu_kn_compile_raw(src, src.bytesize, 1, 0), src)
  puts GPU::KNative.gpu_kn_raw(rk.handle)
  puts GPU::KNative.gpu_kn_outputs(rk.handle)
  puts GPU::KNative.gpu_kn_push_constant_size(rk.handle)
  puts GPU::KNative.gpu_kn_has_axis(rk.handle)
  puts error_of { rk.adopt(rk.handle) }
  puts error_of { rk.dup.handle }
  puts "raw pipeline held: #{pipelines - before}"
  nil
end

puts "== raw kernel handle and finalizer"
puts GPU::KNative.gpu_kn_max_storage_buffers >= 4
puts GPU::KNative.gpu_kn_raw_check_call(k.handle, 1)
puts error_of { GPU.raise_last }
GC.start
raw_before = pipelines
hold_raw(raw_source(77), raw_before)
GC.start
puts "raw pipeline after drop: #{pipelines - raw_before}"
