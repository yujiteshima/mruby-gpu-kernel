# gpu_kernel.rb -- the binding for Spinel of mruby-gpu-kernel (mruby-gpu-runtime's
# docs/spinel.md, section 8).
#
# This file is to Spinel what src/gpu_kernel.c is to mruby. It declares the
# core's functions (src/core/gpu_kernel_core.h) with ffi_func, defines what
# the binding for mruby defines in C (GPU::Kernel.compile and its other class
# methods, GPU::Kernel#call, GPU::Fused#call, #signature and #signature_for),
# with the same checks and the same messages, and then loads the shared Ruby
# (mrblib/gpu_kernel.rb), the same file that mruby compiles: the tracer, the
# code generator, GPU.kernel, GPU.fuse, map, map2, sum. spin compiles the core
# (spin.toml), and never the binding for mruby.
#
#   require "gpu_kernel"
#
# What the Spinel form has is in README.md, "The Spinel form". The programs in
# test/spinel/ run this file, and mruby runs most of them too.
#
# The rules that the bindings for Spinel follow (mruby-gpu-runtime's
# docs/spinel.md, sections 5 and 8):
#
# - A handle is a :ptr. It lives in an instance variable or a local, never in
#   an Array or a Hash of mixed values.
# - An object whose handle is passed to a core function is held in a local,
#   in self or in an argument until the call returns: the runtime's core may
#   run the collect hook inside the call, and a finalizer must not free what
#   the call is using.
# - A class defines initialize, never self.new.
# - An ffi_func is called through its module, spelled out: GPU::KNative.gpu_kn_call,
#   GPU::Native.gpu_core_buffer_dtype. Spinel does not follow a constant that
#   names a module to the module's functions.
require "gpu_narray"

module GPU
  # The core's functions and constants (src/core/gpu_kernel_core.h). The C
  # types are those of the header. A kernel's handle is a gpu_kernel *; an
  # array's is the runtime's gpu_core_buffer *.
  module KNative
    # The version of gpu_kernel_core.h that this file was written against.
    ffi_const :GPU_KN_API_VERSION, 3    # (0 << 16) | 3
    ffi_func :gpu_kn_api_version, [], :long
    ffi_func :gpu_kn_check_core,  [], :long

    # Compiling
    ffi_const :GPU_KN_REDUCE_NONE, 0
    ffi_const :GPU_KN_REDUCE_SUM,  1
    ffi_const :GPU_KN_REDUCE_MIN,  2
    ffi_const :GPU_KN_REDUCE_MAX,  3
    ffi_const :GPU_KN_DTYPE_COMPLEX64, 4
    ffi_func :gpu_kn_buffer_dtype,        [:ptr], :long
    ffi_func :gpu_kn_max_storage_buffers, [], :int64
    ffi_func :gpu_kn_compile,             [:str, :size_t, :int64, :int64, :int64, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_fused,       [:str, :size_t, :int64, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_raw,         [:str, :size_t, :int64, :int64], :ptr
    ffi_func :gpu_kn_dtypes_reset,        [], :void
    ffi_func :gpu_kn_dtypes_add_in,       [:int64], :long
    ffi_func :gpu_kn_dtypes_add_out,      [:int64], :long
    ffi_func :gpu_kn_compile_ex,          [:str, :size_t, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_axis_ex,     [:str, :size_t, :int64, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_fused_ex,    [:str, :size_t, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_message,     [], :str
    ffi_func :gpu_kn_release,             [:ptr], :void
    ffi_func :gpu_kn_inputs,              [:ptr], :long
    ffi_func :gpu_kn_outputs,             [:ptr], :long
    ffi_func :gpu_kn_reduce,              [:ptr], :long
    ffi_func :gpu_kn_has_axis,            [:ptr], :long
    ffi_func :gpu_kn_axis,                [:ptr], :int64
    ffi_func :gpu_kn_ndim,                [:ptr], :long
    ffi_func :gpu_kn_set_ndim,            [:ptr, :int64], :long
    ffi_func :gpu_kn_raw,                 [:ptr], :long
    ffi_func :gpu_kn_out_dtype,           [:ptr], :long
    ffi_func :gpu_kn_out_dtype_at,        [:ptr, :long], :long
    ffi_func :gpu_kn_push_constant_size,  [:ptr], :long
    ffi_func :gpu_kn_precompiled,         [:ptr], :long

    # GPU::Kernel#call. The single/pair calls take the first and second arrays
    # (the second is nil (NULL) for one input); the _ex calls use a staged list
    # for arbitrary inputs, outputs and axis reductions.
    ffi_func :gpu_kn_check_call,          [:ptr, :int64], :long
    ffi_func :gpu_kn_check_arrays,        [:ptr, :ptr, :ptr], :long
    ffi_func :gpu_kn_check_variant,       [:ptr, :int64, :ptr, :ptr], :long
    ffi_func :gpu_kn_call,                [:ptr, :ptr, :ptr], :ptr
    # The result is written to the last pointer, an IO::Buffer of 8 bytes.
    ffi_func :gpu_kn_call_reduce,         [:ptr, :ptr, :ptr, :ptr], :long
    ffi_func :gpu_kn_call_args_reset,     [], :void
    ffi_func :gpu_kn_call_args_add,       [:ptr], :long
    ffi_func :gpu_kn_call_check_arrays,   [:ptr], :long
    ffi_func :gpu_kn_call_check_axis,     [:ptr], :long
    ffi_func :gpu_kn_call_check_variant,  [:ptr, :int64, :int64], :long
    ffi_func :gpu_kn_call_ex,             [:ptr], :long
    ffi_func :gpu_kn_call_reduce_ex,      [:ptr, :ptr], :long
    ffi_func :gpu_kn_take_output,         [:long], :ptr
    ffi_func :gpu_kn_outputs_reset,       [], :void

    # GPU::Fused#call: the arguments are given one by one, then planned.
    ffi_const :GPU_KN_FUSE_MAX_ARGS, 16
    ffi_const :GPU_KN_FUSE_MAX_DIMS, 4
    ffi_func :gpu_kn_fuse_check_arity,     [:int64, :int64], :long
    ffi_func :gpu_kn_args_reset,           [], :void
    ffi_func :gpu_kn_args_add_array,       [:ptr], :long
    ffi_func :gpu_kn_args_add_int,         [:int64], :long
    ffi_func :gpu_kn_args_add_float,       [:double], :long
    ffi_func :gpu_kn_args_add_shape,       [:int64, :int64, :int64, :int64, :int64, :int64], :long
    ffi_func :gpu_kn_fuse_plan,            [:long], :long
    ffi_func :gpu_kn_fuse_signature,       [], :str
    ffi_func :gpu_kn_fuse_check_device,    [], :long
    ffi_func :gpu_kn_fuse_check_device_ex, [:int64], :long
    ffi_func :gpu_kn_fuse_call,            [:ptr], :ptr
    ffi_func :gpu_kn_fuse_call_ex,         [:ptr], :long

    # Float literals, in a buffer of the core's (gpu_kn_float_text).
    ffi_func :gpu_kn_float_text, [:double], :str

    # The table of kernels compiled when the program was built.
    ffi_func :gpu_kn_aot_count,       [], :int64
    ffi_func :gpu_kn_aot_has,         [:str, :size_t], :long
    ffi_func :gpu_kn_aot_hits,        [], :int64
    ffi_func :gpu_kn_aot_misses,      [], :int64
    ffi_func :gpu_kn_aot_only,        [], :long
    ffi_func :gpu_kn_aot_mode,        [], :long
    ffi_func :gpu_kn_aot_set_mode,    [:str], :long
    ffi_func :gpu_kn_aot_bad_setting, [], :str

    # Raw GLSL compute shaders (GPU::RawKernel).
    ffi_func :gpu_kn_raw_args_reset,      [], :void
    ffi_func :gpu_kn_raw_args_add_buffer, [:ptr], :long
    ffi_func :gpu_kn_raw_check_call,      [:ptr, :int64], :long
    ffi_func :gpu_kn_raw_call,            [:ptr, :int64, :int64, :int64, :str, :size_t], :long
  end

  # The core checks that the runtime's core is the version of its copy of
  # gpu_core.h (src/core/), as mrb_mruby_gpu_kernel_gem_init does in mruby.
  GPU.raise_last if GPU::KNative.gpu_kn_check_core != 0

  # A compiled kernel (src/gpu_kernel.c has the same methods for mruby). Its
  # handle is the core's gpu_kernel, which holds the pipeline; the shared Ruby
  # keeps its source in @glsl, and what it was compiled from in @inputs,
  # @reduce, @tree and @dtypes.
  class Kernel
    # GPU::Kernel.compile(glsl_source, inputs, reduce_code,
    #                     in_dtypes = 0, out_dtype = 0, shape = 0) -> GPU::Kernel
    #
    # The last three say what the GLSL expects, and are all float32 and no
    # shape when left out. Starts the device if nothing has used the GPU yet.
    def self.compile(glsl, inputs, reduce, in_dtypes = 0, out_dtype = 0, shape = 0)
      source = Kernel.string_arg(glsl)
      n = NArray.integer_arg(inputs)
      r = NArray.integer_arg(reduce)
      i = NArray.integer_arg(in_dtypes)
      o = NArray.integer_arg(out_dtype)
      s = NArray.integer_arg(shape)
      handle = GPU::KNative.gpu_kn_compile(source, source.bytesize, n, r, i, o, s)
      Kernel.raise_compile_failure if handle == nil
      Kernel.wrap(self, handle, source)
    end

    # GPU::Kernel.compile_fused(glsl_source, arrays, words, out_dtype = 0) ->
    # GPU::Kernel, for GPU::Fused#specialize.
    def self.compile_fused(glsl, arrays, words, out_dtype = 0)
      source = Kernel.string_arg(glsl)
      a = NArray.integer_arg(arrays)
      w = NArray.integer_arg(words)
      o = NArray.integer_arg(out_dtype)
      handle = GPU::KNative.gpu_kn_compile_fused(source, source.bytesize, a, w, o)
      Kernel.raise_compile_failure if handle == nil
      Kernel.wrap(self, handle, source)
    end

    # GPU::Kernel.compile_ex(glsl_source, in_dtypes, out_dtypes,
    #                        reduce_code = 0, shape = 0) -> GPU::Kernel
    def self.compile_ex(glsl, in_dtypes, out_dtypes, reduce = 0, shape = 0)
      source = Kernel.string_arg(glsl)
      in_d = Kernel.array_arg(in_dtypes)
      out_d = Kernel.array_arg(out_dtypes)
      r = NArray.integer_arg(reduce)
      s = NArray.integer_arg(shape)
      GPU::KNative.gpu_kn_dtypes_reset
      Kernel.stage_dtype_array(in_d, false, "compile_ex in_dtypes")
      Kernel.stage_dtype_array(out_d, true, "compile_ex out_dtypes")
      handle = GPU::KNative.gpu_kn_compile_ex(source, source.bytesize, r, s)
      Kernel.raise_compile_failure if handle == nil
      Kernel.wrap(self, handle, source)
    end

    # GPU::Kernel.compile_axis_ex(glsl_source, in_dtypes, reduce_code, axis,
    #                             shape = 0) -> GPU::Kernel
    def self.compile_axis_ex(glsl, in_dtypes, reduce, axis, shape = 0)
      source = Kernel.string_arg(glsl)
      in_d = Kernel.array_arg(in_dtypes)
      r = NArray.integer_arg(reduce)
      a = NArray.integer_arg(axis)
      s = NArray.integer_arg(shape)
      GPU::KNative.gpu_kn_dtypes_reset
      Kernel.stage_dtype_array(in_d, false, "compile_axis_ex in_dtypes")
      if GPU::KNative.gpu_kn_dtypes_add_out(GPU::Native::GPU_CORE_DTYPE_FLOAT32) != 0
        GPU::KNative.gpu_kn_dtypes_reset
        GPU.raise_last
      end
      handle = GPU::KNative.gpu_kn_compile_axis_ex(source, source.bytesize, r, a, s)
      Kernel.raise_compile_failure if handle == nil
      Kernel.wrap(self, handle, source)
    end

    # GPU::Kernel.compile_fused_ex(glsl_source, arrays, words, out_dtypes) ->
    # GPU::Kernel, for multi-output GPU::Fused#specialize.
    def self.compile_fused_ex(glsl, arrays, words, out_dtypes)
      source = Kernel.string_arg(glsl)
      a = NArray.integer_arg(arrays)
      w = NArray.integer_arg(words)
      out_d = Kernel.array_arg(out_dtypes)
      GPU::KNative.gpu_kn_dtypes_reset
      Kernel.stage_dtype_array(out_d, true, "compile_fused_ex out_dtypes")
      handle = GPU::KNative.gpu_kn_compile_fused_ex(source, source.bytesize, a, w)
      Kernel.raise_compile_failure if handle == nil
      Kernel.wrap(self, handle, source)
    end

    # GPU::Kernel.max_storage_buffers -> Integer (starts device if needed).
    def self.max_storage_buffers
      limit = GPU::KNative.gpu_kn_max_storage_buffers
      GPU.raise_last if limit < 0
      limit
    end

    # Stage an Array of integer dtype codes into the core's dtype list.
    def self.stage_dtype_array(ary, is_output, label)
      unless ary.is_a?(Array)
        GPU::KNative.gpu_kn_dtypes_reset
        raise TypeError, "#{label} expects an Array of dtype codes, got #{ary.class}"
      end
      i = 0
      while i < ary.size
        e = ary[i]
        unless e.is_a?(Integer)
          GPU::KNative.gpu_kn_dtypes_reset
          raise TypeError, "#{label} expects Integer dtype codes, got #{e.class}"
        end
        unless NArray.int64?(e)
          GPU::KNative.gpu_kn_dtypes_reset
          raise RangeError, "integer out of range"
        end
        rc = is_output ? GPU::KNative.gpu_kn_dtypes_add_out(e) : GPU::KNative.gpu_kn_dtypes_add_in(e)
        if rc != 0
          GPU::KNative.gpu_kn_dtypes_reset
          GPU.raise_last
        end
        i += 1
      end
    end

    # The kernel that the core made, as an object of `klass`, with its source
    # in @glsl.
    def self.wrap(klass, handle, source)
      k = klass.allocate
      k.adopt(handle)
      k.instance_variable_set(:@glsl, source.dup)
      k
    end

    # Takes the core's kernel: it is released when the object is collected.
    # An object takes one kernel, when it is made: with a second finalizer, a
    # kernel would be released twice.
    def adopt(handle)
      raise TypeError, "#{self.class} already has a kernel" unless @handle.nil?
      @handle = handle
      ObjectSpace.define_finalizer(self, Kernel.releaser(handle))
    end

    # The finalizer is made in a class method, so that it holds the handle and
    # not the object.
    def self.releaser(handle)
      proc { GPU::KNative.gpu_kn_release(handle) }
    end

    # dup and clone copy @handle, but not the finalizer: the copy would use
    # the kernel that its original releases. So a copy has no kernel, as an
    # object of allocate or new has none, and both raise at their first use,
    # as in mruby.
    def initialize_copy(other)
      @handle = nil
    end
    private :initialize_copy

    # The core's kernel, which every method reads through here. An object
    # without one raises the TypeError of the binding for mruby
    # (mrb_data_get_ptr).
    def handle
      raise TypeError, "uninitialized #{self.class} (expected GPU::Kernel)" if @handle.nil?
      @handle
    end

    # kernel.axis -> Integer or nil (for axis reduction kernels).
    def axis
      k = handle
      return GPU::KNative.gpu_kn_axis(k) if GPU::KNative.gpu_kn_has_axis(k) != 0
      nil
    end

    # kernel.ndim -> Integer, the dimensions its arrays have when the block
    # reads neighbours (x.at(-1, 0)), or nil when they may have any number.
    def ndim
      n = GPU::KNative.gpu_kn_ndim(handle)
      n == 0 ? nil : n
    end

    # kernel.ndim = n, for GPU.kernel_for: the core refuses other arrays then.
    def ndim=(n)
      GPU.raise_last if GPU::KNative.gpu_kn_set_ndim(handle, n) != 0
    end

    # kernel.outputs -> Integer (number of output arrays).
    def outputs
      GPU::KNative.gpu_kn_outputs(handle)
    end

    # kernel.out_dtypes -> Array<Integer> (dtype code for each output array).
    def out_dtypes
      k = handle
      n = GPU::KNative.gpu_kn_outputs(k)
      out = []
      i = 0
      while i < n
        out << GPU::KNative.gpu_kn_out_dtype_at(k, i)
        i += 1
      end
      out
    end

    # kernel.call(*arrays) -> GPU::NArray (or Array of GPU::NArray for a
    # multi-output kernel), or the reduced Float for a reduction.
    def call(*args)
      k = handle
      GPU.raise_last if GPU::KNative.gpu_kn_check_call(k, args.size) != 0
      inputs = GPU::KNative.gpu_kn_inputs(k)
      outputs = GPU::KNative.gpu_kn_outputs(k)
      multi_output = @multi_output ? true : false
      i = 0
      while i < args.size
        v = args[i]
        unless NArray.buffer?(v)
          raise TypeError, "GPU::Kernel#call expects a GPU::NArray, got #{v.class}"
        end
        i += 1
      end

      # One shape; and a kernel reads its inputs as the dtypes it was compiled
      # for. For other arrays the shared Ruby compiles the block again
      # (#variant), and keeps that kernel in @variants, which is also what
      # keeps it alive here (together with the `kernel` local).
      has_axis = GPU::KNative.gpu_kn_has_axis(k) != 0
      orig_axis = GPU::KNative.gpu_kn_axis(k)
      orig_reduce = GPU::KNative.gpu_kn_reduce(k)
      Kernel.stage_call_inputs(args)
      needs = GPU::KNative.gpu_kn_call_check_arrays(k)
      if needs < 0
        GPU::KNative.gpu_kn_call_args_reset
        GPU.raise_last
      end
      if has_axis
        is_scalar = GPU::KNative.gpu_kn_call_check_axis(k)
        if is_scalar < 0
          GPU::KNative.gpu_kn_call_args_reset
          GPU.raise_last
        end
        if is_scalar != 0
          GPU::KNative.gpu_kn_call_args_reset
          return reduce_all(args) unless @tree.nil?
          return Kernel.call_raw_axis_scalar(k, args)
        end
      end
      chosen = self
      if needs != 0
        codes = []
        i = 0
        while i < args.size
          codes << GPU::KNative.gpu_kn_buffer_dtype(args[i].handle)
          i += 1
        end
        GPU::KNative.gpu_kn_call_args_reset
        chosen = Kernel.kernel_arg(self.variant(*codes))
        k = chosen.handle
        # Re-stage after running Ruby: #variant may have called another kernel.
        Kernel.stage_call_inputs(args)
        if GPU::KNative.gpu_kn_call_check_variant(k, inputs, outputs) != 0 ||
           GPU::KNative.gpu_kn_call_check_arrays(k) != 0 ||
           (has_axis && GPU::KNative.gpu_kn_call_check_axis(k) != 0)
          GPU::KNative.gpu_kn_call_args_reset
          GPU.raise_last
        end
        if (GPU::KNative.gpu_kn_has_axis(k) != 0) != has_axis ||
           (has_axis && (GPU::KNative.gpu_kn_axis(k) != orig_axis ||
                         GPU::KNative.gpu_kn_reduce(k) != orig_reduce))
          GPU::KNative.gpu_kn_call_args_reset
          raise RuntimeError, "GPU::Kernel#variant returned a kernel for another reduction"
        end
      end

      if GPU::KNative.gpu_kn_reduce(k) == GPU::KNative::GPU_KN_REDUCE_NONE || has_axis
        classes = Kernel.lookup_output_classes(k, outputs)
        nout = GPU::KNative.gpu_kn_call_ex(k)
        GPU.raise_last if nout < 0
        return Kernel.wrap_outputs(classes, nout, multi_output)
      end

      out = IO::Buffer.new(8)
      GPU.raise_last if GPU::KNative.gpu_kn_call_reduce_ex(k, out) != 0
      out.get_value(:f64, 0)
    end

    # Stage validated GPU::NArray objects from `args` into the core's
    # call-argument list.
    def self.stage_call_inputs(args)
      GPU::KNative.gpu_kn_call_args_reset
      i = 0
      while i < args.size
        if GPU::KNative.gpu_kn_call_args_add(args[i].handle) != 0
          GPU::KNative.gpu_kn_call_args_reset
          GPU.raise_last
        end
        i += 1
      end
    end

    # Look up Ruby dtype classes before creating any GPU buffers.
    def self.lookup_output_classes(k, outputs)
      classes = []
      i = 0
      while i < outputs
        classes << Kernel.dtype_class(GPU::KNative.gpu_kn_out_dtype_at(k, i))
        i += 1
      end
      classes
    end

    # Take `nout` output buffers from the core and wrap them into either a
    # single GPU::NArray (when !multi_output) or an Array of GPU::NArray.
    def self.wrap_outputs(classes, nout, multi_output)
      unless multi_output
        buf = GPU::KNative.gpu_kn_take_output(0)
        if buf == nil
          GPU::KNative.gpu_kn_outputs_reset
          raise RuntimeError, "GPU kernel output buffer missing"
        end
        return NArray.wrap(classes[0], buf)
      end
      result = []
      i = 0
      while i < nout
        buf = GPU::KNative.gpu_kn_take_output(i)
        if buf == nil
          GPU::KNative.gpu_kn_outputs_reset
          raise RuntimeError, "GPU kernel output buffer missing"
        end
        result << NArray.wrap(classes[i], buf)
        i += 1
      end
      result
    end

    # Raw GLSL axis kernel without a Ruby tree on a 1-D array: run with m=1
    # and read back the single float32 element.
    def self.call_raw_axis_scalar(k, args)
      Kernel.stage_call_inputs(args)
      nout = GPU::KNative.gpu_kn_call_ex(k)
      GPU.raise_last if nout < 0
      out_buf = GPU::KNative.gpu_kn_take_output(0)
      if out_buf == nil
        GPU::KNative.gpu_kn_outputs_reset
        raise RuntimeError, "GPU kernel output buffer missing"
      end
      mapped = GPU::Native.gpu_core_buffer_map(out_buf)
      if mapped == nil
        GPU::Native.gpu_core_buffer_release(out_buf)
        GPU.raise_last
      end
      val = GPU::NANative.gpu_na_load_float(mapped, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 0)
      GPU::Native.gpu_core_buffer_unmap(out_buf)
      GPU::Native.gpu_core_buffer_release(out_buf)
      val
    end

    # kernel.precompiled? -> true when the kernel's SPIR-V came from the table
    # of kernels compiled when the program was built, false when
    # glslangValidator made it now.
    def precompiled?
      GPU::KNative.gpu_kn_precompiled(handle) != 0
    end

    # GPU::Kernel.precompiled -> how many kernels the table holds. 0 in a
    # program that was built without one.
    def self.precompiled
      GPU::KNative.gpu_kn_aot_count
    end

    # GPU::Kernel.precompiled?(glsl) -> whether the table holds this source.
    def self.precompiled?(glsl)
      source = Kernel.string_arg(glsl)
      GPU::KNative.gpu_kn_aot_has(source, source.bytesize) != 0
    end

    # GPU::Kernel.aot_hits and .aot_misses -> kernels made from the table, and
    # kernels that glslangValidator was asked for or that were refused, since
    # the program started.
    def self.aot_hits
      GPU::KNative.gpu_kn_aot_hits
    end

    def self.aot_misses
      GPU::KNative.gpu_kn_aot_misses
    end

    # GPU::Kernel.aot_only? -> true when the core was compiled with
    # GPU_KERNEL_AOT_ONLY=1, which leaves out the run-time compile: a kernel
    # comes from the table, or it raises GPU::CompileError.
    def self.aot_only?
      GPU::KNative.gpu_kn_aot_only != 0
    end

    # GPU::Kernel.aot_mode -> :auto, :warn, :strict or :off: what happens to a
    # kernel that is not in the table (src/gpu_kernel.c says more).
    def self.aot_mode
      mode = GPU::KNative.gpu_kn_aot_mode
      return :warn if mode == 1
      return :strict if mode == 2
      return :off if mode == 3
      :auto
    end

    # GPU::Kernel.aot_mode = :strict
    def self.aot_mode=(v)
      # Only a String reaches the core: Spinel passes what a :str parameter
      # is given as it is, and an Integer there does not compile.
      status = -1
      status = GPU::KNative.gpu_kn_aot_set_mode(v.to_s) if v.is_a?(Symbol) || v.is_a?(String)
      if status != 0
        raise ArgumentError, "GPU::Kernel.aot_mode takes :auto, :warn, :strict or :off, got #{v.inspect}"
      end
      v
    end

    # GPU::Kernel.float_literal(f) -> String: the GLSL literal for a Float, as
    # the core prints it (gpu_kn_float_literal), which the tracer writes into
    # every kernel.
    def self.float_literal(f)
      GPU::KNative.gpu_kn_float_text(NArray.float_arg(f))
    end

    # --- What the methods above share.

    # Raise what a failed compile reports. A compile error carries
    # glslangValidator's output, which can be longer than the last-error
    # record holds: its whole text is the core's.
    def self.raise_compile_failure
      if GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_COMPILE
        raise GPU::CompileError, GPU::KNative.gpu_kn_compile_message
      end
      GPU.raise_last
    end

    # An argument that the binding for mruby reads with mrb_get_args "s".
    def self.string_arg(v)
      return v if v.is_a?(String)
      raise TypeError, "#{NArray.value_name(v)} cannot be converted to String"
    end

    # An argument that the binding for mruby reads with mrb_get_args "A".
    def self.array_arg(v)
      return v if v.is_a?(Array)
      raise TypeError, "#{NArray.value_name(v)} cannot be converted to Array"
    end

    # What #variant returned, which the binding for mruby reads as a kernel
    # (mrb_data_get_ptr).
    def self.kernel_arg(v)
      raise TypeError, "wrong argument type #{v.class} (expected GPU::Kernel)" unless v.is_a?(Kernel)
      v
    end

    # The class mruby-gpu-narray has for a dtype.
    def self.dtype_class(code)
      return GPU::UInt8 if code == GPU::Native::GPU_CORE_DTYPE_UINT8
      return GPU::UInt16 if code == GPU::Native::GPU_CORE_DTYPE_UINT16
      return GPU::Int32 if code == GPU::Native::GPU_CORE_DTYPE_INT32
      return GPU::SComplex if code == GPU::KNative::GPU_KN_DTYPE_COMPLEX64
      GPU::SFloat
    end
  end

  # A setting that names no mode is not obeyed, and not passed over in
  # silence either, as in mruby.
  bad_aot_setting = GPU::KNative.gpu_kn_aot_bad_setting
  unless bad_aot_setting.nil?
    $stderr.puts "mruby-gpu-kernel: GPU_KERNEL_AOT=#{bad_aot_setting} is not auto, warn, strict or off; " \
                 "it is taken as auto"
  end

  # The object GPU.fuse returns (the rest of it is in mrblib/gpu_kernel.rb).
  # A call hands the arguments to the core one by one; the core plans the
  # call, and the kernel for that kind of call (its signature) is compiled by
  # the shared Ruby the first time.
  class Fused
    # fused.call(*args) -> a new array (or Array of new arrays for a
    # multi-output block), in one dispatch. Each argument is an array or a
    # number; the result has the arrays' broadcast shape and the dtype(s) of
    # the block's expression(s).
    def call(*args)
      Fused.check_arity(self, args.size)
      outputs_v = @outputs
      outputs = outputs_v.nil? ? 1 : (outputs_v.is_a?(Integer) ? outputs_v : -1)
      if outputs < 1
        raise TypeError, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new"
      end
      multi_output = @multi_output ? true : false
      Fused.plan(self, args)
      GPU.raise_last if GPU::KNative.gpu_kn_fuse_check_device_ex(outputs) != 0
      # The kernel for this signature: compiled by the shared Ruby the first
      # time, and kept in @kernels, which is also what keeps it alive here.
      kernels = @kernels
      raise TypeError, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new" unless kernels.is_a?(Hash)
      sig = GPU::KNative.gpu_kn_fuse_signature
      kernel = kernels[sig]
      kernel = specialize(sig) if kernel.nil?
      kernel = Kernel.kernel_arg(kernel)
      k = kernel.handle
      got_outputs = GPU::KNative.gpu_kn_outputs(k)
      if got_outputs != outputs
        raise RuntimeError,
              "GPU.fuse: expected a kernel with #{outputs} output(s) for #{sig.inspect}, got #{got_outputs}"
      end
      classes = Kernel.lookup_output_classes(k, outputs)
      # Ruby may have run since the plan: #specialize, or the default of
      # @kernels, which kernels[sig] runs for a signature the Hash does not
      # hold. That Ruby may have planned calls of its own: plan this one
      # again, whatever ran. It is the same plan, unless that Ruby changed an
      # argument. Between this plan and the dispatch only the collect hook
      # can run Ruby, while the core makes the result, and the core has
      # taken the plan by then.
      Fused.plan(self, args)
      if GPU::KNative.gpu_kn_fuse_signature != sig
        raise RuntimeError, "GPU.fuse: the arguments changed while the kernel for #{sig.inspect} was made"
      end
      unless multi_output
        return NArray.wrap(classes[0], GPU::KNative.gpu_kn_fuse_call(k))
      end
      nout = GPU::KNative.gpu_kn_fuse_call_ex(k)
      GPU.raise_last if nout < 0
      Kernel.wrap_outputs(classes, nout, true)
    end

    # fused.signature(*args) -> String, e.g. "2:bb". Which kernel a call with
    # these arguments runs. Does not start the device.
    def signature(*args)
      Fused.check_arity(self, args.size)
      Fused.plan(self, args)
      GPU::KNative.gpu_kn_fuse_signature
    end

    # fused.signature_for(*descriptions) -> String. The signature of a call
    # whose arguments are described instead of given: a number stands for
    # itself, and an array is [dtype, shape], with the dtype as its letter in
    # a signature ("f", "b", "w" or "i"). For the build step
    # (src/gpu_kernel.c says more).
    def signature_for(*descriptions)
      Fused.check_arity(self, descriptions.size)
      GPU::KNative.gpu_kn_args_reset
      i = 0
      while i < descriptions.size
        Fused.add_description(descriptions[i], i)
        i += 1
      end
      GPU.raise_last if GPU::KNative.gpu_kn_fuse_plan(@coords ? 1 : 0) != 0
      GPU::KNative.gpu_kn_fuse_signature
    end

    # --- What the methods above share.

    # The arity of a GPU::Fused, checked against a call with `argc` arguments.
    def self.check_arity(fused, argc)
      arity = fused.instance_variable_get(:@arity)
      unless arity.is_a?(Integer)
        raise TypeError, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new"
      end
      GPU.raise_last if GPU::KNative.gpu_kn_fuse_check_arity(arity, argc) != 0
    end

    # Plan the call: the core's list from the arguments, then its plan.
    # Raises for arguments that are not arrays or numbers, and for shapes that
    # do not broadcast. The arrays stay in `args` until the call is made.
    def self.plan(fused, args)
      GPU::KNative.gpu_kn_args_reset
      i = 0
      while i < args.size
        v = args[i]
        status = 0
        if v.is_a?(Integer) && NArray.int64?(v)
          status = GPU::KNative.gpu_kn_args_add_int(v)
        elsif v.is_a?(Float)
          status = GPU::KNative.gpu_kn_args_add_float(v)
        elsif NArray.buffer?(v)
          status = GPU::KNative.gpu_kn_args_add_array(v.handle)
        else
          raise TypeError,
                "GPU.fuse takes arrays (GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32, GPU::SComplex) " \
                "and numbers, got #{v.class} as argument #{i + 1}"
        end
        GPU.raise_last if status != 0
        i += 1
      end
      coords = fused.instance_variable_get(:@coords) ? 1 : 0
      GPU.raise_last if GPU::KNative.gpu_kn_fuse_plan(coords) != 0
    end

    # One description of #signature_for, argument `i`, added to the core's
    # list.
    def self.add_description(v, i)
      if v.is_a?(Integer) && NArray.int64?(v)
        GPU.raise_last if GPU::KNative.gpu_kn_args_add_int(v) != 0
        return
      end
      if v.is_a?(Float)
        GPU.raise_last if GPU::KNative.gpu_kn_args_add_float(v) != 0
        return
      end
      letter = nil
      shape = nil
      if v.is_a?(Array) && v.size == 2
        letter = v[0]
        shape = v[1]
      end
      dtype = -1
      dtype = "fbwic".index(letter) || -1 if letter.is_a?(String) && letter.size == 1
      if dtype < 0 || !shape.is_a?(Array) || shape.size < 1 || shape.size > GPU::KNative::GPU_KN_FUSE_MAX_DIMS
        raise ArgumentError,
              "signature_for takes a number, or [dtype, shape] for an array " \
              "(\"f\", \"b\", \"w\", \"i\" or \"c\", and 1 to #{GPU::KNative::GPU_KN_FUSE_MAX_DIMS} extents), " \
              "got #{v.inspect} as argument #{i + 1}"
      end
      extents = [0, 0, 0, 0]
      count = 1
      d = 0
      while d < shape.size
        e = shape[d]
        unless e.is_a?(Integer) && e >= 0 && e <= 4294967295 && count * e <= 4294967295
          raise ArgumentError, "signature_for: argument #{i + 1} is not the shape of an array: #{shape.inspect}"
        end
        extents[d] = e
        count *= e
        d += 1
      end
      status = GPU::KNative.gpu_kn_args_add_shape(dtype, shape.size, extents[0], extents[1],
                                                  extents[2], extents[3])
      GPU.raise_last if status != 0
    end
  end

  # Hand-written GLSL compute shaders dispatched directly on GPU::NArray
  # buffers (src/gpu_kernel.c has the same methods for mruby). For trusted
  # code only. Keyword wrappers .new, #call and GPU.raw_kernel are in
  # mrblib/gpu_kernel.rb.
  class RawKernel
    # GPU::RawKernel.compile(glsl, buffers, push_constants = 0) -> GPU::RawKernel
    def self.compile(glsl, buffers, push_constants = 0)
      source = Kernel.string_arg(glsl)
      unless buffers.is_a?(Integer)
        raise TypeError, "buffers: expects an Integer, got #{buffers.class}"
      end
      unless push_constants.is_a?(Integer)
        raise TypeError, "push_constants: expects an Integer, got #{push_constants.class}"
      end
      b = NArray.integer_arg(buffers)
      p = NArray.integer_arg(push_constants)
      handle = GPU::KNative.gpu_kn_compile_raw(source, source.bytesize, b, p)
      Kernel.raise_compile_failure if handle == nil
      RawKernel.wrap(self, handle, source)
    end

    def self.wrap(klass, handle, source)
      k = klass.allocate
      k.adopt(handle)
      k.instance_variable_set(:@glsl, source.dup)
      k
    end

    def adopt(handle)
      raise TypeError, "#{self.class} already has a kernel" unless @handle.nil?
      @handle = handle
      ObjectSpace.define_finalizer(self, Kernel.releaser(handle))
    end

    def initialize_copy(other)
      @handle = nil
    end
    private :initialize_copy

    def handle
      raise TypeError, "uninitialized #{self.class} (expected GPU::RawKernel)" if @handle.nil?
      @handle
    end

    def glsl
      handle
      @glsl
    end

    def buffers
      GPU::KNative.gpu_kn_inputs(handle)
    end

    def push_constants
      GPU::KNative.gpu_kn_push_constant_size(handle)
    end

    def precompiled?
      GPU::KNative.gpu_kn_precompiled(handle) != 0
    end

    # raw._call(args_array, groups, push) -> nil.
    def _call(args, groups, push)
      k = handle
      unless args.is_a?(Array)
        raise TypeError, "wrong argument type #{args.class} (expected Array)"
      end
      GPU.raise_last if GPU::KNative.gpu_kn_raw_check_call(k, args.size) != 0

      g0 = 0
      g1 = 1
      g2 = 1
      if groups.is_a?(Integer)
        g0 = NArray.integer_arg(groups)
      elsif groups.is_a?(Array)
        n = groups.size
        if n < 1 || n > 3
          raise ArgumentError, "groups: takes 1 to 3 workgroup counts, got #{n}"
        end
        i = 0
        while i < n
          e = groups[i]
          unless e.is_a?(Integer)
            raise TypeError, "groups: elements must be Integers, got #{e.class} at index #{i}"
          end
          val = NArray.integer_arg(e)
          if i == 0
            g0 = val
          elsif i == 1
            g1 = val
          else
            g2 = val
          end
          i += 1
        end
      else
        raise TypeError, "groups: expects an Integer or Array of 1 to 3 Integers, got #{groups.class}"
      end

      push_bytes = ""
      push_size = 0
      unless push.nil?
        unless push.is_a?(String)
          raise TypeError, "push: expects a String of packed bytes or nil, got #{push.class}"
        end
        push_bytes = push
        push_size = push.bytesize
      end

      # Validate every argument before touching the core's buffer list.
      i = 0
      while i < args.size
        arg = args[i]
        unless NArray.buffer?(arg)
          raise TypeError,
                "GPU::RawKernel#call expects a GPU::NArray, got #{arg.class} as argument #{i + 1}"
        end
        i += 1
      end

      GPU::KNative.gpu_kn_raw_args_reset
      i = 0
      while i < args.size
        if GPU::KNative.gpu_kn_raw_args_add_buffer(args[i].handle) != 0
          GPU::KNative.gpu_kn_raw_args_reset
          GPU.raise_last
        end
        i += 1
      end
      GPU.raise_last if GPU::KNative.gpu_kn_raw_call(k, g0, g1, g2, push_bytes, push_size) != 0
      nil
    end
    private :_call
  end
end

require_relative "mrblib/gpu_kernel"     # the shared Ruby, the same file that mruby compiles
