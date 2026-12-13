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
    ffi_const :GPU_KN_API_VERSION, 1    # (0 << 16) | 1
    ffi_func :gpu_kn_api_version, [], :long
    ffi_func :gpu_kn_check_core,  [], :long

    # Compiling
    ffi_const :GPU_KN_REDUCE_NONE, 0
    ffi_const :GPU_KN_REDUCE_SUM,  1
    ffi_const :GPU_KN_REDUCE_MIN,  2
    ffi_const :GPU_KN_REDUCE_MAX,  3
    ffi_func :gpu_kn_compile,         [:str, :size_t, :int64, :int64, :int64, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_fused,   [:str, :size_t, :int64, :int64, :int64], :ptr
    ffi_func :gpu_kn_compile_message, [], :str
    ffi_func :gpu_kn_release,         [:ptr], :void
    ffi_func :gpu_kn_inputs,          [:ptr], :long
    ffi_func :gpu_kn_reduce,          [:ptr], :long
    ffi_func :gpu_kn_out_dtype,       [:ptr], :long
    ffi_func :gpu_kn_precompiled,     [:ptr], :long

    # GPU::Kernel#call. The arrays are the first and the second; the second
    # is nil (NULL) for a kernel of one input.
    ffi_func :gpu_kn_check_call,    [:ptr, :int64], :long
    ffi_func :gpu_kn_check_arrays,  [:ptr, :ptr, :ptr], :long
    ffi_func :gpu_kn_check_variant, [:ptr, :int64, :ptr, :ptr], :long
    ffi_func :gpu_kn_call,          [:ptr, :ptr, :ptr], :ptr
    # The result is written to the last pointer, an IO::Buffer of 8 bytes.
    ffi_func :gpu_kn_call_reduce,   [:ptr, :ptr, :ptr, :ptr], :long

    # GPU::Fused#call: the arguments are given one by one, then planned.
    ffi_const :GPU_KN_FUSE_MAX_ARGS, 16
    ffi_const :GPU_KN_FUSE_MAX_DIMS, 4
    ffi_func :gpu_kn_fuse_check_arity,  [:int64, :int64], :long
    ffi_func :gpu_kn_args_reset,        [], :void
    ffi_func :gpu_kn_args_add_array,    [:ptr], :long
    ffi_func :gpu_kn_args_add_int,      [:int64], :long
    ffi_func :gpu_kn_args_add_float,    [:double], :long
    ffi_func :gpu_kn_args_add_shape,    [:int64, :int64, :int64, :int64, :int64, :int64], :long
    ffi_func :gpu_kn_fuse_plan,         [:long], :long
    ffi_func :gpu_kn_fuse_signature,    [], :str
    ffi_func :gpu_kn_fuse_check_device, [], :long
    ffi_func :gpu_kn_fuse_call,         [:ptr], :ptr

    # Float literals, in a buffer of the core's (gpu_kn_float_text).
    ffi_func :gpu_kn_float_text, [:double], :str

    # The table of kernels compiled when the program was built.
    ffi_func :gpu_kn_aot_count,       [], :int64
    ffi_func :gpu_kn_aot_has,         [:str, :size_t], :long
    ffi_func :gpu_kn_aot_hits,        [], :int64
    ffi_func :gpu_kn_aot_misses,      [], :int64
    ffi_func :gpu_kn_aot_mode,        [], :long
    ffi_func :gpu_kn_aot_set_mode,    [:str], :long
    ffi_func :gpu_kn_aot_bad_setting, [], :str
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

    # kernel.call(a [, b]) -> GPU::NArray for an element-wise kernel, or the
    # reduced Float for a reduction.
    def call(*args)
      k = handle
      GPU.raise_last if GPU::KNative.gpu_kn_check_call(k, args.size) != 0
      i = 0
      while i < args.size
        v = args[i]
        unless NArray.buffer?(v)
          raise TypeError, "GPU::Kernel#call expects a GPU::NArray, got #{v.class}"
        end
        # A GPU::SComplex of shape S is a float32 buffer of shape S + [2]. As a
        # float32 array its real and imaginary parts would be separate
        # elements, and the result would not be complex: refuse it, as
        # GPU.fuse does.
        if v.is_a?(GPU::SComplex)
          raise TypeError,
                "a kernel takes GPU::SFloat, GPU::UInt8, GPU::UInt16 and GPU::Int32 arrays, " \
                "got #{v.class} as argument #{i + 1} (a block has no complex numbers; " \
                "take #real or #magnitude first)"
        end
        i += 1
      end
      return Kernel.call1(self, k, args[0]) if args.size == 1
      Kernel.call2(self, k, args[0], args[1])
    end

    # A call with one array. One shape; and a kernel reads its input as the
    # dtype it was compiled for: for another, the shared Ruby compiles the
    # block again (#variant), and keeps that kernel in @variants, which is also
    # what keeps it alive here.
    def self.call1(kernel, k, a)
      ha = a.handle
      needs = GPU::KNative.gpu_kn_check_arrays(k, ha, nil)
      GPU.raise_last if needs < 0
      if needs != 0
        kernel = Kernel.kernel_arg(kernel.variant(GPU::Native.gpu_core_buffer_dtype(ha)))
        k = kernel.handle
        GPU.raise_last if GPU::KNative.gpu_kn_check_variant(k, 1, ha, nil) != 0
      end
      if GPU::KNative.gpu_kn_reduce(k) == GPU::KNative::GPU_KN_REDUCE_NONE
        klass = Kernel.dtype_class(GPU::KNative.gpu_kn_out_dtype(k))
        return NArray.wrap(klass, GPU::KNative.gpu_kn_call(k, ha, nil))
      end
      out = IO::Buffer.new(8)
      GPU.raise_last if GPU::KNative.gpu_kn_call_reduce(k, ha, nil, out) != 0
      out.get_value(:f64, 0)
    end

    # The same with two arrays.
    def self.call2(kernel, k, a, b)
      ha = a.handle
      hb = b.handle
      needs = GPU::KNative.gpu_kn_check_arrays(k, ha, hb)
      GPU.raise_last if needs < 0
      if needs != 0
        kernel = Kernel.kernel_arg(kernel.variant(GPU::Native.gpu_core_buffer_dtype(ha),
                                                  GPU::Native.gpu_core_buffer_dtype(hb)))
        k = kernel.handle
        GPU.raise_last if GPU::KNative.gpu_kn_check_variant(k, 2, ha, hb) != 0
      end
      if GPU::KNative.gpu_kn_reduce(k) == GPU::KNative::GPU_KN_REDUCE_NONE
        klass = Kernel.dtype_class(GPU::KNative.gpu_kn_out_dtype(k))
        return NArray.wrap(klass, GPU::KNative.gpu_kn_call(k, ha, hb))
      end
      out = IO::Buffer.new(8)
      GPU.raise_last if GPU::KNative.gpu_kn_call_reduce(k, ha, hb, out) != 0
      out.get_value(:f64, 0)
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
    # kernels that glslangValidator was asked for, since the program started.
    def self.aot_hits
      GPU::KNative.gpu_kn_aot_hits
    end

    def self.aot_misses
      GPU::KNative.gpu_kn_aot_misses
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
    # fused.call(*args) -> a new array, in one dispatch. Each argument is an
    # array or a number; the result has the arrays' broadcast shape and the
    # dtype of the block's expression.
    def call(*args)
      Fused.check_arity(self, args.size)
      Fused.plan(self, args)
      GPU.raise_last if GPU::KNative.gpu_kn_fuse_check_device != 0
      # The kernel for this signature: compiled by the shared Ruby the first
      # time, and kept in @kernels, which is also what keeps it alive here.
      kernels = @kernels
      raise TypeError, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new" unless kernels.is_a?(Hash)
      sig = GPU::KNative.gpu_kn_fuse_signature
      kernel = kernels[sig]
      kernel = specialize(sig) if kernel.nil?
      kernel = Kernel.kernel_arg(kernel)
      k = kernel.handle
      klass = Kernel.dtype_class(GPU::KNative.gpu_kn_out_dtype(k))
      # Ruby may have run since the plan: #specialize, or the default of
      # @kernels, which kernels[sig] runs for a signature the Hash does not
      # hold. That Ruby may have planned calls of its own: plan this one
      # again, whatever ran. It is the same plan, unless that Ruby changed an
      # argument. Between this plan and the dispatch only the collect hook
      # can run Ruby, while the core makes the result, and the core has
      # taken the plan by then.
      Fused.plan(self, args)
      if GPU::KNative.gpu_kn_fuse_signature != sig
        raise RuntimeError, "GPU.fuse: the arguments changed while the kernel for #{sig} was made"
      end
      NArray.wrap(klass, GPU::KNative.gpu_kn_fuse_call(k))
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
        elsif !v.is_a?(GPU::SComplex) && NArray.buffer?(v)
          status = GPU::KNative.gpu_kn_args_add_array(v.handle)
        else
          raise TypeError,
                "GPU.fuse takes arrays (GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32) and numbers, " \
                "got #{v.class} as argument #{i + 1}"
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
      dtype = "fbwi".index(letter) || -1 if letter.is_a?(String) && letter.size == 1
      if dtype < 0 || !shape.is_a?(Array) || shape.size < 1 || shape.size > GPU::KNative::GPU_KN_FUSE_MAX_DIMS
        raise ArgumentError,
              "signature_for takes a number, or [dtype, shape] for an array " \
              "(\"f\", \"b\", \"w\" or \"i\", and 1 to #{GPU::KNative::GPU_KN_FUSE_MAX_DIMS} extents), " \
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
end

require_relative "mrblib/gpu_kernel"     # the shared Ruby, the same file that mruby compiles
