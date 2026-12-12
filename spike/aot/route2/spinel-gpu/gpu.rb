# gpu.rb -- a spike: the part of the mruby-gpu gems that is C in mruby,
# written for Spinel on top of native/gpu_sp.c (the flat API over
# mruby-gpu-runtime's own Vulkan core).
#
# One dimension and float32 only. Arithmetic goes through traced kernels
# instead of the narray gem's own shaders, to keep the spike small.
#
# The gems' Ruby halves (mrblib/gpu_narray.rb, mrblib/gpu_kernel.rb) are
# loaded after this file, unchanged.

module GPU
  class Error < StandardError; end
  class DeviceError < Error; end
  class OutOfMemoryError < Error; end
  class UnsupportedError < Error; end
  class CompileError < Error; end
  class ShapeError < ArgumentError; end

  module Native
    ffi_lib "vulkan"

    ffi_func :gsp_last_error,         [], :str
    ffi_func :gsp_last_error_class,   [], :str
    ffi_func :gsp_init,               [], :long
    ffi_func :gsp_device_name,        [], :str
    ffi_func :gsp_backend,            [], :str
    ffi_func :gsp_api_version,        [], :long
    ffi_func :gsp_buffer_new,         [:long], :ptr
    ffi_func :gsp_buffer_free,        [:ptr], :void
    ffi_func :gsp_buffers_alive,      [], :long
    ffi_func :gsp_buffer_write,       [:ptr, :float_array, :long], :long
    ffi_func :gsp_buffer_read,        [:ptr, :float_array, :long], :long
    ffi_func :gsp_buffer_seq,         [:ptr, :double, :double], :long
    ffi_func :gsp_pipeline_from_file, [:str, :long, :long, :str], :ptr
    ffi_func :gsp_dispatch,           [:ptr, :ptr, :ptr, :ptr, :long, :long, :str], :long
    ffi_func :gsp_sync,               [], :long
    ffi_func :gsp_pending,            [], :long
  end

  # Raise what the C side recorded, as the class it named.
  def self.raise_last
    message = Native.gsp_last_error
    name = Native.gsp_last_error_class
    raise DeviceError, message if name == "GPU::DeviceError"
    raise OutOfMemoryError, message if name == "GPU::OutOfMemoryError"
    raise UnsupportedError, message if name == "GPU::UnsupportedError"
    raise CompileError, message if name == "GPU::CompileError"
    raise ShapeError, message if name == "GPU::ShapeError"
    raise ArgumentError, message if name == "ArgumentError"
    raise TypeError, message if name == "TypeError"
    raise Error, message
  end

  def self.info
    version = Native.gsp_api_version
    raise_last if version < 0
    { device: Native.gsp_device_name,
      backend: Native.gsp_backend,
      api_version: "#{version / 1_000_000}.#{(version / 1000) % 1000}.#{version % 1000}" }
  end

  def self.sync
    raise_last if Native.gsp_sync != 0
    nil
  end

  def self.pending
    Native.gsp_pending
  end

  # GPU buffers that have not been freed yet (for tests).
  def self.buffers_alive
    Native.gsp_buffers_alive
  end

  # GLSL -> a SPIR-V file, by glslangValidator, as src/gpu_kernel.c does.
  def self.glsl_to_spirv(source)
    @shader_seq = (@shader_seq || 0) + 1
    dir = ENV["TMPDIR"] || "/tmp"
    base = "#{dir}/spinel-gpu-kernel-#{Process.pid}-#{@shader_seq}"
    File.write("#{base}.comp", source)
    glslang = ENV["GLSLANG"] || "glslangValidator"
    ok = system("\"#{glslang}\" -V \"#{base}.comp\" -o \"#{base}.spv\" > \"#{base}.log\" 2>&1")
    log = File.exist?("#{base}.log") ? File.read("#{base}.log") : ""
    File.delete("#{base}.comp")
    File.delete("#{base}.log") if File.exist?("#{base}.log")
    unless ok
      File.delete("#{base}.spv") if File.exist?("#{base}.spv")
      log = "glslangValidator failed (is it on PATH? override with GLSLANG=)" if log.empty?
      raise CompileError, log
    end
    "#{base}.spv"
  end

  class NArray
    def self.cast(values)
      array = new(values.size)
      array.store(values)
      array
    end

    def initialize(count)
      @size = count
      @buffer = Native.gsp_buffer_new(count)
      GPU.raise_last if @buffer == nil
      # The collector frees the GPU memory with the object. The runtime keeps
      # a buffer that a recorded dispatch still uses until the batch has run.
      buffer = @buffer
      ObjectSpace.define_finalizer(self, proc { Native.gsp_buffer_free(buffer) })
    end

    def buffer
      @buffer
    end

    def size
      @size
    end
    alias length size

    def ndim
      1
    end

    def shape
      [@size]
    end

    def store(values)
      floats = values.map { |v| v.to_f }
      GPU.raise_last if Native.gsp_buffer_write(@buffer, floats, floats.size) != 0
      self
    end

    def seq(start = 0, step = 1)
      GPU.raise_last if Native.gsp_buffer_seq(@buffer, start.to_f, step.to_f) != 0
      self
    end

    def fill(value)
      seq(value, 0)
    end

    # The first k elements, read back from the GPU.
    def head(k)
      k = @size if k > @size
      out = Array.new(k, 0.0)
      GPU.raise_last if Native.gsp_buffer_read(@buffer, out, k) != 0
      out
    end

    def to_a
      head(@size)
    end

    def +(other)
      if other.is_a?(NArray)
        GPU.kernel(arity: 2) { |x, y| x + y }.call(self, other)
      else
        s = other.to_f
        GPU.kernel(arity: 1) { |x| x + s }.call(self)
      end
    end

    def -(other)
      if other.is_a?(NArray)
        GPU.kernel(arity: 2) { |x, y| x - y }.call(self, other)
      else
        s = other.to_f
        GPU.kernel(arity: 1) { |x| x - s }.call(self)
      end
    end

    def *(other)
      if other.is_a?(NArray)
        GPU.kernel(arity: 2) { |x, y| x * y }.call(self, other)
      else
        s = other.to_f
        GPU.kernel(arity: 1) { |x| x * s }.call(self)
      end
    end

    def /(other)
      if other.is_a?(NArray)
        GPU.kernel(arity: 2) { |x, y| x / y }.call(self, other)
      else
        s = other.to_f
        GPU.kernel(arity: 1) { |x| x / s }.call(self)
      end
    end

    def -@
      GPU.kernel(arity: 1) { |x| -x }.call(self)
    end

    def sum
      GPU.kernel(arity: 1, reduce: :sum) { |x| x }.call(self)
    end
  end

  class SFloat < NArray
    def rfft
      raise NotImplementedError, "rfft is not part of the spike"
    end
  end

  class SComplex < NArray
    def power_spectrum(count = nil)
      raise NotImplementedError, "power_spectrum is not part of the spike"
    end
  end

  class Kernel
    def self.compile(source, inputs, reduce_code)
      kernel = new
      kernel.build(source, inputs, reduce_code)
      kernel
    end

    def build(source, inputs, reduce_code)
      @glsl = source
      @arrays = inputs
      @reduce_code = reduce_code
      spirv = GPU.glsl_to_spirv(source)
      @pipeline = Native.gsp_pipeline_from_file(spirv, inputs + 1, 4, "kernel")
      File.delete(spirv)
      GPU.raise_last if @pipeline == nil
    end

    # An element-wise kernel answers a new array; a reduction answers a Float.
    def call(*args)
      unless args.size == @arrays
        raise ArgumentError, "wrong number of arguments (given #{args.size}, expected #{@arrays})"
      end
      a = args[0]
      n = a.size
      second = nil
      if @arrays == 2
        b = args[1]
        raise ShapeError, "shape mismatch: #{n} vs #{b.size}" if b.size != n
        second = b.buffer
      end

      if @reduce_code == 0
        out = SFloat.new(n)
        rc = if @arrays == 2
               Native.gsp_dispatch(@pipeline, a.buffer, second, out.buffer, 3, n, "kernel")
             else
               Native.gsp_dispatch(@pipeline, a.buffer, out.buffer, nil, 2, n, "kernel")
             end
        GPU.raise_last if rc != 0
        return out
      end

      partial = SFloat.new((n + 255) / 256)
      rc = if @arrays == 2
             Native.gsp_dispatch(@pipeline, a.buffer, second, partial.buffer, 3, n, "kernel")
           else
             Native.gsp_dispatch(@pipeline, a.buffer, partial.buffer, nil, 2, n, "kernel")
           end
      GPU.raise_last if rc != 0
      values = partial.to_a
      return values.min if @reduce_code == 2
      return values.max if @reduce_code == 3
      values.sum
    end
  end
end

# The Ruby halves of the gems, as they are in mruby-gpu-narray/mrblib and
# mruby-gpu-kernel/mrblib.
require "gpu/narray"
require "gpu/kernel"
