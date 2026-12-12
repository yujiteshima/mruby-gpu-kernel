# gpu.rb -- a spike: the part of the mruby-gpu gems that is C in mruby,
# written for Spinel on top of native/gpu_sp.c (the flat API over
# mruby-gpu-runtime's own Vulkan core).
#
# Float32 only. Arithmetic goes through traced kernels instead of the narray
# gem's own shaders, to keep the spike small.
#
# From the prototype of 2026-12-12 (~/work/mruby/spinel-gpu-spike), with what
# the ahead-of-time spike needs added: an array has a shape (reshape), there
# is GPU.fftfreq, and GPU::Fused#call and #signature, which are C in the gem,
# are here in Ruby. A fused kernel's SPIR-V comes from the table that the
# build step linked into the program when its GLSL is there, and from
# glslangValidator otherwise.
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
    ffi_func :gsp_buffer_save,        [:ptr, :str], :long
    ffi_func :gsp_aot_count,          [], :long
    ffi_func :gsp_pipeline_precompiled, [:str, :long, :long, :str], :ptr
    ffi_func :gsp_fuse_begin,         [], :void
    ffi_func :gsp_fuse_buffer,        [:ptr], :void
    ffi_func :gsp_fuse_word,          [:long], :void
    ffi_func :gsp_fuse_float,         [:double], :void
    ffi_func :gsp_fuse_dispatch,      [:ptr, :long, :str], :long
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
      @shape = [count]
      @base = nil
      @buffer = Native.gsp_buffer_new(count)
      GPU.raise_last if @buffer == nil
      # The collector frees the GPU memory with the object. The runtime keeps
      # a buffer that a recorded dispatch still uses until the batch has run.
      buffer = @buffer
      ObjectSpace.define_finalizer(self, proc { Native.gsp_buffer_free(buffer) })
    end

    # The same elements under another shape. The copy holds the array it came
    # from, which owns the GPU memory.
    def reshape(*dims)
      count = 1
      dims.each { |d| count *= d }
      unless count == @size
        raise ShapeError, "cannot reshape #{@size} elements to #{dims.inspect}"
      end
      view = dup
      view.become_view(self, dims)
      view
    end

    def become_view(base, dims)
      @base = base
      @shape = dims
    end

    # The raw float32 bytes, to a file.
    def save(path)
      GPU.raise_last if Native.gsp_buffer_save(@buffer, path) != 0
      self
    end

    def buffer
      @buffer
    end

    def size
      @size
    end
    alias length size

    def ndim
      @shape.size
    end

    def shape
      @shape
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

  # numpy.fft.fftfreq(n): 0, 1/n, ..., then the negative frequencies. In the
  # gems this is mruby-gpu-narray's, in C.
  def self.fftfreq(n)
    values = Array.new(n, 0.0)
    n.times { |i| values[i] = (i < (n + 1) / 2 ? i : i - n).to_f / n }
    SFloat.cast(values)
  end

  # How many kernels the build step linked into this program.
  def self.precompiled_count
    Native.gsp_aot_count
  end

  class Kernel
    # The dtype arguments are the gem's; this spike has float32 alone.
    def self.compile(source, inputs, reduce_code, in_dtypes = 0, out_dtype = 0, shape = 0)
      kernel = new
      kernel.build(source, inputs, reduce_code)
      kernel
    end

    # A kernel for GPU.fuse: `arrays` inputs and `words` 32-bit words of push
    # constants. The SPIR-V is the one the build step made for exactly this
    # GLSL, if there is one; otherwise the GLSL is compiled now.
    def self.compile_fused(source, arrays, words, out_code = 0)
      kernel = new
      kernel.build_fused(source, arrays, words)
      kernel
    end

    # The gem's entry point for SPIR-V that GPU.precompile named. Spinel checks
    # that every method the gem's Ruby calls exists, so it is here; the table
    # of a Spinel program is C, and compile_fused already looks there.
    def self.load_fused(source, spirv, arrays, words, out_code = 0)
      compile_fused(source, arrays, words, out_code)
    end

    def build_fused(source, arrays, words)
      @glsl = source
      @arrays = arrays
      @words = words
      @reduce_code = 0
      @precompiled = true
      @pipeline = Native.gsp_pipeline_precompiled(source, arrays + 1, words * 4, "fuse")
      if @pipeline == nil
        GPU.raise_last unless Native.gsp_last_error_class == "NotPrecompiled"
        @precompiled = false
        spirv = GPU.glsl_to_spirv(source)
        @pipeline = Native.gsp_pipeline_from_file(spirv, arrays + 1, words * 4, "fuse")
        File.delete(spirv)
        GPU.raise_last if @pipeline == nil
      end
    end

    # Whether the SPIR-V came from the build step.
    def precompiled?
      @precompiled
    end

    def pipeline
      @pipeline
    end

    def arrays
      @arrays
    end

    def words
      @words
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

module GPU
  # GPU::Fused#signature and #call: fuse_plan and fused_call of the gem's
  # src/gpu_kernel.c, in Ruby. Float32 arrays, Floats and Integers.
  class Fused
    # [signature, the result's shape, the words before the scalars]
    def plan(args)
      unless args.size == @arity
        raise ArgumentError,
              "this fused expression takes #{@arity} argument(s), got #{args.size}"
      end
      rank = 0
      arrays = 0
      args.each do |a|
        if a.is_a?(NArray)
          arrays += 1
          rank = a.ndim if a.ndim > rank
        end
      end
      if arrays == 0
        raise ArgumentError, "GPU.fuse needs at least one array among its arguments"
      end

      # NumPy's rule: line the shapes up at the innermost dimension.
      result = Array.new(rank, 1)
      args.each do |a|
        next unless a.is_a?(NArray)
        shape = a.shape
        shape.size.times do |j|
          d = rank - shape.size + j
          want = shape[j]
          next if want == result[d] || want == 1
          unless result[d] == 1
            raise ShapeError, "GPU.fuse: shapes do not broadcast"
          end
          result[d] = want
        end
      end
      count = 1
      result.each { |e| count *= e }

      coords = @coords ? true : false
      kinds = ""
      letters = ""
      typed = false
      args.each do |a|
        if a.is_a?(NArray)
          if a.size == count
            kinds += "e"
          else
            kinds += "b"
            coords = true
          end
          letters += "f"
        elsif a.is_a?(Integer)
          kinds += "s"
          letters += "i"
          typed = true
        else
          kinds += "s"
          letters += "f"
        end
      end
      signature = "#{coords ? rank : 0}:#{kinds}"
      signature += ":#{letters}" if typed

      words = [count]
      if coords
        (1...rank).each { |d| words << result[d] }
        args.each_with_index do |a, i|
          next unless a.is_a?(NArray) && kinds[i] == "b"
          shape = a.shape
          lead = rank - shape.size
          rank.times do |d|
            stride = 0
            if d >= lead && shape[d - lead] != 1
              stride = 1
              ((d - lead + 1)...shape.size).each { |j| stride *= shape[j] }
            end
            words << stride
          end
        end
      end
      [signature, result, words]
    end

    def signature(*args)
      plan(args)[0]
    end

    def call(*args)
      signature, shape, words = plan(args)
      kernel = @kernels[signature] || specialize(signature)
      count = words[0]
      out = SFloat.new(count)
      Native.gsp_fuse_begin
      args.each { |a| Native.gsp_fuse_buffer(a.buffer) if a.is_a?(NArray) }
      Native.gsp_fuse_buffer(out.buffer)
      words.each { |w| Native.gsp_fuse_word(w) }
      args.each do |a|
        if a.is_a?(Integer)
          Native.gsp_fuse_word(a)
        elsif a.is_a?(Float)
          Native.gsp_fuse_float(a)
        end
      end
      GPU.raise_last if Native.gsp_fuse_dispatch(kernel.pipeline, count, "fuse") != 0
      shape.size > 1 ? out.reshape(*shape) : out
    end

    # Whether the kernel a call with these arguments runs came from the build step.
    def precompiled?(*args)
      signature = plan(args)[0]
      kernel = @kernels[signature] || specialize(signature)
      kernel.precompiled?
    end
  end
end
