# The build step of the spike, for CRuby with Prism (it is part of Ruby from
# 3.3; this was written with 4.0.9).
#
#   1. find    Prism finds every `GPU.fuse { ... }` in a program, and says
#              whether the block can be traced without running the program.
#   2. sign    For each call of the fused object it works out the signature
#              ("2:bb"), from the arguments as they are written; where it
#              cannot, it lists the signatures the call could have.
#   3. trace   The blocks are traced by the gem's own mrblib/gpu_kernel.rb,
#              under CRuby or under an mruby that has the gem, and printed as
#              GLSL for each signature.
#   4. compile glslangValidator turns each GLSL into SPIR-V.
#   5. emit    The table GLSL -> SPIR-V is written as Ruby (for mruby) and
#              as C (for a Spinel package).
#
# route1/aot_build.rb and route2/aot_build.rb are the command lines. Route 2
# adds two things: the types that `spinel --emit-types` infers say what an
# argument is where the source does not, and Spinel can be the tracer.

require "prism"
require "digest"
require "fileutils"
require "open3"
require "tmpdir"

module AOT
  GEM_ROOT = File.expand_path("../../..", __dir__)
  MRBLIB = File.join(GEM_ROOT, "mrblib", "gpu_kernel.rb")

  # What the gem defines in C, for loading its Ruby half under CRuby. Nothing
  # here touches a GPU: tracing and printing GLSL are Ruby alone.
  STUBS = <<~RUBY
    module GPU
      class NArray
        def sum; 0.0; end
      end
      class Kernel; end
    end
  RUBY

  # A `GPU.fuse { ... }` in a program.
  Block = Struct.new(:id, :file, :line, :source, :arity, :reads_shape,
                     :refused,      # why it cannot be traced at build time, or nil
                     :prelude,      # Ruby the block needs before it: locals, constants, methods
                     :variable,     # the local the fused object is assigned to, or nil
                     :calls)        # [Call]

  # A call of a fused object: `low.(a, b)`.
  Call = Struct.new(:line, :source, :args,        # args: [Arg]
                    :signatures,                  # ["2:bb"], or the candidates
                    :exact)                       # the signature was worked out, not enumerated

  # One argument of a call, as far as the source tells.
  #   kind   :scalar or :array, or nil when unknown
  #   dtype  "f", "b", "w" or "i"; for a scalar, f for a Float and i for an Integer
  #   shape  [1, 256], or nil when unknown
  #   note   how it was learned, for the report
  Arg = Struct.new(:source, :kind, :dtype, :shape, :note)

  DTYPE_LETTER = { SFloat: "f", UInt8: "b", UInt16: "w", Int32: "i" }.freeze

  # ---- 1. find ----

  # What the gem defines in C, for compiling its Ruby half alone with Spinel,
  # which wants every method that is called to exist.
  SPINEL_STUBS = <<~RUBY
    module GPU
      class NArray
        def sum; 0.0; end
      end
      class Kernel
        def self.compile(source, inputs, reduce_code, in_dtypes = 0, out_dtype = 0, shape = 0); new; end
        def self.compile_fused(source, arrays, words, out_code = 0); new; end
        def self.load_fused(source, spirv, arrays, words, out_code = 0); new; end
        def call(*args); 0.0; end
      end
    end
    require "gpu/kernel"
    module GPU
      class Fused
        def signature(*args); "0:" + ("e" * args.size); end
        def call(*args); 0.0; end
      end
    end
  RUBY

  # The types of `spinel --emit-types`, by place.
  class SpinelTypes
    def initialize(json_path)
      require "json"
      @records = {}
      JSON.parse(File.read(json_path))["types"].each do |r|
        key = [File.basename(r["file"]), r["line"], r["col"], r["end_line"], r["end_col"], r["kind"]]
        @records[key] = r["rbs"]
      end
    end

    # "Float", "GPU::SFloat", "untyped", ... or nil when Spinel typed nothing there.
    def rbs(path, node)
      l = node.location
      @records[[File.basename(path), l.start_line, l.start_column, l.end_line, l.end_column,
                node.class.name.split("::").last]]
    end
  end

  class Finder
    def initialize(path, vocabulary, types = nil)
      @path = path
      @vocabulary = vocabulary
      @types = types
      @result = Prism.parse_file(path)
      unless @result.success?
        raise ArgumentError, "#{path}: #{@result.errors.map(&:message).join('; ')}"
      end
      @root = @result.value
      @writes = Hash.new { |h, k| h[k] = [] }   # local name -> the values written to it
      @constants = {}                           # constant name -> its write node, at the top level
      @methods = {}                             # method name -> its def node, at the top level
      index(@root)
      @root.statements.body.each do |node|
        @constants[node.name] = node if node.is_a?(Prism::ConstantWriteNode)
        @methods[node.name] = node if node.is_a?(Prism::DefNode) && node.receiver.nil?
      end
    end

    def blocks
      found = []
      walk(@root) do |node, parent|
        next unless fuse_call?(node)
        found << block_for(node, parent, found.size)
      end
      found
    end

    private

    def walk(node, parent = nil, &visit)
      yield node, parent
      node.compact_child_nodes.each { |child| walk(child, node, &visit) }
    end

    def index(node)
      walk(node) do |n, _|
        case n
        when Prism::LocalVariableWriteNode then @writes[n.name] << n.value
        when Prism::LocalVariableOperatorWriteNode, Prism::LocalVariableOrWriteNode,
             Prism::LocalVariableAndWriteNode, Prism::LocalVariableTargetNode
          @writes[n.name] << nil      # written in a way this tool does not follow
        end
      end
    end

    def gpu?(node)
      (node.is_a?(Prism::ConstantReadNode) && node.name == :GPU) ||
        (node.is_a?(Prism::ConstantPathNode) && node.parent.nil? && node.name == :GPU)
    end

    def fuse_call?(node)
      node.is_a?(Prism::CallNode) && node.name == :fuse && node.receiver && gpu?(node.receiver) &&
        node.block.is_a?(Prism::BlockNode)
    end

    def block_for(call, parent, id)
      block = call.block
      b = Block.new(id, @path, call.location.start_line, call.slice, nil, false, nil, "", nil, [])
      b.arity = arity_of(call, block)
      b.refused = "the number of arguments is not written (a |*v| block needs arity: <Integer>)" unless b.arity
      inspect_body(b, block)
      if parent.is_a?(Prism::LocalVariableWriteNode)
        b.variable = parent.name
        if @writes[parent.name].size == 1
          b.calls = calls_of(b)
        else
          b.variable = nil     # assigned more than once: which object a call uses is not known
        end
      end
      b
    end

    def arity_of(call, block)
      keyword = call.arguments&.arguments&.grep(Prism::KeywordHashNode)&.first
      stated = keyword&.elements&.find { |e| e.is_a?(Prism::AssocNode) && e.key.slice == "arity:" }
      return stated.value.value if stated && stated.value.is_a?(Prism::IntegerNode)
      return nil if stated
      params = block.parameters.is_a?(Prism::BlockParametersNode) ? block.parameters.parameters : nil
      return nil unless params
      return nil if params.rest || !params.optionals.empty? || !params.keywords.empty? ||
                    !params.posts.empty?
      params.requireds.size
    end

    # What the block reads from outside itself. A local is fine when the
    # program writes it once, as a number: GPU.fuse reads a local when it
    # traces, so it is a constant of the shader anyway. Constants and methods
    # of the top level are copied into the trace. Anything else is refused.
    def inspect_body(b, block)
      bound = {}
      reads = []
      prelude = []
      problems = []
      walk(block) do |n, _|
        case n
        when Prism::RequiredParameterNode, Prism::OptionalParameterNode,
             Prism::LocalVariableWriteNode, Prism::LocalVariableTargetNode
          bound[n.name] = true
        when Prism::LocalVariableReadNode then reads << n.name
        when Prism::InstanceVariableReadNode, Prism::GlobalVariableReadNode,
             Prism::ClassVariableReadNode, Prism::SelfNode
          problems << "it reads #{n.slice}"
        when Prism::ConstantReadNode
          if @constants[n.name]
            prelude << @constants[n.name].slice
          elsif !Object.const_defined?(n.name)
            problems << "it reads the constant #{n.name}, which this tool cannot find"
          end
        when Prism::CallNode
          b.reads_shape = true if n.receiver.nil? && shape_read?(n)
          next unless n.receiver.nil? && !@vocabulary.include?(n.name)
          if @methods[n.name]
            prelude << @methods[n.name].slice
          else
            problems << "it calls #{n.name}, which is neither the kernel's vocabulary " \
                        "nor a method of the top level"
          end
        end
      end
      (reads.uniq - bound.keys).each do |name|
        values = @writes[name]
        if values.size == 1 && number?(values[0])
          prelude << "#{name} = #{values[0].slice}"
        else
          problems << "it reads the local #{name}, which is not written once as a number"
        end
      end
      b.prelude = prelude.uniq.join("\n")
      b.refused ||= problems.uniq.join("; ") unless problems.empty?
    end

    def shape_read?(call)
      return true if call.name == :row || call.name == :col
      call.name == :index && call.arguments && !call.arguments.arguments.empty?
    end

    def number?(node)
      node.is_a?(Prism::IntegerNode) || node.is_a?(Prism::FloatNode)
    end

    # ---- 2. sign ----

    def calls_of(b)
      calls = []
      walk(@root) do |n, _|
        next unless n.is_a?(Prism::CallNode) && n.name == :call &&
                    n.receiver.is_a?(Prism::LocalVariableReadNode) && n.receiver.name == b.variable
        args = (n.arguments ? n.arguments.arguments : []).map { |a| arg_of(a) }
        calls << Call.new(n.location.start_line, n.slice, args, nil, false)
      end
      calls
    end

    def arg_of(node)
      arg = Arg.new(node.slice, nil, nil, nil, nil)
      value = resolve(node)     # a local that is written once stands for its value
      how = value.equal?(node) ? "literal" : "local, written once"
      case value
      when Prism::FloatNode
        arg.kind, arg.dtype, arg.note = :scalar, "f", "a Float #{how}"
      when Prism::IntegerNode
        arg.kind, arg.dtype, arg.note = :scalar, "i", "an Integer #{how}"
      else
        rbs = @types && @types.rbs(@path, node)
        if rbs == "Float" || rbs == "Integer"
          arg.kind, arg.dtype = :scalar, rbs == "Float" ? "f" : "i"
          arg.note = "#{rbs == 'Float' ? 'a Float' : 'an Integer'}, by Spinel's types"
          return arg
        end
        arg.shape = shape_of(node)
        arg.dtype = dtype_of(node)
        arg.kind = :array if arg.shape || arg.dtype || (rbs && rbs.start_with?("GPU::"))
        notes = []
        notes << (arg.shape ? "shape #{arg.shape.inspect} from reshape" : "shape unknown")
        notes << (arg.dtype ? "dtype #{arg.dtype} from #{@dtype_from}" : "dtype unknown")
        notes << "Spinel's type: #{rbs}" if rbs
        notes << "a number or an array: unknown" unless arg.kind
        arg.note = notes.join(", ")
      end
      arg
    end

    # "f" when Spinel's type for the expression is one of the array classes.
    def typed_dtype(node)
      rbs = @types && @types.rbs(@path, node)
      rbs && rbs.start_with?("GPU::") ? DTYPE_LETTER[rbs.sub("GPU::", "").to_sym] : nil
    end

    # The value of an expression, through locals that are written once.
    def resolve(node, depth = 0)
      return node unless node.is_a?(Prism::LocalVariableReadNode) && depth < 8
      values = @writes[node.name]
      values.size == 1 && values[0] ? resolve(values[0], depth + 1) : node
    end

    # [1, 256] for `anything.reshape(1, 256)`.
    def shape_of(node)
      node = resolve(node)
      return nil unless node.is_a?(Prism::CallNode) && node.name == :reshape && node.arguments
      dims = node.arguments.arguments
      dims.all? { |d| d.is_a?(Prism::IntegerNode) } ? dims.map(&:value) : nil
    end

    # "f" for an array that comes from GPU.fftfreq or from GPU::SFloat, through
    # the methods that keep the dtype.
    def dtype_of(node, depth = 0)
      if (letter = typed_dtype(node))
        @dtype_from = "Spinel's type"
        return letter
      end
      @dtype_from = "where the array is made"
      node = resolve(node)
      return nil unless node.is_a?(Prism::CallNode) && depth < 8
      receiver = node.receiver
      return nil unless receiver
      return "f" if gpu?(receiver) && node.name == :fftfreq
      if receiver.is_a?(Prism::ConstantPathNode) && receiver.parent && gpu?(receiver.parent) &&
         DTYPE_LETTER[receiver.name]
        return DTYPE_LETTER[receiver.name]
      end
      return dtype_of(receiver, depth + 1) if %i[reshape seq fill dup flatten transpose].include?(node.name)
      nil
    end
  end

  # The signature of a call, by the rules of fuse_plan in src/gpu_kernel.c, or
  # nil when some argument's kind, dtype or shape is not known.
  def self.exact_signature(args, reads_shape)
    return nil unless args.all? { |a| a.kind == :scalar || (a.kind == :array && a.shape && a.dtype) }
    arrays = args.select { |a| a.kind == :array }
    return nil if arrays.empty?
    rank = arrays.map { |a| a.shape.size }.max
    result = [1] * rank
    arrays.each do |a|
      a.shape.each_with_index do |want, j|
        d = rank - a.shape.size + j
        next if want == result[d] || want == 1
        return nil unless result[d] == 1    # does not broadcast: the call raises at run time
        result[d] = want
      end
    end
    count = result.inject(1, :*)
    kinds = args.map do |a|
      next "s" if a.kind == :scalar
      a.shape.inject(1, :*) == count ? "e" : "b"
    end
    signature(reads_shape || kinds.include?("b") ? rank : 0, kinds, args.map(&:dtype))
  end

  def self.signature(rank, kinds, letters)
    typed = letters.any? { |l| l != "f" }
    "#{rank}:#{kinds.join}#{typed ? ':' + letters.join : ''}"
  end

  # Every signature a call could have, given what is known of its arguments.
  # An argument of unknown kind is an array or a number (a Float or an
  # Integer); an unknown dtype is each of `dtypes`.
  def self.candidates(args, reads_shape, max_rank: 2, dtypes: ["f"])
    per_arg = args.map do |a|
      if a.kind == :scalar
        [["s", a.dtype]]
      else
        letters = a.dtype ? [a.dtype] : dtypes
        options = %w[e b].product(letters)
        options += [%w[s f], %w[s i]] unless a.kind
        options
      end
    end
    list = []
    combos = per_arg.empty? ? [] : per_arg[0].product(*per_arg[1..])
    combos.each do |combo|
      kinds = combo.map(&:first)
      letters = combo.map(&:last)
      next unless kinds.include?("e") || kinds.include?("b")
      if kinds.include?("b")
        (1..max_rank).each { |r| list << signature(r, kinds, letters) }
      elsif reads_shape
        (1..max_rank).each { |r| list << signature(r, kinds, letters) }
      else
        list << signature(0, kinds, letters)
      end
    end
    list.uniq
  end

  # The names a block may call: GPU::KernelContext's methods.
  def self.vocabulary
    out, status = Open3.capture2("ruby", "-e", <<~RUBY)
      #{STUBS}
      load #{MRBLIB.inspect}
      puts GPU::KernelContext.public_instance_methods(false)
    RUBY
    raise "cannot load #{MRBLIB} under CRuby" unless status.success?
    out.split.map(&:to_sym)
  end

  # Blocks of the programs, with the signatures of their calls filled in.
  # `given` is a list of signatures that replaces what the tool works out.
  # `types` is a SpinelTypes, for route 2.
  def self.find(paths, given: nil, max_rank: 2, dtypes: ["f"], types: nil)
    words = vocabulary
    id = 0
    paths.flat_map do |path|
      Finder.new(path, words, types).blocks.each do |b|
        b.id = id
        id += 1
        if b.calls.empty? && b.arity && !b.refused
          # Never called under a name this tool follows: every argument unknown.
          unknown = (0...b.arity).map { Arg.new("?", nil, nil, nil, "unknown") }
          b.calls << Call.new(b.line, "(no call found)", unknown, nil, false)
        end
        b.calls.each do |c|
          if given
            c.signatures, c.exact = given, true
          elsif (sig = exact_signature(c.args, b.reads_shape))
            c.signatures, c.exact = [sig], true
          else
            c.signatures = candidates(c.args, b.reads_shape, max_rank: max_rank, dtypes: dtypes)
          end
        end
      end
    end
  end

  # ---- 3. trace ----

  Kernel = Struct.new(:block, :signature, :arrays, :words, :out_code, :glsl, :spirv)

  # A Ruby program that traces the blocks and prints, for each signature,
  #   KERNEL <block id> <signature> <arrays> <words> <out dtype code> <bytes>
  # and then the GLSL. It runs under CRuby and under mruby.
  def self.trace_script(blocks)
    lines = []
    blocks.each do |b|
      next if b.refused
      sigs = b.calls.flat_map(&:signatures).uniq
      lines << "begin"
      b.prelude.each_line { |l| lines << "  #{l.chomp}" }
      lines << "  fused = #{b.source}"
      lines << "  #{sigs.inspect}.each do |sig|"
      lines << "    begin"
      lines << "      source, out_type = GPU::Fused.build(fused.expr, sig)"
      lines << "      arrays, words = GPU::Fused.layout_for(sig)"
      lines << "      puts \"KERNEL #{b.id} \#{sig} \#{arrays} \#{words} \#{GPU::TYPES.index(out_type)} \#{source.size}\""
      lines << "      print source"
      lines << "    rescue StandardError => e"
      lines << "      puts \"SKIP #{b.id} \#{sig} \#{e.class}: \#{e.message.split(\"\\n\")[0]}\""
      lines << "    end"
      lines << "  end"
      lines << "rescue StandardError => e"
      lines << "  puts \"REFUSED #{b.id} \#{e.class}: \#{e.message.split(\"\\n\")[0]}\""
      lines << "end"
    end
    lines.join("\n") + "\n"
  end

  # tracer: "cruby"; "spinel", which compiles the trace with the spinel on
  # PATH and runs it (`include` is then the directory that has gpu/kernel.rb);
  # or the path of an mruby that has mruby-gpu-kernel.
  def self.trace(blocks, tracer: "cruby", include: nil, log: $stderr)
    script = trace_script(blocks)
    out = Dir.mktmpdir("aot-trace") do |dir|
      path = File.join(dir, "trace.rb")
      if tracer == "cruby"
        File.write(path, "#{STUBS}\nload #{MRBLIB.inspect}\n#{script}")
        run(["ruby", path])
      elsif tracer == "spinel"
        File.write(path, "#{SPINEL_STUBS}\n#{script}")
        binary = File.join(dir, "trace")
        run(["spinel", "-I", include, path, "-o", binary])
        run([binary])
      else
        File.write(path, script)
        run([tracer, path])
      end
    end
    parse_trace(out, blocks, log)
  end

  def self.run(command)
    out, err, status = Open3.capture3(*command)
    raise "#{command.join(' ')} failed:\n#{err}#{out}" unless status.success?
    out
  end

  def self.parse_trace(out, blocks, log)
    kernels = []
    rest = out.b
    until rest.empty?
      line, rest = rest.split("\n", 2)
      rest ||= "".b
      word, id, tail = line.split(" ", 3)
      block = blocks[id.to_i]
      case word
      when "KERNEL"
        sig, arrays, words, out_code, size = tail.split(" ")
        glsl = rest[0, size.to_i]
        rest = rest[size.to_i..] || "".b
        kernels << Kernel.new(block, sig, arrays.to_i, words.to_i, out_code.to_i, glsl, nil)
      when "SKIP"
        log.puts "  #{File.basename(block.file)}:#{block.line}: signature #{tail}"
      when "REFUSED"
        block.refused = "tracing it raised #{tail}"
      else
        raise "unexpected line from the tracer: #{line}"
      end
    end
    kernels
  end

  # ---- 4. compile ----

  def self.compile(kernels, glslang: ENV["GLSLANG"] || "glslangValidator")
    cache = {}
    Dir.mktmpdir("aot-glsl") do |dir|
      kernels.each do |k|
        k.spirv = cache[k.glsl] ||= begin
          comp = File.join(dir, "k#{cache.size}.comp")
          spv = File.join(dir, "k#{cache.size}.spv")
          File.binwrite(comp, k.glsl)
          out, status = Open3.capture2e(glslang, "-V", comp, "-o", spv)
          raise "#{glslang} refused the GLSL of #{k.signature}:\n#{out}\n#{k.glsl}" unless status.success?
          File.binread(spv)
        end
      end
    end
    kernels
  end

  # One entry for each distinct GLSL.
  def self.table(kernels)
    kernels.uniq(&:glsl)
  end

  # ---- 5. emit ----

  def self.ruby_bytes(bytes)
    '"' + bytes.each_byte.map { |b| format("\\x%02x", b) }.join + '"'
  end

  # Ruby for mruby: one GPU.precompile(glsl, spirv) for each kernel.
  def self.emit_ruby(kernels, note)
    out = +"# Generated by #{note}. Do not edit.\n"
    out << "# Kernels compiled at build time: the GLSL that GPU.fuse prints, and its SPIR-V.\n"
    table(kernels).each do |k|
      out << "\n# #{File.basename(k.block.file)}:#{k.block.line}, signature #{k.signature}, " \
             "#{k.spirv.bytesize} bytes of SPIR-V\n"
      out << "GPU.precompile(#{k.glsl.dump},\n  #{ruby_bytes(k.spirv)})\n"
    end
    out
  end

  # An mrbgem that holds the table, for conf.gem in a build_config.rb.
  def self.emit_gem(dir, kernels, note)
    FileUtils.mkdir_p(File.join(dir, "mrblib"))
    File.write(File.join(dir, "mrbgem.rake"), <<~RUBY)
      # Generated by #{note}. Do not edit.
      MRuby::Gem::Specification.new('mruby-gpu-kernel-precompiled') do |spec|
        spec.license = 'MIT'
        spec.authors = 'generated'
        spec.summary = 'Kernels of one program, compiled at build time'
        spec.add_dependency 'mruby-gpu-kernel'
      end
    RUBY
    File.write(File.join(dir, "mrblib", "precompiled.rb"), emit_ruby(kernels, note))
  end

  def self.c_string(text)
    text.each_line.map { |l| "    " + l.dump }.join("\n")
  end

  # C for a Spinel package (or anything else that links C): the table, and
  # gpu_aot_find(glsl) -> the SPIR-V.
  def self.emit_c(kernels, note)
    entries = table(kernels)
    out = +"/* Generated by #{note}. Do not edit.\n"
    out << " * Kernels compiled at build time: the GLSL that GPU.fuse prints, and its SPIR-V. */\n"
    out << "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n\n"
    entries.each_with_index do |k, i|
      words = k.spirv.unpack("V*")
      out << "/* #{File.basename(k.block.file)}:#{k.block.line}, signature #{k.signature} */\n"
      out << "static const char glsl_#{i}[] =\n#{c_string(k.glsl)};\n"
      out << "static const uint32_t spirv_#{i}[#{words.size}] = {\n"
      words.each_slice(8) { |row| out << "  " + row.map { |w| format("0x%08x", w) }.join(", ") + ",\n" }
      out << "};\n\n"
    end
    out << "static const struct { const char *glsl; size_t glsl_size; const uint32_t *spirv; size_t spirv_size; } table[] = {\n"
    entries.each_index do |i|
      out << "  { glsl_#{i}, sizeof(glsl_#{i}) - 1, spirv_#{i}, sizeof(spirv_#{i}) },\n"
    end
    out << "  { NULL, 0, NULL, 0 }\n" if entries.empty?
    out << "};\n\n"
    out << <<~C
      long gpu_aot_count(void) { return #{entries.size}; }

      /* The SPIR-V for a GLSL source, or NULL when it was not compiled at build
       * time. *size is its size in bytes. */
      const uint32_t *gpu_aot_find(const char *glsl, size_t *size) {
        size_t n = strlen(glsl);
        for (size_t i = 0; i < #{entries.size}; i++) {
          if (table[i].glsl_size == n && memcmp(table[i].glsl, glsl, n) == 0) {
            *size = table[i].spirv_size;
            return table[i].spirv;
          }
        }
        return NULL;
      }
    C
    out
  end

  # What was found and what was made of it, for a person.
  def self.report(blocks, kernels, tracer:)
    out = +""
    blocks.each do |b|
      out << "#{b.file}:#{b.line}: #{b.source}\n"
      if b.refused
        out << "  not compiled at build time: #{b.refused}\n"
        next
      end
      out << "  arity #{b.arity}; reads the shape: #{b.reads_shape ? 'yes' : 'no'}; " \
             "needs before it: #{b.prelude.empty? ? 'nothing' : b.prelude.inspect}\n"
      b.calls.each do |c|
        out << "  line #{c.line}: #{c.source}\n"
        c.args.each_with_index do |a, i|
          out << "    argument #{i + 1}: #{a.source} -- #{a.note}\n"
        end
        out << "    #{c.exact ? 'signature' : "not known from the source; #{c.signatures.size} candidates"}: " \
               "#{c.signatures.join(' ')}\n"
      end
    end
    out << "\ntraced by #{tracer}; #{table(kernels).size} kernel(s):\n"
    table(kernels).each do |k|
      out << "  #{File.basename(k.block.file)}:#{k.block.line} #{k.signature}: " \
             "GLSL #{k.glsl.bytesize} bytes, sha256 #{Digest::SHA256.hexdigest(k.glsl)[0, 16]}; " \
             "SPIR-V #{k.spirv.bytesize} bytes, sha256 #{Digest::SHA256.hexdigest(k.spirv)[0, 16]}\n"
    end
    out
  end
end
