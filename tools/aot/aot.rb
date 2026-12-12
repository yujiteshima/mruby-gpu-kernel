# The build step: compile a program's kernels when the program is built.
#
# This is for CRuby with Prism (part of Ruby from 3.3; `gem install prism`
# before that). It runs on the machine that builds the program, never on the
# device. tools/aot/gpu-kernel-aot is its command line, and mrbgem.rake runs
# it as part of the mruby build.
#
#   1. find     Prism finds the places in the program that make a kernel:
#               GPU.fuse { }, GPU.kernel { }, map { }, map2 { }, sum { }, dot.
#   2. describe For each it works out, from the source, which kernels the
#               place needs: the arguments of a GPU.fuse call (numbers, and
#               the dtypes and shapes of arrays), the dtypes of the others.
#               Where the source does not tell, it lists what is possible.
#   3. trace    An mruby that has this gem traces the blocks and prints the
#               GLSL: the tool writes a Ruby script and runs it. The mruby is
#               the one of the same build, so the text is what the program
#               will print on the device. (CRuby prints some Floats
#               differently: 100.0 / 3 is 33.333333333333336 there and
#               33.3333333333333 in mruby, and the table is keyed by text.)
#               The signature of a GPU.fuse call is worked out by that mruby
#               too, with the gem's own C (GPU::Fused#signature_for).
#   4. compile  glslangValidator turns each GLSL into SPIR-V.
#   5. emit     The table is written as C: include/gpu_kernel_aot.h.
#
# Only blocks that are plain arithmetic are traced, because tracing runs the
# block: operators, numbers, the kernel's own functions (sin, where, iterate,
# ...), locals and constants that the program writes once as a number, and
# top-level methods made of the same. Anything else is left to the run-time
# compile, and the report says why.

require "open3"
require "tmpdir"

begin
  require "prism"
rescue LoadError
  raise LoadError, "the build step of mruby-gpu-kernel needs Prism: run it with Ruby 3.3 or " \
                   "later, or `gem install prism` (#{RUBY_DESCRIPTION} has none)"
end

module GPUKernelAOT
  class Error < StandardError; end

  LETTERS = "fbwi".freeze   # float32, uint8, uint16, int32: the order of GPU::TYPES
  DTYPE_LETTER = { SFloat: "f", UInt8: "b", UInt16: "w", Int32: "i" }.freeze

  # Operators a block may use on a value.
  OPERATORS = %i[+ - * / > < >= <= == != & | ! -@ []].freeze

  # Constants of Ruby itself that a block may read.
  CONSTANTS = %w[Math::PI Math::E Float::INFINITY Float::NAN Float::EPSILON].freeze

  # Methods that give an array of the receiver's dtype, and of its shape.
  KEEP_DTYPE = %i[reshape seq fill dup flatten transpose].freeze
  KEEP_SHAPE = %i[seq fill dup].freeze

  # A place in a program that makes kernels.
  #   kind      :fuse, :kernel, :map, :map2, :sum or :dot
  #   code      the Ruby that the trace script runs for it
  #   refused   why it is not compiled at build time, or nil
  #   prelude   Ruby the block needs before it: locals, constants, methods
  #   uses      [Use]: the calls of a fused object or of a kernel, or the
  #             place itself for map, map2, sum and dot
  Site = Struct.new(:id, :kind, :file, :line, :source, :code, :arity, :reduce, :refused,
                    :prelude, :uses)

  # One use, and what the tracer is asked for it.
  #   requests  for :fuse, lists of argument descriptions for
  #             GPU::Fused#signature_for; for the others, lists of dtype codes
  #   exact     the source told everything: there is one request
  Use = Struct.new(:line, :source, :notes, :requests, :exact, :skipped)

  # What the tracer printed for one request.
  Kernel = Struct.new(:site, :label, :glsl, :spirv)

  # ---- 1. find, 2. describe ----

  class Finder
    def initialize(path, vocabulary, dtypes:, max_rank:, max_requests:)
      @path = path
      @vocabulary = vocabulary
      @dtypes = dtypes
      @max_rank = max_rank
      @max_requests = max_requests
      result = Prism.parse_file(path)
      unless result.success?
        raise Error, "#{path}: #{result.errors.map(&:message).join('; ')}"
      end
      @root = result.value
      @writes = Hash.new { |h, k| h[k] = [] }   # local name -> the values written to it
      @constants = {}                           # constant name -> its value node, at the top level
      @methods = {}                             # method name -> its def node, at the top level
      walk(@root) do |n, _|
        case n.type
        when :local_variable_write_node then @writes[n.name] << n.value
        when :local_variable_operator_write_node, :local_variable_or_write_node,
             :local_variable_and_write_node, :local_variable_target_node
          @writes[n.name] << nil      # written in a way this tool does not follow
        end
      end
      @root.statements.body.each do |n|
        @constants[n.name] = n.value if n.type == :constant_write_node
        @methods[n.name] = n if n.type == :def_node && n.receiver.nil?
      end
    end

    def sites
      found = []
      walk(@root) do |node, parent|
        next unless node.type == :call_node
        site = site_for(node, parent)
        found << site if site
      end
      found
    end

    private

    def walk(node, parent = nil, &visit)
      yield node, parent
      node.compact_child_nodes.each { |child| walk(child, node, &visit) }
    end

    def gpu?(node)
      return false unless node
      (node.type == :constant_read_node && node.name == :GPU) ||
        (node.type == :constant_path_node && node.parent.nil? && node.name == :GPU)
    end

    def block?(call)
      call.block && call.block.type == :block_node
    end

    def arguments(call)
      call.arguments ? call.arguments.arguments : []
    end

    def site_for(call, parent)
      name = call.name
      if gpu?(call.receiver) && name == :fuse && block?(call)
        fuse_site(call, parent)
      elsif gpu?(call.receiver) && name == :kernel && block?(call)
        kernel_site(call, parent)
      elsif call.receiver && %i[map sum].include?(name) && block?(call) && arguments(call).empty?
        method_site(call, name, [call.receiver])
      elsif call.receiver && name == :map2 && block?(call) && arguments(call).size == 1
        method_site(call, name, [call.receiver, arguments(call)[0]])
      elsif call.receiver && name == :dot && call.block.nil? && arguments(call).size == 1
        dot_site(call)
      end
    end

    def new_site(kind, call)
      Site.new(nil, kind, @path, call.location.start_line, call.slice, nil, nil, nil, nil, [], [])
    end

    # ---- what a block may contain ----

    # The problems of `node` as code that the tracer will run, and the Ruby it
    # needs before it (appended to `prelude`). `bound` holds the locals that
    # the code itself binds.
    def check(node, bound, prelude, problems, depth = 0)
      case node.type
      when :block_node
        inner = bound.dup
        bind_parameters(node.parameters, inner, problems)
        check(node.body, inner, prelude, problems, depth) if node.body
      when :statements_node
        node.body.each { |n| check(n, bound, prelude, problems, depth) }
      when :parentheses_node
        check(node.body, bound, prelude, problems, depth) if node.body
      when :integer_node, :float_node, :true_node, :false_node
        nil
      when :local_variable_read_node
        return if bound[node.name]
        values = @writes[node.name]
        if values.size == 1 && number?(values[0])
          prelude << "#{node.name} = #{values[0].slice}"
        else
          problems << "it reads the local #{node.name}, which the program does not write " \
                      "exactly once, as a number"
        end
      when :local_variable_write_node
        check(node.value, bound, prelude, problems, depth)
        bound[node.name] = true
      when :constant_read_node
        if number?(@constants[node.name])
          prelude << "#{node.name} = #{@constants[node.name].slice}"
        else
          problems << "it reads the constant #{node.name}, which is not written at the top " \
                      "level as a number"
        end
      when :constant_path_node
        problems << "it reads the constant #{node.slice}" unless CONSTANTS.include?(node.slice)
      when :call_node
        check_call(node, bound, prelude, problems, depth)
      else
        problems << "it has #{node.type.to_s.sub(/_node\z/, '').tr('_', ' ')} " \
                    "(#{node.slice.lines.first.strip})"
      end
    end

    def check_call(node, bound, prelude, problems, depth)
      if node.receiver
        if node.name == :[] && !(node.receiver.type == :local_variable_read_node &&
                                 bound[node.receiver.name] == :rest)
          # v[0] is an argument of a |*v| block. Anything else that is indexed
          # is not a number: `rows.map { |r| r[2] }` is ordinary Ruby.
          problems << "it indexes a value"
        elsif OPERATORS.include?(node.name)
          check(node.receiver, bound, prelude, problems, depth)
        else
          problems << "it calls #{node.name} on a value"
        end
        problems << "it gives #{node.name} a block" if node.block
      elsif @vocabulary.include?(node.name)
        if node.block
          if node.name == :iterate && node.block.type == :block_node
            check(node.block, bound, prelude, problems, depth)
          else
            problems << "it gives #{node.name} a block"
          end
        end
      elsif @methods[node.name]
        problems << "it gives #{node.name} a block" if node.block
        check_method(@methods[node.name], prelude, problems, depth)
      else
        problems << "it calls #{node.name}, which is neither one of the kernel's functions " \
                    "nor a method defined at the top level"
      end
      arguments(node).each { |a| check(a, bound, prelude, problems, depth) }
    end

    # A top-level method the block calls is copied into the trace, when it is
    # made of the same things as a block.
    def check_method(defn, prelude, problems, depth)
      return if prelude.include?(defn.slice)
      if depth >= 4
        problems << "it calls #{defn.name}, through too many methods to follow"
        return
      end
      bound = {}
      params = defn.parameters
      if params
        plain = params.optionals.empty? && params.rest.nil? && params.posts.empty? &&
                params.keywords.empty? && params.keyword_rest.nil? && params.block.nil? &&
                params.requireds.all? { |r| r.type == :required_parameter_node }
        if plain
          params.requireds.each { |r| bound[r.name] = true }
        else
          problems << "it calls #{defn.name}, whose parameters are not plain names"
        end
      end
      before = []
      check(defn.body, bound, before, problems, depth + 1) if defn.body
      before.each { |line| prelude << line }
      prelude << defn.slice
    end

    def bind_parameters(params, bound, problems)
      return unless params
      unless params.type == :block_parameters_node
        problems << "its parameters have no names (_1, it)"
        return
      end
      params.locals.each { |l| bound[l.name] = true }
      list = params.parameters
      return unless list
      unless list.optionals.empty? && list.posts.empty? && list.keywords.empty? &&
             list.keyword_rest.nil? && list.block.nil?
        problems << "its parameters are not plain names"
      end
      list.requireds.each do |r|
        if r.type == :required_parameter_node
          bound[r.name] = true
        else
          problems << "its parameters are not plain names"
        end
      end
      bound[list.rest.name] = :rest if list.rest && list.rest.type == :rest_parameter_node && list.rest.name
    end

    def number?(node)
      node && (node.type == :integer_node || node.type == :float_node)
    end

    # [problems or nil, prelude] of a block.
    def inspect_block(block)
      prelude = []
      problems = []
      check(block, {}, prelude, problems)
      [problems.empty? ? nil : problems.uniq.join("; "), prelude.uniq.join("\n")]
    end

    # The value of a keyword of a call, as its node; :absent when it is not there.
    def keyword(call, name)
      hash = arguments(call).find { |a| a.type == :keyword_hash_node }
      return :absent unless hash
      pair = hash.elements.find do |e|
        e.type == :assoc_node && e.key.type == :symbol_node && e.key.unescaped == name
      end
      pair ? pair.value : :absent
    end

    # The parameters a block names, or nil when it does not say (|*v|).
    def block_arity(block)
      params = block.parameters
      return 0 unless params
      return nil unless params.type == :block_parameters_node
      list = params.parameters
      return 0 unless list
      return nil if list.rest || !list.optionals.empty? || !list.posts.empty?
      list.requireds.size
    end

    # ---- what an expression is, as far as the source tells ----

    # The value of an expression, through locals that are written once.
    def resolve(node, depth = 0)
      return node unless node.type == :local_variable_read_node && depth < 8
      values = @writes[node.name]
      values.size == 1 && values[0] ? resolve(values[0], depth + 1) : node
    end

    # GPU::SFloat -> "f"; nil for anything else.
    def dtype_class(node)
      return nil unless node && node.type == :constant_path_node && node.parent && gpu?(node.parent)
      DTYPE_LETTER[node.name]
    end

    # The dtype letter of an array, from where it is made, or nil.
    def dtype_of(node, depth = 0)
      node = resolve(node)
      return nil unless node.type == :call_node && node.receiver && depth < 8
      receiver = node.receiver
      return "f" if gpu?(receiver) && node.name == :fftfreq
      letter = dtype_class(receiver)     # GPU::UInt8.new(...), .zeros, .cast, [...]
      return letter if letter
      return dtype_class(arguments(node)[0]) if node.name == :cast_to && arguments(node).size == 1
      return "f" if node.name == :real && arguments(node).empty?
      return dtype_of(receiver, depth + 1) if KEEP_DTYPE.include?(node.name)
      nil
    end

    def integers(nodes)
      nodes = nodes[0].elements if nodes.size == 1 && nodes[0].type == :array_node
      return nil if nodes.empty? || nodes.size > 4
      nodes.all? { |d| d.type == :integer_node && d.value >= 0 } ? nodes.map(&:value) : nil
    end

    # The shape of an array, from literal sizes where it is made, or nil.
    def shape_of(node, depth = 0)
      node = resolve(node)
      return nil unless node.type == :call_node && node.receiver && depth < 8
      receiver = node.receiver
      args = arguments(node)
      return integers(args) if node.name == :reshape
      if node.name == :fftfreq && (gpu?(receiver) || dtype_class(receiver))
        return args[0] && args[0].type == :integer_node ? [args[0].value] : nil
      end
      return integers(args) if dtype_class(receiver) && %i[new zeros ones].include?(node.name)
      return shape_of(receiver, depth + 1) if KEEP_SHAPE.include?(node.name)
      nil
    end

    # Whether an expression is surely not a GPU array: a literal.
    def literal?(node)
      %i[array_node hash_node range_node string_node integer_node float_node symbol_node
         interpolated_string_node].include?(resolve(node).type)
    end

    # ---- GPU.fuse ----

    def fuse_site(call, parent)
      site = new_site(:fuse, call)
      site.code = call.slice
      stated = keyword(call, "arity")
      if stated == :absent
        site.arity = block_arity(call.block)
        site.refused = "the number of arguments is not written (a |*v| block needs arity: " \
                       "with an Integer)" unless site.arity
      elsif stated.type == :integer_node
        site.arity = stated.value
      else
        site.refused = "arity: is not an Integer written in the source"
      end
      problems, site.prelude = inspect_block(call.block)
      site.refused ||= problems
      return site if site.refused

      calls = uses_of(call, parent)
      if calls.empty?
        unknown = [nil] * site.arity
        use = Use.new(site.line, "(no call found)", ["no call of this object was found"], nil, false)
        fill_fuse_use(use, unknown)
        site.uses << use
      end
      calls.each do |c|
        notes = []
        args = arguments(c).map { |a| fuse_argument(a, notes) }
        use = Use.new(c.location.start_line, c.slice, notes, nil, false)
        if args.size == site.arity
          fill_fuse_use(use, args)
        else
          use.skipped = "it has #{args.size} argument(s), and the block takes #{site.arity}"
        end
        site.uses << use
      end
      site
    end

    # The calls of the object a `GPU.fuse { }` or `GPU.kernel { }` makes: the
    # one that is chained to it, or those of the local it is assigned to, when
    # that local is written once.
    def uses_of(call, parent)
      if parent && parent.type == :call_node && parent.name == :call && parent.receiver.equal?(call)
        return [parent]
      end
      return [] unless parent && parent.type == :local_variable_write_node &&
                       @writes[parent.name].size == 1
      found = []
      walk(@root) do |n, _|
        found << n if n.type == :call_node && n.name == :call && n.receiver &&
                      n.receiver.type == :local_variable_read_node && n.receiver.name == parent.name
      end
      found
    end

    # An argument of a GPU.fuse call, as far as the source tells:
    #   "0.5" or "3"            a number, as it is written
    #   ["f", [1, 256]]         an array whose dtype and shape are known
    #   ["f", nil], [nil, nil]  an array whose shape, or dtype too, is not
    #   nil                     nothing is known
    def fuse_argument(node, notes)
      value = resolve(node)
      if number?(value)
        notes << "#{node.slice}: #{value.type == :float_node ? 'a Float' : 'an Integer'}"
        return value.slice
      end
      dtype = dtype_of(node)
      shape = shape_of(node)
      if dtype.nil? && shape.nil?
        notes << "#{node.slice}: a number or an array, the source does not tell"
        return nil
      end
      notes << "#{node.slice}: an array, " \
               "#{dtype ? "dtype #{dtype}" : 'dtype not known'}, " \
               "#{shape ? "shape #{shape.inspect}" : 'shape not known'}"
      [dtype, shape]
    end

    # The descriptions GPU::Fused#signature_for is asked: one when every
    # argument is known, else every kind of call the arguments could make, up
    # to @max_rank dimensions. An array whose shape is not known is given one
    # that makes it stretched, or not: the signature depends on nothing else.
    def fill_fuse_use(use, args)
      if args.all? { |a| a.is_a?(String) || (a.is_a?(Array) && a[0] && a[1]) }
        use.requests = [args.map { |a| a.is_a?(String) ? a : "[#{a[0].inspect}, #{a[1].inspect}]" }]
        use.exact = true
        return
      end
      requests = []
      (1..@max_rank).each do |rank|
        options = args.each_with_index.map do |a, i|
          next [a] if a.is_a?(String)
          letters = a && a[0] ? [a[0]] : @dtypes
          full = [2] * rank
          stretched = [1] * rank
          stretched[i % rank] = 2 if rank > 1
          arrays = letters.flat_map do |l|
            ["[#{l.inspect}, #{full.inspect}]", "[#{l.inspect}, #{stretched.inspect}]"]
          end
          a.nil? ? arrays + ["0.5", "1"] : arrays
        end
        combos = options[0].product(*options[1..])
        requests.concat(combos)
        break if requests.size > @max_requests
      end
      if requests.size > @max_requests
        use.skipped = "the source does not tell what its arguments are, and they could make " \
                      "more than #{@max_requests} kinds of call"
      else
        use.requests = requests
      end
    end

    # ---- GPU.kernel, map, map2, sum, dot ----

    # The lists of dtype codes for arrays whose dtype letters are `letters`,
    # nil for one the source does not tell: each of @dtypes then.
    def code_lists(letters)
      options = letters.map { |l| (l ? [l] : @dtypes).map { |x| LETTERS.index(x) } }
      options[0].product(*options[1..])
    end

    def describe_arrays(nodes, notes)
      nodes.map do |n|
        letter = dtype_of(n)
        notes << "#{n.slice}: #{letter ? "dtype #{letter}" : "dtype not known, taken as #{@dtypes.join(' or ')}"}"
        letter
      end
    end

    def kernel_site(call, parent)
      site = new_site(:kernel, call)
      site.code = call.block.slice
      arity = keyword(call, "arity")
      reduce = keyword(call, "reduce")
      dtypes = keyword(call, "dtypes")
      if arity == :absent
        site.arity = "nil"
      elsif arity.type == :integer_node
        site.arity = arity.slice
      else
        site.refused = "arity: is not an Integer written in the source"
      end
      if reduce == :absent || reduce.type == :nil_node
        site.reduce = "nil"
      elsif reduce.type == :symbol_node
        site.reduce = reduce.slice
      else
        site.refused ||= "reduce: is not a Symbol written in the source"
      end
      inputs = arity == :absent ? ((block_arity(call.block) || 0) > 1 ? 2 : 1) : site.arity.to_i
      base = [LETTERS.index("f")] * inputs
      unless dtypes == :absent
        list = dtypes.type == :array_node ? dtypes.elements : [dtypes]
        letters = list.map { |d| dtype_class(d) }
        if letters.all? && letters.size == inputs
          base = letters.map { |l| LETTERS.index(l) }
        else
          site.refused ||= "dtypes: is not one or two of the array classes written in the source"
        end
      end
      problems, site.prelude = inspect_block(call.block)
      site.refused ||= problems
      return site if site.refused

      site.uses << Use.new(site.line, "(GPU.kernel itself)", [], [base], true)
      # Kernel#call compiles the block again for arrays of other dtypes.
      uses_of(call, parent).each do |c|
        notes = []
        args = arguments(c)
        use = Use.new(c.location.start_line, c.slice, notes, nil, false)
        if args.size == inputs
          letters = describe_arrays(args, notes)
          use.requests = code_lists(letters)
          use.exact = letters.all?
        else
          use.skipped = "it has #{args.size} argument(s), and the kernel takes #{inputs}"
        end
        site.uses << use
      end
      site
    end

    def method_site(call, name, arrays)
      return nil if literal?(call.receiver)
      site = new_site(name, call)
      site.code = call.block.slice
      site.arity = arrays.size.to_s
      site.reduce = name == :sum ? ":sum" : "nil"
      problems, site.prelude = inspect_block(call.block)
      notes = []
      letters = describe_arrays(arrays, notes)
      # `map` with a block is every Array's too. A block that is not a
      # kernel's, on something that is not known to be a GPU array, is
      # ordinary Ruby and none of this tool's business.
      return nil if problems && letters.none?
      site.refused = problems
      site.uses << Use.new(site.line, call.slice.lines.first.strip, notes, code_lists(letters), letters.all?)
      site
    end

    def dot_site(call)
      arrays = [call.receiver, arguments(call)[0]]
      return nil if arrays.any? { |a| literal?(a) }
      site = new_site(:dot, call)
      site.prelude = ""
      notes = []
      letters = describe_arrays(arrays, notes)
      # GPU::NArray#dot makes its kernel for float32 first, whatever the
      # arrays are, and then for the arrays' dtypes.
      requests = ([[0, 0]] + code_lists(letters)).uniq
      site.uses << Use.new(site.line, call.slice, notes, requests, letters.all?)
      site
    end
  end

  # ---- 3. trace ----

  # Run a Ruby script with the tracer, an mruby that has mruby-gpu-kernel.
  def self.run_tracer(mruby, script)
    Dir.mktmpdir("gpu-kernel-aot") do |dir|
      path = File.join(dir, "trace.rb")
      File.write(path, script)
      out, err, status = Open3.capture3(mruby, path)
      unless status.success?
        raise Error, "the tracer (#{mruby}) failed:\n#{err}#{out}"
      end
      out
    end
  rescue SystemCallError => e
    raise Error, "the tracer (#{mruby}) could not be run: #{e.message}"
  end

  # The names a block may call: the methods of GPU::KernelContext.
  def self.vocabulary(mruby)
    out = run_tracer(mruby, 'print GPU::KernelContext.instance_methods(false).join(" ")' "\n")
    words = out.split.map(&:to_sym)
    raise Error, "the tracer (#{mruby}) has no mruby-gpu-kernel" if words.empty?
    words - [:reads_shape?]
  end

  # The script that traces the sites. For each kernel it prints
  #   KERNEL <site id> <label> <bytes of GLSL>
  # and then the GLSL, without a newline after it. The label is the signature
  # for GPU.fuse, and the dtype letters for the others. A request that cannot
  # be a call (shapes that do not broadcast, an expression that has no meaning
  # for those dtypes) prints "SKIP <site id> <message>", and a block that
  # cannot be traced prints "REFUSED <site id> <message>".
  def self.trace_script(sites)
    lines = []
    lines << "def aot_first_line(e)"
    lines << "  \"\#{e.class}: \#{e.message.split(\"\\n\")[0]}\""
    lines << "end"
    sites.each do |s|
      next if s.refused
      requests = s.uses.flat_map { |u| u.requests || [] }.uniq
      next if requests.empty?
      lines << "begin"
      s.prelude.each_line { |l| lines << "  #{l.chomp}" }
      lines << "  seen = {}"
      if s.kind == :fuse
        lines << "  fused = #{s.code}"
        lines << "  [#{requests.map { |r| "[#{r.join(', ')}]" }.join(', ')}].each do |args|"
        lines << "    begin"
        lines << "      sig = fused.signature_for(*args)"
        lines << "      next if seen[sig]"
        lines << "      seen[sig] = true"
        lines << "      source = GPU::Fused.build(fused.expr, sig)[0]"
        lines << "      print \"KERNEL #{s.id} \#{sig} \#{source.bytesize}\\n\""
        lines << "      print source"
        lines << "    rescue StandardError => e"
        lines << "      print \"SKIP #{s.id} \#{aot_first_line(e)}\\n\""
        lines << "    end"
        lines << "  end"
      else
        if s.kind == :dot
          lines << "  inputs = 2"
          lines << "  reduce = :sum"
          lines << "  tree = GPU::NArray.dot_tree"
        else
          lines << "  block = proc #{s.code}"
          lines << "  inputs = GPU.kernel_inputs(#{s.arity}, block)"
          lines << "  reduce = #{s.reduce}"
          lines << "  GPU.check_reduce(reduce)"
          lines << "  tree = GPU.trace_tree(inputs, &block)"
        end
        lines << "  #{requests.inspect}.each do |codes|"
        lines << "    begin"
        lines << "      next if codes.size != inputs"
        lines << "      label = codes.map { |c| #{LETTERS.inspect}[c] }.join"
        lines << "      source = GPU::Kernel.build(tree, inputs, reduce, codes.map { |c| GPU::TYPES[c] })[0]"
        lines << "      print \"KERNEL #{s.id} \#{label} \#{source.bytesize}\\n\""
        lines << "      print source"
        lines << "    rescue StandardError => e"
        lines << "      print \"SKIP #{s.id} \#{aot_first_line(e)}\\n\""
        lines << "    end"
        lines << "  end"
      end
      lines << "rescue StandardError => e"
      lines << "  print \"REFUSED #{s.id} \#{aot_first_line(e)}\\n\""
      lines << "end"
    end
    lines.join("\n") + "\n"
  end

  def self.trace(sites, mruby, log)
    out = run_tracer(mruby, trace_script(sites)).b
    kernels = []
    until out.empty?
      line, out = out.split("\n", 2)
      out ||= "".b
      word, id, rest = line.split(" ", 3)
      site = sites.find { |s| s.id == id.to_i }
      case word
      when "KERNEL"
        label, size = rest.split(" ")
        glsl = out[0, size.to_i]
        out = out[size.to_i..] || "".b
        kernels << Kernel.new(site, label, glsl, nil)
      when "SKIP"
        log << "#{File.basename(site.file)}:#{site.line}: one kind of call left out: #{rest}"
      when "REFUSED"
        site.refused = "tracing it raised #{rest}"
      else
        raise Error, "unexpected line from the tracer: #{line}"
      end
    end
    kernels
  end

  # ---- 4. compile ----

  def self.compile(kernels, glslang)
    cache = {}
    Dir.mktmpdir("gpu-kernel-aot") do |dir|
      kernels.each do |k|
        k.spirv = cache[k.glsl] ||= begin
          comp = File.join(dir, "k#{cache.size}.comp")
          spv = File.join(dir, "k#{cache.size}.spv")
          File.binwrite(comp, k.glsl)
          begin
            out, status = Open3.capture2e(glslang, "-V", comp, "-o", spv)
          rescue SystemCallError => e
            raise Error, "the GLSL compiler (#{glslang}) could not be run: #{e.message}; install " \
                         "glslang, or name it with GLSLANG= or --glslang"
          end
          unless status.success?
            raise Error, "#{glslang} refused the GLSL of #{k.site.file}:#{k.site.line} " \
                         "(#{k.label}):\n#{out}\n#{k.glsl}"
          end
          bytes = File.binread(spv)
          unless bytes.bytesize >= 20 && bytes.bytesize % 4 == 0 && bytes.unpack1("V") == 0x07230203
            raise Error, "#{glslang} wrote something that is not SPIR-V for " \
                         "#{k.site.file}:#{k.site.line} (#{k.label})"
          end
          bytes
        end
      end
    end
    kernels
  end

  # ---- 5. emit ----

  # One record for each distinct GLSL.
  def self.records(kernels)
    kernels.uniq(&:glsl)
  end

  # A C string literal, one line of the text on each line of the source.
  def self.c_string(text)
    text.b.each_line.map do |line|
      escaped = line.each_byte.map do |b|
        case b
        when 0x0a then "\\n"
        when 0x22 then "\\\""
        when 0x5c then "\\\\"
        when 0x3f then "\\?"      # no trigraphs
        when 0x20..0x7e then b.chr
        else format("\\%03o", b)
        end
      end.join
      "    \"#{escaped}\""
    end.join("\n")
  end

  # The table, as C: include/gpu_kernel_aot.h describes it.
  def self.emit_c(kernels, programs)
    list = records(kernels)
    out = +"/* The kernels of #{programs.map { |p| File.basename(p) }.join(', ')}, compiled when the\n"
    out << " * program was built. Written by tools/aot/gpu-kernel-aot of mruby-gpu-kernel:\n"
    out << " * do not edit. include/gpu_kernel_aot.h describes the table. */\n"
    out << "#include <gpu_kernel_aot.h>\n\n"
    out << "#if GPU_KERNEL_AOT_TABLE_VERSION != 1\n"
    out << "#error \"this table was written for version 1 of gpu_kernel_aot.h: make it again\"\n"
    out << "#endif\n\n"
    list.each_with_index do |k, i|
      words = k.spirv.unpack("V*")
      users = kernels.select { |o| o.glsl == k.glsl }
                     .map { |o| "#{File.basename(o.site.file)}:#{o.site.line} #{o.site.kind} #{o.label}" }.uniq
      out << "/* #{users.join('; ')} */\n"
      out << "static const char glsl_#{i}[] =\n#{c_string(k.glsl)};\n"
      out << "static const uint32_t spirv_#{i}[#{words.size}] = {\n"
      words.each_slice(8) { |row| out << "  " + row.map { |w| format("0x%08x", w) }.join(", ") + ",\n" }
      out << "};\n\n"
    end
    out << "const gpu_kernel_aot_entry gpu_kernel_aot_table[#{[list.size, 1].max}] = {\n"
    list.each_index do |i|
      out << "  { glsl_#{i}, sizeof(glsl_#{i}) - 1, spirv_#{i}, sizeof(spirv_#{i}) },\n"
    end
    out << "  { NULL, 0, NULL, 0 }\n" if list.empty?
    out << "};\n"
    out << "const size_t gpu_kernel_aot_table_size = #{list.size};\n"
    out
  end

  # What was found and what was made of it, for a person.
  def self.report(sites, kernels, log, mruby)
    out = +""
    sites.each do |s|
      out << "#{s.file}:#{s.line}: #{s.source.lines.first.strip}#{s.source.lines.size > 1 ? ' ...' : ''}\n"
      if s.refused
        out << "  left to the run-time compile: #{s.refused}\n"
        next
      end
      s.uses.each do |u|
        # A map, map2, sum or dot is its own use: the line is printed above.
        unless u.source.start_with?("(") || !%i[fuse kernel].include?(s.kind)
          out << "  line #{u.line}: #{u.source.lines.first.strip}\n"
        end
        u.notes.each { |n| out << "    #{n}\n" }
        if u.skipped
          out << "    left to the run-time compile: #{u.skipped}\n"
        elsif !u.exact
          out << "    not known from the source: compiled for each kind of call it could be\n"
        end
      end
      mine = kernels.select { |k| k.site.equal?(s) }
      out << "  compiled: #{mine.empty? ? 'nothing' : mine.map(&:label).join(' ')}\n"
    end
    out << "(no kernel found)\n" if sites.empty?
    log.each { |l| out << "note: #{l}\n" }
    list = records(kernels)
    glsl = list.sum { |k| k.glsl.bytesize }
    spirv = list.sum { |k| k.spirv.bytesize }
    out << "\n#{list.size} kernel(s) in the table, traced by #{mruby}: " \
           "#{glsl} bytes of GLSL and #{spirv} bytes of SPIR-V\n"
    out
  end

  # The whole step. Returns [the table as C, the report].
  def self.build(programs, mruby:, glslang: nil, dtypes: ["f"], max_rank: 2, max_requests: 200)
    glslang ||= ENV["GLSLANG"].to_s.empty? ? "glslangValidator" : ENV["GLSLANG"]
    words = vocabulary(mruby)
    sites = programs.flat_map do |path|
      Finder.new(path, words, dtypes: dtypes, max_rank: max_rank, max_requests: max_requests).sites
    end
    sites.each_with_index { |s, i| s.id = i }
    log = []
    kernels = compile(trace(sites, mruby, log), glslang)
    [emit_c(kernels, programs), report(sites, kernels, log, mruby)]
  end
end
