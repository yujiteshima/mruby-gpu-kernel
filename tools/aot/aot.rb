# The build step: compile a program's kernels when the program is built.
#
# This is for CRuby with Prism (part of Ruby from 3.3; `gem install prism`
# before that). It runs on the machine that builds the program, never on the
# device. tools/aot/gpu-kernel-aot is its command line, and mrbgem.rake runs
# it as part of the mruby build.
#
#   1. find     Prism finds the places in the program that make a kernel:
#               GPU.fuse { }, GPU.kernel { }, map { }, map2 { }, sum { }, dot,
#               GPU::RawKernel.new(glsl) and GPU.raw_kernel(glsl).
#   2. describe For each it works out, from the source, which kernels the
#               place needs: the arguments of a GPU.fuse call (numbers, and
#               the dtypes and shapes of arrays), the dtypes of the others,
#               the axis: of a reduction, and the String literals that the
#               GLSL of a raw kernel is made of. Where the source does not
#               tell, it lists what is possible.
#   3. trace    An mruby that has this gem traces the blocks and prints the
#               GLSL: the tool writes a Ruby script and runs it. The mruby is
#               the one of the same build, so the text is what the program
#               will print on the device: the table is keyed by text. (A
#               Float in the text is the gem's core's literal, not
#               Float#to_s, which CRuby and mruby print differently:
#               100.0 / 3 is 33.333332 in the GLSL of both.)
#               The signature of a GPU.fuse call is worked out by that mruby
#               too, with the gem's own C (GPU::Fused#signature_for). And it
#               reads the literals of a raw kernel's GLSL: mruby and CRuby do
#               not read every heredoc alike.
#   4. compile  glslangValidator turns each GLSL into SPIR-V.
#   5. emit     The table is written as C: src/core/gpu_kernel_aot.h.
#
# Only blocks that are plain arithmetic are traced, because tracing runs the
# block: operators, numbers, the kernel's own functions (sin, where, iterate,
# ...), the neighbours of its parameters (x.at(0, 1), x[row, col + 1]), locals
# and constants that the program writes once as a number, and top-level
# methods made of the same. The result may be an Array of such expressions,
# for several arrays from one kernel. Anything else is left to the run-time
# compile, and the report says why.
#
# What the tool gets wrong costs a kernel that is never used, or a kernel that
# is compiled when the program runs after all; it cannot make a program
# compute something else, because the table is keyed by the GLSL itself. But a
# kernel that the report calls compiled and the program then does not find is
# a failure on a device without glslang, so the tool follows only what the
# source says for certain: which variable a name means is Prism's `depth`, a
# parameter is never taken for a local of the same name, and a constant of the
# top level is only followed where it is read outside every class and module.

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

  LETTERS = "fbwic".freeze   # float32, uint8, uint16, int32, complex64: the order of GPU::TYPES
  DTYPE_LETTER = { SFloat: "f", UInt8: "b", UInt16: "w", Int32: "i", SComplex: "c" }.freeze

  # Operators a block may use on a value.
  OPERATORS = %i[+ - * / > < >= <= == != & | ! -@ []].freeze

  # Zero-argument methods on a traced value (complex parts, conjugate, abs, angle).
  VALUE_METHODS = %i[real imag conj conjugate abs angle].freeze

  # The element's own position, in a kernel's block.
  POSITIONS = %i[index row col].freeze

  # What a neighbour outside the array is: keywords of a neighbour, and of
  # every method that takes a kernel's block.
  BOUNDARY_KEYWORDS = %w[boundary cval].freeze

  # Constants of Ruby itself that a block may read.
  CONSTANTS = %w[Math::PI Math::E Float::INFINITY Float::NAN Float::EPSILON].freeze

  # Methods that give an array of the receiver's dtype, and of its shape.
  KEEP_DTYPE = %i[reshape seq fill dup flatten transpose].freeze
  KEEP_SHAPE = %i[seq fill dup rfft fft ifft fft2 ifft2 conj conjugate real imag abs].freeze

  # Methods of a String literal that a raw kernel's GLSL may have on it, and
  # the ones that change a String in place, besides those that end with "!".
  TEXT_METHODS = %i[freeze dup to_s strip chomp].freeze
  TEXT_CHANGES = %i[<< concat prepend replace insert clear setbyte []=].freeze

  # A place in a program that makes kernels.
  #   kind      :fuse, :kernel, :map, :map2, :sum, :dot or :raw
  #   code      the Ruby that the trace script runs for it: the block, and for
  #             :raw the literals of the GLSL
  #   boundary  the Ruby for its boundary: and cval:, "[:zero, 1.0]" (not for
  #             :fuse, whose code has them)
  #   refused   why it is not compiled at build time, or nil
  #   prelude   Ruby the block needs before it: locals, constants, methods
  #   uses      [Use]: the calls of a fused object or of a kernel, or the
  #             place itself for map, map2, sum, dot and a raw kernel
  #   text      for :raw, the GLSL as Prism reads it
  Site = Struct.new(:id, :kind, :file, :line, :source, :code, :arity, :reduce, :refused,
                    :prelude, :uses, :boundary, :text)

  # One use, and what the tracer is asked for it.
  #   requests  for :fuse, lists of argument descriptions for
  #             GPU::Fused#signature_for; for :raw, one empty list; for the
  #             others, [a list of dtype codes, the axis: or nil]
  #   exact     the source told everything: there is one request
  Use = Struct.new(:line, :source, :notes, :requests, :exact, :skipped)

  # What the tracer printed for one request.
  Kernel = Struct.new(:site, :label, :glsl, :spirv)

  # A scope of local variables: the program, a method, a class body, a block.
  #   writes   name -> the values written to it there; nil for a write whose
  #            value this tool does not follow, and for a parameter
  #   changed  name -> true when its value is changed in place (glsl << "...")
  Scope = Struct.new(:writes, :changed)

  # NumPy's rule for the shape of several arrays together, or nil when they do
  # not broadcast. Only for making up shapes for arrays whose shape the source
  # does not tell; the signature itself is always the gem's C.
  def self.broadcast(shapes)
    rank = shapes.map(&:size).max
    result = [1] * rank
    shapes.each do |shape|
      shape.each_with_index do |extent, j|
        d = rank - shape.size + j
        next if extent == result[d] || extent == 1
        return nil unless result[d] == 1
        result[d] = extent
      end
    end
    result
  end

  # ---- 1. find, 2. describe ----

  class Finder
    CLASS_BODIES = %i[class_node module_node singleton_class_node].freeze
    SOFT_SCOPES = %i[block_node lambda_node].freeze
    LOCAL_WRITES = %i[local_variable_operator_write_node local_variable_or_write_node
                      local_variable_and_write_node local_variable_target_node].freeze
    CONSTANT_WRITES = %i[constant_write_node constant_operator_write_node constant_or_write_node
                         constant_and_write_node constant_target_node].freeze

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
      @source = File.binread(path)
      @root = result.value
      # Which variable a read or a write is about is Prism's to say (`depth`:
      # how many blocks out it was declared). A local of the top level and a
      # parameter of the same name are two variables.
      @declared = {}.compare_by_identity     # read or write node -> the Scope of its variable
      @nesting = {}.compare_by_identity      # constant read node -> the classes and modules around it, by name
      @plain = {}.compare_by_identity        # constant write node -> true: a statement of the top level or a class body
      @constants = {}                        # [class or nil for the top level, name] -> the values written to it there
      @path_writes = {}                      # constant name -> true: also written as Filters::NAME = ...
      @constant_changes = {}                 # constant name -> true: its value is changed in place
      @method_defs = Hash.new(0)             # method name -> how often the file defines it, anywhere
      @methods = {}                          # method name -> its def node, at the top level
      index(@root, [], [])
      @root.statements.body.each do |n|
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

    # Record the scope of every local, and what is written to it; and the same
    # for constants, which belong to a class or module: `nesting` has the names
    # of those around `node`, from the outside in.
    def index(node, scopes, nesting)
      type = node.type
      if type == :program_node
        scopes = [new_scope]
        plain_writes(node.statements)
      elsif type == :def_node
        scopes = [new_scope]
        @method_defs[node.name] += 1
        bind_all(node.parameters, scopes[-1]) if node.parameters
      elsif CLASS_BODIES.include?(type)
        scopes = [new_scope]
        nesting += [full_name(node, nesting)]
        plain_writes(node.body)
      elsif SOFT_SCOPES.include?(type)
        scopes += [new_scope]
        bind_all(node.parameters, scopes[-1]) if node.parameters
      elsif type == :local_variable_write_node || LOCAL_WRITES.include?(type)
        scope = scopes[-1 - node.depth]
        if scope
          scope.writes[node.name] << (type == :local_variable_write_node ? node.value : nil)
          @declared[node] = scope
        end
      elsif type == :local_variable_read_node
        scope = scopes[-1 - node.depth]
        @declared[node] = scope if scope
      elsif type == :constant_read_node
        @nesting[node] = nesting
      elsif CONSTANT_WRITES.include?(type)
        (@constants[[nesting.last, node.name]] ||= []) << (@plain[node] ? node.value : nil)
      elsif type.start_with?("constant_path_") && type != :constant_path_node
        @path_writes[path_name(type == :constant_path_target_node ? node : node.target)] = true
      elsif type == :call_node && node.receiver && changes_text?(node.name)
        changed_in_place(node.receiver, scopes)
      end
      node.compact_child_nodes.each { |child| index(child, scopes, nesting) }
    end

    def new_scope
      Scope.new(Hash.new { |h, k| h[k] = [] }, {})
    end

    # The constants that a body writes in a statement of its own, not under an
    # `if` or in a block.
    def plain_writes(body)
      return unless body && body.type == :statements_node
      body.body.each { |n| @plain[n] = true if n.type == :constant_write_node }
    end

    # "Filters::Blur" for `class Blur` in `module Filters`.
    def full_name(node, nesting)
      return "#{nesting.last}::<<self" if node.type == :singleton_class_node
      name = node.constant_path.slice
      name.start_with?("::") ? name[2..] : [*nesting.last, name].join("::")
    end

    def changes_text?(name)
      TEXT_CHANGES.include?(name) || name.match?(/\w!\z/)
    end

    def changed_in_place(node, scopes)
      if node.type == :local_variable_read_node
        scope = scopes[-1 - node.depth]
        scope.changed[node.name] = true if scope
      elsif node.type == :constant_read_node || node.type == :constant_path_node
        @constant_changes[path_name(node)] = true
      end
    end

    # Every parameter and block-local under `node` is a write of an unknown
    # value in `scope`.
    def bind_all(node, scope)
      walk(node) do |n, _|
        next unless n.type.to_s.end_with?("parameter_node") || n.type == :block_local_variable_node
        scope.writes[n.name] << nil if n.respond_to?(:name) && n.name
      end
    end

    # The values the program writes to the variable a read is about.
    def writes_of(read)
      scope = @declared[read]
      scope ? scope.writes[read.name] : []
    end

    # The value of the constant a read is about, or nil when it is not certain.
    # Ruby looks in the class or module of the read first, then in those around
    # that one, then in the superclass, and at the top level last. So one that
    # a class around the read writes, once and in a plain statement, is known;
    # and one of the top level, when no class is around the read, for a
    # superclass may be in another file.
    def constant_value(read)
      around = @nesting[read]
      owner = around.reverse.find { |c| @constants.key?([c, read.name]) }
      return nil if @path_writes[read.name] || (owner.nil? && around.any?)
      values = @constants[[owner, read.name]]
      values && values.size == 1 ? values[0] : nil
    end

    # What parentheses hold, when that is one expression.
    def bare(node)
      while node.type == :parentheses_node && node.body && node.body.type == :statements_node &&
            node.body.body.size == 1
        node = node.body.body[0]
      end
      node
    end

    # ConstantPathNode#name is not in the Prism of Ruby 3.3 (0.19).
    def path_name(node)
      node.respond_to?(:name) ? node.name : node.child.name
    end

    def gpu?(node)
      return false unless node
      (node.type == :constant_read_node && node.name == :GPU) ||
        (node.type == :constant_path_node && node.parent.nil? && path_name(node) == :GPU)
    end

    def block?(call)
      call.block && call.block.type == :block_node
    end

    def arguments(call)
      call.arguments ? call.arguments.arguments : []
    end

    # The arguments of a call without its keywords.
    def positional(call)
      arguments(call).reject { |a| a.type == :keyword_hash_node }
    end

    # Whether the keywords of a map, map2 or sum are a kernel's: boundary:,
    # cval: and, for sum, axis:. `**opts` may hold just these.
    def kernel_keywords?(call)
      given = keywords(call)
      given.nil? || (given.keys - BOUNDARY_KEYWORDS - (call.name == :sum ? ["axis"] : [])).empty?
    end

    def site_for(call, parent)
      name = call.name
      if gpu?(call.receiver) && name == :fuse && block?(call)
        fuse_site(call, parent)
      elsif gpu?(call.receiver) && name == :kernel && block?(call)
        kernel_site(call, parent)
      elsif call.receiver && %i[map sum].include?(name) && block?(call) && positional(call).empty? &&
            kernel_keywords?(call)
        method_site(call, name, [call.receiver])
      elsif call.receiver && name == :map2 && block?(call) && positional(call).size == 1 && kernel_keywords?(call)
        method_site(call, name, [call.receiver, positional(call)[0]])
      elsif call.receiver && name == :dot && call.block.nil? && arguments(call).size == 1
        dot_site(call)
      elsif (gpu?(call.receiver) && name == :raw_kernel) || (name == :new && raw_kernel_class?(call.receiver))
        raw_site(call)
      end
    end

    # GPU::RawKernel
    def raw_kernel_class?(node)
      node && node.type == :constant_path_node && gpu?(node.parent) && path_name(node) == :RawKernel
    end

    def new_site(kind, call)
      Site.new(nil, kind, @path, call.location.start_line, call.slice, nil, nil, nil, nil, "", [])
    end

    # ---- what a block may contain ----

    # The problems of `node` as code that the tracer will run, and the Ruby it
    # needs before it (appended to `prelude`). `bound` holds the locals that
    # the code itself binds. `result`: the value of `node` is what the block
    # returns, where [x + y, x - y] is a kernel of several outputs.
    def check(node, bound, prelude, problems, depth = 0, result = false)
      case node.type
      when :block_node
        inner = bound.dup
        bind_parameters(node.parameters, inner, problems)
        check(node.body, inner, prelude, problems, depth, result) if node.body
      when :statements_node
        node.body.each { |n| check(n, bound, prelude, problems, depth, result && n.equal?(node.body.last)) }
      when :parentheses_node
        check(node.body, bound, prelude, problems, depth, result) if node.body
      when :array_node
        problems << "it has an Array (#{first_line(node)}) where one expression is needed" unless result
        problems << "it returns an empty Array" if result && node.elements.empty?
        node.elements.each { |n| check(n, bound, prelude, problems, depth) }
      when :integer_node, :float_node, :true_node, :false_node
        nil
      when :local_variable_read_node
        problems << "it has an Array (#{node.name}) where one expression is needed" if bound[node.name] == :array && !result
        return if bound[node.name]
        values = writes_of(node)
        if values.size == 1 && number?(values[0])
          prelude << "#{node.name} = #{values[0].slice}"
        else
          problems << "it reads the local #{node.name}, which is not a variable that the " \
                      "program writes exactly once, as a number"
        end
      when :local_variable_write_node
        array = bare(node.value).type == :array_node      # both = [x + y, x - y], which the block may return
        check(node.value, bound, prelude, problems, depth, result || array)
        bound[node.name] = array ? :array : true
      when :constant_read_node
        # A constant is looked up from where it is read, so only a read
        # outside every class and module is known to mean the top level's.
        value = constant_value(node) if @nesting[node].empty?
        if number?(value)
          prelude << "#{node.name} = #{value.slice}"
        else
          problems << "it reads the constant #{node.name}, which is not written exactly once, " \
                      "at the top level and as a number, or is read inside a class or module"
        end
      when :constant_path_node
        problems << "it reads the constant #{node.slice}" unless CONSTANTS.include?(node.slice)
      when :call_node
        check_call(node, bound, prelude, problems, depth, result)
      else
        problems << "it has #{node.type.to_s.sub(/_node\z/, '').tr('_', ' ')} (#{first_line(node)})"
      end
    end

    # The source of a node, or as much of it as goes on one line.
    def first_line(node)
      node.slice.lines.first.to_s.strip
    end

    def check_call(node, bound, prelude, problems, depth, result)
      return check_neighbour(node, bound, prelude, problems, depth) if neighbour?(node, bound)
      if node.receiver
        if node.name == :[] && !rest?(node.receiver, bound)
          # v[0] is an argument of a |*v| block. Anything else that is indexed
          # is not a number: `rows.map { |r| r[2] }` is ordinary Ruby.
          problems << "it indexes a value"
        elsif OPERATORS.include?(node.name) ||
              (VALUE_METHODS.include?(node.name) && arguments(node).empty?)
          check(node.receiver, bound, prelude, problems, depth)
        elsif gpu?(node.receiver) && node.name == :complex
          nil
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
      elsif @methods[node.name] && @method_defs[node.name] == 1
        # The block runs on a GPU::KernelContext, so a call without a receiver
        # that is none of the kernel's functions is a method of Object: one
        # that is defined at the top level.
        problems << "it gives #{node.name} a block" if node.block
        check_method(@methods[node.name], prelude, problems, depth, result)
      else
        problems << "it calls #{node.name}, which is neither one of the kernel's functions " \
                    "nor a method defined once, at the top level of this file"
      end
      arguments(node).each { |a| check(a, bound, prelude, problems, depth) }
    end

    # The parameter of a |*v| block.
    def rest?(node, bound)
      node.type == :local_variable_read_node && bound[node.name] == :rest
    end

    # x.at(0, 1) or x[row, col + 1], where x is a parameter or, in a |*v|
    # block, v[0]. `r[2]` is one in a block that is surely a kernel's. In a
    # `map` of something that may be an Array it is ordinary Ruby, unless it
    # reads the element's position, which only a kernel's block has.
    def neighbour?(node, bound)
      array = node.receiver
      return false unless array && %i[at []].include?(node.name)
      return false unless (array.type == :local_variable_read_node && bound[array.name] == true) ||
                          (array.type == :call_node && array.name == :[] && array.receiver &&
                           rest?(array.receiver, bound))
      return true if node.name == :at || @surely_kernel
      arguments(node).any? do |a|
        found = false
        walk(a) { |n, _| found ||= n.type == :call_node && n.receiver.nil? && POSITIONS.include?(n.name) }
        found
      end
    end

    def check_neighbour(node, bound, prelude, problems, depth)
      places = positional(node)
      @neighbour_dims ||= places.size
      ([node.receiver] + places).each { |n| check(n, bound, prelude, problems, depth) }
      given = keywords(node)
      if given.nil? || (given.keys - BOUNDARY_KEYWORDS).any?
        problems << "it gives #{node.name} something other than offsets, boundary: and cval:"
      else
        check_boundary(given, bound, prelude, problems, depth)
      end
      problems << "it gives #{node.name} a block" if node.block
    end

    # boundary: and cval:, of a neighbour or of a call with a kernel's block.
    def check_boundary(given, bound, prelude, problems, depth = 0)
      mode = given["boundary"]
      problems << "boundary: is not a Symbol written in the source" unless mode.nil? || mode.type == :symbol_node
      check(given["cval"], bound, prelude, problems, depth) if given["cval"]
    end

    # A top-level method the block calls is copied into the trace, when it is
    # made of the same things as a block.
    def check_method(defn, prelude, problems, depth, result)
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
      check(defn.body, bound, before, problems, depth + 1, result) if defn.body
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

    # [problems or nil, prelude, whether the only problems are locals and
    # constants that are not followed] of the block of a call, and of the
    # call's boundary: and cval:. `surely`: it is a kernel's block for certain.
    # `several`: it may return an Array, as every kernel's block but that of a
    # reduction. @neighbour_dims is then how many offsets its neighbours have,
    # or nil.
    def inspect_block(call, surely, several)
      prelude = []
      problems = []
      @surely_kernel = surely
      @neighbour_dims = nil
      check_boundary(keywords(call) || {}, {}, prelude, problems)
      check(call.block, {}, prelude, problems, 0, several)
      [problems.empty? ? nil : problems.uniq.join("; "), prelude.uniq.join("\n"),
       !problems.empty? && problems.all? { |p| p.start_with?("it reads the ") }]
    end

    # The keywords of a call, name -> value node; nil when it has `**opts` or
    # a key that is not a plain symbol: what it is called with is then not
    # written in the source.
    def keywords(call)
      found = {}
      arguments(call).each do |a|
        next unless a.type == :keyword_hash_node
        a.elements.each do |e|
          return nil unless e.type == :assoc_node && e.key.type == :symbol_node && e.key.unescaped
          found[e.key.unescaped] = e.value
        end
      end
      found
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
      values = writes_of(node)
      values.size == 1 && values[0] ? resolve(values[0], depth + 1) : node
    end

    # GPU::SFloat -> "f"; nil for anything else.
    def dtype_class(node)
      return nil unless node && node.type == :constant_path_node && node.parent && gpu?(node.parent)
      DTYPE_LETTER[path_name(node)]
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
      return "c" if %i[rfft fft ifft fft2 ifft2 conj conjugate].include?(node.name)
      return "f" if %i[real imag abs].include?(node.name) && arguments(node).empty?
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

    # Whether an expression is surely not a GPU array: a literal, (0...n), or
    # the Array that to_a gives.
    def literal?(node)
      node = bare(resolve(node))
      %i[array_node hash_node range_node string_node integer_node float_node symbol_node
         interpolated_string_node].include?(node.type) ||
        (node.type == :call_node && node.name == :to_a && arguments(node).empty?)
    end

    # ---- GPU.fuse ----

    ARITY_REFUSED = "arity: is not an Integer of 1 or more written in the source".freeze

    def fuse_site(call, parent)
      site = new_site(:fuse, call)
      site.code = call.slice
      given = keywords(call)
      stated = given && given["arity"]
      if given.nil? || positional(call).any? || (given.keys - ["arity"] - BOUNDARY_KEYWORDS).any?
        site.refused = "what it is called with is not written in the source " \
                       "(only arity: with an Integer, boundary: and cval: are followed)"
      elsif stated.nil?
        site.arity = block_arity(call.block)
        site.refused = "the number of arguments is not written (a |*v| block needs arity: " \
                       "with an Integer)" unless site.arity
      elsif stated.type == :integer_node && stated.value >= 1
        site.arity = stated.value
      else
        site.refused = ARITY_REFUSED
      end
      problems, site.prelude = inspect_block(call, true, true)
      site.refused ||= problems
      return site if site.refused
      dims = @neighbour_dims

      calls = uses_of(call, parent)
      if calls.empty?
        use = Use.new(site.line, "(no call found)", ["no call of this object was found"], nil, false)
        fill_fuse_use(use, [nil] * site.arity, dims)
        site.uses << use
      end
      calls.each do |c|
        notes = []
        use = Use.new(c.location.start_line, c.slice, notes, nil, false)
        if c.block || arguments(c).any? { |a| %i[splat_node keyword_hash_node].include?(a.type) }
          notes << "its arguments are not written one by one"
          fill_fuse_use(use, [nil] * site.arity, dims)
        else
          args = arguments(c).map { |a| fuse_argument(a, notes) }
          if args.size == site.arity
            fill_fuse_use(use, args, dims)
          else
            use.skipped = "it has #{args.size} argument(s), and the block takes #{site.arity}"
          end
        end
        site.uses << use
      end
      site
    end

    # The calls of the object a `GPU.fuse { }` or `GPU.kernel { }` makes: the
    # one that is chained to it, or those of the local it is assigned to, when
    # that variable is written once.
    def uses_of(call, parent)
      if parent && parent.type == :call_node && parent.name == :call && parent.receiver.equal?(call)
        return [parent]
      end
      return [] unless parent && parent.type == :local_variable_write_node
      scope = @declared[parent]
      return [] unless scope && scope.writes[parent.name].size == 1
      found = []
      walk(@root) do |n, _|
        found << n if n.type == :call_node && n.name == :call && n.receiver &&
                      n.receiver.type == :local_variable_read_node &&
                      n.receiver.name == parent.name && @declared[n.receiver].equal?(scope)
      end
      found
    end

    # An argument of a GPU.fuse call, as far as the source tells:
    #   "0.5" or "3"            a number, as it is written
    #   ["f", [1, 256]]         an array whose dtype and shape are known
    #   ["f", nil], [nil, [3]]  an array whose shape, or dtype, is not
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

    def describe(letter, shape)
      "[#{letter.inspect}, #{shape.inspect}]"
    end

    # The descriptions GPU::Fused#signature_for is asked: one when every
    # argument is known, else every kind of call the arguments could make.
    #
    # An array whose shape is not known is given shapes that make it
    # stretched, or not, or make the others stretched: the signature depends
    # on nothing else. Shapes the source does give are kept, and the made-up
    # ones are made to go with them, with as many dimensions or one more.
    # When no shape is known, up to @max_rank dimensions are tried. A block
    # that reads neighbours says how many dimensions the result has: `dims`.
    def fill_fuse_use(use, args, dims)
      if args.all? { |a| a.is_a?(String) || (a.is_a?(Array) && a[0] && a[1]) }
        use.requests = [args.map { |a| a.is_a?(String) ? a : describe(a[0], a[1]) }]
        use.exact = true
        return
      end
      known = args.select { |a| a.is_a?(Array) && a[1] }.map { |a| a[1] }
      base = known.empty? ? nil : GPUKernelAOT.broadcast(known)
      if !known.empty? && base.nil?
        use.skipped = "the shapes that are written do not broadcast"
        return
      end
      shape_sets = if base
                     ones = [1] * base.size
                     lead = [2] * (dims ? [dims - base.size, 0].max : (base.size < 4 ? 1 : 0))
                     [->(_i) { [base, ones, lead + base, lead + ones].uniq }]
                   else
                     (dims ? [dims] : (1..@max_rank)).map do |rank|
                       lambda do |i|
                         stretched = [1] * rank
                         stretched[i % rank] = 2 if rank > 1
                         [[2] * rank, stretched]
                       end
                     end
                   end
      requests = []
      shape_sets.each do |shapes_for|
        options = args.each_with_index.map do |a, i|
          next [a] if a.is_a?(String)
          letters = a && a[0] ? [a[0]] : @dtypes
          shapes = a && a[1] ? [a[1]] : shapes_for.call(i)
          arrays = letters.product(shapes).reject { |l, s| l == "c" && s.size > 3 }
                          .map { |l, s| describe(l, s) }
          a.nil? ? arrays + ["0.5", "1"] : arrays
        end
        return if too_many?(use, requests.size + options.map(&:size).inject(:*))
        requests.concat(options[0].product(*options[1..]))
      end
      use.requests = requests
    end

    # Whether a use could be more kinds of call than are compiled. To be asked
    # before they are listed: 16 unknown arguments can make billions.
    def too_many?(use, count)
      return false if count <= @max_requests
      use.skipped = "the source does not tell what its arguments are, and they could make " \
                    "more than #{@max_requests} kinds of call"
      true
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

    # axis: of a reduction: [the Integer or nil, whether the source tells it].
    def axis_of(node)
      return [nil, true] if node.nil?
      node = bare(resolve(node))
      node = constant_value(node) || node if node.type == :constant_read_node
      return [nil, true] if node.type == :nil_node
      node.type == :integer_node ? [node.value, true] : [nil, false]
    end

    AXIS_REFUSED = "axis: is not an Integer written in the source".freeze

    # What the tracer is asked for a call with arrays of `letters` that are
    # reduced along `axis`, or as a whole or not at all (nil). The GLSL of a
    # reduction along an axis says neither which axis nor how many dimensions
    # the arrays have. But an array of one dimension is reduced to a number,
    # by the kernel without an axis. `rank` is how many dimensions there are,
    # or nil when the source does not tell.
    def fill_use(use, letters, axis, rank)
      axes = [axis]
      if axis && !(-(rank || 4)...(rank || 4)).cover?(axis)
        use.skipped = "axis: #{axis} is out of bounds for an array of " \
                      "#{rank ? "#{rank} dimension(s)" : 'at most 4 dimensions'}"
        return
      elsif axis && rank == 1
        axes = [nil]
        use.notes << "axis: #{axis} of an array of one dimension: it is reduced to a number"
      elsif axis && rank.nil? && [0, -1].include?(axis)
        axes = [axis, nil]
        use.notes << "axis: #{axis}, and the source does not tell how many dimensions the array has: " \
                     "with one, it is reduced to a number, by another kernel"
      end
      return if too_many?(use, @dtypes.size**letters.count(nil) * axes.size)
      use.requests = code_lists(letters).product(axes)
      use.exact = letters.all? && axes.size == 1
    end

    # How many dimensions the arrays of a call have, or nil: from the shape of
    # any of them, for they all have one shape, or from the neighbours.
    def rank_of(arrays, dims)
      shape = arrays.map { |a| shape_of(a) }.compact.first
      shape ? shape.size : dims
    end

    def kernel_site(call, parent)
      site = new_site(:kernel, call)
      site.code = call.block.slice
      given = keywords(call)
      if given.nil? || positional(call).any? || (given.keys - %w[arity reduce axis dtypes] - BOUNDARY_KEYWORDS).any?
        site.refused = "what it is called with is not written in the source " \
                       "(arity:, reduce:, axis:, dtypes:, boundary: and cval: are followed, " \
                       "when they are written out)"
        return site
      end
      site.boundary = boundary_code(given)
      arity = given["arity"]
      reduce = given["reduce"]
      dtypes = given["dtypes"]
      if arity.nil? || arity.type == :nil_node
        site.arity = "nil"
      elsif arity.type == :integer_node && arity.value >= 1
        site.arity = arity.slice
      else
        site.refused = ARITY_REFUSED
      end
      if reduce.nil? || reduce.type == :nil_node
        site.reduce = "nil"
      elsif reduce.type == :symbol_node
        site.reduce = reduce.slice
      else
        site.refused ||= "reduce: is not a Symbol written in the source"
      end
      axis, told = axis_of(given["axis"])
      if !told
        site.refused ||= AXIS_REFUSED
      elsif axis && site.reduce == "nil"
        site.refused ||= "it has an axis: and no reduce:, which GPU.kernel refuses"
      end
      inputs = site.arity == "nil" ? ((ba = block_arity(call.block)) && ba > 1 ? ba : 1) : site.arity.to_i
      base = [LETTERS.index("f")] * inputs
      unless dtypes.nil? || dtypes.type == :nil_node
        list = dtypes.type == :array_node ? dtypes.elements : [dtypes]
        letters = list.map { |d| dtype_class(d) }
        if letters.all? && letters.size == inputs
          base = letters.map { |l| LETTERS.index(l) }
        else
          site.refused ||= "dtypes: does not name #{inputs} array class(es) written in the source"
        end
      end
      problems, site.prelude = inspect_block(call, true, site.reduce == "nil")
      site.refused ||= problems
      return site if site.refused
      dims = @neighbour_dims

      site.uses << Use.new(site.line, "(GPU.kernel itself)", [], [[base, axis]], true)
      # Kernel#call compiles the block again for arrays of other dtypes, and
      # for arrays of one dimension when it reduces along an axis.
      calls = uses_of(call, parent)
      if calls.empty? && axis
        use = Use.new(site.line, "(no call found)", ["no call of this object was found"], nil, false)
        fill_use(use, base.map { |code| LETTERS[code] }, axis, dims)
        site.uses << use
      end
      calls.each do |c|
        notes = []
        args = arguments(c)
        use = Use.new(c.location.start_line, c.slice, notes, nil, false)
        if c.block || args.any? { |a| %i[splat_node keyword_hash_node].include?(a.type) }
          notes << "its arguments are not written one by one"
          fill_use(use, [nil] * inputs, axis, dims)
        elsif args.size == inputs
          fill_use(use, describe_arrays(args, notes), axis, rank_of(args, dims))
        else
          use.skipped = "it has #{args.size} argument(s), and the kernel takes #{inputs}"
        end
        site.uses << use
      end
      site
    end

    def boundary_code(given)
      "[#{given['boundary'] ? given['boundary'].slice : ':clamp'}, #{given['cval'] ? given['cval'].slice : 'nil'}]"
    end

    def method_site(call, name, arrays)
      return nil if literal?(call.receiver)
      return nil if arrays.any? { |a| %i[splat_node keyword_hash_node].include?(a.type) }
      site = new_site(name, call)
      site.code = call.block.slice
      site.arity = arrays.size.to_s
      site.reduce = name == :sum ? ":sum" : "nil"
      given = keywords(call)
      site.boundary = boundary_code(given || {})
      notes = []
      letters = describe_arrays(arrays, notes)
      surely = letters.any? || (!given.nil? && given.any?)
      problems, site.prelude, only_reads = inspect_block(call, surely, name != :sum)
      # `map` with a block is every Array's too, though not with boundary: or
      # cval:. A block that is not a kernel's, on something that is not known
      # to be a GPU array, is ordinary Ruby and none of this tool's business;
      # and so is one with more parameters than there are arrays, as in
      # `pairs.map { |k, v| [v, k] }`.
      # A block that is arithmetic, and only reads something this tool does
      # not follow, may well be a kernel: it is reported, so that it is not a
      # surprise on the device.
      return nil if problems && !surely && !only_reads
      return nil if !surely && (block_arity(call.block) || 0) > arrays.size
      axis, told = axis_of(given && given["axis"])
      if given.nil?
        site.refused = "what it is called with is not written in the source (#{'axis:, ' if name == :sum}" \
                       "boundary: and cval: are followed, when they are written out)"
      else
        site.refused = told ? problems : AXIS_REFUSED
      end
      use = Use.new(site.line, first_line(call), notes, nil, false)
      fill_use(use, letters, axis, axis && rank_of(arrays, @neighbour_dims))
      site.uses << use
      site
    end

    def dot_site(call)
      arrays = [call.receiver, arguments(call)[0]]
      return nil if arrays.any? { |a| literal?(a) || %i[splat_node keyword_hash_node].include?(a.type) }
      site = new_site(:dot, call)
      notes = []
      letters = describe_arrays(arrays, notes)
      # GPU::NArray#dot makes its kernel for float32 first, whatever the
      # arrays are, and then for the arrays' dtypes.
      requests = ([[0, 0]] + code_lists(letters)).uniq.product([nil])
      site.uses << Use.new(site.line, call.slice, notes, requests, letters.all?)
      site
    end

    # ---- GPU::RawKernel ----

    def raw_site(call)
      site = new_site(:raw, call)
      source = positional(call)[0]
      problems = source ? [] : ["the call has none"]
      site.code, site.text = text_of(source, problems) if source
      unless problems.empty?
        site.refused = "its GLSL is not a String literal written in the source: #{problems.uniq.join('; ')}"
      end
      site.uses << Use.new(site.line, first_line(call), [], [[]], true)
      site
    end

    # The String that an expression is, when the source has all of it: [Ruby
    # that makes it, the String as Prism reads it]. That Ruby is literals, `+`
    # and TEXT_METHODS, and needs nothing of the program. For anything else
    # nil, and the reason in `problems`.
    def text_of(node, problems, depth = 0)
      node = bare(node)
      case node.type
      when :string_node
        return [literal_code(node), node.unescaped.b]
      when :interpolated_string_node
        filled = node.parts.find { |p| !%i[string_node interpolated_string_node].include?(p.type) }
        if filled
          problems << "it has #{first_line(filled)} in it"
        elsif node.opening_loc
          return [literal_code(node), node.parts.map(&:unescaped).join.b]
        else                                               # "a" "b"
          return joined(node.parts.map { |p| text_of(p, problems, depth) })
        end
      when :local_variable_read_node
        values = writes_of(node)
        if values.size == 1 && values[0] && !@declared[node].changed[node.name] && depth < 8
          return text_of(values[0], problems, depth + 1)
        end
        problems << "it reads the local #{node.name}, which is not a variable that the program " \
                    "writes exactly once and never changes"
      when :constant_read_node
        value = constant_value(node)
        if value && !@constant_changes[node.name] && depth < 8
          return text_of(value, problems, depth + 1)
        end
        problems << "it reads the constant #{node.name}, which is not written exactly once, and never " \
                    "changed, in the class or module around the call (at the top level, for a call " \
                    "outside every one)"
      when :call_node
        args = arguments(node)
        if node.receiver && node.block.nil? && node.name == :+ && args.size == 1
          return joined([node.receiver, args[0]].map { |n| text_of(n, problems, depth) })
        elsif node.receiver && node.block.nil? && TEXT_METHODS.include?(node.name) && args.empty?
          code, text = text_of(node.receiver, problems, depth)
          return code && ["(#{code}).#{node.name}", text.public_send(node.name)]
        end
        problems << "it comes from #{first_line(node)}"
      else
        problems << "it comes from #{first_line(node)}"
      end
      nil
    end

    def joined(texts)
      texts.all? ? [texts.map(&:first).join(" + "), texts.map(&:last).join] : nil
    end

    # A String literal, as it is written. A heredoc is written again, for the
    # rest of the line it starts on is not its own: its opening, its lines,
    # and the line that closes it, in parentheses.
    def literal_code(node)
      return node.slice.b unless node.opening_loc.slice.start_with?("<<")
      first = node.type == :string_node ? node : node.parts[0]
      from = first.content_loc.start_offset
      lines = @source.byteslice(from, node.closing_loc.start_offset - from)
      "(#{node.opening_loc.slice}\n".b + lines + "#{node.closing_loc.slice.chomp}\n)".b
    end
  end

  # ---- 3. trace ----

  # Run a Ruby script with the tracer, an mruby that has mruby-gpu-kernel.
  # Returns [standard output, standard error, whether it succeeded].
  def self.run_tracer(mruby, script)
    Dir.mktmpdir("gpu-kernel-aot") do |dir|
      path = File.join(dir, "trace.rb")
      File.write(path, script)
      out, err, status = Open3.capture3(mruby, path)
      [out, err.gsub(path, "the trace"), status.success?]
    end
  rescue SystemCallError => e
    raise Error, "the tracer (#{mruby}) could not be run: #{e.message}"
  end

  # The names a block may call: the methods of GPU::KernelContext.
  def self.vocabulary(mruby)
    out, err, ok = run_tracer(mruby, 'print GPU::KernelContext.instance_methods(false).join(" ")' "\n")
    raise Error, "the tracer (#{mruby}) failed:\n#{err}#{out}" unless ok
    words = out.split.map(&:to_sym)
    raise Error, "the tracer (#{mruby}) has no mruby-gpu-kernel" if words.empty?
    words - [:reads_shape?]
  end

  # The tool's half of a trace script. Everything of the tool's is in this
  # module, so that the program's own code, which comes after it, meets none
  # of the tool's variables. For each kernel it prints
  #   KERNEL <label> <bytes of GLSL>
  # and then the GLSL and a newline. The label is the signature for GPU.fuse,
  # "raw" for a raw kernel, and the dtype letters for the others, with "/axis"
  # for a reduction along one. A request that cannot be a call (shapes that do
  # not broadcast, an expression that has no meaning for those dtypes) prints
  # "SKIP <message>" when the source asked for exactly that call, and nothing
  # when it was one of the possible calls.
  TRACE_MODULE = "GPUKernelAOTTrace".freeze
  TRACE_HELPER = <<~'RUBY'.freeze
    module GPUKernelAOTTrace
      def self.fused=(fused)
        @fused = fused
      end

      def self.block=(block)
        @block = block
      end

      def self.emit(label, source)
        print "KERNEL #{label} #{source.bytesize}\n"
        print source
        print "\n"
      end

      def self.skip(error, quiet)
        print "SKIP #{error.class}: #{error.message.split("\n")[0]}\n" unless quiet
      end

      def self.fuse(requests, quiet)
        seen = {}
        requests.each do |args|
          begin
            sig = @fused.signature_for(*args)
            unless seen[sig]
              seen[sig] = true
              emit(sig, GPU::Fused.build(@fused.expr, sig)[0])
            end
          rescue StandardError => e
            skip(e, quiet)
          end
        end
      end

      def self.kernel(arity, reduce, boundary, requests, quiet)
        inputs = GPU.kernel_inputs(arity, @block)
        GPU.check_reduce(reduce)
        trace(GPU.trace_tree(inputs, *boundary, &@block), inputs, reduce, requests, quiet)
      end

      def self.dot(requests, quiet)
        trace(GPU::NArray.dot_tree, 2, :sum, requests, quiet)
      end

      def self.raw(glsl)
        emit("raw", glsl)
      end

      def self.trace(tree, inputs, reduce, requests, quiet)
        requests.each do |codes, axis|
          begin
            if codes.size == inputs
              GPU.check_axis(axis, reduce)
              types = codes.map { |c| GPU::TYPES[c] }
              letters = codes.map { |c| "fbwic"[c] }.join
              emit(axis.nil? ? letters : "#{letters}/axis", GPU::Kernel.build(tree, inputs, reduce, types, axis)[0])
            end
          rescue StandardError => e
            skip(e, quiet)
          end
        end
      end
    end
  RUBY

  # The script that traces one site: the helper, what the block needs before
  # it, as it is written in the program, and the block itself. Each site has
  # a script and a run of its own, so that nothing of one site reaches
  # another, and a site that cannot be traced is the only one that is lost.
  def self.trace_script(site)
    requests = site.uses.flat_map { |u| u.requests || [] }.uniq
    quiet = site.uses.any? { |u| u.requests && !u.exact }
    lines = [TRACE_HELPER]
    lines << site.prelude unless site.prelude.empty?
    case site.kind
    when :fuse
      lines << "#{TRACE_MODULE}.fused = #{site.code}"
      lines << "#{TRACE_MODULE}.fuse([#{requests.map { |r| "[#{r.join(', ')}]" }.join(', ')}], #{quiet})"
    when :dot
      lines << "#{TRACE_MODULE}.dot(#{requests.inspect}, #{quiet})"
    when :raw
      lines << "#{TRACE_MODULE}.raw(#{site.code})"
    else
      lines << "#{TRACE_MODULE}.block = proc #{site.code}"
      lines << "#{TRACE_MODULE}.kernel(#{site.arity}, #{site.reduce}, #{site.boundary}, #{requests.inspect}, #{quiet})"
    end
    lines.join("\n") + "\n"
  end

  def self.trace(sites, mruby, log)
    kernels = []
    sites.each do |site|
      next if site.refused
      next if site.uses.all? { |u| u.requests.nil? }
      if "#{site.prelude}\n#{site.code}".include?(TRACE_MODULE)
        site.refused = "it uses the name #{TRACE_MODULE}, which is this tool's"
        next
      end
      out, err, ok = run_tracer(mruby, trace_script(site))
      unless ok
        site.refused = "tracing it failed: #{err.lines.map(&:strip).reject(&:empty?).last || 'no message'}"
        next
      end
      found = parse_trace(out.b, site, log)
      if found
        kernels.concat(found)
      else
        site.refused = "tracing it printed something this tool does not understand"
        next
      end
      # Spinel reads a program with Prism, and its kernels are looked up in
      # this table too. The two read a line that ends with a backslash, in a
      # <<~'...' heredoc, in their own ways: mruby keeps the spaces that the
      # next line starts with.
      if site.kind == :raw && found.none? { |k| k.glsl == site.text }
        site.uses[0].notes << "mruby and Prism, which Spinel uses, do not read this String alike: compiled as each reads it"
        kernels << Kernel.new(site, "raw/prism", site.text, nil)
      end
    end
    kernels
  end

  # The kernels of one site's trace, or nil when the output is not a trace.
  def self.parse_trace(out, site, log)
    kernels = []
    until out.empty?
      line, out = out.split("\n", 2)
      out ||= "".b
      word, rest = line.split(" ", 2)
      case word
      when "KERNEL"
        label, size = rest.to_s.split(" ")
        return nil unless size && size =~ /\A\d+\z/ && out.bytesize > size.to_i && out[size.to_i] == "\n"
        kernels << Kernel.new(site, label, out[0, size.to_i], nil)
        out = out[(size.to_i + 1)..] || "".b
      when "SKIP"
        log << "#{File.basename(site.file)}:#{site.line}: one kind of call left out: #{rest}"
      else
        return nil
      end
    end
    kernels
  end

  # ---- 4. compile ----

  # The kernels with their SPIR-V. GLSL that the compiler refuses is an error
  # of this gem's, and stops the build, unless the program wrote it: a raw
  # kernel is then reported, and raises GPU::CompileError where it is made.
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
          if !status.success? && k.site.kind == :raw
            error = out.lines.grep(/\AERROR/).first || out.lines.last || "no message"
            k.site.refused = "#{File.basename(glslang)} refuses its GLSL: #{error.strip.sub("#{comp}:", 'line ')}"
            next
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
    kernels.reject { |k| k.site.refused }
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

  # The table, as C: src/core/gpu_kernel_aot.h describes it.
  def self.emit_c(kernels, programs)
    list = records(kernels)
    out = +"/* The kernels of #{programs.map { |p| File.basename(p) }.join(', ')}, compiled when the\n"
    out << " * program was built. Written by tools/aot/gpu-kernel-aot of mruby-gpu-kernel:\n"
    out << " * do not edit. src/core/gpu_kernel_aot.h describes the table. */\n"
    out << "#include <gpu_kernel_aot.h>\n\n"
    out << "#if GPU_KERNEL_AOT_TABLE_VERSION != 1\n"
    out << "#error \"this table was written for version 1 of gpu_kernel_aot.h: make it again\"\n"
    out << "#endif\n\n"
    list.each_with_index do |k, i|
      words = k.spirv.unpack("V*")
      users = kernels.select { |o| o.glsl == k.glsl }.map do |o|
        "#{File.basename(o.site.file)}:#{o.site.line} #{[o.site.kind.to_s, o.label].uniq.join(' ')}"
      end.uniq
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
        # A map, map2, sum, dot or raw kernel is its own use: the line is printed above.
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
    # A build without the run-time compile cannot make these: they are named
    # together, next to the count.
    left = sites.flat_map do |s|
      lines = s.refused ? [s.line] : s.uses.select(&:skipped).map(&:line)
      lines.map { |line| "#{File.basename(s.file)}:#{line}" }
    end.uniq
    out << "\n"
    out << "#{left.size} place(s) left to the run-time compile: #{left.join(', ')}\n" if left.any?
    list = records(kernels)
    glsl = list.sum { |k| k.glsl.bytesize }
    spirv = list.sum { |k| k.spirv.bytesize }
    out << "#{list.size} kernel(s) in the table, traced by #{mruby}: " \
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
