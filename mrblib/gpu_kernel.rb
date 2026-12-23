# Turn a Ruby block into a GPU kernel, on top of mruby-gpu-narray.
#
#   na.map { |x| x * 2 + sin(x) }
#   na.map2(nb) { |x, y| x * y + 1 }
#   na.sum { |x| x * 2 + 1 }
#   GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }.call(fx, fy)
#
# mruby has no way to read a block's AST, so we trace instead. The block is
# called once with a proxy (Expr) in place of the data. Every operator and math
# function on that proxy records itself and returns a new node, so calling the
# block builds an expression tree instead of computing anything. The tree is
# printed as GLSL, compiled to SPIR-V by glslangValidator, and run as a compute
# shader -- see src/gpu_kernel.c for that half.
#
# The compile can be done when the program is built instead (tools/aot): the
# GLSL is then looked up in a table that is linked into the program, and the
# device needs no glslangValidator. That is src/gpu_kernel.c's business too;
# nothing here changes, because the table's key is the GLSL this file prints.
#
# Consequences worth knowing:
#   * The block runs on a KernelContext (instance_exec), which is what lets you
#     write sin(x) rather than x.sin. Methods of the enclosing object are not
#     visible inside; local variables still are.
#   * mruby has no numeric coercion, so `2 * x` cannot work -- same rule as the
#     arrays themselves: keep the expression on the left, as in `x * 2`.
#   * Ruby's own `if`, `while`, `&&` and `||` cannot be traced: the proxy is
#     always truthy, so `if x > 0` takes the same branch for every element.
#     Use where(cond, a, b) for a branch and iterate(init, n) { |acc, i| } for
#     a loop; combine conditions with `&`, `|` and `!`. A Ruby loop with a
#     count known at trace time (3.times { ... }) is simply unrolled.
#   * A parameter is one element of its array. The elements around it are
#     x.at(dr, dc), by offsets, or x[row + dr, col + dc], by coordinates.
#   * The tree has no types. The arrays' dtypes are known only at a call, so
#     the generator types the tree when it prints it (Codegen), and the same
#     traced block is printed again for arrays of other dtypes.

module GPU
  # A node in the traced expression tree.
  class Expr
    # Nodes whose GLSL type is bool rather than float.
    BOOL_OPS = [:>, :<, :>=, :<=, :==, :!=, :and, :or, :not, :bconst].freeze

    def initialize(op, args = [])
      @op = op
      @args = args
    end
    attr_reader :op, :args

    def bool?
      BOOL_OPS.include?(@op)
    end

    def self.wrap(value)
      return value if value.is_a?(Expr)
      return new(:bconst, [value]) if true.equal?(value) || false.equal?(value)
      unless value.is_a?(Numeric)
        raise TypeError,
              "a GPU kernel expression takes Numeric or Expr, got #{value.class}"
      end
      # An Integer stays one (see Codegen); any other number is a float.
      value = value.to_f unless value.is_a?(Integer) || value.is_a?(Float)
      new(:const, [value])
    end

    # wrap, then insist on a float-typed node. `what` names the operation for
    # the error message.
    def self.numeric(value, what)
      e = wrap(value)
      if e.bool?
        raise TypeError,
              "#{what} needs a number but got a condition; " \
              "use where(cond, a, b) to turn a condition into a number"
      end
      e
    end

    # wrap, then insist on a bool-typed node.
    def self.boolean(value, what)
      e = wrap(value)
      unless e.bool?
        raise TypeError,
              "#{what} needs a condition (x > 0, x == 1, ...) but got a number"
      end
      e
    end

    # GLSL reads a bare 2 as an int, which will not implicitly convert in every
    # position, so every literal is emitted as a float. The core prints it
    # (gpu_kn_float_literal): the float32 nearest to the Float, whole when it
    # is a whole number below 1e15 ("2.0"), else as the shortest decimal that
    # reads back as it ("0.01", "33.333332", "1.0e+16"). Not Float#to_s, which
    # prints another text in each form of the gem and in each version of
    # mruby, while the text is in the GLSL, which the table is keyed by, and in
    # #key, which GPU.kernel's cache is keyed by. Infinity and NaN have no
    # literal in GLSL: they are given by their bits.
    def self.literal(f)
      GPU::Kernel.float_literal(f)
    end

    [:+, :-, :*, :/].each do |operator|
      define_method(operator) do |other|
        Expr.new(operator, [Expr.numeric(self, operator.to_s),
                            Expr.numeric(other, operator.to_s)])
      end
    end

    # Comparisons produce bool nodes: feed them to where / & / | / !.
    [:>, :<, :>=, :<=, :==, :!=].each do |operator|
      define_method(operator) do |other|
        Expr.new(operator, [Expr.numeric(self, operator.to_s),
                            Expr.numeric(other, operator.to_s)])
      end
    end

    # && and || cannot be overloaded, so the logical operators are the
    # bitwise ones. They bind tighter than comparisons in Ruby, so
    # parenthesise: (x > 1) & (x < 3).
    def &(other)
      Expr.new(:and, [Expr.boolean(self, "&"), Expr.boolean(other, "&")])
    end

    def |(other)
      Expr.new(:or, [Expr.boolean(self, "|"), Expr.boolean(other, "|")])
    end

    def !
      Expr.new(:not, [Expr.boolean(self, "!")])
    end

    def -@
      Expr.new(:neg, [Expr.numeric(self, "-")])
    end

    def real
      Expr.new(:real, [Expr.numeric(self, "real")])
    end

    def imag
      Expr.new(:imag, [Expr.numeric(self, "imag")])
    end

    def conj
      Expr.new(:conj, [Expr.numeric(self, "conj")])
    end
    alias conjugate conj

    def abs
      Expr.new(:abs, [Expr.numeric(self, "abs")])
    end

    def angle
      Expr.new(:angle, [Expr.numeric(self, "angle")])
    end

    # What a neighbour outside the array is, for an array a b c d:
    #   :clamp    the nearest element       a a a | a b c d | d d d
    #   :zero     cval:, or 0               0 0 0 | a b c d | 0 0 0
    #   :reflect  mirrored about the edge   c b a | a b c d | d c b
    #   :wrap     from the other end        b c d | a b c d | a b c
    # SciPy's names for them are nearest, constant, reflect and wrap.
    BOUNDARIES = [:clamp, :zero, :reflect, :wrap].freeze

    # The array's dimensions, and so the most offsets a neighbour has.
    MAX_DIMS = 4

    # x.at(1), x.at(-1, 0), x.at(0, 0, 1): the element of an input that many
    # steps away from the one being computed, one offset for each dimension,
    # outermost first. An offset is an Integer or an integer expression, such
    # as the round of an iterate or an Integer argument of GPU.fuse.
    #
    # boundary: and cval: are for this access. Without them it follows those
    # of GPU.kernel, GPU.fuse, map, map2 or sum; a boundary: of its own does
    # not take their cval:.
    def at(*offsets, boundary: nil, cval: nil)
      Expr.neighbour(self, offsets.map { |o| Expr.position(o) }, boundary, cval)
    end

    # x[row - 1, col], x[index + 1], x[index(0), index(1), 0]: the same by
    # coordinates, for a place that is not a fixed step away too, as in
    # x[row, int32(y)]. A coordinate below 0 is outside the array, and does
    # not count from its end.
    #
    # A coordinate written from the element's own (row - 1 in dimension 0) is
    # kept as the offset it stands for, so x[row - 1, col] and x.at(-1, 0)
    # are one expression, one shader and one compiled kernel.
    def [](*coords, boundary: nil, cval: nil)
      n = coords.size
      places = (0...n).map do |d|
        c = Expr.position(coords[d])
        Expr.offset_in(c, d, n) || Expr.new(:pos, [c])
      end
      Expr.neighbour(self, places, boundary, cval)
    end

    # places: for each dimension an offset, or a :pos node with a coordinate.
    def self.neighbour(array, places, boundary, cval)
      unless array.op == :var
        raise TypeError,
              "only an input array has neighbours, and #{array.inspect} is a computed expression; " \
              "take the neighbours of the inputs first, as in x.at(1) * 2 for (x * 2).at(1), " \
              "or compute the expression in a call of its own"
      end
      if places.empty? || places.size > MAX_DIMS
        raise ArgumentError,
              "a neighbour takes one offset or coordinate for each dimension of the array, " \
              "1 to #{MAX_DIMS}, got #{places.size}"
      end
      if boundary.nil?
        boundary = array.args[1] || :clamp
        cval = array.args[2] if cval.nil?
      end
      new(:at, [array, boundary, outside(boundary, cval)] + places)
    end

    # Checks boundary: and cval:, and returns the expression for cval:, nil
    # when it is not given.
    def self.outside(boundary, cval)
      unless BOUNDARIES.include?(boundary)
        raise ArgumentError,
              "unknown boundary mode #{boundary.inspect}; use :clamp, :zero, :reflect or :wrap"
      end
      return nil if cval.nil?
      unless boundary == :zero
        raise ArgumentError,
              "cval: is what boundary: :zero gives outside the array, and the boundary " \
              "here is #{boundary.inspect}"
      end
      numeric(cval, "cval:")
    end

    # One offset or coordinate. Codegen checks that an expression is an
    # integer, once the arrays' dtypes are known.
    def self.position(value)
      unless value.is_a?(Integer) || value.is_a?(Expr)
        raise TypeError,
              "a neighbour's offset or coordinate is an Integer or an integer expression, " \
              "got #{value.inspect}"
      end
      numeric(value, "a neighbour's offset or coordinate")
    end

    # The offset that the coordinate `e` is from the element's own in
    # dimension d, when it is written as one: 1 for row + 1, i - 1 for
    # row + i - 1, 0 for row. nil for any other. `index` is a coordinate for
    # an array of one dimension only.
    def self.offset_in(e, d, ndim)
      case e.op
      when :index
        own = e.args[0]
        own = 0 if own.nil? && ndim == 1
        own == d ? new(:const, [0]) : nil
      when :+, :-
        step = offset_in(e.args[0], d, ndim)
        return offset_sum(e.op, step, e.args[1]) unless step.nil?
        return nil if e.op == :-
        step = offset_in(e.args[1], d, ndim)
        step.nil? ? nil : offset_sum(:+, e.args[0], step)
      end
    end

    # a + b or a - b, worked out when both are Integers.
    def self.offset_sum(op, a, b)
      x = a.integer_literal
      y = b.integer_literal
      return new(:const, [op == :+ ? x + y : x - y]) unless x.nil? || y.nil?
      return b if x == 0 && op == :+
      return a if y == 0
      new(op, [a, b])
    end

    # The Integer this node is, nil when it is anything else.
    def integer_literal
      @op == :const && @args[0].is_a?(Integer) ? @args[0] : nil
    end

    # GLSL for a tree without loops. Kernel.source_for handles the general
    # case, where a loop needs statements as well as an expression.
    def to_glsl
      Codegen.new.expr(self)
    end

    # S-expression view of the tree, handy when showing what tracing produced.
    def inspect
      case @op
      when :var    then @args[0]
      when :const  then @args[0].is_a?(Integer) ? @args[0].to_s : Expr.literal(@args[0])
      when :bconst then @args[0].to_s
      when :acc    then "acc"
      when :idx    then "i"
      when :index  then @args[0] ? "(index #{@args[0]})" : "index"
      when :cast   then "(#{@args[0]} #{@args[1].inspect})"
      when :and    then "(& #{@args[0].inspect} #{@args[1].inspect})"
      when :or     then "(| #{@args[0].inspect} #{@args[1].inspect})"
      when :not    then "(! #{@args[0].inspect})"
      when :loop
        init, count, _acc, _idx, body = @args
        "(iterate #{init.inspect} #{count} #{body.inspect})"
      when :pos    then "[#{@args[0].inspect}]"
      when :at
        places = (3...@args.size).map { |i| @args[i].inspect }.join(" ")
        "(at #{@args[0].inspect} #{places} :#{@args[1]}#{@args[2].nil? ? '' : " #{@args[2].inspect}"})"
      else "(#{@op} #{@args.map { |a| a.inspect }.join(' ')})"
      end
    end
    alias to_s inspect

    # A string that two trees share only if they are the same expression. It
    # is what compiled kernels are cached by. #inspect is not enough: it shows
    # every loop's variables as acc and i. And the GLSL is not enough either:
    # x * 2 and float(x) * 2 print the same shader for a GPU::SFloat, and
    # different ones for a GPU::UInt8.
    def key(ids = {})
      case @op
      when :var    then @args[0]
      when :const  then @args[0].is_a?(Integer) ? @args[0].to_s : Expr.literal(@args[0])
      when :bconst then @args[0].to_s
      when :acc    then "acc##{ids[object_id]}"
      when :idx    then "i##{ids[object_id]}"
      when :index  then "index(#{@args[0]})"
      when :cast   then "(#{@args[0]} #{@args[1].key(ids)})"
      when :loop
        return "(loop##{ids[object_id]})" if ids[object_id]   # the same loop, used again
        init, count, acc, idx, body = @args
        n = ids.size
        ids[object_id] = n
        ids[acc.object_id] = n
        ids[idx.object_id] = n
        "(iterate##{n} #{init.key(ids)} #{count} #{body.key(ids)})"
      when :at
        places = (3...@args.size).map { |i| @args[i].key(ids) }.join(" ")
        "(at #{@args[0].key(ids)} #{@args[1]} #{@args[2].nil? ? '-' : @args[2].key(ids)} #{places})"
      else "(#{@op} #{@args.map { |a| a.key(ids) }.join(' ')})"
      end
    end
  end

  # Expression tree -> GLSL. An expression may need statements ahead of it (a
  # loop is a `for` in GLSL, not an expression), so the generator returns the
  # expression string and collects those statements in #lines, indented for
  # the block they belong in.
  #
  # The tree has no types: a block is traced before the arrays are known. The
  # generator gives each node one when it prints, from the dtypes of the
  # variables:
  #
  #   :f32                a float in GLSL
  #   :u8, :u16, :i32     an int in GLSL; which one decides the result's dtype
  #   :weak               an Integer literal, an Integer argument, the element
  #                       index or a loop's round: a number without a dtype
  #
  # An operation has the widest type of its operands (weak < u8 < u16 < i32 <
  # f32), which are mruby-gpu-narray's promotion rules. A weak value takes the
  # type of what it meets, and where only weak values meet (1 / 2, idx > 5,
  # the whole block) they are floats if the first array is a GPU::SFloat and
  # ints otherwise. So a kernel over GPU::SFloat arrays is all floats, as it
  # was before there were other dtypes.
  class Codegen
    RANK = { weak: 0, u8: 1, u16: 2, i32: 3, f32: 4, c64: 5 }.freeze
    CAST_NAMES = { f32: "float", u8: "uint8", u16: "uint16", i32: "int32" }.freeze

    # Built-ins that GLSL also has for int. The others turn an int into a float.
    INT_FUNCS = [:abs, :sign, :min, :max, :clamp].freeze

    COMPARISONS = [:>, :<, :>=, :<=, :==, :!=].freeze

    # The GLSL type of one loaded element of each dtype.
    ELEMENT = { f32: "float", u8: "int", u16: "int", i32: "int", c64: "vec2" }.freeze

    # The function that brings a coordinate back into the array.
    AT_BOUNDARY = { clamp: :at_clamp, reflect: :at_reflect, wrap: :at_wrap }.freeze

    # Float -> integer dtype: the limits as floats and as ints.
    SATURATE = {
      u8:  ["0.0", "255.0", "0", "255"],
      u16: ["0.0", "65535.0", "0", "65535"],
      i32: ["-2147483648.0", "2147483648.0", "(-2147483647 - 1)", "2147483647"]
    }.freeze

    # Functions a shader gets only when the expression uses them. Integer rules
    # follow mruby-gpu-narray (shader/elementwise.comp) and complex rules follow
    # mruby-gpu-narray (shader/complex.comp) and NumPy's complex64 loops:
    # `precise` prevents FMA contraction, Smith's division avoids overflow and
    # underflow, a 0+0i divisor divides each part by +0, and complex_abs is
    # overflow/underflow-safe hypot.
    #
    # Integer arithmetic is done on uints, here and in #emit_as. GLSL's ints
    # wrap around, but Metal, which MoltenVK compiles to, treats an overflow
    # of a signed integer as undefined and optimises on that: x + 1 > x became
    # true, and -2147483648 / 2 was off by one. Unsigned arithmetic wraps
    # everywhere, and has the same bits.
    #
    # floor_div never divides by zero, not even on a path whose result is
    # thrown away. With an early `if (y == 0) return 0;` the division still
    # ran once the function was inlined and flattened, and Metal, for which a
    # division by zero is undefined too, then took y for non-zero:
    # x / uint16(127 / (y * 0)) came out as x / 65535.
    HELPERS = {
      floor_div: <<~GLSL,
        int floor_div(int x, int y) {
            uint ux = x < 0 ? 0u - uint(x) : uint(x);
            uint uy = y < 0 ? 0u - uint(y) : uint(y);
            uint uq = ux / max(uy, 1u);
            uint q = (x < 0) == (y < 0) ? uq : 0u - uq - (uq * uy != ux ? 1u : 0u);
            return y == 0 ? 0 : int(q);
        }
      GLSL
      saturate: <<~GLSL,
        int saturate(float f, float lo, float hi, int ilo, int ihi) {
            if ((floatBitsToUint(f) & 0x7fffffffu) > 0x7f800000u) { return 0; }
            if (f <= lo) { return ilo; }
            if (f >= hi) { return ihi; }
            return int(f);
        }
      GLSL
      complex_add: <<~GLSL,
        vec2 complex_add(vec2 x, vec2 y) {
            precise float re = x.x + y.x;
            precise float im = x.y + y.y;
            return vec2(re, im);
        }
      GLSL
      complex_sub: <<~GLSL,
        vec2 complex_sub(vec2 x, vec2 y) {
            precise float re = x.x - y.x;
            precise float im = x.y - y.y;
            return vec2(re, im);
        }
      GLSL
      complex_add_real: <<~GLSL,
        vec2 complex_add_real(vec2 x, float s) {
            precise float re = x.x + s;
            uint im = floatBitsToUint(x.y);
            if (im == 0x80000000u) { im = 0u; }
            return vec2(re, uintBitsToFloat(im));
        }
      GLSL
      complex_sub_real: <<~GLSL,
        vec2 complex_sub_real(vec2 x, float s) {
            precise float re = x.x - s;
            return vec2(re, x.y);
        }
      GLSL
      complex_rsub_real: <<~GLSL,
        vec2 complex_rsub_real(float s, vec2 y) {
            precise float re = s - y.x;
            uint wy = floatBitsToUint(y.y);
            uint im = (wy & 0x7fffffffu) == 0u ? 0u : (wy ^ 0x80000000u);
            return vec2(re, uintBitsToFloat(im));
        }
      GLSL
      complex_mul: <<~GLSL,
        vec2 complex_mul(vec2 x, vec2 y) {
            precise float re = x.x * y.x - x.y * y.y;
            precise float im = x.x * y.y + x.y * y.x;
            return vec2(re, im);
        }
      GLSL
      complex_scale: <<~GLSL,
        vec2 complex_scale(vec2 x, float s) {
            precise float re = x.x * s;
            precise float im = x.y * s;
            return vec2(re, im);
        }
      GLSL
      complex_over_zero: <<~GLSL,
        float complex_over_zero(float v) {
            uint w = floatBitsToUint(v);
            uint m = w & 0x7fffffffu;
            if (m == 0u || m > 0x7f800000u) { return uintBitsToFloat(0x7fc00000u); }
            return uintBitsToFloat((w & 0x80000000u) | 0x7f800000u);
        }
      GLSL
      complex_div: <<~GLSL,
        vec2 complex_div(vec2 x, vec2 y) {
            if (((floatBitsToUint(y.x) | floatBitsToUint(y.y)) & 0x7fffffffu) == 0u) {
                return vec2(complex_over_zero(x.x), complex_over_zero(x.y));
            }
            precise float re, im;
            if (abs(y.x) >= abs(y.y)) {
                precise float rat = y.y / y.x;
                precise float scl = 1.0 / (y.x + y.y * rat);
                re = (x.x + x.y * rat) * scl;
                im = (x.y - x.x * rat) * scl;
            } else {
                precise float rat = y.x / y.y;
                precise float scl = 1.0 / (y.y + y.x * rat);
                re = (x.x * rat + x.y) * scl;
                im = (x.y * rat - x.x) * scl;
            }
            return vec2(re, im);
        }
      GLSL
      complex_div_real: <<~GLSL,
        vec2 complex_div_real(vec2 x, float s) {
            if ((floatBitsToUint(s) & 0x7fffffffu) == 0u) {
                return vec2(complex_over_zero(x.x), complex_over_zero(x.y));
            }
            precise float re = x.x / s;
            precise float im = x.y / s;
            return vec2(re, im);
        }
      GLSL
      complex_conj: <<~GLSL,
        vec2 complex_conj(vec2 z) {
            return vec2(z.x, uintBitsToFloat(floatBitsToUint(z.y) ^ 0x80000000u));
        }
      GLSL
      complex_abs: <<~GLSL,
        float complex_abs(vec2 z) {
            uint mr = floatBitsToUint(z.x) & 0x7fffffffu;
            uint mi = floatBitsToUint(z.y) & 0x7fffffffu;
            if (mr == 0x7f800000u || mi == 0x7f800000u) { return uintBitsToFloat(0x7f800000u); }
            if (mr > 0x7f800000u || mi > 0x7f800000u) { return uintBitsToFloat(0x7fc00000u); }
            float x = uintBitsToFloat(mr);
            float y = uintBitsToFloat(mi);
            float big = max(x, y);
            float small = min(x, y);
            if (small <= big * 0.000244140625) { return big; }
            precise float r = small / big;
            precise float h = big * sqrt(1.0 + r * r);
            return h;
        }
      GLSL
      complex_angle: <<~GLSL,
        float complex_angle(vec2 z) {
            if (z.x == 0.0 && z.y == 0.0) {
                bool negx = (floatBitsToUint(z.x) & 0x80000000u) != 0u;
                bool negy = (floatBitsToUint(z.y) & 0x80000000u) != 0u;
                float a = negx ? 3.1415927 : 0.0;
                return negy ? -a : a;
            }
            return atan(z.y, z.x);
        }
      GLSL
      # The coordinate d steps from c, where c < n, in a dimension of extent n.
      # On uints, and with no sum that can wrap, so that it holds for every
      # extent and every d.
      at_clamp: <<~GLSL,
        uint at_clamp(uint c, int d, uint n) {
            uint m = d < 0 ? 0u - uint(d) : uint(d);
            if (d < 0) { return m < c ? c - m : 0u; }
            return m < n - c ? c + m : n - 1u;
        }
      GLSL
      at_reflect: <<~GLSL,
        uint at_reflect(uint c, int d, uint n) {
            uint m = d < 0 ? 0u - uint(d) : uint(d);
            uint q = m / n;
            m -= q * n;
            bool over = d < 0 ? m > c : m >= n - c;
            uint i = d < 0 ? (over ? n - (m - c) : c - m) : (over ? m - (n - c) : c + m);
            return ((q + (over ? 1u : 0u)) & 1u) == 0u ? i : n - 1u - i;
        }
      GLSL
      at_wrap: <<~GLSL,
        uint at_wrap(uint c, int d, uint n) {
            uint m = (d < 0 ? 0u - uint(d) : uint(d)) % n;
            if (d < 0) { return m > c ? n - (m - c) : c - m; }
            return m < n - c ? c + m : m - (n - c);
        }
      GLSL
      at_inside: <<~GLSL
        bool at_inside(uint c, int d, uint n) {
            return d < 0 ? 0u - uint(d) <= c : uint(d) < n - c;
        }
      GLSL
    }.freeze

    attr_reader :lines

    # The dimensions whose coordinate the expression read, with index(d) or
    # for a neighbour, for a generator without a rank.
    attr_reader :coords

    # vars:    name -> type, for the block's parameters; float where not given
    # default: the first array's type, which weak values fall back to
    # rank:    the result's dimensions when the coordinates c0, c1, ... exist
    #          for exactly those (GPU.fuse); nil when the shader computes each
    #          coordinate that is asked for (GPU.kernel)
    def initialize(depth = 1, vars = {}, default = :f32, rank = nil)
      @lines = []
      @depth = depth
      @vars = vars
      @default_type = default
      @default = Codegen.glsl(default)
      @real_default = (default == :f32 || default == :c64) ? :float : :int
      @rank = rank
      @tmp = 0
      @scopes = [{}]    # per open block: loop node -> [accumulator name, :int / :float]
      @names = {}       # acc / idx node -> GLSL name, set when its loop is emitted
      @acc_class = {}   # acc node -> :int / :float, likewise
      @acc_types = {}   # acc node -> type, set when its loop is typed
      @types = {}
      @helpers = []
      @coords = []
      @arrays = {}        # name -> [buffer, prefix of its strides or nil], for the arrays
      @count = "pc.n"
      @integers = false   # printing a neighbour's offset or coordinate
      @locals = [{}]      # per open block: GLSL -> the local that holds its value
      @shape = false
      @outermost = false
    end

    # Where the neighbours are read from.
    # arrays: name -> [the buffer, nil] for an array whose elements are in the
    #         result's order, [the buffer, "pc.st0_"] for one that is read with
    #         strides of its own; no entry for a number
    # count:  the GLSL of the number of elements
    def read_from(arrays, count = "pc.n")
      @arrays = arrays
      @count = count
    end

    # Whether the shader needs the shape's push constants, and whether it
    # needs e0, the extent of the outermost dimension, which is not one.
    def shape?
      @shape || !@coords.empty?
    end

    def outermost?
      @outermost
    end

    # :int, :float or :vec2 for a type, nil for :weak.
    def self.glsl(type)
      return nil if type == :weak
      return :vec2 if type == :c64
      type == :f32 ? :float : :int
    end

    def self.wider(a, b)
      RANK[a] >= RANK[b] ? a : b
    end

    # The GLSL of the functions the expression needs, to go before main().
    def helpers
      @helpers.map { |h| HELPERS[h] + "\n" }.join
    end

    # [GLSL, type] of the whole block: the type is the result's dtype.
    def result(tree)
      t = type(tree)
      t = @default_type if t == :weak
      [expr(tree, Codegen.glsl(t)), t]
    end

    def type(e)
      @types[e.object_id] ||= type_of(e)
    end

    # A single number without a dtype: it takes the type of what it meets.
    # An operation on such numbers does not; see #computed_as.
    WEAK_LEAVES = [:const, :var, :idx, :index, :acc].freeze

    # What `e` is computed in, :int, :float or :vec2, when its user wants
    # `want`. A node with a dtype is computed in it. A single weak number is
    # computed as what its user wants (or :float if the user wants :vec2). An
    # operation on weak numbers alone (7 / 2, row * 10 + col, a where between
    # two Integers) is computed in the first array's real kind whoever uses it,
    # and converted afterwards: so 7 / 2 is 3 over an integer array and 3.5
    # over a GPU::SFloat or GPU::SComplex, in any place.
    def computed_as(e, want = nil)
      as = Codegen.glsl(type(e))
      return as if as
      if WEAK_LEAVES.include?(e.op)
        return (want == :vec2 ? :float : want) || weak_kind
      end
      weak_kind
    end

    # The GLSL for `e`, as an int, float or vec2 when `want` says so.
    def expr(e, want = nil)
      t = type(e)
      if @integers && floats?(e)
        # A float inside a coordinate, as in int32(sin(row / 2) * 3), is
        # computed as it is anywhere else.
        @integers = false
        s = expr(e, want)
        @integers = true
        return s
      end
      return condition(e) if t == :bool
      as = computed_as(e, want)
      s, have = emit_as(e, as)
      want ||= as
      return s if have == want
      if want == :vec2
        return "vec2(#{s}, 0.0)" if have == :float
        return "vec2(float(#{s}), 0.0)"
      end
      if have == :vec2
        raise TypeError,
              "a complex expression cannot be used where a real number is expected; " \
              "use .real, .imag or .abs"
      end
      return "float(#{s})" if want == :float
      # An operation on numbers without a dtype, computed in floats over a
      # GPU::SFloat and used among integers: converted as int32() converts.
      need(:saturate)
      "saturate(#{s}, #{SATURATE[:i32].join(', ')})"
    end

    private

    # What numbers without a dtype are computed in where only they meet.
    def weak_kind
      @integers ? :int : @real_default
    end

    # Whether `e` is computed in floats whatever its user wants.
    def floats?(e)
      t = type(e)
      t = widest(e.args) if t == :bool && COMPARISONS.include?(e.op)
      t == :f32 || t == :c64
    end

    def type_of(e)
      case e.op
      when :var   then @vars[e.args[0]] || :f32
      when :const then e.args[0].is_a?(Integer) ? :weak : :f32
      when :idx, :index then :weak
      when :acc
        @acc_types[e.object_id] ||
          raise(ArgumentError, "a loop variable was used outside its iterate block")
      when :cast
        if type(e.args[1]) == :c64
          raise TypeError,
                "cannot convert a complex value with #{CAST_NAMES[e.args[0]]}(); " \
                "use .real, .imag or .abs"
        end
        e.args[0]
      when :real, :imag
        at = type(e.args[0])
        at == :c64 ? :f32 : at
      when :conj
        type(e.args[0])
      when :abs
        at = type(e.args[0])
        at == :c64 ? :f32 : at
      when :angle
        type(e.args[0])
        :f32
      when :complex
        if e.args.size == 2 && (type(e.args[0]) == :c64 || type(e.args[1]) == :c64)
          raise TypeError, "complex(re, im) requires real arguments, got complex"
        end
        e.args.each { |a| type(a) }
        :c64
      when :loop  then loop_type(e)
      when :at    then neighbour_type(e)
      when :where
        type(e.args[0])
        Codegen.wider(type(e.args[1]), type(e.args[2]))
      when :neg, :+, :-, :*, :/ then widest(e.args)
      when :>, :<, :>=, :<=
        if type(e.args[0]) == :c64 || type(e.args[1]) == :c64
          raise TypeError,
                "comparison #{e.op} is not supported for complex values; " \
                "compare .real, .imag or .abs"
        end
        :bool
      when :==, :!=, :and, :or, :not
        e.args.each { |a| type(a) }
        :bool
      else
        if e.bool?
          :bool
        else
          if e.args.any? { |a| type(a) == :c64 }
            raise TypeError, "#{e.op} is not supported for complex values"
          end
          INT_FUNCS.include?(e.op) ? widest(e.args) : :f32
        end
      end
    end

    def widest(args)
      args.map { |a| type(a) }.inject { |a, b| Codegen.wider(a, b) }
    end

    # The accumulator has the widest type of its start and of what a round
    # gives, and a round's type depends on the accumulator's: go up until it
    # holds. Types read through the accumulator are forgotten on the way.
    def loop_type(e)
      init, _count, acc, _idx, body = e.args
      t = type(init)
      while true
        @acc_types[acc.object_id] = t
        @types = {}
        wider = Codegen.wider(t, type(body))
        return t if wider == t
        t = wider
      end
    end

    # A neighbour has the dtype of its array. What can be wrong with it is
    # known here: the arguments, their dtypes and the result's rank.
    def neighbour_type(e)
      array = e.args[0]
      ndim = e.args.size - 3
      unless @arrays[array.args[0]]
        raise TypeError,
              "#{e.inspect} reads a neighbour of #{array.inspect}, which is a number " \
              "in this call; only an array has neighbours"
      end
      t = type(array)
      if t == :c64 && ndim > 3
        raise GPU::ShapeError,
              "#{e.inspect} names a neighbour in #{ndim} dimensions, and a complex array " \
              "has 1 to 3 dimensions"
      end
      if @rank && @rank != ndim
        raise GPU::ShapeError,
              "#{e.inspect} names a neighbour in #{ndim} dimension#{ndim == 1 ? '' : 's'}, " \
              "and the result of this call has #{@rank}"
      end
      (3...e.args.size).each do |i|
        place = e.args[i]
        place = place.args[0] if place.op == :pos
        next unless [:f32, :c64].include?(type(place))
        raise TypeError,
              "a neighbour's offset or coordinate is an integer, and #{place.inspect} is " \
              "#{type(place) == :c64 ? 'complex' : 'a float'}; convert it with int32()"
      end
      type(e.args[2]) unless e.args[2].nil?
      t
    end

    def emit(line)
      @lines << ("    " * @depth) + line
    end

    # The name of a local with this value, declared where it is first asked
    # for. It is reused in that block and the blocks inside it: every name
    # the value reads holds still there.
    def local(glsl_type, prefix, value)
      @locals.reverse_each { |names| return names[value] if names[value] }
      name = fresh(prefix)
      emit "#{glsl_type} #{name} = #{value};"
      @locals.last[value] = name
      name
    end

    def fresh(prefix)
      @tmp += 1
      "#{prefix}#{@tmp}"
    end

    def need(helper)
      @helpers << helper unless @helpers.include?(helper)
    end

    def int_literal(v)
      unless v >= -2147483648 && v <= 2147483647
        raise RangeError, "#{v} does not fit in the 32 bits a kernel computes integers in"
      end
      v == -2147483648 ? "(-2147483647 - 1)" : v.to_s
    end

    # [GLSL, :int, :float or :vec2]. `as` is what the node computes in; a leaf
    # that is an int in the shader says so, and #expr converts it.
    def emit_as(e, as)
      case e.op
      when :var
        [e.args[0], Codegen.glsl(type(e)) || :int]
      when :const
        v = e.args[0]
        return [Expr.literal(v), :float] unless v.is_a?(Integer)
        as == :int ? [int_literal(v), :int] : [Expr.literal(v.to_f), :float]
      when :idx
        [@names[e.object_id] ||
          raise(ArgumentError, "a loop variable was used outside its iterate block"), :int]
      when :acc
        [@names[e.object_id] ||
          raise(ArgumentError, "a loop variable was used outside its iterate block"),
         @acc_class[e.object_id]]
      when :index then ["#{as}(#{coordinate(e.args[0])})", as]
      when :real
        if type(e.args[0]) == :c64
          ["#{expr(e.args[0], :vec2)}.x", :float]
        else
          [expr(e.args[0], as), as]
        end
      when :imag
        if type(e.args[0]) == :c64
          ["#{expr(e.args[0], :vec2)}.y", :float]
        else
          [as == :int ? "0" : "0.0", as]
        end
      when :conj
        if type(e.args[0]) == :c64
          need(:complex_conj)
          ["complex_conj(#{expr(e.args[0], :vec2)})", :vec2]
        else
          [expr(e.args[0], as), as]
        end
      when :abs
        if type(e.args[0]) == :c64
          need(:complex_abs)
          ["complex_abs(#{expr(e.args[0], :vec2)})", :float]
        else
          ["abs(#{expr(e.args[0], as)})", as]
        end
      when :angle
        need(:complex_angle)
        if type(e.args[0]) == :c64
          ["complex_angle(#{expr(e.args[0], :vec2)})", :float]
        else
          ["complex_angle(vec2(#{expr(e.args[0], :float)}, 0.0))", :float]
        end
      when :complex
        if e.args.size == 1
          [expr(e.args[0], :vec2), :vec2]
        else
          re_s = expr(e.args[0], :float)
          im_s = expr(e.args[1], :float)
          ["vec2(#{re_s}, #{im_s})", :vec2]
        end
      when :neg
        s = expr(e.args[0], as)
        return ["int(0u - uint(#{s}))", as] if as == :int
        # "--7.0" would be GLSL's decrement.
        [s.start_with?("-") ? "(-(#{s}))" : "(-#{s})", as]
      when :+, :-, :*
        return emit_complex_binop(e) if as == :vec2
        if as == :int
          ["int(uint(#{expr(e.args[0], as)}) #{e.op} uint(#{expr(e.args[1], as)}))", as]
        else
          ["(#{expr(e.args[0], as)} #{e.op} #{expr(e.args[1], as)})", as]
        end
      when :/
        return emit_complex_binop(e) if as == :vec2
        if as == :int
          need(:floor_div)
          ["floor_div(#{expr(e.args[0], as)}, #{expr(e.args[1], as)})", as]
        else
          ["(#{expr(e.args[0], as)} / #{expr(e.args[1], as)})", as]
        end
      when :where
        ["(#{expr(e.args[0])} ? #{expr(e.args[1], as)} : #{expr(e.args[2], as)})", as]
      when :cast then [cast(e.args[0], e.args[1]), as]
      when :loop then loop(e, as)
      when :at   then [neighbour(e), as]
      else
        # A built-in. Only INT_FUNCS can be here as ints.
        ["#{e.op}(#{e.args.map { |a| expr(a, as) }.join(', ')})", as]
      end
    end

    def emit_complex_binop(e)
      a, b = e.args
      lc = type(a) == :c64
      rc = type(b) == :c64
      case e.op
      when :+
        if lc && rc
          need(:complex_add)
          ["complex_add(#{expr(a, :vec2)}, #{expr(b, :vec2)})", :vec2]
        elsif lc
          need(:complex_add_real)
          ["complex_add_real(#{expr(a, :vec2)}, #{expr(b, :float)})", :vec2]
        else
          sa = expr(a, :float)
          sb = expr(b, :vec2)
          need(:complex_add_real)
          ["complex_add_real(#{sb}, #{sa})", :vec2]
        end
      when :-
        if lc && rc
          need(:complex_sub)
          ["complex_sub(#{expr(a, :vec2)}, #{expr(b, :vec2)})", :vec2]
        elsif lc
          need(:complex_sub_real)
          ["complex_sub_real(#{expr(a, :vec2)}, #{expr(b, :float)})", :vec2]
        else
          need(:complex_rsub_real)
          ["complex_rsub_real(#{expr(a, :float)}, #{expr(b, :vec2)})", :vec2]
        end
      when :*
        if lc && rc
          need(:complex_mul)
          ["complex_mul(#{expr(a, :vec2)}, #{expr(b, :vec2)})", :vec2]
        elsif lc
          need(:complex_scale)
          ["complex_scale(#{expr(a, :vec2)}, #{expr(b, :float)})", :vec2]
        else
          sa = expr(a, :float)
          sb = expr(b, :vec2)
          need(:complex_scale)
          ["complex_scale(#{sb}, #{sa})", :vec2]
        end
      when :/
        need(:complex_over_zero)
        if lc && !rc
          need(:complex_div_real)
          ["complex_div_real(#{expr(a, :vec2)}, #{expr(b, :float)})", :vec2]
        else
          need(:complex_div)
          ["complex_div(#{expr(a, :vec2)}, #{expr(b, :vec2)})", :vec2]
        end
      end
    end

    def condition(e)
      case e.op
      when :bconst then e.args[0] ? "true" : "false"
      when :not    then "(!#{expr(e.args[0])})"
      when :and    then "(#{expr(e.args[0])} && #{expr(e.args[1])})"
      when :or     then "(#{expr(e.args[0])} || #{expr(e.args[1])})"
      else
        as = Codegen.glsl(widest(e.args)) || weak_kind
        if as == :vec2 && e.op != :== && e.op != :!=
          raise TypeError,
                "comparison #{e.op} is not supported for complex values; " \
                "compare .real, .imag or .abs"
        end
        "(#{expr(e.args[0], as)} #{e.op} #{expr(e.args[1], as)})"
      end
    end

    # The uint the element's index is: idx in row-major order for nil, else
    # the coordinate in dimension d, which is 0 past the last dimension.
    def coordinate(d)
      return "idx" if d.nil?
      if @rank
        d < @rank ? "c#{d}" : "0u"
      else
        @coords << d unless @coords.include?(d)
        "c#{d}"
      end
    end

    # The local that holds x.at(-1, 0). Each coordinate and each element is
    # one local, however often the block uses it: a 3 x 3 stencil finds two
    # rows and two columns beside its own, and loads nine elements.
    #
    # No load is outside the buffer. :clamp, :reflect and :wrap give a
    # coordinate inside the array. :zero loads element 0 for a place outside
    # and drops it, because a compiler may turn `inside ? a[j] : 0.0` into a
    # load that is always made.
    def neighbour(e)
      array, boundary, cval = e.args[0], e.args[1], e.args[2]
      name = array.args[0]
      type = type(array)
      places = (3...e.args.size).map { |i| e.args[i] }
      ndim = places.size
      return name if places.all? { |place| place.integer_literal == 0 }
      buffer, strides = @arrays[name]
      inside = []
      terms = (0...ndim).map do |d|
        at = coordinate_at(places[d], d, ndim, boundary, inside)
        elements = stride(strides, d, ndim)
        elements ? "#{at} * #{elements}" : at
      end
      index = terms.join(" + ")
      if boundary != :zero
        index = local("uint", "j", index) if type == :u8 || type == :u16
        return local(ELEMENT[type], "t", Kernel.load(type, buffer, index))
      end
      value = if cval.nil? then type == :c64 ? "vec2(0.0)" : (type == :f32 ? "0.0" : "0")
              else type == :c64 ? expr(cval, :vec2) : cast(type, cval)
              end
      hit = local("bool", "inside", inside.join(" && "))
      at = local("uint", "j", "#{hit} ? #{index} : 0u")
      local(ELEMENT[type], "t", "#{hit} ? #{Kernel.load(type, buffer, at)} : #{value}")
    end

    # The GLSL of one coordinate of a neighbour. For :zero it is right only
    # where the test added to `inside` holds.
    def coordinate_at(place, d, ndim, boundary, inside)
      return own_coordinate(d, ndim) if place.integer_literal == 0
      if place.op == :pos
        from = "0u"
        step = integer(place.args[0])
      else
        from = own_coordinate(d, ndim)
        step = integer(place)
      end
      args = "#{from}, #{step}, #{extent(d, ndim)}"
      if boundary == :zero
        need(:at_inside)
        inside << "at_inside(#{args})"
        return "(#{from} + uint(#{step}))"
      end
      helper = AT_BOUNDARY[boundary]
      need(helper)
      local("uint", "j", "#{helper}(#{args})")
    end

    # The element's own coordinate in dimension d. An array of one dimension
    # needs no push constant for it, and none for its extent: idx and n are
    # these.
    def own_coordinate(d, ndim)
      ndim == 1 && @rank.nil? ? "idx" : coordinate(d)
    end

    def extent(d, ndim)
      return @count if ndim == 1
      @shape = true
      return "#{@rank ? 'pc.d' : 'pc.e'}#{d}" if d > 0
      @outermost = true
      "e0"
    end

    # The elements that one step in dimension d covers, nil for one. GPU.fuse
    # has the extents, and GPU.kernel, whose block the arrays must fit, the
    # products.
    def stride(strides, d, ndim)
      return "#{strides}#{d}" if strides
      return nil if d == ndim - 1
      @rank ? Fused.elements_inside(d, ndim) : "pc.s#{d}"
    end

    # An offset or a coordinate, as an int. Among integers it stays one: a
    # row / 2 inside x[row / 2, col] is a whole row over float arrays too.
    def integer(e)
      was = @integers
      @integers = true
      s = expr(e, :int)
      @integers = was
      s
    end

    # float(e), int32(e), uint8(e), uint16(e).
    def cast(to, e)
      return expr(e, :float) if to == :f32
      if computed_as(e, :int) == :float
        need(:saturate)
        return "saturate(#{expr(e, :float)}, #{SATURATE[to].join(', ')})"
      end
      s = expr(e, :int)
      case to
      when :u8  then "(#{s} & 255)"
      when :u16 then "(#{s} & 65535)"
      else s
      end
    end

    # iterate(init, count) { |acc, i| body } becomes
    #     float accN = <init>;
    #     for (int iN = 0; iN < count; iN++) { accN = <body>; }
    # and the expression is accN. A node reached twice inside one block is
    # emitted once; reached again in a different block it is emitted afresh
    # there, because the first accumulator is out of scope.
    def loop(e, as)
      # One that was computed in floats does not serve a coordinate, and the
      # other way round.
      @scopes.reverse_each { |s| return s[e.object_id] if s[e.object_id] && s[e.object_id][1] == as }
      init, count, acc, idx, body = e.args
      acc_name = fresh("acc")
      i_name = fresh("i")
      init_s = expr(init, as)
      emit "#{as} #{acc_name} = #{init_s};"
      @names[acc.object_id] = acc_name
      @acc_class[acc.object_id] = as
      @names[idx.object_id] = i_name
      emit "for (int #{i_name} = 0; #{i_name} < #{count}; #{i_name}++) {"
      @depth += 1
      @scopes.push({})
      @locals.push({})
      body_s = expr(body, as)
      emit "#{acc_name} = #{body_s};"
      @locals.pop
      @scopes.pop
      @depth -= 1
      emit "}"
      @scopes.last[e.object_id] = [acc_name, as]
    end
  end

  # The block is instance_exec'd here, so these become the vocabulary available
  # inside a kernel. Every name below is a GLSL built-in of the same name,
  # plus where / iterate for control flow.
  class KernelContext
    UNARY = [:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh,
             :exp, :exp2, :log, :log2, :sqrt, :inversesqrt, :abs, :sign,
             :floor, :ceil, :fract, :radians, :degrees].freeze
    BINARY = [:min, :max, :pow, :mod, :step].freeze
    TERNARY = [:clamp, :mix, :smoothstep].freeze

    UNARY.each do |f|
      define_method(f) { |a| Expr.new(f, [Expr.numeric(a, f.to_s)]) }
    end
    BINARY.each do |f|
      define_method(f) do |a, b|
        Expr.new(f, [Expr.numeric(a, f.to_s), Expr.numeric(b, f.to_s)])
      end
    end
    TERNARY.each do |f|
      define_method(f) do |a, b, c|
        Expr.new(f, [Expr.numeric(a, f.to_s), Expr.numeric(b, f.to_s),
                     Expr.numeric(c, f.to_s)])
      end
    end

    # where(cond, a, b) -> a where cond holds, else b. GLSL's `cond ? a : b`.
    # This is the branch: Ruby's `if` cannot be traced.
    def where(cond, a, b)
      Expr.new(:where, [Expr.boolean(cond, "where"),
                        Expr.numeric(a, "where"), Expr.numeric(b, "where")])
    end
    alias select where

    # The element's own position, as a number without a dtype: a float among
    # floats and an int among ints.
    #   index      its index in row-major order (0, 1, 2, ...)
    #   index(d)   its coordinate in dimension d, 0 for the outermost; 0 in a
    #              dimension the array does not have
    #   row, col   index(0) and index(1): for an image [height, width], y and x
    # In GPU.fuse this is the position in the result.
    def index(d = nil)
      unless d.nil? || (d.is_a?(Integer) && d >= 0 && d <= 3)
        raise ArgumentError, "index takes a dimension from 0 to 3, got #{d.inspect}"
      end
      @reads_shape = true if d
      Expr.new(:index, [d])
    end

    def row
      index(0)
    end

    def col
      index(1)
    end

    # Whether the block asked for a coordinate, which needs the shape.
    def reads_shape?
      @reads_shape ? true : false
    end

    # Conversions, to the dtype the result should have or to wrap in the
    # middle of an expression. From a float to an integer they truncate
    # toward zero and saturate, and NaN becomes 0; from an integer to a
    # narrower one they keep the low bits. These are GPU::UInt8.cast's rules.
    { float: :f32, uint8: :u8, uint16: :u16, int32: :i32 }.each do |name, type|
      define_method(name) { |a| Expr.new(:cast, [type, Expr.numeric(a, name.to_s)]) }
    end

    # Complex accessors and constructor inside a traced block.
    def real(a)
      Expr.new(:real, [Expr.numeric(a, "real")])
    end

    def imag(a)
      Expr.new(:imag, [Expr.numeric(a, "imag")])
    end

    def conj(a)
      Expr.new(:conj, [Expr.numeric(a, "conj")])
    end
    alias conjugate conj

    def angle(a)
      Expr.new(:angle, [Expr.numeric(a, "angle")])
    end

    def complex(*args)
      GPU.complex(*args)
    end

    # iterate(init, count) { |acc, i| ... } -> the value of acc after `count`
    # rounds of acc = block(acc, i). A real GLSL `for` loop; `count` must be
    # an Integer at trace time, `i` is the round as a float (0, 1, ...).
    # Nests freely. This is the loop: Ruby's `while` cannot be traced.
    #
    # The block is run with `yield`, so its `self` is the block's own: the
    # kernel's context, which runs the block that holds it. (instance_exec
    # here would make the inner block of a nested loop one that Spinel
    # cannot compile when it reads the outer block's parameters.)
    def iterate(init, count)
      raise ArgumentError, "iterate requires a block" unless block_given?
      unless count.is_a?(Integer)
        raise TypeError,
              "iterate needs an Integer count known when the block is traced, " \
              "got #{count.class}"
      end
      raise ArgumentError, "iterate count must be >= 0, got #{count}" if count < 0
      acc = Expr.new(:acc, [])
      idx = Expr.new(:idx, [])
      body = Expr.numeric(yield(acc, idx), "iterate body")
      Expr.new(:loop, [Expr.numeric(init, "iterate init"), count, acc, idx, body])
    end
  end

  class Kernel
    # Reductions: GLSL identity, GLSL combine step, and the code src/gpu_kernel.c
    # uses to combine the per-workgroup partials on the host.
    REDUCE = {
      sum: ["0.0",                          "sdata[tid] + sdata[tid + s]",   1],
      min: ["uintBitsToFloat(0x7F800000u)", "min(sdata[tid], sdata[tid + s])", 2],
      max: ["uintBitsToFloat(0xFF800000u)", "max(sdata[tid], sdata[tid + s])", 3]
    }.freeze

    # Axis reductions: identity and combine expression for one thread per output.
    AXIS_REDUCE = {
      sum: ["0.0",                          "(red_acc + val)"],
      min: ["uintBitsToFloat(0x7F800000u)", "min(red_acc, val)"],
      max: ["uintBitsToFloat(0xFF800000u)", "max(red_acc, val)"]
    }.freeze

    # Set by GPU::Kernel.compile in C: the exact GLSL that was compiled.
    # Showing it is half the fun.
    def glsl
      @glsl
    end

    # 1 or more input arrays.
    def inputs
      @inputs
    end

    # nil for an element-wise kernel, else :sum / :min / :max.
    def reduce
      @reduce
    end

    # The gpu_rt_dtype codes the kernel was compiled for, one for each input.
    def dtypes
      @dtypes
    end

    # The kernel for arrays of other dtypes than this one was compiled for.
    # Kernel#call asks for it, so one kernel object serves every dtype: the
    # tree is typed and printed again, and compiled once for each combination.
    def variant(*codes)
      unless @tree
        raise TypeError, "this kernel was compiled from GLSL for float32 arrays, " \
                         "and has no block to compile for other dtypes"
      end
      @variants ||= {}
      @variants[codes] ||= GPU.kernel_for(@tree, @inputs, @reduce, codes, axis)
    end

    # Used by Kernel#call when an axis reduction receives a 1-D array (axis 0
    # or -1): returns a scalar Float via the full-array tree reduction.
    def reduce_all(args)
      codes = args.map { |a| GPU.dtype_code(a) }
      GPU.kernel_for(@tree, @inputs, @reduce, codes, nil).call(*args)
    end

    # How a shader declares a buffer of each type, and what one element is
    # once loaded. UInt8 and UInt16 are packed into 32-bit words, in host byte
    # order: element i of a UInt8 array is bits 8 * (i % 4) and up of word
    # i / 4. That is how mruby-gpu-narray stores them, and it needs no 8-bit
    # or 16-bit storage feature of the device.
    WORD = { f32: "float", i32: "int", u8: "uint", u16: "uint", c64: "vec2" }.freeze

    # GLSL for element `i` (the name of a uint) of the buffer `buf`.
    def self.load(type, buf, i)
      case type
      when :u8  then "int((#{buf}[#{i} >> 2u] >> ((#{i} & 3u) * 8u)) & 0xffu)"
      when :u16 then "int((#{buf}[#{i} >> 1u] >> ((#{i} & 1u) * 16u)) & 0xffffu)"
      else "#{buf}[#{i}]"
      end
    end

    # "float x = a[idx];", "vec2 x = a[idx];" and the like.
    def self.declare(type, name, value)
      "#{Codegen::ELEMENT[type]} #{name} = #{value};"
    end

    # main(), and what it needs before it. `body` is the lines that load the
    # inputs and prepare the result for the element `idx`; `result` is the
    # GLSL of its value.
    #
    # One thread per element where an element is a word (or vec2). For UInt8
    # and UInt16 one thread owns one whole output word, 4 or 2 elements, so
    # that no two threads write the same word.
    def self.main(out, out_type, body, result, note)
      text = body.map { |l| "    #{l}\n" }.join
      if out_type == :f32 || out_type == :i32 || out_type == :c64
        return <<~GLSL
          // generated by #{note}
          void main() {
              uint idx = gl_GlobalInvocationID.x;
              if (idx >= pc.n) { return; }
          #{text}    #{out}[idx] = #{result};
          }
        GLSL
      end
      per, bits, mask = out_type == :u8 ? [4, 8, "0xffu"] : [2, 16, "0xffffu"]
      <<~GLSL
        // generated by #{note}
        int element(uint idx) {
        #{text}    return #{result};
        }

        void main() {
            uint word = gl_GlobalInvocationID.x;
            if (word * #{per}u >= pc.n) { return; }
            uint packed = 0u;
            for (uint k = 0u; k < #{per}u; k++) {
                uint idx = word * #{per}u + k;
                if (idx >= pc.n) { break; }
                packed |= (uint(element(idx)) & #{mask}) << (k * #{bits}u);
            }
            #{out}[word] = packed;
        }
      GLSL
    end

    # main() for multi-output kernels (or any combination of output dtypes).
    # One thread owns max(elements_per_thread(out_types)) consecutive elements
    # so no two threads ever write the same packed 32-bit word of a UInt8 or
    # UInt16 output buffer.
    def self.main_multi(outs, out_types, body, results, note)
      per = out_types.map { |t| t == :u8 ? 4 : (t == :u16 ? 2 : 1) }.max
      if per == 1
        text = body.map { |l| "    #{l}\n" }.join
        writes = outs.each_index.map { |m| "    #{outs[m]}[idx] = #{results[m]};\n" }.join
        return <<~GLSL
          // generated by #{note}
          void main() {
              uint idx = gl_GlobalInvocationID.x;
              if (idx >= pc.n) { return; }
          #{text}#{writes}}
        GLSL
      end

      inits = []
      packs = []
      flushes = []
      outs.each_index do |m|
        case out_types[m]
        when :u8
          inits << "    uint packed#{m} = 0u;"
          packs << "        packed#{m} |= (uint(#{results[m]}) & 0xffu) << (k * 8u);"
          flushes << "    #{outs[m]}[word] = packed#{m};"
        when :u16
          if per == 2
            inits << "    uint packed#{m} = 0u;"
            packs << "        packed#{m} |= (uint(#{results[m]}) & 0xffffu) << (k * 16u);"
            flushes << "    #{outs[m]}[word] = packed#{m};"
          else
            inits << "    uint packed#{m}_0 = 0u;"
            inits << "    uint packed#{m}_1 = 0u;"
            packs << "        if (k < 2u) { packed#{m}_0 |= (uint(#{results[m]}) & 0xffffu) << (k * 16u); }" \
                     " else { packed#{m}_1 |= (uint(#{results[m]}) & 0xffffu) << ((k - 2u) * 16u); }"
            flushes << "    #{outs[m]}[word * 2u] = packed#{m}_0;"
            flushes << "    if (word * 4u + 2u < pc.n) { #{outs[m]}[word * 2u + 1u] = packed#{m}_1; }"
          end
        else
          packs << "        #{outs[m]}[idx] = #{results[m]};"
        end
      end

      text = body.map { |l| "        #{l}\n" }.join
      <<~GLSL
        // generated by #{note}
        void main() {
            uint word = gl_GlobalInvocationID.x;
            if (word * #{per}u >= pc.n) { return; }
        #{inits.join("\n")}
            for (uint k = 0u; k < #{per}u; k++) {
                uint idx = word * #{per}u + k;
                if (idx >= pc.n) { break; }
        #{text}#{packs.join("\n")}
            }
        #{flushes.join("\n")}
        }
      GLSL
    end

    # The push constants of a kernel, and the lines that turn idx into the
    # coordinates the block read with index(d), row or col, or for a
    # neighbour. The shape arrives padded on the right with 1 to four
    # dimensions, as each dimension's extent e<d> and the elements one step in
    # it covers, s<d>. So one shader serves every rank, and a dimension the
    # array does not have is 0.
    def self.coordinates(gen)
      return ["layout(push_constant) uniform PushConstants { uint n; } pc;", []] unless gen.shape?
      pc = "layout(push_constant) uniform PushConstants {\n" \
           "    uint n;\n" \
           "    uint s0; uint s1; uint e1; uint s2; uint e2; uint e3;\n" \
           "} pc;"
      [pc, coordinate_lines(gen, "pc.n")]
    end

    # The outermost extent e0 is no push constant: it is worked out from the
    # number of elements, `count`, where a neighbour needs it.
    def self.coordinate_lines(gen, count)
      lines = gen.coords.sort.map do |d|
        case d
        when 0 then "uint c0 = idx / pc.s0;"
        when 3 then "uint c3 = idx % pc.e3;"
        else "uint c#{d} = (idx / pc.s#{d}) % pc.e#{d};"
        end
      end
      lines << "uint e0 = #{count} / pc.s0;" if gen.outermost?
      lines
    end

    def self.source_for(tree, inputs = 1, reduce = nil, types = nil, axis = nil)
      build(tree, inputs, reduce, types, axis)[0]
    end

    # [GLSL, the result's type (or Array of types for multi-output), whether the shader takes the shape]
    def self.build(tree, inputs = 1, reduce = nil, types = nil, axis = nil)
      types ||= [:f32] * inputs
      if reduce
        axis.nil? ? reduce_source(tree, inputs, reduce, types)
                  : reduce_axis_source(tree, inputs, reduce, types)
      else
        map_source(tree, inputs, types)
      end
    end

    # The buffers of the inputs: a and b, or in0, in1, ... for more than two
    # and for a block with several results.
    def self.buffer_names(inputs, multi = false)
      inputs <= 2 && !multi ? ["a", "b"] : (0...inputs).map { |i| "in#{i}" }
    end

    def self.loads(inputs, types, names)
      (0...inputs).map { |i| declare(types[i], Fused.var_name(i), load(types[i], names[i], "idx")) }
    end

    def self.generator(depth, types, names, count = "pc.n")
      vars = {}
      arrays = {}
      types.each_index do |i|
        vars[Fused.var_name(i)] = types[i]
        arrays[Fused.var_name(i)] = [names[i], nil]
      end
      gen = Codegen.new(depth, vars, types[0])
      gen.read_from(arrays, count)
      gen
    end

    # Element-wise: out[idx] = expr, or out0[idx] = expr0; out1[idx] = expr1; ...
    def self.map_source(tree, inputs, types)
      in_names = buffer_names(inputs, tree.is_a?(Array))
      gen = generator(1, types, in_names)
      if tree.is_a?(Array)
        results = tree.map { |t| gen.result(t) }
        exprs = results.map { |r| r[0] }
        out_types = results.map { |r| r[1] }
        pc, coords = coordinates(gen)
        out_names = (0...out_types.size).map { |m| "out#{m}" }
        body = coords + loads(inputs, types, in_names) + gen.lines.map { |l| l[4..-1] }
        source = <<~GLSL
          #version 450

          layout(local_size_x = 256) in;

          #{bindings_multi(in_names, types, out_names, out_types)}

          #{pc}

          #{gen.helpers}#{main_multi(out_names, out_types, body, exprs, 'GPU.kernel')}
        GLSL
        return [source.chomp, out_types, gen.shape?]
      end

      result, out_type = gen.result(tree)
      pc, coords = coordinates(gen)
      if inputs > 2
        out = "result"
        decls = bindings_multi(in_names, types, [out], [out_type], ["BufOut"])
      else
        out = inputs == 2 ? "c" : "b"
        decls = bindings(inputs, out, types, out_type)
      end
      body = coords + loads(inputs, types, in_names) + gen.lines.map { |l| l[4..-1] }
      source = <<~GLSL
        #version 450

        layout(local_size_x = 256) in;

        #{decls}

        #{pc}

        #{gen.helpers}#{main(out, out_type, body, result, 'GPU.kernel')}
      GLSL
      [source.chomp, out_type, gen.shape?]
    end

    # Reduction: expr per element, then a tree reduction in shared memory, one
    # partial per workgroup. The host combines the partials (gpu_kernel.c).
    # The bounds check is an `if`, not a `return`: every thread must reach
    # the barriers. The reduction is in float32 whatever the inputs are.
    def self.reduce_source(tree, inputs, reduce, types)
      identity, combine, _code = REDUCE[reduce]
      in_names = buffer_names(inputs)
      gen = generator(2, types, in_names)
      if gen.type(tree) == :c64
        raise TypeError,
              "reduce: #{reduce} requires a real expression, got complex; " \
              "use .real, .imag or .abs"
      end
      result = gen.expr(tree, :float)
      pc, coords = coordinates(gen)
      if inputs > 2
        decls = bindings_multi(in_names, types, ["partial"], [:f32], ["BufOut"])
      else
        decls = bindings(inputs, "partial", types, :f32)
      end
      body = (coords + loads(inputs, types, in_names)).map { |l| "        #{l}\n" }.join +
             gen.lines.map { |l| "#{l}\n" }.join
      source = <<~GLSL
        #version 450

        layout(local_size_x = 256) in;

        #{decls}

        #{pc}

        shared float sdata[256];

        #{gen.helpers}// generated by GPU.kernel (reduce: #{reduce})
        void main() {
            uint tid = gl_LocalInvocationID.x;
            uint idx = gl_GlobalInvocationID.x;
            float v = #{identity};
            if (idx < pc.n) {
        #{body}        v = #{result};
            }
            sdata[tid] = v;
            barrier();
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) { sdata[tid] = #{combine}; }
                barrier();
            }
            if (tid == 0u) { partial[gl_WorkGroupID.x] = sdata[0]; }
        }
      GLSL
      [source, :f32, gen.shape?]
    end

    # Axis reduction: one thread per output element (outer * inner), looping
    # sequentially over `len` elements along the reduced axis. Avoids shared
    # memory races and handles any rank/extent/axis via push constants
    # (m, len, inner[, shape...]). Always outputs float32.
    def self.reduce_axis_source(tree, inputs, reduce, types)
      identity, combine = AXIS_REDUCE[reduce]
      in_names = buffer_names(inputs)
      gen = generator(2, types, in_names, "(pc.m * pc.len)")
      if gen.type(tree) == :c64
        raise TypeError,
              "reduce: #{reduce} requires a real expression, got complex; " \
              "use .real, .imag or .abs"
      end
      result = gen.expr(tree, :float)
      if !gen.shape?
        pc = <<~GLSL.chomp
          layout(push_constant) uniform PushConstants {
              uint m;
              uint len;
              uint inner;
          } pc;
        GLSL
        coord_lines = []
      else
        pc = <<~GLSL.chomp
          layout(push_constant) uniform PushConstants {
              uint m;
              uint len;
              uint inner;
              uint s0; uint s1; uint e1; uint s2; uint e2; uint e3;
          } pc;
        GLSL
        coord_lines = coordinate_lines(gen, "(pc.m * pc.len)")
      end
      if inputs > 2
        decls = bindings_multi(in_names, types, ["result"], [:f32], ["BufOut"])
      else
        decls = bindings(inputs, "result", types, :f32)
      end
      body = (coord_lines + loads(inputs, types, in_names)).map { |l| "        #{l}\n" }.join +
             gen.lines.map { |l| "#{l}\n" }.join
      source = <<~GLSL
        #version 450

        layout(local_size_x = 256) in;

        #{decls}

        #{pc}

        #{gen.helpers}// generated by GPU.kernel (reduce: #{reduce}, axis)
        void main() {
            uint out_idx = gl_GlobalInvocationID.x;
            if (out_idx >= pc.m) { return; }
            uint outer_idx = out_idx / pc.inner;
            uint inner_idx = out_idx % pc.inner;
            uint base_idx = outer_idx * (pc.len * pc.inner) + inner_idx;
            float red_acc = #{identity};
            for (uint k_idx = 0u; k_idx < pc.len; k_idx++) {
                uint idx = base_idx + k_idx * pc.inner;
        #{body}        float val = #{result};
                red_acc = #{combine};
            }
            result[out_idx] = red_acc;
        }
      GLSL
      [source, :f32, gen.shape?]
    end

    def self.bindings_multi(in_names, in_types, out_names, out_types, out_structs = nil)
      lines = in_names.each_index.map do |i|
        "layout(set = 0, binding = #{i}) buffer Buf#{i} { #{WORD[in_types[i]]} #{in_names[i]}[]; };"
      end
      out_names.each_index do |m|
        slot = in_names.size + m
        sname = out_structs ? out_structs[m] : "BufOut#{m}"
        lines << "layout(set = 0, binding = #{slot}) buffer #{sname} { #{WORD[out_types[m]]} #{out_names[m]}[]; };"
      end
      lines.join("\n")
    end

    def self.bindings(inputs, out, types = [:f32, :f32], out_type = :f32)
      lines = ["layout(set = 0, binding = 0) buffer BufA { #{WORD[types[0]]} a[]; };"]
      lines << "layout(set = 0, binding = 1) buffer BufB { #{WORD[types[1]]} b[]; };" if inputs == 2
      slot = inputs == 2 ? 2 : 1
      name = (out == "partial" || out == "result") ? "BufOut" : "Buf#{out.upcase}"
      lines << "layout(set = 0, binding = #{slot}) buffer #{name} { #{WORD[out_type]} #{out}[]; };"
      lines.join("\n")
    end
  end

  # The types of the code generator, in the order of gpu_rt_dtype (plus c64
  # for GPU::SComplex), and the classes mruby-gpu-narray has for them.
  TYPES = [:f32, :u8, :u16, :i32, :c64].freeze
  TYPE_CLASSES = [:SFloat, :UInt8, :UInt16, :Int32, :SComplex].freeze

  # Build a complex expression inside a traced block: GPU.complex(re, im) or
  # GPU.complex(re) (same as complex(re, im) inside a block).
  def self.complex(*args)
    if args.size == 1
      Expr.new(:complex, [Expr.numeric(args[0], "complex")])
    elsif args.size == 2
      Expr.new(:complex, [Expr.numeric(args[0], "complex"), Expr.numeric(args[1], "complex")])
    else
      raise ArgumentError, "wrong number of arguments (given #{args.size}, expected 1..2)"
    end
  end

  # The kernel dtype code of an array, or of one of the array classes.
  # Anything else is float32, and Kernel#call refuses what is not an array.
  def self.dtype_code(obj)
    (1...TYPE_CLASSES.size).each do |code|
      klass = const_get(TYPE_CLASSES[code])
      return code if obj.is_a?(klass) || obj.equal?(klass)
    end
    0
  end

  def self.wrap_result(raw, what)
    if raw.is_a?(Array)
      if raw.empty?
        raise ArgumentError, "#{what} returned an empty Array; return at least one expression"
      end
      return raw.map { |el| Expr.numeric(el, what) }
    end
    Expr.numeric(raw, what)
  end

  def self.tree_key(tree)
    ids = {}
    tree.is_a?(Array) ? "[#{tree.map { |t| t.key(ids) }.join(',')}]" : tree.key(ids)
  end

  # boundary, cval: what x.at(...) and x[...] do where they do not say.
  def self.trace_tree(inputs, boundary = :clamp, cval = nil, &block)
    vars = block_variables(inputs, boundary, cval)
    raw = KernelContext.new.instance_exec(*vars, &block)
    tree = wrap_result(raw, "a kernel body")
    check_tree(tree, vars)
    tree
  end

  # The proxies a block is called with.
  def self.block_variables(inputs, boundary, cval)
    cval = Expr.outside(boundary, cval)
    (0...inputs).map { |i| Expr.new(:var, [Fused.var_name(i), boundary, cval]) }
  end

  # dtypes: [GPU::UInt8, GPU::SFloat] -> [1, 0]; nil -> float32 for each input.
  def self.kernel_codes(dtypes, inputs)
    return [0] * inputs if dtypes.nil?
    list = dtypes.is_a?(Array) ? dtypes : [dtypes]
    unless list.size == inputs
      raise ArgumentError, "dtypes: names #{list.size} array(s), and the kernel takes #{inputs}"
    end
    list.map do |klass|
      code = (0...TYPE_CLASSES.size).find { |c| klass.equal?(const_get(TYPE_CLASSES[c])) }
      unless code
        raise TypeError, "dtypes: takes GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32 or GPU::SComplex, " \
                         "got #{klass.inspect}"
      end
      code
    end
  end

  # The compiled kernel for a traced tree and the dtypes of its inputs. The
  # same expression for the same dtypes is compiled once. The cache is keyed
  # by the tree, not by the GLSL: a kernel keeps its tree to compile itself
  # for other dtypes (Kernel#variant), and two blocks that print the same
  # GLSL for these dtypes can print different GLSL for others.
  def self.kernel_for(tree, inputs, reduce, codes, axis = nil)
    if reduce && tree.is_a?(Array)
      raise ArgumentError, "reduce: supports a single output expression, got #{tree.size}"
    end
    check_axis(axis, reduce)
    @kernel_cache ||= {}
    @kernel_cache["#{codes.join(',')}|#{inputs}|#{reduce}|#{axis}|#{tree_key(tree)}"] ||= begin
      multi = tree.is_a?(Array)
      source, out, shape = Kernel.build(tree, inputs, reduce, codes.map { |c| TYPES[c] }, axis)
      reduce_code = reduce ? Kernel::REDUCE[reduce][2] : 0
      if !axis.nil?
        k = Kernel.compile_axis_ex(source, codes, reduce_code, axis, shape ? 1 : 0)
      elsif multi
        out_codes = out.map { |t| TYPES.index(t) }
        k = Kernel.compile_ex(source, codes, out_codes, reduce_code, shape ? 1 : 0)
      elsif inputs > 2 || codes.any? { |c| c >= 4 } || TYPES.index(out) >= 4
        k = Kernel.compile_ex(source, codes, [TYPES.index(out)], reduce_code, shape ? 1 : 0)
      else
        k = Kernel.compile(source, inputs, reduce_code,
                           codes[0] | ((codes[1] || 0) << 2), TYPES.index(out), shape ? 1 : 0)
      end
      k.instance_variable_set(:@inputs, inputs)
      k.instance_variable_set(:@reduce, reduce)
      k.instance_variable_set(:@tree, tree)
      k.instance_variable_set(:@dtypes, codes)
      k.instance_variable_set(:@multi_output, multi)
      ndim = neighbour_dims(tree)
      k.ndim = ndim unless ndim.nil?
      k
    end
  end

  # A variable is printed by its name, and the names are the parameters'
  # positions (x, y, ...). So an expression traced by another block (the
  # #expr of a GPU.fuse, say) would silently read this block's parameters in
  # that block's order. Refuse a tree with a variable this trace did not make.
  #
  # And the neighbours of one block all have the same number of dimensions,
  # which is the arrays'.
  def self.check_tree(tree, vars)
    ndim = nil
    each_node(tree) do |e|
      if e.op == :var
        next if vars.any? { |v| v.equal?(e) }
        raise ArgumentError,
              "the block uses an expression that another block traced (its variable " \
              "#{e.args[0]} is not a parameter of this block); a traced expression " \
              "cannot be reused, so write it out again or call a Ruby method that builds it"
      end
      next unless e.op == :at
      dims = e.args.size - 3
      ndim = dims if ndim.nil?
      next if dims == ndim
      raise ArgumentError,
            "the block names neighbours in #{[ndim, dims].min} and in #{[ndim, dims].max} dimensions; " \
            "give each one offset or coordinate for each dimension of the arrays"
    end
  end

  # How many offsets or coordinates the block names a neighbour by, nil when
  # it reads none.
  def self.neighbour_dims(tree)
    each_node(tree) { |e| return e.args.size - 3 if e.op == :at }
    nil
  end

  # Each node of a traced tree, or of the trees of several results, once.
  def self.each_node(tree)
    seen = {}
    todo = tree.is_a?(Array) ? tree.dup : [tree]
    until todo.empty?
      e = todo.pop
      next if seen[e.object_id]
      seen[e.object_id] = true
      yield e
      e.args.each { |a| todo << a if a.is_a?(Expr) }
    end
  end

  def self.kernel_inputs(arity, block)
    inputs = arity
    if inputs.nil?
      inputs = block.respond_to?(:arity) && block.arity > 1 ? block.arity : 1
    end
    unless inputs.is_a?(Integer) && inputs >= 1
      raise ArgumentError, "a kernel takes 1 or more input arrays, got arity: #{inputs.inspect}"
    end
    inputs
  end

  def self.check_reduce(reduce)
    return if reduce.nil? || Kernel::REDUCE.key?(reduce)
    raise ArgumentError,
          "unknown reduction #{reduce.inspect}; use :sum, :min or :max"
  end

  def self.check_axis(axis, reduce)
    return if axis.nil?
    unless axis.is_a?(Integer)
      raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
    end
    unless reduce
      raise ArgumentError, "axis: requires reduce: (:sum, :min or :max)"
    end
    if axis < -2147483648 || axis > 2147483647
      raise IndexError, "axis #{axis} is out of bounds (arrays have at most 4 dimensions)"
    end
  end

  # GPU.kernel { |x| ... }                    -> GPU::Kernel, element-wise
  # GPU.kernel { |x, y, z| ... }              -> 3 inputs (from the block's arity)
  # GPU.kernel { |a, b| [a + b, a - b] }      -> multiple outputs (returns Array)
  # GPU.kernel(arity: 4) { |*v| ... }         -> 4 inputs, stated explicitly
  # GPU.kernel(reduce: :sum) { |x| ... }      -> Kernel#call returns a Float
  # GPU.kernel(reduce: :sum, axis: 0) { ... } -> reduces along axis (GPU::SFloat or Float for 1-D)
  # GPU.kernel(dtypes: GPU::UInt8) { ... }    -> compiled for that dtype at once
  # GPU.kernel(boundary: :wrap) { |x| x.at(1) } -> what a neighbour outside the array is
  #                                              (Expr::BOUNDARIES; cval: goes with :zero)
  #
  # Traces the block and returns a reusable, compiled kernel. Identical source
  # is compiled once and cached, so calling this in a loop is cheap. The
  # kernel is compiled for GPU::SFloat arrays unless dtypes: says otherwise,
  # and Kernel#call compiles it again for arrays of other dtypes.
  def self.kernel(arity: nil, reduce: nil, axis: nil, dtypes: nil, boundary: :clamp, cval: nil, &block)
    raise ArgumentError, "GPU.kernel requires a block" unless block
    inputs = kernel_inputs(arity, block)
    check_reduce(reduce)
    check_axis(axis, reduce)
    tree = trace_tree(inputs, boundary, cval, &block)
    kernel_for(tree, inputs, reduce, kernel_codes(dtypes, inputs), axis)
  end

  # Trace the block into GLSL without compiling it -- for tests and for showing
  # the generated shader on a slide.
  def self.kernel_source(arity: nil, reduce: nil, axis: nil, dtypes: nil, boundary: :clamp, cval: nil, &block)
    raise ArgumentError, "GPU.kernel_source requires a block" unless block
    check_reduce(reduce)
    check_axis(axis, reduce)
    inputs = kernel_inputs(arity, block)
    tree = trace_tree(inputs, boundary, cval, &block)
    if reduce && tree.is_a?(Array)
      raise ArgumentError, "reduce: supports a single output expression, got #{tree.size}"
    end
    types = kernel_codes(dtypes, inputs).map { |c| TYPES[c] }
    Kernel.source_for(tree, inputs, reduce, types, axis)
  end

  # What GPU.fuse returns: an expression over whole arrays, traced once and
  # run as one dispatch by #call.
  #
  #   lowpass = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
  #   mask = lowpass.call(fx, fy)     # fx is [1, 256], fy is [256, 1] -> [256, 256]
  #
  # Each argument of #call is a GPU::SFloat or a number, and the arrays are
  # broadcast by NumPy's rules. #call and #signature are in src/gpu_kernel.c,
  # which also describes the signature and the push constants.
  #
  # The tree is the same for every call, but the shader is not: it depends on
  # which arguments are numbers and which arrays are stretched. So a kernel is
  # compiled for each *signature* the object is called with, and kept. It does
  # not depend on the shapes themselves or on the numbers, which travel as
  # push constants.
  class Fused
    # FUSE_MAX_ARGS in src/gpu_kernel.c.
    MAX_ARGUMENTS = 16

    def initialize(tree, arity, coords = false)
      @tree = tree
      @arity = arity
      @coords = coords   # the block reads index(d) or a neighbour, so every call needs the coordinates
      @multi_output = tree.is_a?(Array)
      @outputs = @multi_output ? tree.size : 1
      @kernels = {}   # signature -> GPU::Kernel
    end

    # How many arguments #call takes, and how many output arrays it produces.
    attr_reader :arity, :outputs

    # The traced expression (GPU::Expr), or Array of GPU::Expr for a multi-output
    # block. Its variables are x, y, z, w, then v4, v5, ... in the order of the
    # block's parameters.
    def expr
      @tree
    end

    # The GLSL a call with these arguments runs. Nothing is compiled.
    def glsl(*args)
      Fused.build(@tree, signature(*args))[0]
    end

    # The signatures compiled so far, e.g. ["2:bb", "0:es"].
    def signatures
      @kernels.keys
    end

    # Called by #call the first time it sees a signature.
    def specialize(signature)
      source, out = Fused.build(@tree, signature)
      arrays, words = Fused.layout_for(signature)
      if @multi_output
        @kernels[signature] = GPU.fused_kernel_multi(source, arrays, words, out.map { |t| TYPES.index(t) })
      else
        @kernels[signature] = GPU.fused_kernel(source, arrays, words, TYPES.index(out))
      end
    end

    def self.var_name(i)
      ["x", "y", "z", "w"][i] || "v#{i}"
    end

    # "2:bes" -> [2, ["b", "e", "s"], [:f32, :f32, :f32]]
    # "0:es:bi" -> [0, ["e", "s"], [:u8, :weak]]
    #
    # The third part gives each argument's dtype (f, b, w, i, c for float32,
    # uint8, uint16, int32, complex64) and is left out when every one is f. A
    # number is f when it is a Float and i when it is an Integer. An Integer
    # argument is a number without a dtype, exactly as an Integer written in
    # the block.
    def self.parse(signature)
      rank, kinds, dtypes = signature.split(":")
      kinds = (0...kinds.size).map { |i| kinds[i] }
      types = (0...kinds.size).map do |i|
        type = TYPES["fbwic".index(dtypes ? dtypes[i] : "f")]
        kinds[i] == "s" && type == :i32 ? :weak : type
      end
      [rank.to_i, kinds, types]
    end

    # The GLSL of the elements inside one step of dimension d, which is not
    # the innermost: the product of the extents after it.
    def self.elements_inside(d, rank)
      extents = (d + 1...rank).map { |i| "pc.d#{i}" }
      extents.size == 1 ? extents[0] : "(#{extents.join(' * ')})"
    end

    # [storage buffers for the inputs, 32-bit words of push constants]
    def self.layout_for(signature)
      rank, kinds, _types = parse(signature)
      words = 1 + (rank > 1 ? rank - 1 : 0) +
              kinds.count("b") * rank + kinds.count("s")
      [kinds.size - kinds.count("s"), words]
    end

    def self.source_for(tree, signature)
      build(tree, signature)[0]
    end

    # [GLSL, the result's type]. An argument is loaded as
    #   s: float x = pc.s0;
    #   e: float x = in0[idx];
    #   b: float x = in0[c0 * pc.st0_0 + c1 * pc.st0_1];
    # where c0, c1, ... are the element's coordinates in the result. The
    # result has the type of the expression; an expression of numbers alone
    # has the first array's.
    #
    # A neighbour's coordinates are the result's too, and so are its bounds:
    # a broadcast array has the neighbours it would have written out in full.
    def self.build(tree, signature)
      rank, kinds, types = parse(signature)
      vars = {}
      arrays = {}
      kinds.each_index do |i|
        vars[var_name(i)] = types[i]
        next if kinds[i] == "s"
        arrays[var_name(i)] = ["in#{arrays.size}", kinds[i] == "b" ? "pc.st#{i}_" : nil]
      end
      first = (0...kinds.size).find { |i| kinds[i] != "s" }
      gen = Codegen.new(1, vars, types[first], rank)
      gen.read_from(arrays)
      multi = tree.is_a?(Array)
      if multi
        results = tree.map { |t| gen.result(t) }
        exprs = results.map { |r| r[0] }
        out_types = results.map { |r| r[1] }
      else
        result, out_type = gen.result(tree)
      end

      buffers = []
      shape = (1...rank).map { |d| "uint d#{d};" }
      strides = []
      scalars = []
      loads = []
      kinds.each_index do |i|
        name = var_name(i)
        type = types[i]
        if kinds[i] == "s"
          scalars << "#{type == :weak ? 'int' : 'float'} s#{i};"
          loads << "#{type == :weak ? 'int' : 'float'} #{name} = pc.s#{i};"
          next
        end
        slot = buffers.size
        buffers << "layout(set = 0, binding = #{slot}) buffer Buf#{slot} " \
                   "{ #{Kernel::WORD[type]} in#{slot}[]; };"
        at = "idx"
        if kinds[i] == "b"
          strides << (0...rank).map { |d| "uint st#{i}_#{d};" }.join(" ")
          at = (0...rank).map { |d| "c#{d} * pc.st#{i}_#{d}" }.join(" + ")
          if type == :u8 || type == :u16
            loads << "uint p#{i} = #{at};"   # a packed element reads its index twice
            at = "p#{i}"
          end
        end
        loads << Kernel.declare(type, name, Kernel.load(type, "in#{slot}", at))
      end
      if multi
        out_names = (0...out_types.size).map { |m| "out#{m}" }
        out_types.each_with_index do |t, m|
          buffers << "layout(set = 0, binding = #{buffers.size}) buffer BufOut#{m} " \
                     "{ #{Kernel::WORD[t]} #{out_names[m]}[]; };"
        end
      else
        buffers << "layout(set = 0, binding = #{buffers.size}) buffer BufOut " \
                   "{ #{Kernel::WORD[out_type]} result[]; };"
      end

      # idx -> coordinates, innermost first. The outermost needs no extent,
      # and where a neighbour does, it is what the others leave of n.
      coords = []
      if rank > 0
        coords << "uint rem = idx;"
        (rank - 1).downto(1) do |d|
          coords << "uint c#{d} = rem % pc.d#{d};"
          coords << "rem = rem / pc.d#{d};"
        end
        coords << "uint c0 = rem;"
        coords << "uint e0 = pc.n / #{elements_inside(0, rank)};" if gen.outermost?
      end

      members = (["uint n;"] + shape + strides + scalars).map { |m| "    #{m}\n" }.join
      body = coords + loads + gen.lines.map { |l| l[4..-1] }
      main_src = multi ? Kernel.main_multi(out_names, out_types, body, exprs, "GPU.fuse (#{signature})")
                       : Kernel.main('result', out_type, body, result, "GPU.fuse (#{signature})")
      source = <<~GLSL
        #version 450

        layout(local_size_x = 256) in;

        #{buffers.join("\n")}

        layout(push_constant) uniform PushConstants {
        #{members}} pc;

        #{gen.helpers}#{main_src}
      GLSL
      [source.chomp, multi ? out_types : out_type]
    end
  end

  # GPU.fuse { |x, y| ... }           -> GPU::Fused, as many arguments as the block has
  # GPU.fuse(arity: 3) { |*v| ... }   -> stated, for a block that does not say
  # GPU.fuse(boundary: :zero, cval: 1.0) { |x| x.at(0, 1) }   -> as for GPU.kernel
  #
  # Traces the block now, once, and compiles nothing yet: see GPU::Fused. A
  # local variable the block reads is therefore read now, and becomes a
  # constant of the shader; pass a value that changes as an argument instead.
  def self.fuse(arity: nil, boundary: :clamp, cval: nil, &block)
    raise ArgumentError, "GPU.fuse requires a block" unless block
    n = arity
    n = block.arity if n.nil? && block.respond_to?(:arity)
    unless n.is_a?(Integer) && n >= 1
      raise ArgumentError,
            "GPU.fuse needs a block with one or more parameters ({ |x, y| ... }), " \
            "or arity: for a block that takes any number; got #{n.inspect}"
    end
    if n > Fused::MAX_ARGUMENTS
      raise ArgumentError,
            "GPU.fuse takes at most #{Fused::MAX_ARGUMENTS} arguments, got a block with #{n}"
    end
    vars = block_variables(n, boundary, cval)
    context = KernelContext.new
    raw = context.instance_exec(*vars, &block)
    tree = wrap_result(raw, "a fused expression")
    check_tree(tree, vars)
    Fused.new(tree, n, context.reads_shape? || !neighbour_dims(tree).nil?)
  end

  # Fused kernels are shared by their source, like GPU.kernel's: two fused
  # objects that come to the same GLSL compile it once.
  def self.fused_kernel(source, arrays, words, out_code)
    @fused_cache ||= {}
    @fused_cache[source] ||= Kernel.compile_fused(source, arrays, words, out_code)
  end

  def self.fused_kernel_multi(source, arrays, words, out_codes)
    @fused_cache ||= {}
    @fused_cache[source] ||= Kernel.compile_fused_ex(source, arrays, words, out_codes)
  end

  # A hand-written GLSL compute shader dispatched directly on GPU::NArray
  # buffers, for what the tracer cannot express (like cupy.RawKernel).
  #
  # FOR TRUSTED CODE ONLY: glslangValidator parses and compiles the GLSL
  # source, and the GPU driver compiles and executes arbitrary shader code
  # with direct access to the bound storage buffers. Never pass untrusted or
  # user-supplied GLSL.
  #
  #   k = GPU::RawKernel.new(glsl, buffers: 2, push_constants: 4)
  #   k.call(a, b, groups: (a.size + 255) / 256, push: [a.size].pack("V"))
  #
  # Entry point is "main". Bindings are set = 0, binding = 0 .. buffers - 1.
  # push_constants is the byte size of the push-constant block (0 or a
  # multiple of 4). #call returns nil and joins the deferred batch.
  class RawKernel
    def self.new(source, buffers:, push_constants: 0)
      compile(source, buffers, push_constants)
    end

    def call(*args, groups:, push: nil)
      _call(args, groups, push)
    end
  end

  # GPU.raw_kernel(source, buffers:, push_constants: 0) -> GPU::RawKernel
  #
  # For trusted code only; see GPU::RawKernel.
  def self.raw_kernel(source, buffers:, push_constants: 0)
    RawKernel.new(source, buffers: buffers, push_constants: push_constants)
  end

  class NArray
    # na.map { |x| x * 2 + sin(x) } -- the block becomes one GPU kernel, so the
    # whole expression is a single dispatch no matter how long it is. The
    # kernel is compiled for this array's dtype.
    # na.map(boundary: :wrap) { |x| x.at(1) - x } -- boundary: and cval: are
    # GPU.kernel's.
    def map(boundary: :clamp, cval: nil, &block)
      raise ArgumentError, "map requires a block" unless block
      tree = GPU.trace_tree(1, boundary, cval, &block)
      GPU.kernel_for(tree, 1, nil, [GPU.dtype_code(self)]).call(self)
    end

    # na.map2(nb) { |x, y| x * y + 1 } -- two inputs, one dispatch.
    def map2(other, boundary: :clamp, cval: nil, &block)
      raise ArgumentError, "map2 requires a block" unless block
      codes = [GPU.dtype_code(self), GPU.dtype_code(other)]
      GPU.kernel_for(GPU.trace_tree(2, boundary, cval, &block), 2, nil, codes).call(self, other)
    end

    # na.sum { |x| x * 2 + 1 } -- expression and reduction in one dispatch.
    # na.sum(axis: 0) { |x| x * 2 + 1 } -- reduction along an axis (returns a
    # GPU::SFloat without that axis, or a Float for a 1-D array).
    # boundary: and cval: are GPU.kernel's.
    # Without a block this is the sum of mruby-gpu-narray, and all arguments
    # go straight to it (such as axis:).
    alias sum_without_block sum
    def sum(*args, **kw, &block)
      return sum_without_block(*args, **kw) unless block
      unless args.empty?
        raise ArgumentError,
              "sum with a block accepts only the axis: keyword, boundary: and cval: " \
              "(got #{args.size} positional argument(s))"
      end
      axis = nil
      boundary = :clamp
      cval = nil
      kw.each do |k, v|
        case k
        when :axis     then axis = v
        when :boundary then boundary = v
        when :cval     then cval = v
        else
          raise ArgumentError,
                "unknown keyword: #{k.inspect} (sum with a block accepts only axis:, boundary: and cval:)"
        end
      end
      unless axis.nil?
        unless axis.is_a?(Integer)
          raise TypeError, "axis must be an Integer or nil, got #{axis.class}"
        end
        ndim = shape.size
        k = axis < 0 ? axis + ndim : axis
        if k < 0 || k >= ndim
          raise IndexError,
                "axis #{axis} is out of bounds for an array of #{ndim} dimension#{ndim == 1 ? '' : 's'}"
        end
        axis = nil if ndim == 1
      end
      tree = GPU.trace_tree(1, boundary, cval, &block)
      GPU.kernel_for(tree, 1, :sum, [GPU.dtype_code(self)], axis).call(self)
    end

    # na.dot(nb) -- inner product, one dispatch. The block captures nothing,
    # so the kernel is traced once and kept: tracing a block and looking its
    # source up in the cache costs a few hundred microseconds of Ruby time,
    # which matters in a loop. (a.sum { ... } traces on every call, because
    # its block may capture a local that changes.)
    def dot(other)
      GPU::NArray.dot_kernel.call(self, other)
    end

    def self.dot_kernel
      @dot_kernel ||= GPU.kernel_for(dot_tree, 2, :sum, [0, 0])
    end

    # The expression of #dot, traced. The build step asks for it too, to
    # compile #dot's kernels when the program is built (tools/aot).
    def self.dot_tree
      # float() first: the product of two integers would wrap at 32 bits
      # before it is summed.
      GPU.trace_tree(2) { |x, y| float(x) * float(y) }
    end
  end
end
