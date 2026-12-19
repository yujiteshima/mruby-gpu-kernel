# Reductions: sum { } and the kernels of reduce: :sum, :min and :max, of one
# array and of two, dot, arrays of many workgroups, of other dtypes, and
# empty arrays. Each result is a Float whose exact value is whole at the
# scale it is printed at. mruby runs this program too and must print the
# same bytes (README.md in test/spinel).
require "gpu_kernel" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

a = GPU::SFloat[1, 2, 3, 4, 5, 6, 7, 8]
b = GPU::SFloat[8, 7, 6, 5, 4, 3, 2, 1]

puts "== one array"
r = a.sum { |x| x * x }
show "sum { x * x }", r.to_i
show "its class", r.class
show "min", GPU.kernel(reduce: :min) { |x| x - 3.0 }.call(a).to_i
show "max", GPU.kernel(reduce: :max) { |x| x * -2.0 }.call(a).to_i
show "sum with where", a.sum { |x| where(x > 4.0, 1.0, 0.0) }.to_i
show "sum of halves", (a.sum { |x| x * 0.5 } * 2).to_i

puts "== two arrays"
show "dot", a.dot(b).to_i
show "reduce: :sum of x * y", GPU.kernel(reduce: :sum) { |x, y| x * y }.call(a, b).to_i
show "reduce: :max of x - y", GPU.kernel(reduce: :max) { |x, y| x - y }.call(a, b).to_i

puts "== many workgroups"
ones = GPU::SFloat.ones(100000)
show "sum of 100000 ones", ones.sum { |x| x }.to_i
show "sum of 100000 halves", (ones.sum { |x| x * 0.5 } * 2).to_i
s = GPU::SFloat.new(70000).seq
show "max of seq", GPU.kernel(reduce: :max) { |x| x }.call(s).to_i
show "min of seq - 5", GPU.kernel(reduce: :min) { |x| x - 5.0 }.call(s).to_i

puts "== other dtypes"
show "sum of UInt8", GPU::UInt8[1, 2, 250, 255].sum { |x| x }.to_i
show "max of Int32", GPU.kernel(reduce: :max) { |x| x }.call(GPU::Int32[-7, 3, -100]).to_i
show "dot of UInt16", GPU::UInt16[1, 2, 3].dot(GPU::UInt16[4, 5, 6]).to_i

puts "== empty arrays"
empty = GPU::SFloat.new(0)
show "sum of nothing", empty.sum { |x| x + 1.0 }.to_i
puts error_of { GPU.kernel(reduce: :min) { |x| x }.call(empty) }
puts error_of { GPU.kernel(reduce: :max) { |x| x }.call(empty) }
