# NumPy / CuPy to mruby-gpu-kernel

What this gem offers, beside the NumPy and CuPy it corresponds to. The arrays
themselves, their operators and `rfft` are
[mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray)'s.

In the mruby-gpu-kernel column, `a` and `b` are `GPU::SFloat` arrays. Inside a block,
keep the expression on the left (`x * 2`, not `2 * x`), and write a branch as
`where(cond, a, b)`: see the [README](../README.md).

| NumPy | CuPy | mruby-gpu-kernel | Notes |
|---|---|---|---|
| `np.where(x * x + y * y < 0.01, 1.0, 0.0)` (one temporary array for each operator) | `f = cupy.fuse(lambda x, y: cupy.where(x * x + y * y < 0.01, 1.0, 0.0))`, then `f(x, y)` | `f = GPU.fuse { \|x, y\| where(x * x + y * y < 0.01, 1.0, 0.0) }`, then `f.call(x, y)` | One dispatch. The arguments are arrays or numbers, broadcast by NumPy's rules. The result is a `GPU::SFloat`. Traced once, by `GPU.fuse`; compiled once for each kind of call (which arguments are numbers, which arrays are stretched), not for each shape. |
| `a * x + y` with a scalar `a` | `cupy.fuse(lambda a, x, y: a * x + y)(2.0, x, y)` | `GPU.fuse { \|a, x, y\| a * x + y }.call(2.0, x, y)` | A number passed to `call` is a push constant: a new value does not compile a new shader. |
| `a * 2 + np.sin(a)` | `cupy.ElementwiseKernel('float32 x', 'float32 z', 'z = x * 2 + sin(x)')(a)` | `a.map { \|x\| x * 2 + sin(x) }` | One array, one dispatch. The result has the shape of `a`. |
| `a * b + 1` | `cupy.ElementwiseKernel('float32 x, float32 y', 'float32 z', 'z = x * y + 1')(a, b)` | `a.map2(b) { \|x, y\| x * y + 1 }` | Two arrays with the same number of elements; no broadcasting. Use `GPU.fuse` to broadcast. |
| a function kept for reuse | a `cupy.ElementwiseKernel` object | `k = GPU.kernel { \|x, y\| x - y }`, then `k.call(a, b)` | One or two arrays. `k.glsl` is the shader. |
| `np.sum(a * 2 + 1)` | `cupy.ReductionKernel('float32 x', 'float32 y', 'x * 2 + 1', 'a + b', 'y = a', '0')(a)` | `a.sum { \|x\| x * 2 + 1 }` | The expression and the sum in one dispatch. Returns a Float. |
| `np.max(np.abs(a))`, `np.min(...)` | `cupy.ReductionKernel` with `max(a, b)` or `min(a, b)` | `GPU.kernel(reduce: :max) { \|x\| abs(x) }.call(a)` | `reduce:` is `:sum`, `:min` or `:max`. Returns a Float. |
| `np.dot(a, b)` | `cupy.dot(a, b)` | `a.dot(b)` | One-dimensional arrays. One dispatch. Returns a Float. |
| `np.where(c, a, b)` | `cupy.where(c, a, b)` | `where(c, a, b)` inside a block | The condition comes from `> < >= <= == !=`, combined with `&`, `\|` and `!`. |
| `np.sin`, `np.sqrt`, `np.minimum`, `np.clip`, ... | the same names in `cupy` | `sin`, `sqrt`, `min`, `clamp`, ... inside a block | GLSL's names: the list is in the README, under "API". |
| a Python loop with a fixed count | a loop in the kernel's C body | `iterate(init, n) { \|acc, i\| ... }` inside a block | A GLSL `for` loop. `n` is an Integer when the block is traced. |
