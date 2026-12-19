# NumPy / CuPy to mruby-gpu-kernel

What this gem offers, beside the NumPy and CuPy it corresponds to. The arrays
themselves, their operators and `rfft` are
[mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray)'s.

In the mruby-gpu-kernel column, `a` and `b` are arrays of any dtype (`GPU::SFloat`,
`GPU::UInt8`, `GPU::UInt16`, `GPU::Int32`) unless the row says otherwise. Inside a block,
keep the expression on the left (`x * 2`, not `2 * x`), and write a branch as
`where(cond, a, b)`: see the [README](../README.md).

| NumPy | CuPy | mruby-gpu-kernel | Notes |
|---|---|---|---|
| `np.where(x * x + y * y < 0.01, 1.0, 0.0)` (one temporary array for each operator) | `f = cupy.fuse(lambda x, y: cupy.where(x * x + y * y < 0.01, 1.0, 0.0))`, then `f(x, y)` | `f = GPU.fuse { \|x, y\| where(x * x + y * y < 0.01, 1.0, 0.0) }`, then `f.call(x, y)` | One dispatch. The arguments are arrays or numbers, broadcast by NumPy's rules. The result has the dtype of the expression. Traced once, by `GPU.fuse`; compiled once for each kind of call (which arguments are numbers, which arrays are stretched), not for each shape. |
| `a * x + y` with a scalar `a` | `cupy.fuse(lambda a, x, y: a * x + y)(2.0, x, y)` | `GPU.fuse { \|a, x, y\| a * x + y }.call(2.0, x, y)` | A number passed to `call` is a push constant: a new value does not compile a new shader. |
| `a * 2 + np.sin(a)` | `cupy.ElementwiseKernel('float32 x', 'float32 z', 'z = x * 2 + sin(x)')(a)` | `a.map { \|x\| x * 2 + sin(x) }` | One array, one dispatch. The result has the shape of `a`, and the dtype of the expression. |
| `a * b + 1` | `cupy.ElementwiseKernel('float32 x, float32 y', 'float32 z', 'z = x * y + 1')(a, b)` | `a.map2(b) { \|x, y\| x * y + 1 }` | Two arrays of one shape; no broadcasting. Use `GPU.fuse` to broadcast. |
| a function kept for reuse | a `cupy.ElementwiseKernel` object | `k = GPU.kernel { \|x, y\| x - y }`, then `k.call(a, b)` | One or more arrays of one shape (up to `GPU::Kernel.max_storage_buffers - outputs`). `k.glsl` is the shader. |
| `a * b + c` (3+ inputs) and `[a + b, b * c]` (multiple outputs) | `cupy.ElementwiseKernel('float32 a, float32 b, float32 c', 'float32 o0, float32 o1', 'o0 = a + b; o1 = b * c')` | `GPU.kernel { \|a, b, c\| [a + b, b * c] }.call(a, b, c)` or `GPU.fuse { \|a, b, c\| [a + b, b * c] }.call(a, b, c)` | Any number of inputs (up to 16 in `GPU.fuse`, up to device limit in `GPU.kernel`) and multiple outputs when the block returns an `Array` of expressions. Single dispatch; each output keeps its own expression dtype (including mixed `UInt8`/`UInt16`/`Int32`/`SFloat`). Returning a single expression returns a single array as before. |
| `np.sum(a * 2 + 1)` | `cupy.ReductionKernel('float32 x', 'float32 y', 'x * 2 + 1', 'a + b', 'y = a', '0')(a)` | `a.sum { \|x\| x * 2 + 1 }` | The expression and the sum in one dispatch, in float32. Returns a Float. |
| `np.max(np.abs(a))`, `np.min(...)` | `cupy.ReductionKernel` with `max(a, b)` or `min(a, b)` | `GPU.kernel(reduce: :max) { \|x\| abs(x) }.call(a)` | `reduce:` is `:sum`, `:min` or `:max`. Returns a Float. |
| `np.sum(a * 2 + 1, axis=0)` | `cupy.ReductionKernel('float32 x', 'float32 y', 'x * 2 + 1', 'a + b', 'y = a', '0')(a, axis=0)` | `a.sum(axis: 0) { \|x\| x * 2 + 1 }` or `GPU.kernel(reduce: :sum, axis: 0) { \|x\| x * 2 + 1 }.call(a)` | Reduces along one axis (negative wraps; 1-D `axis: 0`/`-1` returns a Float, 2-D to 4-D returns a `GPU::SFloat` without that axis). Supports `:sum`, `:min`, `:max` and multiple inputs of one shape, in float32. |
| `np.dot(a, b)` | `cupy.dot(a, b)` | `a.dot(b)` | One-dimensional arrays. One dispatch. Returns a Float. |
| `np.where(c, a, b)` | `cupy.where(c, a, b)` | `where(c, a, b)` inside a block | The condition comes from `> < >= <= == !=`, combined with `&`, `\|` and `!`. |
| `np.sin`, `np.sqrt`, `np.minimum`, `np.clip`, ... | the same names in `cupy` | `sin`, `sqrt`, `min`, `clamp`, ... inside a block | GLSL's names: the list is in the README, under "API". |
| `np.where(img > 128, 255, 0).astype(np.uint8)` | `cupy.where(img > 128, 255, 0).astype(cupy.uint8)` | `img.map { \|x\| where(x > 128, 255, 0) }` | `img` is a `GPU::UInt8`. An integer with an Integer keeps the dtype, so the result is a `GPU::UInt8` without a cast. |
| `(a * 1.5).clip(0, 255).astype(np.uint8)` | the same in `cupy` | `a.map { \|x\| uint8(x * 1.5) }` | `uint8`, `uint16` and `int32` saturate a float; `float` converts to float32. One dispatch. NumPy's `astype` wraps or is undefined where this saturates. |
| `a.astype(np.float32) / 255` | the same in `cupy` | `a.map { \|x\| x / 255.0 }` | An integer with a Float is a `GPU::SFloat`. |
| `np.arange(a.size).reshape(a.shape)` | `i` in a `cupy.ElementwiseKernel` body | `index` inside a block | The element's position in row-major order. |
| `r, c = np.indices(a.shape)` | `i / width`, `i % width` in a kernel body | `row`, `col` inside a block; `index(d)` for dimension `d` | For an image `[height, width]`, `row` is y and `col` is x. A float among floats, an integer among integers. |
| a Python loop with a fixed count | a loop in the kernel's C body | `iterate(init, n) { \|acc, i\| ... }` inside a block | A GLSL `for` loop. `n` is an Integer when the block is traced. |
| (no NumPy equivalent) | `k = cupy.RawKernel(src, 'main')`, then `k((gx, gy, gz), (bx, by, bz), (a, b))` | `k = GPU::RawKernel.new(glsl, buffers: 2, push_constants: 4)` (or `GPU.raw_kernel(...)`), then `k.call(a, b, groups: gx, push: [n].pack("V"))` | **Trusted code only** — compiles GLSL with `glslangValidator` and runs arbitrary shader code on the GPU driver (never pass untrusted input). Workgroup size is declared in GLSL (`local_size_x/y/z`); entry point is `"main"`. Accepts any `GPU::NArray` (including `GPU::SComplex`), multiple outputs, and in-place writes. Returns `nil`. |
