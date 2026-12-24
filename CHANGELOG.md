# Changelog

All notable changes to `mruby-gpu-kernel` are documented in this file.

## [0.4.0] - 2026-12-24

### Added

- **Complex arrays (`GPU::SComplex`) in `GPU.fuse` and `GPU.kernel`** (#37, `f22ac69`):
  support 1-D to 3-D `GPU::SComplex` inputs and outputs in traced blocks (mruby, Spinel,
  and AOT), including `real`, `imag`, `conj`/`conjugate`, `abs` (overflow-safe `hypot`),
  `angle`, unary `-`, `+ - * /` (precise non-FMA multiply, Smith's division, mixing real
  arrays and scalars with broadcasting), `==`/`!=`, `where`, `iterate`, multi-output,
  real-valued reductions, and `complex(re, im)` / `GPU.complex(re, im)`.
- **Neighbor stencils in traced blocks** (#38, `0e542ec`): read neighboring elements as
  `x.at(d)` / `x.at(dr, dc)` / `x.at(d0, d1, d2)` or `x[row + dr, col + dc]` (including
  dynamic integer expressions) in `GPU.fuse`, `GPU.kernel`, `map`, `map2`, and `sum`,
  with `boundary:` modes `:clamp` (default), `:zero` (`cval:`), `:reflect`, and `:wrap`
  per call or per access. One compiled shader serves every shape across 1–4D real arrays
  and 1–3D `GPU::SComplex`. Adds `GPU::Kernel#ndim`, `gpu_kn_set_ndim`, and `gpu_kn_ndim`
  (Core API `0.2`).
- **AOT-only builds without `posix_spawnp` (`GPU_KERNEL_AOT_ONLY=1`)** (#39, `ba9e5ca`):
  compile-time option for mruby, standalone C core, and Spinel builds that omits runtime
  `glslangValidator` spawning completely (zero `posix_spawn*`, `waitpid`, `pipe`,
  `mkdtemp`, or `environ` symbol references; compiles for iOS/tvOS/watchOS SDKs). Adds
  `GPU::Kernel.aot_only?` and `gpu_kn_aot_only()` (Core API `0.3`).
- **Expanded `tools/aot` precompilation** (#40, `dd30891`): build-time AOT compilation
  now precompiles multi-output blocks, constant `axis:` reductions, and static
  `GPU::RawKernel` / `GPU.raw_kernel` GLSL strings (running under `GPU_KERNEL_AOT_ONLY=1`
  with empty `PATH` and `GLSLANG` in both mruby and Spinel), reports dynamic `axis:` and
  runtime-constructed GLSL clearly in the build report, and fixes two edge cases in
  `tools/aot` (`arity: 16` splat explosion and `arity: -1`) plus a CI check bug.

## [0.3.0] - 2026-12-19

### Added

- **`GPU.fuse` (`GPU::Fused`)** (#20, `0ee0e1b`): fuse whole-array expressions with
  NumPy-style broadcasting and scalar push-constant arguments into a single compute
  dispatch (up to 16 arguments, cached per call signature via `gpu_kernel_fuse_plan_make`).
- **Integer and multi-dimensional arrays in traced blocks** (#21, `fc93893`): support
  `GPU::UInt8`, `GPU::UInt16`, and `GPU::Int32` (packed 32-bit storage words, saturated
  float-to-int casts, wrapping 32-bit `uint` arithmetic to avoid Metal signed-overflow
  UB) and 2-D to 4-D shapes; add `index`, `index(d)`, `row`, `col`, and the conversions
  `float`, `uint8`, `uint16`, and `int32`. Refuse `GPU::SComplex` in traced kernels and
  compare shapes in `map2`.
- **Ahead-of-time (AOT) kernel compilation** (#24, `93d8b6b`): Prism-based build step
  (`tools/aot/`, `GPU_KERNEL_PRECOMPILE` / `g.precompile`, `GPU_KERNEL_TABLE` /
  `g.kernel_table`, `tools/aot/gpu-kernel-aot`) that compiles traced kernels to SPIR-V
  and embeds a lookup table in the binary so programs need no `glslangValidator` on the
  device. Adds `GPU_KERNEL_AOT=auto|warn|strict|off`, `GPU::Kernel.precompiled`,
  `.precompiled?`, `.aot_hits`, `.aot_misses`, `.aot_mode`, `#precompiled?`, SPIR-V
  header/length checks, and cross-build numeric-config validation.
- **Spinel package and binding** (#29, `2158106`; synced in #34, `6783b66`): add
  `spin.toml` and `gpu_kernel.rb` FFI binding over `src/core/`, `test/spinel/` (including
  `test/spinel/table` with an AOT table), and GitHub Actions `spin test` jobs on
  `ubuntu-24.04` and `ubuntu-24.04-arm`.
- **`GPU::RawKernel` and `GPU.raw_kernel`** (#31, `012ed8e`): compile and dispatch
  hand-written GLSL compute shaders (trusted code only) with `buffers:`,
  `push_constants:`, `groups:`, and binary `push:` bytes into the deferred batch, with
  AOT table lookup support and pure-C core API (`gpu_kn_compile_raw`, `gpu_kn_raw_call`).
- **3+ inputs and multiple outputs in traced kernels** (#32, `88eb3c5`): lift the
  2-input, 1-output limit in `GPU.kernel` (up to `GPU::Kernel.max_storage_buffers - outputs`)
  and `GPU.fuse` (up to 16 arguments within the device storage-buffer limit). Returning
  an `Array` of expressions writes multiple independently typed output arrays in one
  dispatch. Adds `GPU::Kernel.max_storage_buffers`, `GPU::Kernel#outputs`, `#out_dtypes`,
  `GPU::Fused#outputs`, and stops clamping inferred `GPU.kernel` arity to 2 in
  `tools/aot/aot.rb`.
- **`axis:` reductions** (#33, `03dfb19`): support `axis:` in `sum(axis:) { ... }` and
  `GPU.kernel(reduce: :sum | :min | :max, axis: ...)` on 1-D to 4-D arrays, returning a
  `GPU::SFloat` without the reduced axis (or a scalar `Float` for 1-D). Adds
  `gpu_kn_compile_axis_ex`, `gpu_kn_has_axis`, `gpu_kn_axis`, `gpu_kn_call_check_axis`,
  `GPU::Kernel.compile_axis_ex`, and `GPU::Kernel#axis`.

### Changed

- **Build on `mruby-gpu-runtime`'s public C API** (#17, `0cf5e9f`): use `gpu_runtime.h`
  instead of internal headers and drop the redundant direct Vulkan link config from
  `mrbgem.rake`.
- **Use `mruby-gpu-runtime`'s `GPU::Error` hierarchy** (#18, `ed107a1`; #19, `f5a1aed`):
  define `GPU::CompileError` only when the runtime has not already defined it, then raise
  the runtime's `GPU::Error` classes (`GPU::CompileError`, `GPU::ShapeError`, etc.).
- **Split into a plain-C core and an mruby binding** (#25, `a54917b`): move GPU, AOT
  lookup, and fuse planning into `src/core/` (`gpu_kernel_core.h`, `gpu_kernel_aot.h`,
  `gpu_kernel_fuse.h`, no mruby headers), keeping the mruby binding in `src/gpu_kernel.c`.
  Format float32 shader literals in the core (`GPU::Kernel.float_literal`) so GLSL is
  identical across mruby versions and Spinel; re-plan fused calls after Ruby callbacks
  and consume each plan once. Adds `test/core/plan_once.c` and the CI `Build the core alone`
  jobs (`gcc` and `clang`).
- **Refresh `src/core/gpu_core.h`** (#28, `7ad2eb6`): sync copied header with
  `mruby-gpu-runtime` (`c62e7b5`).
- **Sync Spinel binding with PRs #31–#33** (#34, `6783b66`): add `GPU::RawKernel`,
  multi-input/multi-output `*_ex` methods, and `axis:` reductions to `gpu_kernel.rb`;
  drop the branch pin on `gpu_narray` in `spin.toml` so it tracks `main`; match
  `mrb_get_args`'s Array `TypeError` message in `compile_*_ex`; add
  `test/spinel/test/extensions_test.rb`.

### Fixed

- **Forward `sum` arguments without a block** (#26, `cacbe7c`): pass all arguments
  unchanged to `mruby-gpu-narray`'s `sum` when no block is given.
- **Run `glslangValidator` without a shell** (#30, `870fc41`): replace `system(cmd)` in
  `glsl_to_spirv` with `posix_spawnp` and an `argv` array, merging stdout/stderr via a
  pipe, dynamically allocating temp paths, handling `EINTR` and signal termination, and
  adding shell-injection and special-path tests in `test/aot/run.sh`.

## [0.2.0] - 2026-11-21

Initial tagged release (merge commit `04948ff`, PR #16), marking the state at the start
of the Ruby Association Grant 2026 period:

- Traced Ruby block -> GLSL -> Vulkan compute shader (`GPU.kernel`, `GPU.kernel_source`,
  `map`; `8cd5293`).
- Two inputs (`map2`), fused reductions (`sum { }`, `dot`, `reduce: :sum | :min | :max`),
  and traced control flow (`where`, `iterate`, `&`, `|`, `!`) (#1, `524843d`).
- Dispatch through `mruby-gpu-narray`'s deferred batch via `dispatch_pipeline()`
  (#2, `d017002`).
- GitHub Actions CI on Mesa lavapipe (#3, `7feb06d`) and PR template linking GitHub and
  Linear issues (#5, `a643f7e`).
