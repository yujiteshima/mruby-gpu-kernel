# test/spinel: the binding for Spinel

Programs that run the binding for Spinel (`gpu_kernel.rb` at the root of the
repository) over the core, with `spin test`. Each `test/*.rb` is one program.
Its output must equal its `test/*.rb.expected`, byte for byte.

| Program | What it runs | mruby too |
|---|---|---|
| `fuse_test.rb` | `GPU.fuse` as Example 1 uses it (`example1/lowpass.rb` of mruby-gpu-examples): the mask over two broadcast frequency arrays, its signature, its GLSL, the class, shape and ones of the result. Then a subclass of `GPU::Fused` whose `@kernels` has a default that calls another `GPU::Fused` first: each call dispatches its own arguments | Yes |
| `kernel_call_test.rb` | `GPU::Kernel#call` with one and two arrays, `map`, `map2`, `iterate` (also within an `iterate`), the kernels made again for `UInt8`, `UInt16` and `Int32`, `dtypes:`, `row` and `col`, a kernel compiled from GLSL, and a subclass of `GPU::Kernel` | Yes |
| `reduce_test.rb` | `sum { }`, and kernels of `reduce: :sum`, `:min` and `:max`, of one array and of two, with `where`; `dot`; arrays of many workgroups, of other dtypes, and empty ones | Yes |
| `errors_test.rb` | Every error that the bindings raise, and those of the core that they pass on, class and message: `GPU::Kernel.compile`'s arguments, read as mruby reads them, and what the core checks; a compile error; `#call`; a `GPU::Kernel` without a kernel (`allocate`, `new`, `dup`, `clone`); the class methods; the tracer; `GPU::Fused#call` and `#signature_for` | Yes |
| `glsl_test.rb` | 25 float literals, and the GLSL of 17 kernels: 11 from `GPU.kernel_source` (the vocabulary, `where`, `iterate` within `iterate`, dtypes, reductions, `row` and `col`) and 6 from `GPU.fuse`, of signatures of several kinds | Yes |
| `memory_test.rb` | 1,500 rounds of `GPU.fuse`, `map` and a reduction over temporaries, with a collection every 64 rounds; 40 kernels compiled from GLSL and dropped; 50 `GPU::Fused` made and dropped; every result checked | Yes |
| `table_test.rb` | A program without a table: its counts, its mode, and its kernels compiled when it runs | Yes |
| `extensions_test.rb` | 3+ inputs, multi-output `GPU.kernel` and `GPU.fuse`, `axis:` reductions, `sum(axis:)` forwarding, and `GPU::RawKernel` | Yes |
| `complex_test.rb` | Complex arrays (`GPU::SComplex`) in `GPU.fuse` and `GPU.kernel`: Example 2 cross-power spectrum, `real`/`imag`/`conj`/`abs`/`angle`/`complex`, arithmetic, Smith's division edge cases, broadcasting, multi-output, `iterate`, real-valued reductions, and error checks | Yes |
| `stencil_test.rb` | Neighbours, `x.at(dr, dc)` and `x[row + dr, col + dc]`, in `GPU.fuse`, `GPU.kernel`, `map`, `map2` and `sum`: the four modes of `boundary:` and `cval:`, in 1 to 4 dimensions and of every dtype, coordinates read from another array, loops, broadcast arrays, reductions, one shader for every shape, the GLSL of 4 kernels, and 22 errors | Yes |
| `binding_test.rb` | What only the binding for Spinel has: `GPU::KNative`, `GPU::Kernel.wrap`, `#handle`, `#adopt` refusing a second kernel, copies without one, and the finalizer that gives a kernel's pipeline back | No |

This directory is a spin application, because `spin test` runs the programs
in `test/` of the directory it runs in. Its `spin.toml` names the repository
root as the package `gpu_kernel`, so the programs run the core and the binding
of this checkout, and spin takes mruby-gpu-runtime and mruby-gpu-narray as the
root's `spin.toml` says. `spin test` writes no `spin.lock` here, and none is
committed: a library leaves the commits of its dependencies to the
application.

## An application with a table

`table/` is a second spin application: one with a table of kernels compiled
when it was built. Its program, `table/test/hits_test.rb`, sets the strict
mode, so each kernel that runs comes from the table, and one that the build
did not see raises instead of being compiled. It prints the same with no GLSL
compiler in reach. Its kernels are of every form: of one array and of several,
of neighbours, `map`, `sum { }`, `dot`, reductions along an axis, and GLSL that
the program holds.

- `native/gpu_kernel_aot_table.c` is the table, named in its `spin.toml`'s
  `sources`. Its definitions are strong and win over the core's weak default,
  which `table_test.rb` above links instead.
- `make_table.sh /path/to/bin/mruby` writes it again, with
  `tools/aot/gpu-kernel-aot`, from the blocks of `table/test/*_test.rb`. The
  mruby is any build that has this gem: it traces the blocks, which print the
  same GLSL in mruby as in Spinel. The GLSL of a raw kernel is in the table as
  each of the two reads it. Write the table again when a kernel's GLSL
  changes: `hits_test.rb` fails then, under the strict mode. Its SPIR-V is
  what the machine's `glslangValidator` made, so the file also changes with
  the compiler's version. It holds no path of the machine.
- `gpu_kernel_aot.h` is a copy of `src/core/gpu_kernel_aot.h`. spin compiles
  an application's C with `-I` of the application alone (and Spinel's own
  headers), and the table includes `<gpu_kernel_aot.h>`. `header-copies.yml`
  compares the two.
- mruby built with the same file (`GPU_KERNEL_TABLE=.../native/gpu_kernel_aot_table.c`)
  prints the same bytes from the same program: one table, in both forms. CI's
  kernel jobs build it so.

### Without the run-time compile

`hits_test.rb` is also the test of a build with `GPU_KERNEL_AOT_ONLY=1`
(README.md, "A build without the run-time compile"). It then prints
`test/hits_test.rb.aot_only.expected`: the same kernels and results, and for
the kernels at the end, which are not in the table, an error that names the
option, in each of the four modes. `spin test` compares with `.expected`
alone, so build the program as one of `bin/`, and compare it yourself:

```sh
cd table
mkdir -p bin && cp test/hits_test.rb bin/
spin clean                                             # see below
CC='cc -DGPU_KERNEL_AOT_ONLY=1' spin build hits_test
env PATH=/nonexistent build/bin/hits_test | diff test/hits_test.rb.aot_only.expected -
```

spin keeps the objects of each `CC` apart, but takes a program that is newer
than its sources as up to date, whatever `CC` was: without `spin clean`, a
program that was built before stays as it was. On stderr is one line, of the
`:warn` mode. CI runs this in the spin jobs, and mruby built with the option
and the same table prints the same bytes in the kernel jobs.

## Running them

Build Spinel at the commit that CI uses (`SPINEL_COMMIT` in
`.github/workflows/ci.yml`). Building it needs a Ruby with Prism (3.4 or later):

```sh
git clone https://github.com/matz/spinel.git
cd spinel && git checkout <SPINEL_COMMIT> && make deps && make && make install PREFIX=$HOME/spinel
```

Then, from this directory:

```sh
export PATH=$HOME/spinel/bin:$PATH
export XDG_CACHE_HOME=$PWD/.cache    # spin's caches, kept apart from other checkouts
spin test                            # 11/11 passed
(cd table && spin test)              # 1/1 passed
```

On macOS with Homebrew's Vulkan loader, add
`CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib`. On Linux, the
Vulkan loader's development files (`libvulkan-dev`). The programs compile
their kernels when they run, as in mruby, with `glslangValidator` on `PATH`;
`table/` needs none.

A program that changes what it prints needs its `.expected` written again.
`spin test --regen` cannot do it, because it runs the programs under CRuby,
which has no binding. For a program of both forms, the `.expected` is what
mruby prints, with an mruby built with this gem as CI builds it; Spinel must
then print the same. For `binding_test.rb`, run the built program. Either
way, read the difference before you commit it:

```sh
<mruby build>/bin/mruby test/kernel_call_test.rb > test/kernel_call_test.rb.expected 2>&1
spin test binding_test.rb; ./build/test/binding_test > test/binding_test.rb.expected 2>&1
```

## With the stress switch

CI runs the programs once more with `GPU_CORE_GC_STRESS=1`. mruby-gpu-runtime's
core then also collects before every creation of a buffer, so a binding that
leaves an array or a kernel in use unreachable fails at once:

```sh
GPU_CORE_GC_STRESS=1 spin test              # 11/11 passed
(cd table && GPU_CORE_GC_STRESS=1 spin test)  # 1/1 passed
```

Every program prints the same with it, and none skips itself. `spin test`
compiles nothing again here: it runs each program, and marks the ones whose
binary it kept "(cached)".

## With AddressSanitizer

`CC` is what spin compiles the packages' C with (this core, the runtime's and
narray's), and `--cc` after `--` what the Spinel compiler compiles the program
with:

```sh
ASAN='clang -fsanitize=address -mllvm -asan-stack=0'
CC="$ASAN" ASAN_OPTIONS=detect_leaks=0 GPU_CORE_GC_STRESS=1 spin test -- --cc="$ASAN"
```

spin keeps the objects of each compiler apart, so this builds the packages
again once. ASan reports nothing in the eight programs on macOS, with the
switch. `spin test` still fails the four programs that raise an exception
(`binding_test.rb`, `errors_test.rb`, `kernel_call_test.rb`, `reduce_test.rb`):
Spinel unwinds with longjmp, and ASan then prints a warning of three lines of
its own, once, "ASan is ignoring requested __asan_handle_no_return". Its
outputs, in `build/test-flags/`, are the `.expected` without them:

```sh
for t in binding_test errors_test kernel_call_test reduce_test; do
  grep -v -e '^==[0-9]*==WARNING: ASan is ignoring' -e '^False positive error reports may follow' \
    -e '^For details see https://github.com/google/sanitizers/issues/189' build/test-flags/$t.out |
    diff test/$t.rb.expected - && echo "$t: the same"
done
```

## Both forms

The programs marked "mruby too" use only what both forms have, and start
with `require "gpu_kernel" if RUBY_ENGINE == "spinel"`, so mruby runs them as
they are and must print the same bytes. From the repository root:

```sh
for t in fuse_test kernel_call_test reduce_test errors_test glsl_test memory_test table_test \
         extensions_test complex_test stencil_test; do
  <mruby build>/bin/mruby test/spinel/test/$t.rb 2>&1 | diff test/spinel/test/$t.rb.expected -
done
```

CI does this in the kernel jobs (`TWIN_TESTS`), with mruby 3.4.0 and 4.0.0,
and once more with `GPU_CORE_GC_STRESS=1`. It fails if mruby ends a program
with a status other than 0.

## Without spin, on a machine without Spinel

`spin pack` writes a directory that builds a program from C alone, with a C
compiler and `make`. Run the `spin` of Spinel's build tree, `bin/spin` in the
clone: the tree that `make install` writes has no C sources of Spinel's
runtime. It packs `bin/*.rb`, not tests, so copy the program first. Give it a
directory outside this repository with `--out`: a pack gets a copy of every
header under the package root, which is the repository.

```sh
mkdir -p bin && cp test/fuse_test.rb bin/
<the clone of spinel>/bin/spin pack fuse_test --out ~/packs/fuse_test
cd ~/packs/fuse_test && make && ./fuse_test
```

On macOS, `make` needs the same `CPATH` and `LIBRARY_PATH` as `spin test`.
A pack holds the absolute paths of the machine that made it, in its
generated C. Git ignores `bin/`, `build/` and `.cache/` here. Never commit a
pack.

The nine programs at 531b9ab, packed on macOS, build with `make -j2` and
print their `.expected` on a Raspberry Pi 5 (V3D 7.1, gcc 13.3), with and
without the stress switch, and `hits_test` also with no GLSL compiler.

## Rules for the programs

- Print nothing that depends on the machine: device names, memory in bytes,
  counts that a collector decides. The counts that `binding_test.rb` prints
  are the runtime's, of pipelines and buffers, after `GC.start`.
- Print no Float: `Float#to_s` differs between Spinel and mruby. A float32
  result is printed as Integers, each value times a scale and rounded, from
  inputs whose exact results are whole at that scale.
- Print through `puts`, not `p`: mruby 3.4 buffers `p` apart from `puts`, and
  in a file their lines come out of order.
- `GPU::Native`, `GPU::NANative` and `GPU::KNative` are spelled out. Spinel
  does not follow a constant that names a module to its functions or its
  constants.
- A program prints the same with `GPU_CORE_GC_STRESS=1`, and none skips
  itself.
- Write a number on the right of an operator of a block, `x * 2.0`, not
  `2.0 * x` (README.md, "Two rules"). The tracer has no `coerce`, and a Float
  on the left raises TypeError in both forms, but with a message of each
  one's own: mruby's "GPU::Expr cannot be converted to Float", Spinel's
  "GPU::Expr can't be coerced into Float". So no twin prints it.
- Spinel (at `SPINEL_COMMIT`) refuses to build an `iterate` within an
  `iterate`'s block in `map` of an array whose class it does not know when it
  builds the program: one from `[]`, `cast` or an operation ("unsupported
  call: ... CallNode `iterate`"). `map` of an array from `new`, `zeros` or
  `seq` takes it, and so do `GPU.kernel` and `GPU.fuse`; one `iterate` in
  `map` builds whatever the array. `kernel_call_test.rb` runs the nested one
  through `GPU.kernel` and through `map` of an array from `seq`.
- Hold the objects whose collection a program counts in a local of a method,
  as `binding_test.rb`'s `hold_kernels` does. Spinel may keep what a local of
  the program's top level held after it is set to nil.
- A subclass of `GPU::Kernel` may define `initialize`: `compile` makes the
  object without it and `new` calls it, in both forms. (The array classes of
  mruby-gpu-narray differ: their `new` is C in mruby.)
