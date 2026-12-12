# Spike: compile `GPU.fuse` blocks ahead of time, by two routes

This is the report of the spike of [#14](https://github.com/yujiteshima/mruby-gpu-kernel/issues/14) (MRBGPU-35), written on 2026-12-12. It is not meant to be merged: its outcome is the decision about [#15](https://github.com/yujiteshima/mruby-gpu-kernel/issues/15), which the maintainer makes.

## The answer

**Yes.** The `GPU.fuse` block of Example 1 can be found, traced and compiled when the program is built, and Example 1 then runs on a device without glslang, with the same result bit for bit.

| | Route 1: mruby, with a build step that uses Prism | Route 2: Spinel |
|---|---|---|
| Example 1 runs without glslang | **Yes, unchanged**, on mruby 4.0.0 and 3.4.0 | Its fused kernel does. The rest of Example 1 is C that the Spinel package does not have |
| Same result as the run-time compile | `lowpass.png` and `out.f32` are identical | The mask is identical, and identical to mruby's |
| First frame of Example 1, Mac | 46.6 ms → 10.1 ms | not applicable |
| First frame of Example 1, Raspberry Pi 5 | 188.9 ms → 35.7 ms | not applicable |
| Change to this gem | 28 lines of Ruby, about 60 lines of C | none (the Spinel package has its own C) |

**Recommendation: continue with #15, by route 1.** Both routes use the same build step and make the same SPIR-V, so what is built for route 1 is not lost if Spinel becomes a target later. The details are in "Recommendation" below.

## What is here

| | |
|---|---|
| [lib/aot.rb](lib/aot.rb) | The build step, shared by both routes: find the blocks, work out the signatures, trace, compile, write the table. CRuby with Prism. |
| [route1/aot_build.rb](route1/aot_build.rb) | Route 1's command line. Writes the table as Ruby and as an mrbgem. |
| [route1/run_example1.sh](route1/run_example1.sh) | Route 1's evidence: Example 1 with and without the table, with and without glslang. |
| [route1/hook_test.rb](route1/hook_test.rb) | What the hook does on a hit, on a miss and with bad bytes, without glslang. |
| [route1/samples/blocks.rb](route1/samples/blocks.rb) | Seven blocks the build step is tried on, two of which it refuses. |
| [build_config.rb](build_config.rb) | The mruby build: the five GPU gems, and the table gem when `AOT_GEM` names it. |
| [route2/aot_build.rb](route2/aot_build.rb) | Route 2's command line. Reads the types of `spinel --emit-types`, writes the table as C. |
| [route2/spinel-gpu/](route2/spinel-gpu/) | The Spinel package of the prototype of 2026-12-12, extended. `setup.sh` fetches the files it takes unchanged from the gems. |
| [route2/lowpass/](route2/lowpass/) | A Spinel program with Example 1's two lines about the kernel. |
| [route2/run_lowpass.sh](route2/run_lowpass.sh) | Route 2's evidence. |
| [tools/glslang_log.sh](tools/glslang_log.sh) | Stands in for glslangValidator and records each call. |
| [tools/pi_run.sh](tools/pi_run.sh) | Both routes on the Raspberry Pi 5. |

### The changes to the gem's own code

- `mrblib/gpu_kernel.rb` (+27 lines, −1)
  - `GPU.fused_kernel` looks the GLSL up in a table before it compiles. When the table has it, it calls `GPU::Kernel.load_fused`; otherwise `GPU::Kernel.compile_fused`, as before. Without a table the only extra work is one test of an instance variable that is nil.
  - `GPU.precompile(glsl, spirv)` adds an entry to the table. `GPU.precompiled` lists the GLSL sources in it.
- `src/gpu_kernel.c` (+81 lines, −21)
  - The glslang half of `compile_kernel` is now a function of its own, `glsl_to_spirv`. `compile_kernel` takes SPIR-V, and calls `glsl_to_spirv` when it is given none.
  - `GPU::Kernel.load_fused(glsl, spirv, arrays, words, out_dtype)` is the entry point that takes SPIR-V. It refuses bytes that do not start as SPIR-V.
  - When the shell cannot run the GLSL compiler (exit status 126 or 127), the `GPU::CompileError` now says so, and says what to do. Before, the message was the shell's alone (`sh: glslangValidator: command not found`).

Nothing else in the gem changed. `GPU.kernel`, `map`, `map2` and `sum { }` still always compile at run time: the hook is in `GPU.fuse`'s path only, which is all Example 1 needs.

## The seven questions

### 1. Finding the block

**It can be found, with Prism from CRuby.** `GPU.fuse { ... }` is a `CallNode` named `fuse` whose receiver is the constant `GPU` and which has a `BlockNode`. `Finder#blocks` in `lib/aot.rb` walks the tree for these. For Example 1:

```
$ ruby route1/aot_build.rb --out out /path/to/example1/lowpass.rb
lowpass.rb:13: GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) }
  arity 2; reads the shape: no; needs before it: nothing
  line 14: low.(f.reshape(1, 256), f.reshape(256, 1))
    argument 1: f.reshape(1, 256) -- shape [1, 256] from reshape, dtype f from where the array is made
    argument 2: f.reshape(256, 1) -- shape [256, 1] from reshape, dtype f from where the array is made
    signature: 2:bb

traced by cruby; 1 kernel(s):
  lowpass.rb:13 2:bb: GLSL 735 bytes, sha256 c9f3b369e23e501a; SPIR-V 2756 bytes, sha256 0ccf3d35af094260
```

The build step takes 0.12 s on the Mac. It runs on the build machine: the Pi's Ruby 3.2.3 has no Prism.

**This block is the only thing Example 1 compiles at run time.** With `GLSLANG` pointing at `tools/glslang_log.sh`, `lowpass_file.rb` calls the compiler once, and the GLSL it hands over is byte for byte the GLSL the build step printed (the same sha256, `c9f3b369…`), and so is the SPIR-V (`0ccf3d35…`). The other 25 dispatches of Example 1 use SPIR-V that is already inside the gems.

What the finder does not see: a `GPU.fuse` reached through another name (`g = GPU; g.fuse { }`, `send(:fuse)`), and a block passed on as `&blk`. Such a block is simply not in the table and is compiled at run time.

### 2. Tracing it

**It can be traced at build time, by the gem's own Ruby.** Tracing does not need a GPU: `GPU.fuse` runs the block once on proxy objects, and `GPU::Fused.build(tree, signature)` prints the GLSL. Both are in `mrblib/gpu_kernel.rb`, which loads under CRuby with a few lines of stand-ins for what the gem defines in C. So the build step does not reimplement the tracer: it writes a small Ruby program that contains the block's source, and runs it.

What must be known, and how each route learns it:

| | Route 1 (Prism alone) | Route 2 (Prism and Spinel's types) |
|---|---|---|
| The block's source | from the syntax tree | the same |
| The arity | the block's parameters, or a literal `arity:` | the same |
| Locals the block reads | a local written once, as a number, is copied into the trace. Any other is refused | the same. Spinel's types say that a local is a Float, not which Float |
| Constants and top-level methods the block uses | copied into the trace | the same |
| An argument is a number or an array | only for a literal, or a local written once as a literal | **from the type** (`Float`, `Integer`, `GPU::SFloat`) wherever Spinel inferred one |
| An array's dtype | from where it is made, followed through locals written once: `GPU.fftfreq`, `GPU::SFloat.…`, then `reshape` and the like | from the type, when it is one of the dtype classes |
| An array's shape, and so the rank and which arguments are stretched | only from `reshape` with literal sizes | the same. **Spinel has no shapes** |

A kernel is compiled for a *signature* (`2:bb`: rank 2, both arguments stretched, all float32), not for shapes: the sizes travel as push constants. So "the shapes" are needed only to tell the rank and which arguments broadcast.

For Example 1 the source says everything: `f` comes from `GPU.fftfreq`, and both arguments are `f.reshape` with literal sizes. The build step applies the rules of `fuse_plan` in `src/gpu_kernel.c` and gets `2:bb`, exactly.

**When the source does not say everything, the build step compiles every signature the call could have.** In `route2/lowpass/bin/lowpass_mask.rb`, the call `scale.(mask, gain)` has a `gain` that comes from `ARGV`:

| | Candidates | Why |
|---|---|---|
| Route 1 | 19 | each argument may be an array (stretched or not), a Float or an Integer; ranks up to 2 |
| Route 2 | 3 (`0:es`, `1:bs`, `2:bs`) | Spinel says `gain` is a `Float` |

The call uses `0:es` at run time, which is among both. The candidates are bounded by `--max-rank` (2 by default) and `--dtypes` (float32 by default); `--signatures` states them outright.

**What the build step refuses** (`route1/samples/blocks.rb`): a block that reads a local written more than once or not as a number, an instance or global variable, or a method that is neither the kernel's vocabulary nor defined at the top level; and a `|*v|` block whose `arity:` is not a literal. It says why, and leaves the block to the run-time compile.

**When a call does not match what was compiled**, nothing wrong can run, because the table is keyed by the whole GLSL source: SPIR-V is only ever used for the exact shader it was compiled from. A miss falls back to the run-time compile when glslang is there. When it is not, the call raises (`route1/hook_test.rb` checks all three cases):

```
lowpass_file.rb:15:in compile_fused: this kernel must be compiled when the program runs, and the
GLSL compiler could not be run (/nonexistent/glslangValidator): install glslang (glslangValidator
on PATH), name the compiler with GLSLANG=, or compile the kernel when the program is built
(GPU.precompile)
sh: /nonexistent/glslangValidator: No such file or directory
 (GPU::CompileError)
```

**One trap: the tracer must print floats as the device does.** The key is text, and the text contains the block's numbers.

| `100.0 / 3` printed by | |
|---|---|
| CRuby 4.0.9, Spinel | `33.333333333333336` |
| mruby 3.4.0, mruby 4.0.0 | `33.3333333333333` |

A table traced by CRuby would miss for that block on mruby, silently, and fall back. Example 1's numbers (`0.01`, `1.0`, `0.0`) print the same everywhere, so it is not affected. The build step can trace with the target's own interpreter instead: `--tracer mruby=/path/to/mruby` for route 1 (the host mruby of the same build), `--tracer spinel` for route 2. Of the 16 kernels of the samples, 15 are the same text from CRuby, mruby 3.4.0 and mruby 4.0.0; the one with `100.0 / 3` differs.

### 3. Embedding it

**A table from the GLSL source to its SPIR-V.** The build step writes it in two forms.

For mruby it is Ruby, in a generated mrbgem that depends on this gem:

```ruby
GPU.precompile("#version 450\n\nlayout(local_size_x = 256) in;\n...",
  "\x03\x02\x23\x07\x00\x00\x01\x00...")
```

`conf.gem` in `build_config.rb` adds it, mrbc compiles it into the mruby binary, and it runs when the interpreter starts. The program itself does not change. The same file also works without rebuilding mruby: `mruby -r precompiled.rb program.rb`.

For Spinel it is C, written into the program's own package as `native/precompiled.c`: one `uint32_t` array for each kernel and a function `gpu_aot_find(glsl, &size)`. The package's C has a weak definition of that function that finds nothing, so a program without a table links too.

At run time the hook is where the GLSL is already at hand, in `GPU.fused_kernel`: the source is the key of the kernel cache there, and the table is asked before the compiler.

**The smallest change to the gem** is the one made here: the hook, `GPU.precompile`, and `GPU::Kernel.load_fused`, which is `compile_fused` without the glslang half.

Things the spike decided quickly, for #15 to decide properly:

- **The key.** The whole GLSL (735 bytes for Example 1) is safe and simple, and costs its own size in the binary. A hash of it would cost 8 bytes and a comparison of the text could go, at the price of trusting the hash.
- **Where the SPIR-V lives.** As a Ruby string it is a literal in the bytecode. As a C array that a generated gem registers, it would be in read-only memory with no Ruby object at all, and that is how the gems embed their own shaders. It needs a small public C header in this gem.
- **The key depends on the gem's version.** A change to the code generator changes the GLSL, and old tables then miss, safely. The table has to be made again when the gem is updated.

### 4. Evidence for route 1

`route1/run_example1.sh` runs `lowpass_file.rb` and `lowpass_loop.rb`, unchanged, with two mrubys: one without the table and with glslang, one with the table gem and with `GLSLANG=/nonexistent/glslangValidator` and `PATH=/nonexistent`.

On the Mac (Apple M6, MoltenVK), mruby 4.0.0 and 3.4.0 give the same lines:

```
== 1. The run-time compile (glslang: /opt/homebrew/bin/glslangValidator) ==
lowpass_file.rb ran glslang 1 time(s)
== 2. With the table, and no glslang: GLSLANG names a file that is not there, PATH is empty ==
lowpass_file.rb and lowpass_loop.rb ran
== 3. With the table, glslang is not called even when it is there ==
no call
== 4. The same results ==
file.png: identical, 69808 bytes, cksum 1139309741
loop.png: identical, 70038 bytes, cksum 1766029714
loop_out.f32: identical, 262144 bytes, cksum 1454684318
loop_frame.png: identical, 307768 bytes, cksum 4101914957
== 5. Without the table and without glslang: the error ==
(the message shown under question 2)
== 6. The first frame of lowpass_loop.rb, 20 runs each (ms, wall) ==
run-time compile: median 46.610 (min 46.045, max 54.586)
table:            median 10.118 (min 9.929, max 10.332)
ALL CHECKS PASSED
```

`file.png` is the `lowpass.png` of `lowpass_file.rb`; `loop_out.f32` is the result of the sixth frame of `lowpass_loop.rb` before the colormap, as float32.

On the Raspberry Pi 5:

The Pi has no Prism (its Ruby is 3.2.3), so the table gem was made on the Mac and sent to the Pi with the sources. The Pi built mruby 4.0.0 twice, without and with the gem (about 130 s each), and ran the same script, 10 runs (`tools/pi_run.sh`; V3D 7.1.10.2, Ubuntu, Linux 6.8.0-1068-raspi, glslang 15.1.0):

```
== 1. The run-time compile (glslang: /usr/bin/glslangValidator) ==
lowpass_file.rb ran glslang 1 time(s)
== 2. With the table, and no glslang: GLSLANG names a file that is not there, PATH is empty ==
lowpass_file.rb and lowpass_loop.rb ran
== 3. With the table, glslang is not called even when it is there ==
no call
== 4. The same results ==
file.png: identical, 69806 bytes, cksum 1623022707
loop.png: identical, 70038 bytes, cksum 1766029714
loop_out.f32: identical, 262144 bytes, cksum 1565320202
loop_frame.png: identical, 307768 bytes, cksum 4101914957
== 5. Without the table and without glslang: the error ==
(the message shown under question 2)
== 6. The first frame of lowpass_loop.rb, 10 runs each (ms, wall) ==
run-time compile: median 188.923 (min 187.698, max 197.285)
table:            median 35.727 (min 34.538, max 36.324)
ALL CHECKS PASSED
```

The table made on the Mac hit on the Pi: the GLSL that mruby prints on the Pi is, byte for byte, the GLSL that CRuby printed on the Mac. `file.png` and `loop_out.f32` differ from the Mac's (another GPU and driver), with the run-time compile as much as with the table; on each machine the two ways give identical files. On the Pi `test/kernel_test.rb` passes (313 of 313) and `route1/hook_test.rb` passes (6 of 6, without glslang).

### 5. Route 2

**Route 2 got further than the task expected: the Spinel binary runs the real `2:bb` kernel, with broadcasting, from SPIR-V linked into it.**

The prototype of 2026-12-12 had one-dimensional arrays and no call of a fused kernel. Three things were added to its package (`route2/spinel-gpu/`), all in the package, none in the gem:

- An array has a shape, and `reshape` gives the same buffer under another shape.
- `GPU::Fused#signature` and `#call`, which are C in the gem, are about 110 lines of Ruby here: the broadcast rule, the signature, the strides and the push constants.
- `GPU::Kernel.compile_fused` asks the linked-in table first.

The gem's `mrblib/gpu_kernel.rb` is used as it is on this branch, hook included.

`route2/lowpass/bin/lowpass_mask.rb` has Example 1's two lines about the kernel as they are in `lowpass.rb`:

```ruby
f   = GPU.fftfreq(256)
low = GPU.fuse { |x, y| where(x * x + y * y < 0.01, 1.0, 0.0) } # one kernel (*)
mask = low.(f.reshape(1, 256), f.reshape(256, 1))               # (*)
```

The build step (`route2/aot_build.rb`) runs `spinel --emit-types`, finds the blocks, traces them (by CRuby, or by a trace program that Spinel compiles), and writes `native/precompiled.c`; `spin build` links it. For `low` it makes the same GLSL and the same SPIR-V as route 1 (the same sha256 values).

`route2/run_lowpass.sh` on the Mac:

```
== 1. The Spinel binary, no glslang: GLSLANG names a file that is not there, PATH is empty ==
engine: spinel, device: Apple M6
kernels linked into this program: 4
low:   2:bb, from the build: true
scale: 0:es, from the build: true
mask: shape [256, 256], 2061 of 65536 frequencies kept
== 2. The same binary with the table switched off (GPU_AOT_IGNORE=1) and glslang ==
mask.f32: identical with and without the table
== 4. mruby and the real gems, with the run-time compile ==
mask: identical to mruby's, 262144 bytes, cksum 3076948004
== 5. The whole program, 20 runs each (seconds for all the runs) ==
run-time compile: real 1.82
table:            real 0.31
ALL CHECKS PASSED
```

2061 is the number Example 1's README gives for the mask. The whole program, which compiles two kernels, goes from 91 ms to 16 ms.

On the Raspberry Pi 5, built from `spin pack`'s C with `cc` and `make` alone:

```
lowpass_mask: built in 44 s, 3699024 bytes
== 1. The Spinel binary, no glslang: GLSLANG names a file that is not there, PATH is empty ==
engine: spinel, device: V3D 7.1.10.2
kernels linked into this program: 4
low:   2:bb, from the build: true
scale: 0:es, from the build: true
mask: shape [256, 256], 2061 of 65536 frequencies kept
== 2. The same binary with the table switched off (GPU_AOT_IGNORE=1) and glslang ==
mask.f32: identical with and without the table
== 4. mruby and the real gems, with the run-time compile ==
mask: identical to mruby's, 262144 bytes, cksum 3076948004
== 5. The whole program, 10 runs each (seconds for all the runs) ==
run-time compile: real 3.84
table:            real 0.68
ALL CHECKS PASSED
```

The Pi has no Spinel and no Prism, and glslang was out of reach in step 1; the whole program goes from 384 ms to 68 ms. The mask is the Mac's, bit for bit (the same cksum). One step was needed by hand: the Makefile of `spin pack` finds Spinel's own `mruby.h` before the package's stand-in, so the package's four C files were compiled with `cc -O2 -Inative/gpu -c` before `make` (it is in `tools/pi_run.sh`).

**Example 1 itself does not run as a Spinel binary.** The camera, the cast, the slice, `fft2`, `ifft2`, `real`, the colormap and the PNG are C in mruby-gpu-narray, -camera and -image that works on `mrb_value`, and the stand-in header does not carry that over. That is the work of mruby-gpu-narray#32 and mruby-gpu-runtime#26, and it is much larger than this spike.

**What Spinel gives that route 1 cannot:**

- **The kind of each argument, at build time.** `spinel --emit-types` gave `Float` for `gain` and `GPU::SFloat` for `f`, where Prism alone sees only names. That cut the candidates of one call from 19 to 3.
- **A build that already exists.** `spin build` compiles and links the table with the program, and `spin pack` carries it to the device as C. Route 1 needs a generated gem and a second mruby build.
- **Refusals at build time.** A program that calls a method that does not exist does not build.

**What it does not give:**

- **Shapes.** No type says rank 2 or "stretched". They come from the `reshape` literals, as in route 1, or from candidates.
- **The dtype after the first step.** `f` is `GPU::SFloat`, but `f.reshape(1, 256)` is `GPU::NArray`, and the result of a fused call is `untyped`: the result's class depends on the kernel, which is decided at run time. The build step follows `reshape` back to `f` itself.
- **Which fused object a call uses**, when it is passed around: the type is `GPU::Fused` for all of them.
- **Tracing.** Spinel compiles the block as code; the expression tree exists only when that code runs. So the block is traced by running a program at build time, as in route 1.

**What it costs:**

- Everything in "Example 1 itself does not run" above. Route 2 is only worth having once the gems run on Spinel at all.
- A second implementation of `Fused#call` in Ruby, to keep in step with the C.
- Spinel refuses a block inside a block that reads the outer block's argument, the form of `iterate(x, 20) { |g, i| (g + x / g) * 0.5 }`. This is still so at 4aba5e87, both for the program and for a Spinel trace of it. Example 1's block has no `iterate`.
- Spinel checks that every method the gem's Ruby calls exists. Adding `Kernel.load_fused` to the gem broke the Spinel build until the package had one too.
- Spinel moves daily, and building it needs a CRuby with Prism.

### 6. Costs of each route

**The build steps, and where their tools are needed.**

| | Route 1 | Route 2 |
|---|---|---|
| On the build machine | CRuby ≥ 3.3 (Prism), glslangValidator, this gem's checkout | the same, and `spinel` and `spin` |
| The steps | `aot_build.rb program.rb`, then build mruby with the generated gem (`AOT_GEM=`) | `aot_build.rb app/`, then `spin build`, or `spin pack` for a device |
| Time of the build step, Mac | 0.12 s | 0.5 s (1.8 s when Spinel traces) |
| On the device | mruby and its toolchain, as today. **No glslang, no Prism** | `cc` and `make` for a pack. **No glslang, no Spinel, no Ruby** |
| When the build machine is the device | not possible on the Pi as it is (Ruby 3.2.3) | not possible on the Pi without a Spinel built there |

Route 1 can also be done with no build of mruby at all: `mruby -r precompiled.rb program.rb`.

**The size of the program.** Example 1's kernel is 735 bytes of GLSL and 2,756 bytes of SPIR-V.

| The mruby binary (4.0.0) | Without the table | With the table | Difference |
|---|---|---|---|
| Raspberry Pi 5, ELF, `.rodata` | 306,416 | 309,936 | +3,520 bytes |
| Raspberry Pi 5, file after `strip` | 1,712,904 | 1,712,904 | 0 (sections are padded) |
| Mac, Mach-O, file | 1,806,728 | 1,807,608 | +880 bytes (16 KB pages) |
| The table as `.mrb` | | 3,594 bytes | |

So a kernel costs its SPIR-V, its GLSL (the key) and a few bytes: about 3.5 KB for Example 1's. A hash of the GLSL as the key would save the 735 bytes. The hook itself added 688 bytes to the Mac binary. The Spinel binary with four kernels grew from 1,484,704 to 1,501,168 bytes on the Mac.

**The start-up time saved.**

| First frame of `lowpass_loop.rb` (median) | Run-time compile | Table | Saved |
|---|---|---|---|
| Mac, Apple M6, mruby 4.0.0, 20 runs | 46.6 ms | 10.1 ms | 36.5 ms |
| Mac, mruby 3.4.0, 20 runs | 46.7 ms | 10.1 ms | 36.6 ms |
| Raspberry Pi 5, mruby 4.0.0, 10 runs | 188.9 ms | 35.7 ms | 153.2 ms |

One run of glslangValidator on this kernel takes 36 ms on the Mac and 152 ms on the Pi, so what is saved is the compiler's process, and nothing else changed. The saving is once for each kernel, in the first frame; later frames are the same (the kernel is cached either way).

**What a user of the gem has to do.** Route 1: run `aot_build.rb` on the program, and add one `conf.gem` line (or one `-r`). The program is not changed. When the build step reports candidates or a refusal, the user can leave it (the run-time compile still works where glslang is), state the signatures, or write the call so that the source tells (`reshape` with literal sizes). Route 2: run `aot_build.rb` on the application before `spin build`.

**What the gem then has to maintain.**

- The hook and `load_fused`: small, and tested by `hook_test.rb`.
- The build step: about 650 lines of Ruby. Its weak point is `exact_signature`, which repeats the rules of `fuse_plan` in C. They must not drift apart; a signature the build step gets wrong is a miss, not a wrong result.
- The promise that `mrblib/gpu_kernel.rb` loads under CRuby (today it does, with a few lines of stand-ins), or the rule that the trace runs under mruby.
- For route 2, in addition, the Spinel package.

### 7. Recommendation

**Continue with #15, by route 1.**

- It delivers what #15 asks for, on the interpreter the gems run on today, for the whole of Example 1.
- The change to the gem is small and does nothing unless a table is present.
- Route 2 cannot run Example 1 until the gems themselves run on Spinel, which is other issues' work. When they do, the build step and the table are the same: route 2's command line is 70 lines on top of the shared library, and the SPIR-V is identical.
- Spinel's types are a real gain for calls the source does not explain, but Example 1 does not need them, and they do not give shapes.

**What #15's work would be:**

1. **Settle the table's form**: the key (the GLSL or a hash of it), and SPIR-V as a C array registered by a generated gem instead of a Ruby string. Add the public C header that needs.
2. **Trace with the target's interpreter by default.** Use the host mruby of the same build, so that floats print as on the device, and make the build step part of the mruby build (a rake task in `mrbgem.rake` that takes the programs' paths), so the user does not run two commands.
3. **Cover the other kernels**: `GPU.kernel`, `map`, `map2`, `sum { }` and `dot` go through `GPU.kernel_for`, which has no hook yet. Their key is simpler (dtypes, no shapes). `dot` alone would make every program that uses it free of glslang.
4. **One source for the signature rules.** Expose `fuse_plan`'s rule so that the build step does not repeat it, or test the two against each other.
5. **Tests in CI.** The runners have Ruby 3.2 without Prism: install the `prism` gem there, build the table, and run `hook_test.rb` and Example 1 with glslang removed from `PATH`.
6. **A way to see misses**: a count, or a warning under an environment variable, for kernels that were compiled at run time although a table is present.
7. **Documentation**, and removing "glslangValidator must be on PATH at run time" from Example 1's README for builds with a table.

**The risks:**

- **Silent misses.** A miss is safe but invisible where glslang is installed, and an error only where it is not: a program can pass on the development machine and fail on the device. Items 2 and 6 are about this.
- **Programs the source does not explain.** Shapes that come from data cannot be known at build time. Candidates cover them up to a rank, at 1.5 to 3 KB for each candidate.
- **The build machine needs Prism**, so the Pi cannot build its own table with its own Ruby.
- **Drift** between the build step's rules and the C, and between CRuby and mruby when the trace runs under CRuby.

## Open questions

- Should the table be allowed to make glslang *unnecessary to install*, or also *forbidden to call*? A strict mode that raises on a miss, even where glslang is installed, would make the device's behaviour testable on the development machine.
- Is a generated gem the right vehicle for route 1, or should the table be a file that the program names itself?
- How far should the build step go in reading programs? Today it follows locals that are written once. Anything more is a type checker, which is what Spinel is.
- For route 2: the result of a fused call is `untyped` to Spinel. Would one array class with the dtype as a field, instead of a class for each dtype, type better? That is a question for mruby-gpu-narray#32.

## How to run it

Route 1, on the build machine:

```sh
ruby spike/aot/route1/aot_build.rb --out out /path/to/mruby-gpu-examples/example1/lowpass.rb
cd /path/to/mruby
MRUBY_CONFIG=/path/to/spike/aot/build_config.rb AOT_BUILD_DIR=$PWD/build-hook rake
MRUBY_CONFIG=/path/to/spike/aot/build_config.rb AOT_BUILD_DIR=$PWD/build-aot AOT_GEM=/path/to/out/mruby-gpu-kernel-precompiled rake
spike/aot/route1/run_example1.sh $PWD/build-hook/bin/mruby $PWD/build-aot/bin/mruby /path/to/mruby-gpu-examples/example1 run
```

Route 2, with Spinel 4aba5e87 (`git clone https://github.com/matz/spinel && make deps && make`) on `PATH`:

```sh
export CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib   # this Mac has no pkg-config
spike/aot/route2/setup.sh
ruby spike/aot/route2/aot_build.rb spike/aot/route2/lowpass
(cd spike/aot/route2/lowpass && spin build)
spike/aot/route2/run_lowpass.sh $PWD/spike/aot/route2/lowpass/build/bin/lowpass_mask /path/to/build-hook/bin/mruby run2
```

On a device without Prism and Spinel, after sending it this branch, the examples branch, the table gem, `precompiled.rb` and the `spin pack` of `route2/lowpass` (the script's header lists them):

```sh
sh mruby-gpu-kernel/spike/aot/tools/pi_run.sh 10 > logs/pi_run.log 2>&1
```

It needs about 340 MB. Afterwards `mruby/`, `build-hook/`, `build-aot/`, `lowpass_mask/` and the two `run-*/` directories can be deleted; `logs/` holds the results.

## Tests

- `test/kernel_test.rb`, 313 tests: all pass on this branch on the Mac (MoltenVK) with mruby 4.0.0 and 3.4.0, with and without the table gem in the build.
- `route1/hook_test.rb`, 6 checks, without glslang: all pass with mruby 4.0.0 and 3.4.0.
- `route1/run_example1.sh` and `route2/run_lowpass.sh`: pass, as shown above.
- On the Raspberry Pi 5 (mruby 4.0.0, V3D): `test/kernel_test.rb` 313 of 313, `route1/hook_test.rb` 6 of 6, and both scripts pass.
- CI (mruby 3.4.0 and 4.0.0, x86-64 and arm64, lavapipe) runs `test/kernel_test.rb` on this branch.

The gems were at mruby-gpu-runtime 22a0055, mruby-gpu-narray f23a588, mruby-gpu-camera 96c0e49 and mruby-gpu-image 6539cbe; Example 1 at mruby-gpu-examples 159dc3a; glslang 16.6.0 on the Mac and 15.1.0 on the Pi; Spinel 2026.11.29+5712 (4aba5e87).

## Slow, or broken for a reason that was not expected

- **CRuby and mruby print the same Float differently** (`33.333333333333336` and `33.3333333333333`), so a table keyed by text and traced by CRuby misses on mruby for some blocks. Both give the same float32 in the shader, and so the same SPIR-V.
- **`puts` does not add a newline to a string that ends with one.** The trace protocol counted one that was not there, and it showed only with a second kernel.
- **macOS binaries hide small size changes.** The mruby binary grew by 880 bytes on disk for 3.5 KB of table, and not at all after `strip`, because segments are padded to 16 KB pages.
- **Spinel's package cache is keyed by name and version**, under `~/.cache/spin`. This spike's package was first `gpu 0.0.1`, as the prototype's is, and shared its cache entry. It is `0.0.2` now, and the spike's builds used `XDG_CACHE_HOME` inside the worktree.
- **Adding a method to the gem can break the Spinel build**: Spinel refuses a program that calls a method no class defines, even on a path that never runs.
- **An empty environment variable is not an unset one.** The Pi script passed `AOT_GEM=` for the build without a table; `ENV['AOT_GEM']` was `""`, which is true in Ruby, and `File.expand_path("")` is the current directory, so mruby looked for a gem in its own checkout. The first Pi run stopped there.
- **A wait that looks for a process by name can find itself.** `pgrep -f pi_run.sh` over ssh matched the waiting command's own line, so the wait could not end. It waits on the pid now.
- **`time` in a `sh` script is not the shell's.** In dash it is `/usr/bin/time`, which cannot run a shell function and printed `real 0.00`. The Mac's `sh` hid this.
- **Adding 3.5 KB made `.text` 8 KB smaller on the Pi.** The build without the table had two veneers of the linker's workaround for Cortex-A53 erratum 843419, each padded to 4 KB; the build with it needed none. The honest number is `.rodata`.
- **The packed Spinel program carries the build machine's paths**: its error messages on the Pi name `/Users/…/gpu.rb`.
- **Spinel compiled today's `mrblib/gpu_kernel.rb` unchanged**, 1,200 lines, including the hook. That was not expected to be so easy.
