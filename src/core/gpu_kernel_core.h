/* gpu_kernel_core.h -- the core of mruby-gpu-kernel: kernels traced from
 * Ruby blocks, compiled and dispatched on the runtime's core, in plain C.
 *
 * Both forms of the gem are built on it (the runtime's docs/spinel.md,
 * section 6): the binding for mruby (src/gpu_kernel.c) and the binding for
 * Spinel. The tracer and the code generator are Ruby (mrblib/gpu_kernel.rb),
 * which both forms share; what is here is what happens to the GLSL they
 * print, and to the arrays a kernel is called with. The core includes no
 * mruby header and no Spinel header, and it never raises. It follows the
 * conventions of the runtime's gpu_core.h:
 *
 *  - A function that makes something returns it, or NULL. A function that
 *    does something else returns 0, or -1. The reason for a failure is in
 *    the runtime's last-error record (gpu_core_last_error_kind(),
 *    _message()), and the binding raises what it stands for. The messages
 *    are the ones mruby-gpu-kernel has always raised.
 *  - Arguments and results are integers, doubles, C strings, plain pointers
 *    and handles, so that Spinel's ffi_func can call every function here.
 *    A number that comes from Ruby and that the core checks is an int64_t,
 *    so that it reaches the check whole.
 *  - An array is a gpu_core_buffer of the runtime's core. A kernel is a
 *    gpu_kernel handle, which the binding keeps in its GPU::Kernel object
 *    and gives back with gpu_kn_release().
 *  - A function that makes a buffer may start a collection (the runtime's
 *    collect hook) before it returns. Whatever the caller passes in must
 *    stay reachable until the call returns: an object that holds an array
 *    or a kernel is kept in a local variable, in `self` or in an argument.
 *  - Everything runs on one thread.
 *
 * What a binding does on its own: the classes, reading Ruby's arguments
 * (an Integer from a Float, the class of an argument, the messages that
 * name it), choosing the class of a result from its dtype, and calling the
 * Ruby methods that run between two core calls (GPU::Kernel#variant,
 * GPU::Fused#specialize).
 *
 * This file includes "gpu_core.h", a copy of the runtime's src/core/gpu_core.h
 * kept next to it, because spin gives a package's C no path to another
 * package's headers. CI fails when the copy differs from the runtime's, and
 * gpu_kn_check_core() fails when the runtime it runs with has another API.
 */
#ifndef GPU_KERNEL_CORE_H
#define GPU_KERNEL_CORE_H

#include <stddef.h>
#include <stdint.h>
#include "gpu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- API version ----
 *
 * The version of this header. The rules are those of GPU_CORE_API_VERSION. */
#define GPU_KN_API_VERSION_MAJOR 0
#define GPU_KN_API_VERSION_MINOR 3   /* 0.3: gpu_kn_aot_only()
                                      * 0.2: gpu_kn_set_ndim(), gpu_kn_ndim() */
#define GPU_KN_API_VERSION ((GPU_KN_API_VERSION_MAJOR << 16) | GPU_KN_API_VERSION_MINOR)

long gpu_kn_api_version(void);

/* Check that the runtime's core is the API version of the copy of gpu_core.h
 * that this core was compiled with: the same major number, and while it is
 * 0 the same minor number. 0, or -1 (GPU_CORE_RUNTIME) with a message that
 * names both versions. Needs no device. A binding calls it once, when it
 * loads. */
long gpu_kn_check_core(void);

/* ---- Kernels ---- */

typedef struct gpu_kernel gpu_kernel;

/* Query the device's storage-buffer limit per shader stage (starts the
 * device if needed). Returns -1 on failure. */
int64_t gpu_kn_max_storage_buffers(void);

/* How a reduction combines its partials: GPU::Kernel::REDUCE's codes. */
enum { GPU_KN_REDUCE_NONE = 0, GPU_KN_REDUCE_SUM, GPU_KN_REDUCE_MIN, GPU_KN_REDUCE_MAX };

/* Kernel dtype codes: 0..3 match gpu_core_dtype (FLOAT32, UINT8, UINT16,
 * INT32), and 4 is complex float32 (GPU::SComplex: a float32 buffer of
 * shape S + [2] tagged with GPU_KN_TAG_COMPLEX, matching mruby-gpu-narray's
 * GPU_NA_TAG_COMPLEX). */
#define GPU_KN_DTYPE_COMPLEX64 4
#define GPU_KN_DTYPE_COUNT     5
#define GPU_KN_TAG_COMPLEX     1u

/* Effective kernel dtype of a buffer: GPU_KN_DTYPE_COMPLEX64 when the buffer
 * carries GPU_KN_TAG_COMPLEX, else gpu_core_buffer_dtype(buf). */
long gpu_kn_buffer_dtype(const gpu_core_buffer *buf);

/* GLSL source of `glsl_size` bytes -> a kernel of GPU.kernel, map, map2,
 * sum and dot: `inputs` arrays (1 or 2) and one result, the result array or
 * the partials of a reduction (`reduce`, GPU_KN_REDUCE_ ...). `in_dtypes`
 * holds the dtypes the GLSL reads its inputs as, the first in bits 0-1 and
 * the second in bits 2-3; `out_dtype` is the dtype it writes; `shape` is not
 * 0 when the block reads index(d), and the push constants then carry the
 * shape.
 *
 * The SPIR-V comes from the table of kernels compiled when the program was
 * built (gpu_kernel_aot.h) when the source is in it. Otherwise
 * glslangValidator compiles it now, unless the table's mode is strict
 * (gpu_kn_aot_mode) or this core has no run-time compile (gpu_kn_aot_only).
 * Starts the device.
 *
 * NULL on failure: GPU_CORE_ARGUMENT for codes that are wrong, the
 * device's kind when it cannot start, GPU_CORE_COMPILE for GLSL that does
 * not compile or is not compiled now (gpu_kn_compile_message() then has the
 * whole message), and the kind of the pipeline's failure otherwise. */
gpu_kernel *gpu_kn_compile(const char *glsl, size_t glsl_size, int64_t inputs, int64_t reduce,
                           int64_t in_dtypes, int64_t out_dtype, int64_t shape);

/* The same for a kernel of GPU.fuse: `arrays` arrays (1 to
 * GPU_KN_FUSE_MAX_ARGS) and `words` 32-bit words of push constants (1 to
 * GPU_KN_FUSE_MAX_WORDS), as GPU::Fused.layout_for says. */
gpu_kernel *gpu_kn_compile_fused(const char *glsl, size_t glsl_size, int64_t arrays,
                                 int64_t words, int64_t out_dtype);

/* Hand-written GLSL compute shader -> a raw kernel of `buffers` storage
 * buffers at set 0, bindings 0 .. buffers - 1, and `push_constant_size`
 * bytes of push constants (0, or a multiple of 4 up to the device limit).
 * For trusted code only: the driver compiles and executes arbitrary shader
 * code, and glslangValidator compiles untrusted GLSL.
 *
 * Uses the AOT table when the exact GLSL is in it; otherwise
 * glslangValidator compiles it now, unless GPU_KERNEL_AOT=strict or this core
 * has no run-time compile (gpu_kn_aot_only). Starts the device.
 *
 * NULL on failure: GPU_CORE_ARGUMENT for counts/sizes that are out of range
 * or not aligned, the device's kind when it cannot start, GPU_CORE_COMPILE
 * for GLSL that does not compile or is not compiled now
 * (gpu_kn_compile_message() then has the whole message), and the kind of the
 * pipeline's failure otherwise. */
gpu_kernel *gpu_kn_compile_raw(const char *glsl, size_t glsl_size, int64_t buffers,
                               int64_t push_constant_size);

/* Stage input and output dtypes for gpu_kn_compile_ex() /
 * gpu_kn_compile_fused_ex(). Plain C lists so Spinel's FFI can specify any
 * number of inputs and outputs without passing pointer arrays. Lists grow as
 * needed and are cleared at the start of compile (and by reset). */
void gpu_kn_dtypes_reset(void);
long gpu_kn_dtypes_add_in(int64_t dtype);
long gpu_kn_dtypes_add_out(int64_t dtype);

/* Compile a kernel with the staged input and output dtypes (at least 1 input,
 * at least 1 output, exactly 1 output for reductions, and
 * inputs + outputs <= gpu_core_max_storage_buffers()). Clears the staged
 * lists first, whether compilation succeeds or not. */
gpu_kernel *gpu_kn_compile_ex(const char *glsl, size_t glsl_size, int64_t reduce, int64_t shape);

/* Axis-reduction variant of gpu_kn_compile_ex(): compiles a kernel that
 * reduces along `axis` (negative counts from the last dimension) into a
 * float32 output array missing that dimension (or a scalar Float for 1-D).
 * Push constants carry (m, len, inner), plus the 6 shape words when `shape`
 * is non-zero. Requires `reduce` in GPU_KN_REDUCE_SUM..GPU_KN_REDUCE_MAX and
 * exactly one FLOAT32 output dtype staged. Clears the staged lists first. */
gpu_kernel *gpu_kn_compile_axis_ex(const char *glsl, size_t glsl_size, int64_t reduce,
                                   int64_t axis, int64_t shape);

/* The same for a kernel of GPU.fuse: `arrays` arrays (1 to
 * GPU_KN_FUSE_MAX_ARGS), `words` 32-bit words of push constants (1 to
 * GPU_KN_FUSE_MAX_WORDS), and the output dtypes staged with
 * gpu_kn_dtypes_add_out() (at least 1, and arrays + outputs <= device limit).
 * Clears the staged lists first. */
gpu_kernel *gpu_kn_compile_fused_ex(const char *glsl, size_t glsl_size, int64_t arrays,
                                    int64_t words);

/* The whole message of the last failure of gpu_kn_compile(),
 * gpu_kn_compile_ex(), gpu_kn_compile_axis_ex(), gpu_kn_compile_fused(),
 * gpu_kn_compile_fused_ex(), or gpu_kn_compile_raw(), "" before there was one.
 * The last-error record holds its first GPU_CORE_MESSAGE_SIZE - 1 bytes, and
 * glslangValidator's output, which the message carries, can be longer: a
 * binding raises GPU::CompileError with this text when the record's is cut. */
const char *gpu_kn_compile_message(void);

/* Give a kernel back. Never fails and never waits: the runtime keeps its
 * pipeline until the dispatches that are only recorded have run. NULL is
 * ignored. */
void gpu_kn_release(gpu_kernel *k);

/* What a kernel was compiled with. */
long gpu_kn_inputs(const gpu_kernel *k);        /* input arrays (or buffer count for GPU::RawKernel) */
long gpu_kn_outputs(const gpu_kernel *k);       /* output arrays (1 for reduce, 0 for GPU::RawKernel) */
long gpu_kn_reduce(const gpu_kernel *k);        /* a GPU_KN_REDUCE_ code */
long gpu_kn_has_axis(const gpu_kernel *k);      /* 1 for an axis reduction */
int64_t gpu_kn_axis(const gpu_kernel *k);       /* axis when gpu_kn_has_axis(k) is 1, else 0 */
long gpu_kn_ndim(const gpu_kernel *k);          /* gpu_kn_set_ndim()'s, 0 for any */
long gpu_kn_fused(const gpu_kernel *k);         /* 1 for a kernel of GPU.fuse */
long gpu_kn_raw(const gpu_kernel *k);           /* 1 for a kernel of GPU::RawKernel */
long gpu_kn_in_dtype(const gpu_kernel *k, long i);   /* input i (not for GPU.fuse / GPU::RawKernel) */
long gpu_kn_out_dtype(const gpu_kernel *k);     /* output 0 */
long gpu_kn_out_dtype_at(const gpu_kernel *k, long i); /* output i (not for GPU::RawKernel) */
long gpu_kn_words(const gpu_kernel *k);         /* 32-bit words of push constants */
long gpu_kn_push_constant_size(const gpu_kernel *k); /* bytes of push constants */
long gpu_kn_precompiled(const gpu_kernel *k);   /* 1 when its SPIR-V came from the table */

/* The dimensions of the arrays that a kernel of GPU.kernel, map, map2 or sum
 * takes: 1 to GPU_CORE_MAX_DIMS, or 0 for any, which is what a new kernel
 * has. A block that reads neighbours (x.at(-1, 0), x[row - 1, col]) names
 * them by one offset for each dimension, and its shader finds them in arrays
 * of that many dimensions only, so the binding sets the number once the
 * kernel is compiled. gpu_kn_check_arrays() and gpu_kn_call_check_arrays()
 * then fail with GPU_CORE_SHAPE for other arrays. A kernel of GPU.fuse has
 * its rank in the signature. GPU_CORE_ARGUMENT for a number out of range or
 * a kernel that takes none. 0 or -1. */
long gpu_kn_set_ndim(gpu_kernel *k, int64_t ndim);

/* ---- GPU::Kernel#call ----
 *
 * One or two arrays, of one shape, which the kernel reads as the dtypes it
 * was compiled for. A binding makes the calls in this order, and between
 * the second and the last it asks GPU::Kernel#variant for a kernel of the
 * arrays' dtypes when the second says so. `b` is NULL for a kernel of one
 * input. */

/* `argc` arrays for this kernel: GPU_CORE_TYPE for a kernel of GPU.fuse,
 * GPU_CORE_ARGUMENT for another count than its inputs. 0 or -1. */
long gpu_kn_check_call(const gpu_kernel *k, int64_t argc);

/* GPU_CORE_SHAPE when two arrays have two shapes (GPU.fuse broadcasts;
 * this does not), or not the kernel's number of dimensions
 * (gpu_kn_set_ndim()). Then 0 when the kernel reads the arrays as their dtypes,
 * and 1 when the binding needs a variant for them, of the dtypes
 * gpu_core_buffer_dtype() gives. -1 on failure. */
long gpu_kn_check_arrays(const gpu_kernel *k, const gpu_core_buffer *a, const gpu_core_buffer *b);

/* The variant that GPU::Kernel#variant returned fits arrays that `inputs`
 * arrays a and b: GPU_CORE_RUNTIME when it does not. 0 or -1. */
long gpu_kn_check_variant(const gpu_kernel *k, int64_t inputs, const gpu_core_buffer *a,
                          const gpu_core_buffer *b);

/* Dispatch an element-wise kernel: a new array of a's shape and the
 * kernel's dtype, which the caller owns, or NULL. GPU_CORE_SHAPE for an
 * array that holds fewer bytes than the kernel reads. */
gpu_core_buffer *gpu_kn_call(gpu_kernel *k, gpu_core_buffer *a, gpu_core_buffer *b);

/* Dispatch a reduction, and combine its float32 partials in double
 * precision on the host into *out. 0.0 for the sum of no elements, and
 * GPU_CORE_ARGUMENT for the min or max of none. Waits for the dispatch. The
 * partials are a buffer of the core's, given back before this returns.
 * 0 or -1. */
long gpu_kn_call_reduce(gpu_kernel *k, gpu_core_buffer *a, gpu_core_buffer *b, double *out);

/* ---- Arbitrary inputs and outputs for GPU::Kernel#call ----
 *
 * Like GPU.fuse and GPU::RawKernel, input buffers are staged one at a time so
 * FFI bindings pass no pointer arrays. Call gpu_kn_call_args_reset() and
 * gpu_kn_call_args_add() for each input, check with gpu_kn_call_check_arrays()
 * (and gpu_kn_call_check_variant() after invoking GPU::Kernel#variant, which
 * may run Ruby so the binding re-stages inputs first), then dispatch with
 * gpu_kn_call_ex() or gpu_kn_call_reduce_ex(). Output buffers created by
 * gpu_kn_call_ex() or gpu_kn_fuse_call_ex() are retrieved once each via
 * gpu_kn_take_output(i), transferring ownership to the caller. */
void gpu_kn_call_args_reset(void);
long gpu_kn_call_args_add(gpu_core_buffer *buf);
long gpu_kn_call_check_arrays(const gpu_kernel *k);
/* Validate k's axis against the first staged input buffer's rank (call after
 * gpu_kn_call_check_arrays()). Returns 0 for an array output, 1 when ndim == 1
 * and axis is 0 or -1 (caller returns a scalar Float), or -1 on error
 * (GPU_CORE_INDEX for out-of-bounds axis, GPU_CORE_ARGUMENT for bad args). */
long gpu_kn_call_check_axis(const gpu_kernel *k);
long gpu_kn_call_check_variant(const gpu_kernel *k, int64_t inputs, int64_t outputs);
long gpu_kn_call_ex(gpu_kernel *k);
long gpu_kn_call_reduce_ex(gpu_kernel *k, double *out);
gpu_core_buffer *gpu_kn_take_output(long i);
void gpu_kn_outputs_reset(void);

/* ---- GPU.fuse ----
 *
 * A GPU::Fused call takes any number of arrays and numbers, broadcast by
 * NumPy's rules. Its arguments go into a list, one call each, because the
 * FFI passes no list of pointers. The plan made from the list (the
 * signature, the result's shape and the push constants) is the core's until
 * the next list, or the call. src/core/gpu_kernel_fuse.h describes the rule.
 *
 * A binding makes the calls in this order: the arity, the list, the plan,
 * the device, and then, with the kernel for the plan's signature, the call.
 * Finding that kernel can run Ruby: GPU::Fused#specialize, and the default
 * of the Hash in @kernels, which a subclass may give one. That Ruby can make
 * a list and a plan of its own (it can call another GPU::Fused), so the
 * binding makes the list and the plan again after the lookup, whatever it
 * ran, and checks that the signature is the same. A plan serves one call:
 * gpu_kn_fuse_call() empties the list. */

#define GPU_KN_FUSE_MAX_ARGS 16
#define GPU_KN_FUSE_MAX_DIMS 4   /* GPU_CORE_MAX_DIMS */
#define GPU_KN_FUSE_MAX_WORDS (GPU_KN_FUSE_MAX_DIMS + GPU_KN_FUSE_MAX_ARGS * GPU_KN_FUSE_MAX_DIMS)

/* A call with `argc` arguments of an expression whose block has `arity`
 * parameters: GPU_CORE_ARGUMENT for an arity past GPU_KN_FUSE_MAX_ARGS, or
 * another count. 0 or -1. */
long gpu_kn_fuse_check_arity(int64_t arity, int64_t argc);

/* Empty the list. */
void gpu_kn_args_reset(void);

/* Add an argument to the list: an array (its buffer is used by the
 * dispatch, so it stays reachable until gpu_kn_fuse_call() returns), an
 * Integer, a Float (as the float32 the shader gets), or for
 * GPU::Fused#signature_for an array described by its dtype and its `ndim`
 * extents d0, d1, ... (outermost first; an extent past `ndim` is ignored),
 * which has no buffer and cannot be dispatched. GPU_CORE_ARGUMENT when the
 * list holds GPU_KN_FUSE_MAX_ARGS, or for a description that is no array:
 * the binding checks what it is given first, with messages that name it.
 * 0 or -1. */
long gpu_kn_args_add_array(gpu_core_buffer *buf);
long gpu_kn_args_add_int(int64_t value);
long gpu_kn_args_add_float(double value);
long gpu_kn_args_add_shape(int64_t dtype, int64_t ndim, int64_t d0, int64_t d1, int64_t d2,
                           int64_t d3);

/* The plan of a call with the arguments in the list. `coords` is not 0 when
 * the block reads index(d). GPU_CORE_ARGUMENT for numbers alone or a result
 * of more than 2**32 - 1 elements, GPU_CORE_SHAPE for shapes that do not
 * broadcast, GPU_CORE_RANGE for an Integer outside int32. Does not start
 * the device. 0 or -1. */
long gpu_kn_fuse_plan(long coords);

/* The last plan's signature ("2:bb"), "" before there is one. */
const char *gpu_kn_fuse_signature(void);

/* Start the device, and check that it binds the last plan's arrays and the
 * result(s) in one shader, and holds its push constants: GPU_CORE_ARGUMENT
 * when not. 0 or -1. */
long gpu_kn_fuse_check_device(void);
long gpu_kn_fuse_check_device_ex(int64_t outputs);

/* Dispatch `k`, the kernel of the last plan's signature: a new array of the
 * broadcast shape and the kernel's dtype, which the caller owns, or NULL.
 * GPU_CORE_RUNTIME for a kernel that does not fit the plan. The arrays of
 * the list are the plan's. The call takes the plan and empties the list
 * first, whether it then succeeds or not: a call without a new list and a
 * new plan fails with GPU_CORE_ARGUMENT ("no plan"), and a collection that
 * the call starts (it makes the result) can make plans of its own. */
gpu_core_buffer *gpu_kn_fuse_call(gpu_kernel *k);

/* Multi-output counterpart to gpu_kn_fuse_call(): creates k->outputs new
 * arrays of the broadcast shape, retrievable via gpu_kn_take_output(i).
 * Takes the plan and empties the arg list first. Returns k->outputs (>= 1),
 * or -1 on failure. */
long gpu_kn_fuse_call_ex(gpu_kernel *k);

/* ---- Float literals ----
 *
 * The literal for a Ruby Float in GLSL. Both forms print it here, so the
 * text is the same in both, while Float#to_s differs between them (mruby
 * prints 100.0 / 3 as 33.3333333333333, CRuby and Spinel as
 * 33.333333333333336), and between versions of mruby (4.0.0 prints Math::E
 * as 2.71828182845905, 3.4.0 as 2.71828182845904). The text is part of the
 * GLSL, which the table and the cache of GPU.fuse's kernels are keyed by,
 * and of Expr#key, which the cache of GPU.kernel's kernels is keyed by.
 *
 * The text depends only on the float32 nearest to the Float, which is what
 * a shader computes with, and what an SFloat array stores for the Float (a
 * value halfway between two float32 values goes to the even one). So one
 * float32 has one text, and two Floats with the same float32 give the same
 * GLSL and the same cached kernel:
 *
 *   - a float32 that is a whole number below 1e15 is printed whole, all its
 *     digits, as mruby prints such a Float ("2.0", "255.0", "4294967296.0",
 *     and "16777216.0" for 16777217.0, whose float32 it is);
 *   - any other float32 is the shortest decimal that reads back as it both
 *     when it is read straight into a float32 and when it is read into a
 *     double that is then rounded, as glslang reads it ("0.01", "33.333332"),
 *     in the notation of Float#to_s: fixed from 1e-4 to 1e15, and "1.0e-05"
 *     outside;
 *   - NaN, and a Float whose float32 is infinite, have no literal in GLSL:
 *     uintBitsToFloat(0x7FC00000u), (0x7F800000u) or (0xFF800000u).
 *
 * Writes at most GPU_KN_FLOAT_LITERAL_SIZE bytes into `out`, ending with a
 * NUL, and returns the length. Never fails. */
#define GPU_KN_FLOAT_LITERAL_SIZE 32

long gpu_kn_float_literal(double value, char *out);

/* The same, in a buffer of the core's that the next call overwrites, for a
 * binding that reads a C string (Spinel's :str). */
const char *gpu_kn_float_text(double value);

/* ---- The table of kernels compiled when the program was built ----
 *
 * gpu_kernel_aot.h has the table and its rules. These are for a binding,
 * which cannot read the table's variables. */

/* How many kernels the table holds: 0 in a program built without one. */
int64_t gpu_kn_aot_count(void);

/* 1 when the table holds this GLSL, whatever the mode is, else 0. */
long gpu_kn_aot_has(const char *glsl, size_t glsl_size);

/* Kernels made from the table, and kernels that were not, since the program
 * started: glslangValidator was asked for those, or they were refused (the
 * strict mode, or gpu_kn_aot_only()). */
int64_t gpu_kn_aot_hits(void);
int64_t gpu_kn_aot_misses(void);

/* 1 when this core was compiled with GPU_KERNEL_AOT_ONLY=1, else 0.
 *
 * Such a core has no run-time compile, and refers to nothing that starts a
 * process (posix_spawnp, waitpid, pipe, environ): iOS and other sandboxes do
 * not let a program do that. A kernel comes from the table or not at all. One
 * that does not fails with GPU_CORE_COMPILE, in every mode, and is counted as
 * a miss; the message says that this build has no run-time compile, and what
 * to do. The modes otherwise mean what gpu_kernel_aot.h says. */
long gpu_kn_aot_only(void);

/* The mode (GPU_KERNEL_AOT_AUTO ...), and its name: "auto", "warn",
 * "strict" or "off". */
long        gpu_kn_aot_mode(void);
const char *gpu_kn_aot_mode_name(long mode);

/* Set the mode by its name. 0, or -1 for a name that is no mode; the mode
 * then stays, and nothing is recorded: the binding's message names the
 * Ruby value it was given. */
long gpu_kn_aot_set_mode(const char *name);

/* The value of GPU_KERNEL_AOT when it is set and names no mode, for the
 * warning a binding prints when it loads; NULL otherwise. */
const char *gpu_kn_aot_bad_setting(void);

/* ---- Raw GLSL kernels ----
 *
 * Hand-written GLSL compute shaders dispatched with explicit storage buffers
 * and workgroup counts. For trusted code only. Like GPU.fuse, the buffers of
 * a call go into a list, one call each, so that Spinel's ffi_func can call
 * every function here. The list grows as needed up to the device's storage
 * buffer limit, and gpu_kn_raw_call() takes and empties it first, whether it
 * then succeeds or not. */

/* Empty the buffer list for gpu_kn_raw_call(). */
void gpu_kn_raw_args_reset(void);

/* Add a storage buffer to the list for the next gpu_kn_raw_call(). The caller
 * keeps the buffer reachable until gpu_kn_raw_call() returns. 0 or -1. */
long gpu_kn_raw_args_add_buffer(gpu_core_buffer *buf);

/* Check that `k` is a raw kernel and `argc` matches its buffer count.
 * 0 or -1 (GPU_CORE_ARGUMENT or GPU_CORE_TYPE). */
long gpu_kn_raw_check_call(const gpu_kernel *k, int64_t argc);

/* Dispatch raw kernel `k` with the buffers in the list, (gx, gy, gz)
 * workgroups, and optional `push_data` of `push_size` bytes. Takes and
 * empties the list first, whether it succeeds or not. `push_size` must match
 * the kernel's declared push_constant_size (0 with NULL allowed when none).
 * Workgroup counts must be in 0 .. UINT32_MAX, with gx <= max_workgroups; if
 * any count is 0, validation runs and nothing is dispatched. 0 or -1. */
long gpu_kn_raw_call(gpu_kernel *k, int64_t gx, int64_t gy, int64_t gz,
                     const void *push_data, size_t push_size);

#ifdef __cplusplus
}
#endif

#endif
