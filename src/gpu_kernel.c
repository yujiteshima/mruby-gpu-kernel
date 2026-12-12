/* gpu_kernel.c -- kernels compiled at run time (GPU::Kernel).
 *
 * The Ruby side (mrblib/gpu_kernel.rb) traces a block into GLSL source. This
 * file takes that source, runs it through glslangValidator, builds a compute
 * pipeline from the SPIR-V, and dispatches it.
 *
 * Everything on the GPU goes through mruby-gpu-runtime's C API
 * (gpu_runtime.h): the pipeline is created from the SPIR-V by the runtime, the
 * arrays that Ruby passes in are read as its buffers, and the result is a
 * buffer it creates. A kernel is one or two input buffers plus one output
 * buffer (the result array, or the per-workgroup partials of a reduction), so
 * its layout is two or three storage buffers and four bytes of push constants.
 * This file does not call Vulkan itself.
 *
 * GPU.fuse (GPU::Fused, the second half of this file) is the same thing for
 * whole arrays: any number of input arrays and scalars, broadcast by NumPy's
 * rules. Its layout is one storage buffer for each array plus the result, and
 * its push constants carry the element count, the result's shape, the strides
 * of each array that is broadcast, and the scalars.
 *
 * Dispatch goes through gpu_rt_dispatch(), so a traced kernel joins the same
 * deferred batch as mruby-gpu-narray's built-in operators: nothing is
 * submitted until a result is read.
 *
 * We shell out to glslangValidator rather than linking glslang, so the link
 * dependency stays libvulkan only -- and the compiler is already required to
 * build mruby-gpu-narray's own shaders.
 *
 * A kernel whose GLSL is in the table of kernels that were compiled when the
 * program was built (include/gpu_kernel_aot.h) is not compiled here: its
 * pipeline is made from the table's SPIR-V, and glslangValidator is not run.
 *
 * This file is the binding for mruby: arguments, exceptions, classes. What
 * needs no mruby is in gpu_kernel_aot.c (the table) and gpu_kernel_fuse.c
 * (the signature of a GPU.fuse call).
 */
#include <gpu_kernel_aot.h>
#include <gpu_runtime.h>
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/error.h>
#include <mruby/hash.h>
#include <mruby/string.h>
#include <mruby/array.h>
#include <mruby/variable.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "gpu_kernel_fuse.h"

/* Matches GPU::Kernel::REDUCE in mrblib/gpu_kernel.rb. */
enum { REDUCE_NONE = 0, REDUCE_SUM = 1, REDUCE_MIN = 2, REDUCE_MAX = 3 };

typedef struct {
  gpu_rt_pipeline *pipeline;
  int inputs;   /* input arrays: 1 or 2, or any number for a fused kernel */
  int reduce;   /* REDUCE_NONE for element-wise, else how partials combine */
  int words;    /* 32-bit words of push constants: 1, 7 with the shape, or what GPU.fuse needs */
  int fused;    /* compiled for GPU.fuse: run by GPU::Fused#call, not Kernel#call */
  gpu_rt_dtype in_dtype[2];   /* what the shader reads its inputs as (not for a fused kernel) */
  gpu_rt_dtype out_dtype;     /* what it writes */
  int shape;    /* the block reads index(d): the push constants carry the shape */
  int precompiled;   /* its SPIR-V came from the table, not from glslangValidator */
} GpuKernel;

/* Push constants of a kernel whose block reads index(d): n, then s0, s1, e1,
 * s2, e2, e3 (GPU::Kernel.coordinates in mrblib/gpu_kernel.rb). */
#define KERNEL_SHAPE_WORDS 7

/* The class mruby-gpu-narray has for a dtype. Looked up, not kept: the
 * classes are that gem's. */
static struct RClass *dtype_class(mrb_state *mrb, gpu_rt_dtype dtype) {
  static const char *const names[GPU_RT_DTYPE_COUNT] = { "SFloat", "UInt8", "UInt16", "Int32" };
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), names[dtype]);
}

/* UInt8 and UInt16 are packed into 32-bit words, and one thread writes one
 * whole word: this many elements. */
static uint32_t elements_per_thread(gpu_rt_dtype dtype) {
  return dtype == GPU_RT_DTYPE_UINT8 ? 4 : dtype == GPU_RT_DTYPE_UINT16 ? 2 : 1;
}

static void kernel_free(mrb_state *mrb, void *p) {
  GpuKernel *k = (GpuKernel *)p;
  if (!k) return;
  /* Safe from the GC: the runtime keeps the pipeline until the dispatches
   * that are still only recorded have run. */
  gpu_rt_pipeline_release(mrb, k->pipeline);
  mrb_free(mrb, k);
}

static const struct mrb_data_type gpu_kernel_type = {
  "GPU::Kernel", kernel_free
};

/* ---- file helpers ---- */

static uint8_t *read_file(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (len < 0) { fclose(f); return NULL; }
  uint8_t *buf = (uint8_t *)malloc((size_t)len + 1);
  if (buf) {
    size_t got = fread(buf, 1, (size_t)len, f);
    buf[got] = '\0';
    if (size) *size = got;
  }
  fclose(f);
  return buf;
}

/* ---- mruby surface ---- */

/* GLSL source -> SPIR-V, by glslangValidator. The caller frees the result.
 *
 * Raises GPU::CompileError carrying glslang's own output, so a bad block reads
 * like a Ruby error rather than a silent failure. The class is
 * mruby-gpu-runtime's, a GPU::Error.
 */
static uint8_t *glsl_to_spirv(mrb_state *mrb, const char *src, mrb_int src_len, size_t *size) {
  struct RClass *cerr = gpu_rt_error_class(mrb, GPU_RT_ERROR_COMPILE);

  const char *tmpdir = getenv("TMPDIR");
  if (!tmpdir || !*tmpdir) tmpdir = "/tmp";

  static unsigned long seq = 0;
  unsigned long id = seq++;
  char comp_path[1024], spv_path[1024], log_path[1024], cmd[4096];
  snprintf(comp_path, sizeof(comp_path), "%s/mruby-gpu-kernel-%ld-%lu.comp",
           tmpdir, (long)getpid(), id);
  snprintf(spv_path, sizeof(spv_path), "%s/mruby-gpu-kernel-%ld-%lu.spv",
           tmpdir, (long)getpid(), id);
  snprintf(log_path, sizeof(log_path), "%s/mruby-gpu-kernel-%ld-%lu.log",
           tmpdir, (long)getpid(), id);

  FILE *f = fopen(comp_path, "wb");
  if (!f) mrb_raisef(mrb, cerr, "cannot write %s", comp_path);
  fwrite(src, 1, (size_t)src_len, f);
  fclose(f);

  const char *glslang = getenv("GLSLANG");
  if (!glslang || !*glslang) glslang = "glslangValidator";

  snprintf(cmd, sizeof(cmd), "\"%s\" -V \"%s\" -o \"%s\" > \"%s\" 2>&1",
           glslang, comp_path, spv_path, log_path);
  int rc = system(cmd);

  if (rc != 0) {
    uint8_t *log = read_file(log_path, NULL);
    mrb_value msg;
    if (rc != -1 && WIFEXITED(rc) && (WEXITSTATUS(rc) == 126 || WEXITSTATUS(rc) == 127)) {
      /* The shell's status for a command it could not find or run. Without
       * this the message would be the shell's alone ("sh: ...: not found"). */
      char what[160];
      msg = mrb_str_new_lit(mrb, "this kernel (");
      mrb_str_cat_cstr(mrb, msg, gpu_kernel_aot_describe(src, (size_t)src_len, what, sizeof(what)));
      mrb_str_cat_lit(mrb, msg, ") was not compiled when the program was built, and the GLSL "
                                "compiler could not be run now (");
      mrb_str_cat_cstr(mrb, msg, glslang);
      mrb_str_cat_lit(mrb, msg, "): install glslang (glslangValidator on PATH), name the compiler "
                                "with GLSLANG=, or compile the kernel when the program is built "
                                "(GPU_KERNEL_PRECOMPILE; see the README)");
      if (log && *log) {
        mrb_str_cat_lit(mrb, msg, "\n");
        mrb_str_cat_cstr(mrb, msg, (const char *)log);
      }
    } else {
      msg = mrb_str_new_cstr(mrb, log ? (const char *)log
        : "glslangValidator failed (is it on PATH? override with GLSLANG=)");
    }
    free(log);
    remove(comp_path);
    remove(log_path);
    remove(spv_path);
    mrb_exc_raise(mrb, mrb_exc_new_str(mrb, cerr, msg));
  }

  uint8_t *spv = read_file(spv_path, size);
  remove(comp_path);
  remove(log_path);
  remove(spv_path);
  if (!spv) {
    mrb_exc_raise(mrb, mrb_exc_new_str(mrb, cerr, mrb_str_new_cstr(mrb,
      "glslangValidator reported success but its SPIR-V output could not be read")));
  }
  return spv;
}

/* GLSL source -> a GPU::Kernel of class `klass`, whose layout is `inputs` + 1
 * storage buffers and `words` 32-bit words of push constants.
 *
 * The SPIR-V is the table's when the source is in the table of kernels that
 * were compiled when the program was built; otherwise the source is compiled
 * here, by glslangValidator. What a miss does besides is GPU_KERNEL_AOT's to
 * say (GPU::Kernel.aot_mode): nothing, a line on stderr, or an error in
 * place of the compile.
 *
 * Starts the device if nothing has used the GPU yet.
 */
static mrb_value compile_kernel(mrb_state *mrb, struct RClass *klass,
                                const char *src, mrb_int src_len,
                                int inputs, int reduce, int words, int fused,
                                mrb_int in_dtypes, mrb_int out_dtype, int shape) {
  if (out_dtype < 0 || out_dtype >= GPU_RT_DTYPE_COUNT || in_dtypes < 0 || in_dtypes > 15) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "unknown dtype codes %i and %i", in_dtypes, out_dtype);
  }
  gpu_rt_context *ctx = gpu_rt_context_get(mrb);

  size_t spv_size = 0;
  int damaged = 0;
  const uint8_t *spv = (const uint8_t *)gpu_kernel_aot_find(src, (size_t)src_len, &spv_size,
                                                            &damaged);
  uint8_t *compiled = NULL;
  if (!spv) {
    gpu_kernel_aot_mode mode = gpu_kernel_aot_get_mode();
    char what[160];
    if (damaged) {
      /* Said in every mode: the table is not what the build step wrote. The
       * kernel is then one that is not in the table. */
      fprintf(stderr, "mruby-gpu-kernel: the table has this kernel (%s), but what it holds for "
                      "it is not SPIR-V; the table is damaged, and the kernel is not taken "
                      "from it\n",
              gpu_kernel_aot_describe(src, (size_t)src_len, what, sizeof(what)));
    }
    if (mode == GPU_KERNEL_AOT_STRICT) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_COMPILE),
        "this kernel (%s) is not among the %i compiled when the program was built, "
        "and GPU_KERNEL_AOT=strict does not compile it now",
        gpu_kernel_aot_describe(src, (size_t)src_len, what, sizeof(what)),
        (mrb_int)gpu_kernel_aot_table_size);
    }
    if (mode == GPU_KERNEL_AOT_WARN) {
      fprintf(stderr, "mruby-gpu-kernel: compiling a kernel now (%s): it is not among the %lu "
                      "compiled when the program was built\n",
              gpu_kernel_aot_describe(src, (size_t)src_len, what, sizeof(what)),
              (unsigned long)gpu_kernel_aot_table_size);
    }
    spv = compiled = glsl_to_spirv(mrb, src, src_len, &spv_size);
  }

  /* (a, out) or (a, b, out) with { uint n; } as push constants; a fused
   * kernel has as many inputs and words as its GLSL declares. The error
   * struct makes the runtime report a shader the device refuses instead of
   * raising, so that the message can say the GLSL itself compiled. The class
   * is the one the runtime names: GPU::CompileError like any other bad block,
   * unless the VkResult is about memory, the device or a missing feature.
   * (GPU::Fused#call has checked the layout against the device's limits.) */
  gpu_rt_layout layout = {
    .storage_buffers = (uint32_t)inputs + 1,
    .push_constant_size = (uint32_t)words * sizeof(uint32_t)
  };
  gpu_rt_error err;
  gpu_rt_pipeline *pipeline = gpu_rt_pipeline_create(mrb, ctx, spv, spv_size, &layout,
                                                     fused ? "fuse" : "kernel", &err);
  int precompiled = compiled == NULL;
  free(compiled);
  if (!pipeline) {
    char msg[320];
    snprintf(msg, sizeof(msg),
      "%s but the compute pipeline could not be created: "
      "%s failed: %s (VkResult %d)",
      precompiled ? "the SPIR-V was made when the program was built" : "SPIR-V compiled",
      err.operation, err.reason, (int)err.vk_result);
    mrb_exc_raise(mrb, mrb_exc_new_str(mrb, gpu_rt_error_class(mrb, err.kind),
                                       mrb_str_new_cstr(mrb, msg)));
  }

  GpuKernel *k = (GpuKernel *)mrb_malloc(mrb, sizeof(GpuKernel));
  k->pipeline = pipeline;
  k->inputs = inputs;
  k->reduce = reduce;
  k->words = words;
  k->fused = fused;
  k->in_dtype[0] = (gpu_rt_dtype)(in_dtypes & 3);
  k->in_dtype[1] = (gpu_rt_dtype)((in_dtypes >> 2) & 3);
  k->out_dtype = (gpu_rt_dtype)out_dtype;
  k->shape = shape;
  k->precompiled = precompiled;

  struct RObject *obj = (struct RObject *)mrb_obj_alloc(mrb, MRB_TT_CDATA, klass);
  mrb_value kernel = mrb_obj_value(obj);
  DATA_PTR(kernel) = k;
  DATA_TYPE(kernel) = &gpu_kernel_type;
  mrb_iv_set(mrb, kernel, mrb_intern_lit(mrb, "@glsl"),
             mrb_str_new(mrb, src, src_len));
  return kernel;
}

/* GPU::Kernel.compile(glsl_source, inputs, reduce_code,
 *                     in_dtypes = 0, out_dtype = 0, shape = 0) -> GPU::Kernel
 *
 * The last three say what the GLSL expects, and are all float32 and no shape
 * when left out: the dtype codes of the inputs (the first in bits 0-1, the
 * second in bits 2-3), the dtype of the output, and whether the push
 * constants carry the shape. */
static mrb_value kernel_s_compile(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, inputs, reduce, in_dtypes = 0, out_dtype = 0, shape = 0;
  mrb_get_args(mrb, "sii|iii", &src, &src_len, &inputs, &reduce, &in_dtypes, &out_dtype, &shape);

  if (inputs != 1 && inputs != 2) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "a kernel takes 1 or 2 inputs, got %i", inputs);
  }
  if (reduce < REDUCE_NONE || reduce > REDUCE_MAX) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "unknown reduction code %i", reduce);
  }
  return compile_kernel(mrb, mrb_class_ptr(self), src, src_len,
                        (int)inputs, (int)reduce, shape ? KERNEL_SHAPE_WORDS : 1, 0,
                        in_dtypes, out_dtype, shape ? 1 : 0);
}

/* Append a shape, as "[2, 3]", to a message. */
static void cat_shape(mrb_state *mrb, mrb_value str, const uint32_t *shape, uint32_t ndim) {
  char num[16];
  mrb_str_cat_lit(mrb, str, "[");
  for (uint32_t d = 0; d < ndim; d++) {
    snprintf(num, sizeof(num), d ? ", %u" : "%u", (unsigned)shape[d]);
    mrb_str_cat_cstr(mrb, str, num);
  }
  mrb_str_cat_lit(mrb, str, "]");
}

/* kernel.call(a [, b]) -> GPU::NArray for an element-wise kernel, or the
 * reduced Float for a reduction. */
static mrb_value kernel_call(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);

  GpuKernel *k = (GpuKernel *)DATA_GET_PTR(mrb, self, &gpu_kernel_type, GpuKernel);

  if (k->fused) {
    mrb_raise(mrb, E_TYPE_ERROR,
      "this kernel was compiled for GPU.fuse; call the object GPU.fuse returned");
  }
  if (argc != k->inputs) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "this kernel takes %i array(s) (its block has that many parameters), got %i",
      (mrb_int)k->inputs, argc);
  }

  struct RClass *scomplex = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "SComplex");

  /* Copy out of the VM stack before allocating anything. */
  mrb_value args[2] = {mrb_nil_value(), mrb_nil_value()};
  gpu_rt_buffer *in[2] = {NULL, NULL};
  gpu_rt_dtype dtype[2] = {GPU_RT_DTYPE_FLOAT32, GPU_RT_DTYPE_FLOAT32};
  for (mrb_int i = 0; i < argc; i++) {
    args[i] = argv[i];
    in[i] = gpu_rt_buffer_check(mrb, args[i]);
    if (!in[i]) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU::Kernel#call expects a GPU::NArray, got %s",
                 mrb_obj_classname(mrb, args[i]));
    }
    /* A GPU::SComplex of shape S is a float32 buffer of shape S + [2]. As a
     * float32 array its real and imaginary parts would be separate elements,
     * and the result would not be complex: refuse it, as GPU.fuse does. */
    if (mrb_obj_is_kind_of(mrb, args[i], scomplex)) {
      mrb_raisef(mrb, E_TYPE_ERROR,
        "a kernel takes GPU::SFloat, GPU::UInt8, GPU::UInt16 and GPU::Int32 arrays, "
        "got %s as argument %i (a block has no complex numbers; "
        "take #real or #magnitude first)",
        mrb_obj_classname(mrb, args[i]), i + 1);
    }
    dtype[i] = gpu_rt_buffer_dtype(mrb, in[i]);
  }
  /* Two arrays must have one shape: [2, 3] with [3, 2] is an error although
   * the element counts agree. Broadcasting is GPU.fuse's. */
  uint32_t ndim = gpu_rt_buffer_ndim(mrb, in[0]);
  uint32_t shape[GPU_RT_MAX_DIMS];
  gpu_rt_buffer_shape(mrb, in[0], shape);
  if (k->inputs == 2) {
    uint32_t ndim1 = gpu_rt_buffer_ndim(mrb, in[1]);
    uint32_t shape1[GPU_RT_MAX_DIMS];
    gpu_rt_buffer_shape(mrb, in[1], shape1);
    if (ndim != ndim1 || memcmp(shape, shape1, sizeof(shape)) != 0) {
      mrb_value msg = mrb_str_new_lit(mrb, "shape mismatch: ");
      cat_shape(mrb, msg, shape, ndim);
      mrb_str_cat_lit(mrb, msg, " vs ");
      cat_shape(mrb, msg, shape1, ndim1);
      mrb_str_cat_lit(mrb, msg, " (map2 and GPU.kernel need one shape; GPU.fuse broadcasts)");
      mrb_exc_raise(mrb, mrb_exc_new_str(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE), msg));
    }
  }

  /* A kernel reads its inputs as the dtypes it was compiled for. For other
   * arrays the Ruby side compiles the block again, and keeps that kernel in
   * @variants, which is also what keeps it alive here. */
  if (dtype[0] != k->in_dtype[0] || (k->inputs == 2 && dtype[1] != k->in_dtype[1])) {
    mrb_value codes[2] = { mrb_fixnum_value(dtype[0]), mrb_fixnum_value(dtype[1]) };
    mrb_value variant = mrb_funcall_argv(mrb, self, mrb_intern_lit(mrb, "variant"),
                                         k->inputs, codes);
    int inputs = k->inputs;
    k = (GpuKernel *)DATA_GET_PTR(mrb, variant, &gpu_kernel_type, GpuKernel);
    if (k->fused || k->inputs != inputs || dtype[0] != k->in_dtype[0] ||
        (inputs == 2 && dtype[1] != k->in_dtype[1])) {
      mrb_raise(mrb, E_RUNTIME_ERROR, "GPU::Kernel#variant returned a kernel for other arrays");
    }
  }

  /* What the shader relies on, whatever was checked above: every input holds
   * the n elements it reads, as the dtype the kernel reads it as. An array of
   * one shape and a narrower dtype is shorter in bytes, and reading it as the
   * wider one would run past its end. */
  uint32_t n = (uint32_t)gpu_rt_buffer_count(mrb, in[0]);
  for (int i = 0; i < k->inputs; i++) {
    size_t need = (size_t)n * gpu_rt_dtype_size(mrb, k->in_dtype[i]);
    if (gpu_rt_buffer_size(mrb, in[i]) < need) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
        "argument %d holds %i bytes and the kernel reads %i",
        i + 1, (mrb_int)gpu_rt_buffer_size(mrb, in[i]), (mrb_int)need);
    }
  }

  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  uint32_t groups = (n + 255) / 256;
  uint32_t pc[KERNEL_SHAPE_WORDS] = { n };
  if (k->shape) {
    /* The shape padded on the right with 1: e1, e2, e3, and the elements one
     * step in each dimension covers: s0, s1, s2. */
    uint32_t e[GPU_RT_MAX_DIMS];
    for (uint32_t d = 0; d < GPU_RT_MAX_DIMS; d++) e[d] = d < ndim ? shape[d] : 1;
    pc[6] = e[3];
    pc[5] = e[2];
    pc[4] = e[3];                 /* s2 */
    pc[3] = e[1];
    pc[2] = e[2] * e[3];          /* s1 */
    pc[1] = e[1] * e[2] * e[3];   /* s0 */
  }
  gpu_rt_buffer *bufs[3] = {in[0], in[1], NULL};   /* inputs, then the output */
  gpu_rt_buffer_desc out_desc = { .usage = GPU_RT_BUFFER_STORAGE };
  gpu_rt_dispatch_desc dispatch = {
    .pipeline = k->pipeline,
    .buffers = bufs, .buffer_count = (uint32_t)k->inputs + 1,
    .push_constants = pc, .push_constant_size = (uint32_t)k->words * sizeof(uint32_t),
    .groups = { groups },
    .label = "kernel",
  };

  if (k->reduce == REDUCE_NONE) {
    /* The result has the first array's shape and the dtype of the block's
     * expression. */
    uint32_t per = elements_per_thread(k->out_dtype);
    dispatch.groups[0] = ((n + per - 1) / per + 255) / 256;
    out_desc.dtype = k->out_dtype;
    out_desc.ndim = ndim;
    memcpy(out_desc.shape, shape, sizeof(out_desc.shape));
    struct RClass *klass = dtype_class(mrb, k->out_dtype);
    gpu_rt_buffer *out = gpu_rt_buffer_create(mrb, ctx, &out_desc);
    /* Wrapped before dispatching: a failed dispatch raises, and the GC can
     * only free what it owns. */
    mrb_value result = gpu_rt_buffer_wrap(mrb, klass, out);
    bufs[k->inputs] = out;
    gpu_rt_dispatch(mrb, &dispatch);
    return result;
  }

  /* Reduction: one float32 partial per workgroup, combined here in double
   * precision (the same arrangement as mruby-gpu-narray's #sum). */
  if (n == 0) {
    if (k->reduce == REDUCE_SUM) return mrb_float_value(mrb, 0.0);
    mrb_raise(mrb, E_ARGUMENT_ERROR, "min/max of an empty array");
  }
  out_desc.size = (size_t)groups * sizeof(float);
  struct RClass *scratch = dtype_class(mrb, GPU_RT_DTYPE_FLOAT32);   /* before the buffer: it can raise */
  gpu_rt_buffer *partial = gpu_rt_buffer_create(mrb, ctx, &out_desc);
  gpu_rt_buffer_wrap(mrb, scratch, partial);   /* GC-owned scratch */
  bufs[k->inputs] = partial;
  gpu_rt_dispatch(mrb, &dispatch);

  /* Mapping runs the batch: the partials are its last dispatch. */
  float *pm = (float *)gpu_rt_buffer_map(mrb, partial);
  double acc = (k->reduce == REDUCE_SUM) ? 0.0 : (double)pm[0];
  for (uint32_t i = 0; i < groups; i++) {
    double v = (double)pm[i];
    switch (k->reduce) {
      case REDUCE_SUM: acc += v; break;
      case REDUCE_MIN: if (v < acc) acc = v; break;
      case REDUCE_MAX: if (v > acc) acc = v; break;
    }
  }
  gpu_rt_buffer_unmap(mrb, partial);
  return mrb_float_value(mrb, (mrb_float)acc);
}

/* ---- GPU.fuse ----
 *
 * The Ruby side traces the block once, when GPU.fuse is called. What is left
 * for a call is here: look at the arguments, broadcast their shapes, pick the
 * kernel for that kind of call, and dispatch it once.
 *
 * A kernel is specialised on the *signature* of a call, not on its shapes:
 *
 *     "<rank>:<one letter for each argument>"
 *
 *   s  a number; its value is a push constant
 *   e  an array with as many elements as the result: read as in[idx]
 *   b  an array that is broadcast: read as in[c0 * st0 + c1 * st1 + ...],
 *      where the stride of a broadcast dimension is 0
 *
 * When some argument is not float32, a third part gives each argument's
 * dtype: f, b, w or i for float32, uint8, uint16 and int32 ("0:es:bi"). A
 * number is `i`, an int in the shader, when it is an Integer, and `f`, a
 * float, when it is a Float.
 *
 * <rank> is the result's number of dimensions when some argument is `b` or
 * the block reads index(d), and 0 otherwise, because only they need the
 * coordinates. So "0:ee" serves any
 * two arrays of one shape, and "2:bb" serves [N, 1] with [1, M] for every N
 * and M. Push constants, in this order, one 32-bit word each:
 *
 *     n                      elements of the result
 *     d1 .. d(rank-1)        the result's extents, without the outermost
 *     st<i>_0 .. _(rank-1)   for each `b` argument i, its stride in each
 *                            dimension of the result
 *     s<i>                   for each `s` argument i, the float
 *
 * GPU::Fused.source_for (mrblib/gpu_kernel.rb) declares the same block.
 *
 * The rule itself is gpu_kernel_fuse_plan_make (gpu_kernel_fuse.c), which
 * takes a description of the arguments. Here the description is made: from
 * the arguments of a call, or for GPU::Fused#signature_for from shapes that
 * the build step read in the program's source.
 */
#define FUSE_MAX_ARGS GPU_KERNEL_FUSE_MAX_ARGS
#define FUSE_MAX_WORDS GPU_KERNEL_FUSE_MAX_WORDS

/* The core has its own name for the runtime's limit, so that it needs no
 * header of the runtime. */
typedef char fuse_dims_agree[GPU_KERNEL_FUSE_MAX_DIMS == GPU_RT_MAX_DIMS ? 1 : -1];

typedef struct {
  gpu_rt_buffer *bufs[FUSE_MAX_ARGS + 1];   /* the arrays, then the result */
  gpu_kernel_fuse_plan plan;
} FusePlan;

/* The arity of a GPU::Fused, checked against a call with `argc` arguments. */
static void fuse_check_arity(mrb_state *mrb, mrb_value self, mrb_int argc) {
  mrb_value arity_v = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@arity"));
  if (!mrb_integer_p(arity_v)) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new");
  }
  mrb_int arity = mrb_integer(arity_v);
  if (arity > FUSE_MAX_ARGS) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "GPU.fuse takes at most %d arguments, got a block with %i",
               FUSE_MAX_ARGS, arity);
  }
  if (argc != arity) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "this fused expression takes %i argument(s) (its block has that many parameters), got %i",
      arity, argc);
  }
}

/* Run the rule on a description of the arguments, and raise what it refuses. */
static void fuse_make(mrb_state *mrb, mrb_value self, const gpu_kernel_fuse_arg *args,
                      mrb_int argc, gpu_kernel_fuse_plan *plan) {
  int coords = mrb_test(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@coords")));
  char message[1024];
  struct RClass *klass = NULL;
  switch (gpu_kernel_fuse_plan_make(args, (int)argc, coords, plan, message, sizeof(message))) {
    case GPU_KERNEL_FUSE_OK: return;
    case GPU_KERNEL_FUSE_SHAPE: klass = gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE); break;
    case GPU_KERNEL_FUSE_RANGE: klass = E_RANGE_ERROR; break;
    default: klass = E_ARGUMENT_ERROR; break;
  }
  mrb_exc_raise(mrb, mrb_exc_new_str(mrb, klass, mrb_str_new_cstr(mrb, message)));
}

/* Fill `plan` from the arguments of a call. Raises for arguments that are not
 * arrays or numbers, and for shapes that do not broadcast. Allocates only to
 * raise, and never reads `argv` after that, so the caller may pass the VM's
 * own argument pointer. */
static void fuse_plan(mrb_state *mrb, mrb_value self, const mrb_value *argv, mrb_int argc,
                      FusePlan *plan) {
  fuse_check_arity(mrb, self, argc);

  struct RClass *scomplex = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "SComplex");
  gpu_kernel_fuse_arg args[FUSE_MAX_ARGS];
  int arrays = 0;
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value v = argv[i];
    gpu_kernel_fuse_arg *a = &args[i];
    gpu_rt_buffer *buf = NULL;
    memset(a, 0, sizeof(*a));
    if (mrb_integer_p(v)) {
      a->kind = GPU_KERNEL_FUSE_INTEGER;
      a->integer = (long long)mrb_integer(v);
    } else if (mrb_float_p(v)) {
      a->kind = GPU_KERNEL_FUSE_FLOAT;
      a->number = (float)mrb_float(v);
    } else if (!mrb_obj_is_kind_of(mrb, v, scomplex) && (buf = gpu_rt_buffer_check(mrb, v))) {
      a->kind = GPU_KERNEL_FUSE_ARRAY;
      a->dtype = (int)gpu_rt_buffer_dtype(mrb, buf);
      a->ndim = gpu_rt_buffer_ndim(mrb, buf);
      gpu_rt_buffer_shape(mrb, buf, a->shape);
      a->count = gpu_rt_buffer_count(mrb, buf);
      plan->bufs[arrays++] = buf;
    } else {
      mrb_raisef(mrb, E_TYPE_ERROR,
        "GPU.fuse takes arrays (GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32) and numbers, "
        "got %s as argument %i",
        mrb_obj_classname(mrb, v), i + 1);
    }
  }
  fuse_make(mrb, self, args, argc, &plan->plan);
}

/* fused.signature(*args) -> String, e.g. "2:bb". Which kernel a call with
 * these arguments runs; see above. Does not start the device. */
static mrb_value fused_signature(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  FusePlan plan;
  fuse_plan(mrb, self, argv, argc, &plan);
  return mrb_str_new_cstr(mrb, plan.plan.sig);
}

/* fused.signature_for(*descriptions) -> String. The signature of a call whose
 * arguments are described instead of given: a number stands for itself, and
 * an array is [dtype, shape], with the dtype as its letter in a signature
 * ("f", "b", "w" or "i" for float32, uint8, uint16 and int32):
 *
 *     low.signature_for(["f", [1, 256]], ["f", [256, 1]])   # => "2:bb"
 *
 * This is #signature's rule, by the same code, for the build step: it reads
 * shapes in the program's source and has no arrays and no device. */
static mrb_value fused_signature_for(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);
  fuse_check_arity(mrb, self, argc);

  gpu_kernel_fuse_arg args[FUSE_MAX_ARGS];
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value v = argv[i];
    gpu_kernel_fuse_arg *a = &args[i];
    memset(a, 0, sizeof(*a));
    if (mrb_integer_p(v)) {
      a->kind = GPU_KERNEL_FUSE_INTEGER;
      a->integer = (long long)mrb_integer(v);
      continue;
    }
    if (mrb_float_p(v)) {
      a->kind = GPU_KERNEL_FUSE_FLOAT;
      a->number = (float)mrb_float(v);
      continue;
    }
    mrb_value letter = mrb_nil_value(), shape = mrb_nil_value();
    if (mrb_array_p(v) && RARRAY_LEN(v) == 2) {
      letter = RARRAY_PTR(v)[0];
      shape = RARRAY_PTR(v)[1];
    }
    const char *at = NULL;
    if (mrb_string_p(letter) && RSTRING_LEN(letter) == 1) {
      at = memchr("fbwi", RSTRING_PTR(letter)[0], 4);
    }
    if (!at || !mrb_array_p(shape) || RARRAY_LEN(shape) < 1 ||
        RARRAY_LEN(shape) > GPU_KERNEL_FUSE_MAX_DIMS) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
        "signature_for takes a number, or [dtype, shape] for an array "
        "(\"f\", \"b\", \"w\" or \"i\", and 1 to %d extents), got %!v as argument %i",
        GPU_KERNEL_FUSE_MAX_DIMS, v, i + 1);
    }
    a->kind = GPU_KERNEL_FUSE_ARRAY;
    a->dtype = (int)(at - "fbwi");
    a->ndim = (uint32_t)RARRAY_LEN(shape);
    a->count = 1;
    for (uint32_t d = 0; d < a->ndim; d++) {
      mrb_value extent = RARRAY_PTR(shape)[d];
      if (!mrb_integer_p(extent) || mrb_integer(extent) < 0 ||
          (uint64_t)mrb_integer(extent) > UINT32_MAX ||
          (uint64_t)a->count * (uint64_t)mrb_integer(extent) > UINT32_MAX) {
        mrb_raisef(mrb, E_ARGUMENT_ERROR,
          "signature_for: argument %i is not the shape of an array: %!v", i + 1, shape);
      }
      a->shape[d] = (uint32_t)mrb_integer(extent);
      a->count *= a->shape[d];
    }
  }
  gpu_kernel_fuse_plan plan;
  fuse_make(mrb, self, args, argc, &plan);
  return mrb_str_new_cstr(mrb, plan.sig);
}

/* fused.call(*args) -> a new array, in one dispatch. Each argument is an
 * array or a number; the result has the arrays' broadcast shape and the
 * dtype of the block's expression. */
static mrb_value fused_call(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);

  /* Everything the call needs from the arguments is in the plan from here.
   * The arrays stay alive as the caller's arguments. */
  FusePlan call;
  fuse_plan(mrb, self, argv, argc, &call);
  const gpu_kernel_fuse_plan *plan = &call.plan;
  int arrays = plan->arrays;

  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  gpu_rt_limits limits;
  gpu_rt_context_limits(mrb, ctx, &limits);
  if ((uint32_t)arrays + 1 > limits.max_storage_buffers) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "GPU.fuse: %d arrays and the result are %d storage buffers, "
      "and this device binds %d in one shader",
      arrays, arrays + 1, (int)limits.max_storage_buffers);
  }
  if ((uint32_t)plan->nwords * sizeof(uint32_t) > limits.max_push_constant_size) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "GPU.fuse: this call needs %d bytes of push constants (shapes, strides and scalars), "
      "and this device has %d; pass fewer scalars or broadcast fewer arrays",
      plan->nwords * (int)sizeof(uint32_t), (int)limits.max_push_constant_size);
  }

  /* The kernel for this signature: compiled by the Ruby side the first time,
   * and kept in @kernels, which is also what keeps it alive here. */
  mrb_value kernels = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@kernels"));
  if (!mrb_hash_p(kernels)) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new");
  }
  mrb_value sig = mrb_str_new_cstr(mrb, plan->sig);
  mrb_value kernel = mrb_hash_get(mrb, kernels, sig);
  if (mrb_nil_p(kernel)) {
    kernel = mrb_funcall_argv(mrb, self, mrb_intern_lit(mrb, "specialize"), 1, &sig);
  }
  GpuKernel *k = (GpuKernel *)DATA_GET_PTR(mrb, kernel, &gpu_kernel_type, GpuKernel);
  if (!k->fused || k->inputs != arrays || k->words != plan->nwords) {
    mrb_raisef(mrb, E_RUNTIME_ERROR,
      "GPU.fuse: the kernel for %s does not fit the call (%d arrays, %d words)",
      plan->sig, arrays, plan->nwords);
  }

  gpu_rt_buffer_desc out_desc = {
    .usage = GPU_RT_BUFFER_STORAGE, .dtype = k->out_dtype, .ndim = plan->ndim,
  };
  memcpy(out_desc.shape, plan->shape, sizeof(out_desc.shape));
  /* The class is looked up, not kept: mruby-gpu-narray owns it. Looked up
   * before the buffer exists, because the lookup can raise and nothing would
   * free the buffer then. */
  struct RClass *klass = dtype_class(mrb, k->out_dtype);
  gpu_rt_buffer *out = gpu_rt_buffer_create(mrb, ctx, &out_desc);
  /* Wrapped before dispatching: a failed dispatch raises, and the GC can only
   * free what it owns. */
  mrb_value result = gpu_rt_buffer_wrap(mrb, klass, out);
  uint32_t per = elements_per_thread(k->out_dtype);

  call.bufs[arrays] = out;
  gpu_rt_dispatch_desc dispatch = {
    .pipeline = k->pipeline,
    .buffers = call.bufs, .buffer_count = (uint32_t)arrays + 1,
    .push_constants = plan->words,
    .push_constant_size = (uint32_t)plan->nwords * sizeof(uint32_t),
    .groups = { (uint32_t)(((plan->count + per - 1) / per + 255) / 256) },
    .label = "fuse",
  };
  gpu_rt_dispatch(mrb, &dispatch);
  return result;
}

/* GPU::Kernel.compile_fused(glsl_source, arrays, words, out_dtype) ->
 * GPU::Kernel, for GPU::Fused#specialize. */
static mrb_value kernel_s_compile_fused(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, arrays, words, out_dtype = 0;
  mrb_get_args(mrb, "sii|i", &src, &src_len, &arrays, &words, &out_dtype);
  if (arrays < 1 || arrays > FUSE_MAX_ARGS || words < 1 || words > FUSE_MAX_WORDS) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "a fused kernel takes 1 to %d arrays and 1 to %d words of push constants, got %i and %i",
      FUSE_MAX_ARGS, FUSE_MAX_WORDS, arrays, words);
  }
  return compile_kernel(mrb, mrb_class_ptr(self), src, src_len,
                        (int)arrays, REDUCE_NONE, (int)words, 1, 0, out_dtype, 0);
}

/* kernel.precompiled? -> true when the kernel's SPIR-V came from the table of
 * kernels compiled when the program was built, false when glslangValidator
 * made it now. */
static mrb_value kernel_precompiled_p(mrb_state *mrb, mrb_value self) {
  GpuKernel *k = (GpuKernel *)DATA_GET_PTR(mrb, self, &gpu_kernel_type, GpuKernel);
  return mrb_bool_value(k->precompiled);
}

/* GPU::Kernel.precompiled -> how many kernels the table holds. 0 in a program
 * that was built without one. */
static mrb_value kernel_s_precompiled(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kernel_aot_table_size);
}

/* GPU::Kernel.precompiled?(glsl) -> whether the table holds this source. */
static mrb_value kernel_s_precompiled_p(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len;
  (void)self;
  mrb_get_args(mrb, "s", &src, &src_len);
  return mrb_bool_value(gpu_kernel_aot_peek(src, (size_t)src_len, NULL, NULL) != NULL);
}

/* GPU::Kernel.aot_hits and .aot_misses -> kernels made from the table, and
 * kernels that glslangValidator was asked for, since the program started. A
 * kernel that is kept and used again is counted once. */
static mrb_value kernel_s_aot_hits(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kernel_aot_hits());
}

static mrb_value kernel_s_aot_misses(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kernel_aot_misses());
}

/* GPU::Kernel.aot_mode -> :auto, :warn, :strict or :off: what happens to a
 * kernel that is not in the table. It starts as the environment variable
 * GPU_KERNEL_AOT says, and as :auto without it.
 *
 *   :auto    it is compiled now, by glslangValidator
 *   :warn    the same, and a line on stderr says so
 *   :strict  GPU::CompileError: nothing is compiled when the program runs
 *   :off     the table is not used: every kernel is compiled now */
static mrb_value kernel_s_aot_mode(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_symbol_value(mrb_intern_cstr(mrb, gpu_kernel_aot_mode_name(gpu_kernel_aot_get_mode())));
}

/* GPU::Kernel.aot_mode = :strict */
static mrb_value kernel_s_set_aot_mode(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  gpu_kernel_aot_mode mode;
  (void)self;
  mrb_get_args(mrb, "o", &v);
  mrb_value name = mrb_symbol_p(v) ? mrb_sym_str(mrb, mrb_symbol(v)) : v;
  if (!mrb_string_p(name) || gpu_kernel_aot_mode_parse(mrb_string_value_cstr(mrb, &name), &mode) != 0) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "GPU::Kernel.aot_mode takes :auto, :warn, :strict or :off, got %!v", v);
  }
  gpu_kernel_aot_set_mode(mode);
  return v;
}

void mrb_mruby_gpu_kernel_gem_init(mrb_state *mrb) {
  /* Written against version 0.1 of the runtime's C API. */
  gpu_rt_require(mrb, 0, 1);

  struct RClass *gpu = mrb_define_module(mrb, "GPU");
  /* GPU::CompileError and the other exception classes are
   * mruby-gpu-runtime's (gpu_rt_error_class). */

  struct RClass *kernel = mrb_define_class_under(mrb, gpu, "Kernel", mrb->object_class);
  MRB_SET_INSTANCE_TT(kernel, MRB_TT_CDATA);
  mrb_define_class_method(mrb, kernel, "compile", kernel_s_compile, MRB_ARGS_ARG(3, 3));
  mrb_define_method(mrb, kernel, "call", kernel_call, MRB_ARGS_ANY());
  mrb_define_class_method(mrb, kernel, "compile_fused", kernel_s_compile_fused, MRB_ARGS_ARG(3, 1));
  mrb_define_method(mrb, kernel, "precompiled?", kernel_precompiled_p, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "precompiled", kernel_s_precompiled, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "precompiled?", kernel_s_precompiled_p, MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, kernel, "aot_hits", kernel_s_aot_hits, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_misses", kernel_s_aot_misses, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_mode", kernel_s_aot_mode, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_mode=", kernel_s_set_aot_mode, MRB_ARGS_REQ(1));

  /* A setting that names no mode is not obeyed, and not passed over in
   * silence either: the program would run with the run-time compile where
   * its author asked for something else. */
  if (gpu_kernel_aot_bad_setting()) {
    fprintf(stderr, "mruby-gpu-kernel: GPU_KERNEL_AOT=%s is not auto, warn, strict or off; "
                    "it is taken as auto\n", gpu_kernel_aot_bad_setting());
  }

  /* The rest of GPU::Fused is in mrblib/gpu_kernel.rb. */
  struct RClass *fused = mrb_define_class_under(mrb, gpu, "Fused", mrb->object_class);
  mrb_define_method(mrb, fused, "call", fused_call, MRB_ARGS_ANY());
  mrb_define_method(mrb, fused, "signature", fused_signature, MRB_ARGS_ANY());
  mrb_define_method(mrb, fused, "signature_for", fused_signature_for, MRB_ARGS_ANY());
}

void mrb_mruby_gpu_kernel_gem_final(mrb_state *mrb) {
  (void)mrb;
}
