/* gpu_kernel.c -- the binding of mruby-gpu-kernel for mruby: GPU::Kernel and
 * GPU::Fused.
 *
 * The Ruby side (mrblib/gpu_kernel.rb) traces a block into GLSL source. What
 * happens to that source, and to the arrays a kernel is called with, is the
 * core's (src/core/, gpu_kernel_core.h): compiling it, or taking its SPIR-V
 * from the table of kernels compiled when the program was built, the checks
 * of a call and their messages, the plan of a GPU.fuse call, and the
 * dispatches. The binding for Spinel calls the same core.
 *
 * What is here needs mruby: reading the arguments, the classes (an array is
 * a GPU::NArray of mruby-gpu-narray, and its class is chosen from its
 * dtype), the Ruby methods that run between two calls of the core
 * (GPU::Kernel#variant, GPU::Fused#specialize), wrapping the arrays the
 * core makes, and raising what it reports, with gpu_mrb_raise_last().
 *
 * The core may create buffers, and the runtime's core may then run a GC to
 * make room. gpu_mrb_collect_for() names the state it runs on, before every
 * call of the core that may create one. The arrays passed to the core are
 * the method's arguments, which the GC sees on the VM's stack, and the
 * kernels are `self` and those that `self` keeps (@variants, @kernels).
 */
#include <gpu_runtime.h>
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/error.h>
#include <mruby/hash.h>
#include <mruby/string.h>
#include <mruby/array.h>
#include <mruby/variable.h>
#include <stdio.h>
#include <string.h>

#include "gpu_kernel_core.h"

/* The class mruby-gpu-narray has for a dtype. Looked up, not kept: the
 * classes are that gem's. */
static struct RClass *dtype_class(mrb_state *mrb, long dtype) {
  static const char *const names[GPU_KN_DTYPE_COUNT] = {
    "SFloat", "UInt8", "UInt16", "Int32", "SComplex"
  };
  if (dtype < 0 || dtype >= GPU_KN_DTYPE_COUNT) dtype = 0;
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), names[dtype]);
}

static void kernel_free(mrb_state *mrb, void *p) {
  (void)mrb;
  /* Safe from the GC: the runtime keeps the pipeline until the dispatches
   * that are still only recorded have run. */
  gpu_kn_release((gpu_kernel *)p);
}

static const struct mrb_data_type gpu_kernel_type = {
  "GPU::Kernel", kernel_free
};

static const struct mrb_data_type gpu_raw_kernel_type = {
  "GPU::RawKernel", kernel_free
};

/* The core's kernel of a GPU::Kernel. Raises TypeError for anything else,
 * and for a GPU::Kernel that GPU::Kernel.compile did not make. */
static gpu_kernel *kernel_get(mrb_state *mrb, mrb_value obj) {
  return (gpu_kernel *)mrb_data_get_ptr(mrb, obj, &gpu_kernel_type);
}

static gpu_kernel *raw_kernel_get(mrb_state *mrb, mrb_value obj) {
  return (gpu_kernel *)mrb_data_get_ptr(mrb, obj, &gpu_raw_kernel_type);
}

/* Raise what a failed compile reports. A compile error carries
 * glslangValidator's output, which can be longer than the last-error
 * record holds: its whole text is the core's. */
static mrb_noreturn void raise_compile_failure(mrb_state *mrb) {
  if (gpu_core_last_error_kind() == GPU_CORE_COMPILE) {
    mrb_value msg = mrb_str_new_cstr(mrb, gpu_kn_compile_message());
    mrb_exc_raise(mrb, mrb_exc_new_str(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_COMPILE), msg));
  }
  gpu_mrb_raise_last(mrb);
}

/* A kernel the core made, as the object `obj` of GPU::Kernel (or of the
 * subclass the compile was called on), with its source in @glsl. */
static mrb_value kernel_adopt(mrb_state *mrb, struct RData *obj, gpu_kernel *k,
                              const char *src, mrb_int src_len) {
  obj->data = k;
  obj->type = &gpu_kernel_type;
  mrb_value kernel = mrb_obj_value(obj);
  mrb_iv_set(mrb, kernel, mrb_intern_lit(mrb, "@glsl"), mrb_str_new(mrb, src, src_len));
  return kernel;
}

/* GPU::Kernel.compile(glsl_source, inputs, reduce_code,
 *                     in_dtypes = 0, out_dtype = 0, shape = 0) -> GPU::Kernel
 *
 * The last three say what the GLSL expects, and are all float32 and no shape
 * when left out: the dtype codes of the inputs (the first in bits 0-1, the
 * second in bits 2-3), the dtype of the output, and whether the push
 * constants carry the shape. Starts the device if nothing has used the GPU
 * yet. */
static mrb_value kernel_s_compile(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, inputs, reduce, in_dtypes = 0, out_dtype = 0, shape = 0;
  mrb_get_args(mrb, "sii|iii", &src, &src_len, &inputs, &reduce, &in_dtypes, &out_dtype, &shape);
  /* The object first: nothing can fail between the core's return and its
   * owning the kernel. */
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile(src, (size_t)src_len, inputs, reduce, in_dtypes, out_dtype, shape);
  if (!k) raise_compile_failure(mrb);
  return kernel_adopt(mrb, obj, k, src, src_len);
}

/* GPU::Kernel.compile_fused(glsl_source, arrays, words, out_dtype) ->
 * GPU::Kernel, for GPU::Fused#specialize. */
static mrb_value kernel_s_compile_fused(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, arrays, words, out_dtype = 0;
  mrb_get_args(mrb, "sii|i", &src, &src_len, &arrays, &words, &out_dtype);
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile_fused(src, (size_t)src_len, arrays, words, out_dtype);
  if (!k) raise_compile_failure(mrb);
  return kernel_adopt(mrb, obj, k, src, src_len);
}

/* Stage an Array of integer dtype codes into the core's dtype list. */
static void stage_dtype_array(mrb_state *mrb, mrb_value ary, int is_output, const char *label) {
  if (!mrb_array_p(ary)) {
    gpu_kn_dtypes_reset();
    mrb_raisef(mrb, E_TYPE_ERROR, "%s expects an Array of dtype codes, got %s",
               label, mrb_obj_classname(mrb, ary));
  }
  const mrb_int len = RARRAY_LEN(ary);
  for (mrb_int i = 0; i < len; i++) {
    mrb_value e = RARRAY_PTR(ary)[i];
    if (!mrb_integer_p(e)) {
      gpu_kn_dtypes_reset();
      mrb_raisef(mrb, E_TYPE_ERROR, "%s expects Integer dtype codes, got %s",
                 label, mrb_obj_classname(mrb, e));
    }
    long rc = is_output ? gpu_kn_dtypes_add_out((int64_t)mrb_integer(e))
                        : gpu_kn_dtypes_add_in((int64_t)mrb_integer(e));
    if (rc != 0) {
      gpu_kn_dtypes_reset();
      gpu_mrb_raise_last(mrb);
    }
  }
}

/* GPU::Kernel.compile_ex(glsl_source, in_dtypes, out_dtypes,
 *                        reduce_code = 0, shape = 0) -> GPU::Kernel */
static mrb_value kernel_s_compile_ex(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, reduce = 0, shape = 0;
  mrb_value in_ary, out_ary;
  mrb_get_args(mrb, "sAA|ii", &src, &src_len, &in_ary, &out_ary, &reduce, &shape);
  gpu_kn_dtypes_reset();
  stage_dtype_array(mrb, in_ary, 0, "compile_ex in_dtypes");
  stage_dtype_array(mrb, out_ary, 1, "compile_ex out_dtypes");
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile_ex(src, (size_t)src_len, reduce, shape);
  if (!k) raise_compile_failure(mrb);
  return kernel_adopt(mrb, obj, k, src, src_len);
}

/* GPU::Kernel.compile_axis_ex(glsl_source, in_dtypes, reduce_code, axis,
 *                             shape = 0) -> GPU::Kernel */
static mrb_value kernel_s_compile_axis_ex(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, reduce, axis, shape = 0;
  mrb_value in_ary;
  mrb_get_args(mrb, "sAii|i", &src, &src_len, &in_ary, &reduce, &axis, &shape);
  gpu_kn_dtypes_reset();
  stage_dtype_array(mrb, in_ary, 0, "compile_axis_ex in_dtypes");
  if (gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32) != 0) {
    gpu_kn_dtypes_reset();
    gpu_mrb_raise_last(mrb);
  }
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile_axis_ex(src, (size_t)src_len, (int64_t)reduce,
                                         (int64_t)axis, (int64_t)shape);
  if (!k) raise_compile_failure(mrb);
  return kernel_adopt(mrb, obj, k, src, src_len);
}

/* kernel.axis -> Integer or nil (for axis reduction kernels). */
static mrb_value kernel_axis(mrb_state *mrb, mrb_value self) {
  gpu_kernel *k = kernel_get(mrb, self);
  return gpu_kn_has_axis(k) ? mrb_int_value(mrb, (mrb_int)gpu_kn_axis(k)) : mrb_nil_value();
}

/* kernel.ndim -> Integer, the dimensions its arrays have when the block reads
 * neighbours (x.at(-1, 0)), or nil when they may have any number. */
static mrb_value kernel_ndim(mrb_state *mrb, mrb_value self) {
  const long ndim = gpu_kn_ndim(kernel_get(mrb, self));
  return ndim ? mrb_int_value(mrb, (mrb_int)ndim) : mrb_nil_value();
}

/* kernel.ndim = n, for GPU.kernel_for: the core refuses other arrays then. */
static mrb_value kernel_set_ndim(mrb_state *mrb, mrb_value self) {
  mrb_int ndim;
  mrb_get_args(mrb, "i", &ndim);
  if (gpu_kn_set_ndim(kernel_get(mrb, self), ndim) != 0) gpu_mrb_raise_last(mrb);
  return mrb_int_value(mrb, ndim);
}

/* GPU::Kernel.compile_fused_ex(glsl_source, arrays, words, out_dtypes) ->
 * GPU::Kernel, for multi-output GPU::Fused#specialize. */
static mrb_value kernel_s_compile_fused_ex(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len, arrays, words;
  mrb_value out_ary;
  mrb_get_args(mrb, "siiA", &src, &src_len, &arrays, &words, &out_ary);
  gpu_kn_dtypes_reset();
  stage_dtype_array(mrb, out_ary, 1, "compile_fused_ex out_dtypes");
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile_fused_ex(src, (size_t)src_len, arrays, words);
  if (!k) raise_compile_failure(mrb);
  return kernel_adopt(mrb, obj, k, src, src_len);
}

/* GPU::Kernel.max_storage_buffers -> Integer (starts device if needed). */
static mrb_value kernel_s_max_storage_buffers(mrb_state *mrb, mrb_value self) {
  (void)self;
  int64_t limit = gpu_kn_max_storage_buffers();
  if (limit < 0) gpu_mrb_raise_last(mrb);
  return mrb_int_value(mrb, (mrb_int)limit);
}

/* kernel.outputs -> Integer (number of output arrays). */
static mrb_value kernel_outputs(mrb_state *mrb, mrb_value self) {
  return mrb_int_value(mrb, (mrb_int)gpu_kn_outputs(kernel_get(mrb, self)));
}

/* kernel.out_dtypes -> Array<Integer> (dtype code for each output array). */
static mrb_value kernel_out_dtypes(mrb_state *mrb, mrb_value self) {
  gpu_kernel *k = kernel_get(mrb, self);
  const long n = gpu_kn_outputs(k);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)n);
  for (long i = 0; i < n; i++) {
    mrb_ary_push(mrb, ary, mrb_int_value(mrb, (mrb_int)gpu_kn_out_dtype_at(k, i)));
  }
  return ary;
}

/* Stage validated GPU::NArray objects from `args_ary` into the core's
 * call-argument list. */
static void stage_call_inputs(mrb_state *mrb, mrb_value args_ary, mrb_int argc) {
  gpu_kn_call_args_reset();
  for (mrb_int i = 0; i < argc; i++) {
    gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, RARRAY_PTR(args_ary)[i]);
    if (!buf || gpu_kn_call_args_add(buf) != 0) {
      gpu_kn_call_args_reset();
      if (!buf) {
        mrb_raisef(mrb, E_TYPE_ERROR, "GPU::Kernel#call expects a GPU::NArray, got %s",
                   mrb_obj_classname(mrb, RARRAY_PTR(args_ary)[i]));
      }
      gpu_mrb_raise_last(mrb);
    }
  }
}

/* Look up Ruby dtype classes for all `outputs` outputs of `k` BEFORE creating
 * any GPU buffers, stored in a GC-managed Ruby Array so an exception cannot
 * leak heap memory. */
static mrb_value lookup_output_classes(mrb_state *mrb, const gpu_kernel *k, long outputs) {
  mrb_value classes = mrb_ary_new_capa(mrb, (mrb_int)outputs);
  for (long i = 0; i < outputs; i++) {
    mrb_ary_push(mrb, classes, mrb_obj_value(dtype_class(mrb, gpu_kn_out_dtype_at(k, i))));
  }
  return classes;
}

/* Take `nout` output buffers from the core and wrap them into either a single
 * GPU::NArray (when !multi_output) or the pre-allocated Array `out_ary`. */
static mrb_value wrap_outputs(mrb_state *mrb, mrb_value classes, mrb_value out_ary,
                              long nout, int multi_output) {
  if (!multi_output) {
    gpu_core_buffer *out = gpu_kn_take_output(0);
    if (!out) {
      gpu_kn_outputs_reset();
      mrb_raise(mrb, E_RUNTIME_ERROR, "GPU kernel output buffer missing");
    }
    return gpu_rt_buffer_wrap(mrb, mrb_class_ptr(RARRAY_PTR(classes)[0]), out);
  }
  int ai = mrb_gc_arena_save(mrb);
  for (long i = 0; i < nout; i++) {
    gpu_core_buffer *buf = gpu_kn_take_output(i);
    if (!buf) {
      gpu_kn_outputs_reset();
      mrb_raise(mrb, E_RUNTIME_ERROR, "GPU kernel output buffer missing");
    }
    mrb_ary_push(mrb, out_ary, gpu_rt_buffer_wrap(mrb, mrb_class_ptr(RARRAY_PTR(classes)[i]), buf));
    mrb_gc_arena_restore(mrb, ai);
  }
  return out_ary;
}

/* kernel.call(*arrays) -> GPU::NArray (or Array of GPU::NArray for a
 * multi-output kernel), or the reduced Float for a reduction. */
static mrb_value kernel_call(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_get_args(mrb, "*", &argv, &argc);

  gpu_kernel *k = kernel_get(mrb, self);
  if (gpu_kn_check_call(k, argc) != 0) gpu_mrb_raise_last(mrb);
  const long inputs = gpu_kn_inputs(k);
  const long outputs = gpu_kn_outputs(k);
  const int multi_output = mrb_test(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@multi_output")));

  /* Keep all input arrays in a Ruby Array rooted on the VM stack so invoking
   * #variant cannot invalidate pointers or lose GC roots. */
  mrb_value args_ary = mrb_ary_new_from_values(mrb, argc, argv);
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value arg = RARRAY_PTR(args_ary)[i];
    if (!gpu_rt_buffer_check(mrb, arg)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU::Kernel#call expects a GPU::NArray, got %s",
                 mrb_obj_classname(mrb, arg));
    }
  }

  /* One shape; and a kernel reads its inputs as the dtypes it was compiled
   * for. For other arrays the Ruby side compiles the block again, and keeps
   * that kernel in @variants, which is also what keeps it alive here. */
  const long has_axis = gpu_kn_has_axis(k);
  const int64_t orig_axis = gpu_kn_axis(k);
  const long orig_reduce = gpu_kn_reduce(k);
  stage_call_inputs(mrb, args_ary, argc);
  const long needs_variant = gpu_kn_call_check_arrays(k);
  if (needs_variant < 0) {
    gpu_kn_call_args_reset();
    gpu_mrb_raise_last(mrb);
  }
  if (has_axis) {
    const long is_scalar = gpu_kn_call_check_axis(k);
    if (is_scalar < 0) {
      gpu_kn_call_args_reset();
      gpu_mrb_raise_last(mrb);
    }
    if (is_scalar) {
      gpu_kn_call_args_reset();
      if (!mrb_nil_p(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@tree")))) {
        return mrb_funcall_argv(mrb, self, mrb_intern_lit(mrb, "reduce_all"), 1, &args_ary);
      }
      /* Raw GLSL axis kernel without a Ruby tree: run with m=1 and read back
       * the single float32 element. */
      stage_call_inputs(mrb, args_ary, argc);
      gpu_mrb_collect_for(mrb);
      long nout = gpu_kn_call_ex(k);
      if (nout < 0) gpu_mrb_raise_last(mrb);
      gpu_core_buffer *out = gpu_kn_take_output(0);
      if (!out) {
        gpu_kn_outputs_reset();
        mrb_raise(mrb, E_RUNTIME_ERROR, "GPU kernel output buffer missing");
      }
      const float *pm = (const float *)gpu_core_buffer_map(out);
      if (!pm) {
        gpu_core_buffer_release(out);
        gpu_mrb_raise_last(mrb);
      }
      double val = (double)pm[0];
      gpu_core_buffer_unmap(out);
      gpu_core_buffer_release(out);
      return mrb_float_value(mrb, (mrb_float)val);
    }
  }
  if (needs_variant) {
    mrb_value codes_ary = mrb_ary_new_capa(mrb, argc);
    for (mrb_int i = 0; i < argc; i++) {
      gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, RARRAY_PTR(args_ary)[i]);
      mrb_ary_push(mrb, codes_ary, mrb_fixnum_value(gpu_kn_buffer_dtype(buf)));
    }
    gpu_kn_call_args_reset();
    mrb_value variant = mrb_funcall_argv(mrb, self, mrb_intern_lit(mrb, "variant"),
                                         RARRAY_LEN(codes_ary), RARRAY_PTR(codes_ary));
    k = kernel_get(mrb, variant);
    /* Re-stage after running Ruby: #variant may have called another kernel. */
    stage_call_inputs(mrb, args_ary, argc);
    if (gpu_kn_call_check_variant(k, inputs, outputs) != 0 ||
        gpu_kn_call_check_arrays(k) != 0 ||
        (has_axis && gpu_kn_call_check_axis(k) != 0)) {
      gpu_kn_call_args_reset();
      gpu_mrb_raise_last(mrb);
    }
    if (gpu_kn_has_axis(k) != has_axis ||
        (has_axis && (gpu_kn_axis(k) != orig_axis || gpu_kn_reduce(k) != orig_reduce))) {
      gpu_kn_call_args_reset();
      mrb_raise(mrb, E_RUNTIME_ERROR, "GPU::Kernel#variant returned a kernel for another reduction");
    }
  }

  if (gpu_kn_reduce(k) == GPU_KN_REDUCE_NONE || has_axis) {
    /* Look up classes and allocate the return Array before creating buffers:
     * nothing may raise between gpu_kn_call_ex() and wrapping its outputs. */
    mrb_value classes = lookup_output_classes(mrb, k, outputs);
    mrb_value out_ary = multi_output ? mrb_ary_new_capa(mrb, (mrb_int)outputs) : mrb_nil_value();
    gpu_mrb_collect_for(mrb);
    long nout = gpu_kn_call_ex(k);
    if (nout < 0) gpu_mrb_raise_last(mrb);
    return wrap_outputs(mrb, classes, out_ary, nout, multi_output);
  }

  double result = 0.0;
  gpu_mrb_collect_for(mrb);
  if (gpu_kn_call_reduce_ex(k, &result) != 0) gpu_mrb_raise_last(mrb);
  return mrb_float_value(mrb, (mrb_float)result);
}

/* ---- GPU.fuse ----
 *
 * The Ruby side traces the block once, when GPU.fuse is called. What is left
 * for a call is the core's: look at the arguments, broadcast their shapes,
 * pick the kernel for that kind of call (its signature, gpu_kernel_fuse.h),
 * and dispatch it once. Here the arguments are read and handed to the core
 * one by one. */

/* The arity of a GPU::Fused, checked against a call with `argc` arguments. */
static void fuse_check_arity(mrb_state *mrb, mrb_value self, mrb_int argc) {
  mrb_value arity_v = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@arity"));
  if (!mrb_integer_p(arity_v)) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new");
  }
  if (gpu_kn_fuse_check_arity(mrb_integer(arity_v), argc) != 0) gpu_mrb_raise_last(mrb);
}

/* Plan the call: the core's list from the arguments, then its plan. Raises
 * for arguments that are not arrays or numbers, and for shapes that do not
 * broadcast. */
static void fuse_plan(mrb_state *mrb, mrb_value self, const mrb_value *args, mrb_int argc) {
  gpu_kn_args_reset();
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value v = args[i];
    gpu_rt_buffer *buf = NULL;
    long status;
    if (mrb_integer_p(v)) {
      status = gpu_kn_args_add_int((int64_t)mrb_integer(v));
    } else if (mrb_float_p(v)) {
      status = gpu_kn_args_add_float((double)mrb_float(v));
    } else if ((buf = gpu_rt_buffer_check(mrb, v))) {
      status = gpu_kn_args_add_array(buf);
    } else {
      mrb_raisef(mrb, E_TYPE_ERROR,
        "GPU.fuse takes arrays (GPU::SFloat, GPU::UInt8, GPU::UInt16, GPU::Int32, GPU::SComplex) "
        "and numbers, got %s as argument %i",
        mrb_obj_classname(mrb, v), i + 1);
    }
    if (status != 0) gpu_mrb_raise_last(mrb);
  }
  const long coords = mrb_test(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@coords")));
  if (gpu_kn_fuse_plan(coords) != 0) gpu_mrb_raise_last(mrb);
}

/* The arguments of a call, checked against the arity and copied out of the
 * VM's stack, which a Ruby method may move. */
static void fuse_take_args(mrb_state *mrb, mrb_value self, mrb_value *args,
                           const mrb_value **argv, mrb_int *argc) {
  mrb_get_args(mrb, "*", argv, argc);
  fuse_check_arity(mrb, self, *argc);
  for (mrb_int i = 0; i < *argc; i++) args[i] = (*argv)[i];
}

/* fused.signature(*args) -> String, e.g. "2:bb". Which kernel a call with
 * these arguments runs. Does not start the device. */
static mrb_value fused_signature(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_value args[GPU_KN_FUSE_MAX_ARGS];
  fuse_take_args(mrb, self, args, &argv, &argc);
  fuse_plan(mrb, self, args, argc);
  return mrb_str_new_cstr(mrb, gpu_kn_fuse_signature());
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

  gpu_kn_args_reset();
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value v = argv[i];
    long status;
    if (mrb_integer_p(v)) {
      status = gpu_kn_args_add_int((int64_t)mrb_integer(v));
      if (status != 0) gpu_mrb_raise_last(mrb);
      continue;
    }
    if (mrb_float_p(v)) {
      status = gpu_kn_args_add_float((double)mrb_float(v));
      if (status != 0) gpu_mrb_raise_last(mrb);
      continue;
    }
    mrb_value letter = mrb_nil_value(), shape = mrb_nil_value();
    if (mrb_array_p(v) && RARRAY_LEN(v) == 2) {
      letter = RARRAY_PTR(v)[0];
      shape = RARRAY_PTR(v)[1];
    }
    const char *at = NULL;
    if (mrb_string_p(letter) && RSTRING_LEN(letter) == 1) {
      at = memchr("fbwic", RSTRING_PTR(letter)[0], 5);
    }
    if (!at || !mrb_array_p(shape) || RARRAY_LEN(shape) < 1 ||
        RARRAY_LEN(shape) > GPU_KN_FUSE_MAX_DIMS) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
        "signature_for takes a number, or [dtype, shape] for an array "
        "(\"f\", \"b\", \"w\", \"i\" or \"c\", and 1 to %d extents), got %!v as argument %i",
        GPU_KN_FUSE_MAX_DIMS, v, i + 1);
    }
    const mrb_int ndim = RARRAY_LEN(shape);
    int64_t extent[GPU_KN_FUSE_MAX_DIMS] = { 0, 0, 0, 0 };
    uint64_t count = 1;
    for (mrb_int d = 0; d < ndim; d++) {
      mrb_value e = RARRAY_PTR(shape)[d];
      if (!mrb_integer_p(e) || mrb_integer(e) < 0 || (uint64_t)mrb_integer(e) > UINT32_MAX ||
          count * (uint64_t)mrb_integer(e) > UINT32_MAX) {
        mrb_raisef(mrb, E_ARGUMENT_ERROR,
          "signature_for: argument %i is not the shape of an array: %!v", i + 1, shape);
      }
      extent[d] = (int64_t)mrb_integer(e);
      count *= (uint64_t)extent[d];
    }
    status = gpu_kn_args_add_shape((int64_t)(at - "fbwic"), (int64_t)ndim,
                                   extent[0], extent[1], extent[2], extent[3]);
    if (status != 0) gpu_mrb_raise_last(mrb);
  }
  const long coords = mrb_test(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@coords")));
  if (gpu_kn_fuse_plan(coords) != 0) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, gpu_kn_fuse_signature());
}

/* fused.call(*args) -> a new array (or Array of new arrays for a multi-output
 * block), in one dispatch. Each argument is an array or a number; the result
 * has the arrays' broadcast shape and the dtype(s) of the block's expression(s). */
static mrb_value fused_call(mrb_state *mrb, mrb_value self) {
  const mrb_value *argv;
  mrb_int argc;
  mrb_value args[GPU_KN_FUSE_MAX_ARGS];
  fuse_take_args(mrb, self, args, &argv, &argc);
  mrb_value outputs_v = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@outputs"));
  const long outputs = mrb_nil_p(outputs_v) ? 1
    : (mrb_integer_p(outputs_v) ? (long)mrb_integer(outputs_v) : -1);
  if (outputs < 1) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new");
  }
  const int multi_output = mrb_test(mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@multi_output")));

  fuse_plan(mrb, self, args, argc);
  if (gpu_kn_fuse_check_device_ex(outputs) != 0) gpu_mrb_raise_last(mrb);

  /* The kernel for this signature: compiled by the Ruby side the first time,
   * and kept in @kernels, which is also what keeps it alive here. */
  mrb_value kernels = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@kernels"));
  if (!mrb_hash_p(kernels)) {
    mrb_raise(mrb, E_TYPE_ERROR, "a GPU::Fused comes from GPU.fuse, not from GPU::Fused.new");
  }
  mrb_value sig = mrb_str_new_cstr(mrb, gpu_kn_fuse_signature());
  mrb_value kernel = mrb_hash_get(mrb, kernels, sig);
  if (mrb_nil_p(kernel)) {
    kernel = mrb_funcall_argv(mrb, self, mrb_intern_lit(mrb, "specialize"), 1, &sig);
  }
  gpu_kernel *k = kernel_get(mrb, kernel);
  if (gpu_kn_outputs(k) != outputs) {
    mrb_raisef(mrb, E_RUNTIME_ERROR,
      "GPU.fuse: expected a kernel with %d output(s) for %v, got %d",
      (int)outputs, sig, (int)gpu_kn_outputs(k));
  }

  /* The classes are looked up and the return Array allocated before any GPU
   * buffer exists, because nothing may raise between dispatch and wrapping. */
  mrb_value classes = lookup_output_classes(mrb, k, outputs);
  mrb_value out_ary = multi_output ? mrb_ary_new_capa(mrb, (mrb_int)outputs) : mrb_nil_value();

  /* Ruby may have run since the plan: #specialize, or the default of
   * @kernels, which mrb_hash_get runs for a signature the Hash does not
   * hold. That Ruby may have planned calls of its own: plan this one again,
   * whatever ran. It is the same plan, unless that Ruby changed an
   * argument. Nothing after this runs Ruby. */
  fuse_plan(mrb, self, args, argc);
  if (strcmp(gpu_kn_fuse_signature(), RSTRING_PTR(sig)) != 0) {
    mrb_raisef(mrb, E_RUNTIME_ERROR,
      "GPU.fuse: the arguments changed while the kernel for %v was made", sig);
  }
  gpu_mrb_collect_for(mrb);
  if (!multi_output) {
    gpu_core_buffer *out = gpu_kn_fuse_call(k);
    if (!out) gpu_mrb_raise_last(mrb);
    return gpu_rt_buffer_wrap(mrb, mrb_class_ptr(RARRAY_PTR(classes)[0]), out);
  }
  long nout = gpu_kn_fuse_call_ex(k);
  if (nout < 0) gpu_mrb_raise_last(mrb);
  return wrap_outputs(mrb, classes, out_ary, nout, 1);
}

/* kernel.precompiled? -> true when the kernel's SPIR-V came from the table of
 * kernels compiled when the program was built, false when glslangValidator
 * made it now. */
static mrb_value kernel_precompiled_p(mrb_state *mrb, mrb_value self) {
  return mrb_bool_value(gpu_kn_precompiled(kernel_get(mrb, self)) != 0);
}

/* GPU::Kernel.precompiled -> how many kernels the table holds. 0 in a program
 * that was built without one. */
static mrb_value kernel_s_precompiled(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kn_aot_count());
}

/* GPU::Kernel.precompiled?(glsl) -> whether the table holds this source. */
static mrb_value kernel_s_precompiled_p(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len;
  (void)self;
  mrb_get_args(mrb, "s", &src, &src_len);
  return mrb_bool_value(gpu_kn_aot_has(src, (size_t)src_len) != 0);
}

/* GPU::Kernel.aot_hits and .aot_misses -> kernels made from the table, and
 * kernels that glslangValidator was asked for or that were refused, since the
 * program started. A kernel that is kept and used again is counted once. */
static mrb_value kernel_s_aot_hits(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kn_aot_hits());
}

static mrb_value kernel_s_aot_misses(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_int_value(mrb, (mrb_int)gpu_kn_aot_misses());
}

/* GPU::Kernel.aot_only? -> true in a build with GPU_KERNEL_AOT_ONLY=1, which
 * has no run-time compile: a kernel comes from the table, or it raises
 * GPU::CompileError. */
static mrb_value kernel_s_aot_only_p(mrb_state *mrb, mrb_value self) {
  (void)mrb;
  (void)self;
  return mrb_bool_value(gpu_kn_aot_only() != 0);
}

/* GPU::Kernel.aot_mode -> :auto, :warn, :strict or :off: what happens to a
 * kernel that is not in the table. It starts as the environment variable
 * GPU_KERNEL_AOT says, and as :auto without it.
 *
 *   :auto    it is compiled now, by glslangValidator
 *   :warn    the same, and a line on stderr says so
 *   :strict  GPU::CompileError: nothing is compiled when the program runs
 *   :off     the table is not used: every kernel is compiled now
 *
 * Where GPU::Kernel.aot_only? is true, "compiled now" is GPU::CompileError. */
static mrb_value kernel_s_aot_mode(mrb_state *mrb, mrb_value self) {
  (void)self;
  return mrb_symbol_value(mrb_intern_cstr(mrb, gpu_kn_aot_mode_name(gpu_kn_aot_mode())));
}

/* GPU::Kernel.aot_mode = :strict */
static mrb_value kernel_s_set_aot_mode(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  (void)self;
  mrb_get_args(mrb, "o", &v);
  mrb_value name = mrb_symbol_p(v) ? mrb_sym_str(mrb, mrb_symbol(v)) : v;
  if (!mrb_string_p(name) || gpu_kn_aot_set_mode(mrb_string_value_cstr(mrb, &name)) != 0) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "GPU::Kernel.aot_mode takes :auto, :warn, :strict or :off, got %!v", v);
  }
  return v;
}

/* GPU::Kernel.float_literal(f) -> String: the GLSL literal for a Float, as
 * the core prints it (gpu_kn_float_literal), which the tracer writes into
 * every kernel. */
static mrb_value kernel_s_float_literal(mrb_state *mrb, mrb_value self) {
  mrb_float f;
  char text[GPU_KN_FLOAT_LITERAL_SIZE];
  (void)self;
  mrb_get_args(mrb, "f", &f);
  const long length = gpu_kn_float_literal((double)f, text);
  return mrb_str_new(mrb, text, (size_t)length);
}

/* ---- GPU::RawKernel ----
 *
 * Hand-written GLSL compute shaders dispatched directly on GPU::NArray
 * buffers. For trusted code only. */

/* GPU::RawKernel.compile(glsl, buffers, push_constants = 0) -> GPU::RawKernel */
static mrb_value raw_kernel_s_compile(mrb_state *mrb, mrb_value self) {
  const char *src;
  mrb_int src_len;
  mrb_value buffers_v, push_v = mrb_fixnum_value(0);
  mrb_get_args(mrb, "so|o", &src, &src_len, &buffers_v, &push_v);
  if (!mrb_integer_p(buffers_v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "buffers: expects an Integer, got %s",
               mrb_obj_classname(mrb, buffers_v));
  }
  if (!mrb_integer_p(push_v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "push_constants: expects an Integer, got %s",
               mrb_obj_classname(mrb, push_v));
  }
  /* The object first: nothing can fail between the core's return and its
   * owning the kernel. */
  struct RData *obj = mrb_data_object_alloc(mrb, mrb_class_ptr(self), NULL, NULL);
  gpu_kernel *k = gpu_kn_compile_raw(src, (size_t)src_len,
                                     (int64_t)mrb_integer(buffers_v),
                                     (int64_t)mrb_integer(push_v));
  if (!k) raise_compile_failure(mrb);
  obj->data = k;
  obj->type = &gpu_raw_kernel_type;
  mrb_value raw = mrb_obj_value(obj);
  mrb_iv_set(mrb, raw, mrb_intern_lit(mrb, "@glsl"), mrb_str_new(mrb, src, src_len));
  return raw;
}

static mrb_value raw_kernel_glsl(mrb_state *mrb, mrb_value self) {
  raw_kernel_get(mrb, self);
  return mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "@glsl"));
}

static mrb_value raw_kernel_buffers(mrb_state *mrb, mrb_value self) {
  return mrb_int_value(mrb, (mrb_int)gpu_kn_inputs(raw_kernel_get(mrb, self)));
}

static mrb_value raw_kernel_push_constants(mrb_state *mrb, mrb_value self) {
  return mrb_int_value(mrb, (mrb_int)gpu_kn_push_constant_size(raw_kernel_get(mrb, self)));
}

static mrb_value raw_kernel_precompiled_p(mrb_state *mrb, mrb_value self) {
  return mrb_bool_value(gpu_kn_precompiled(raw_kernel_get(mrb, self)) != 0);
}

/* raw._call(args_array, groups, push) -> nil.
 *
 * Does not create any buffers, so the runtime's GC hook is not triggered
 * during the call; args_array remains on the VM stack throughout. */
static mrb_value raw_kernel_call(mrb_state *mrb, mrb_value self) {
  mrb_value args_v, groups_v, push_v;
  mrb_get_args(mrb, "Aoo", &args_v, &groups_v, &push_v);

  gpu_kernel *k = raw_kernel_get(mrb, self);
  const mrb_int argc = RARRAY_LEN(args_v);
  if (gpu_kn_raw_check_call(k, (int64_t)argc) != 0) gpu_mrb_raise_last(mrb);

  int64_t g[3] = { 0, 1, 1 };
  if (mrb_integer_p(groups_v)) {
    g[0] = (int64_t)mrb_integer(groups_v);
  } else if (mrb_array_p(groups_v)) {
    const mrb_int n = RARRAY_LEN(groups_v);
    if (n < 1 || n > 3) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
                 "groups: takes 1 to 3 workgroup counts, got %i", n);
    }
    for (mrb_int i = 0; i < n; i++) {
      mrb_value e = RARRAY_PTR(groups_v)[i];
      if (!mrb_integer_p(e)) {
        mrb_raisef(mrb, E_TYPE_ERROR,
                   "groups: elements must be Integers, got %s at index %i",
                   mrb_obj_classname(mrb, e), i);
      }
      g[i] = (int64_t)mrb_integer(e);
    }
  } else {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "groups: expects an Integer or Array of 1 to 3 Integers, got %s",
               mrb_obj_classname(mrb, groups_v));
  }

  const void *push_data = NULL;
  size_t push_size = 0;
  if (!mrb_nil_p(push_v)) {
    if (!mrb_string_p(push_v)) {
      mrb_raisef(mrb, E_TYPE_ERROR,
                 "push: expects a String of packed bytes or nil, got %s",
                 mrb_obj_classname(mrb, push_v));
    }
    push_data = RSTRING_PTR(push_v);
    push_size = (size_t)RSTRING_LEN(push_v);
  }

  /* Validate every argument before touching the core's buffer list. */
  for (mrb_int i = 0; i < argc; i++) {
    mrb_value arg = RARRAY_PTR(args_v)[i];
    if (!gpu_rt_buffer_check(mrb, arg)) {
      mrb_raisef(mrb, E_TYPE_ERROR,
                 "GPU::RawKernel#call expects a GPU::NArray, got %s as argument %i",
                 mrb_obj_classname(mrb, arg), i + 1);
    }
  }

  gpu_kn_raw_args_reset();
  for (mrb_int i = 0; i < argc; i++) {
    gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, RARRAY_PTR(args_v)[i]);
    if (gpu_kn_raw_args_add_buffer(buf) != 0) {
      gpu_kn_raw_args_reset();
      gpu_mrb_raise_last(mrb);
    }
  }
  if (gpu_kn_raw_call(k, g[0], g[1], g[2], push_data, push_size) != 0) {
    gpu_mrb_raise_last(mrb);
  }
  return mrb_nil_value();
}

void mrb_mruby_gpu_kernel_gem_init(mrb_state *mrb) {
  /* Written against version 0.1 of the runtime's C API, and against the
   * runtime's core whose copy is src/core/gpu_core.h. A failure here is
   * printed too: mruby may not show an exception raised while it opens. */
  gpu_rt_require(mrb, 0, 1);
  if (gpu_kn_check_core() != 0) {
    fprintf(stderr, "mruby-gpu-kernel: %s\n", gpu_core_last_error_message());
    gpu_mrb_raise_last(mrb);
  }

  struct RClass *gpu = mrb_define_module(mrb, "GPU");
  /* GPU::CompileError and the other exception classes are
   * mruby-gpu-runtime's (gpu_rt_error_class). */

  struct RClass *kernel = mrb_define_class_under(mrb, gpu, "Kernel", mrb->object_class);
  MRB_SET_INSTANCE_TT(kernel, MRB_TT_CDATA);
  mrb_define_class_method(mrb, kernel, "compile", kernel_s_compile, MRB_ARGS_ARG(3, 3));
  mrb_define_class_method(mrb, kernel, "compile_ex", kernel_s_compile_ex, MRB_ARGS_ARG(3, 2));
  mrb_define_class_method(mrb, kernel, "compile_axis_ex", kernel_s_compile_axis_ex, MRB_ARGS_ARG(4, 1));
  mrb_define_method(mrb, kernel, "call", kernel_call, MRB_ARGS_ANY());
  mrb_define_method(mrb, kernel, "axis", kernel_axis, MRB_ARGS_NONE());
  mrb_define_method(mrb, kernel, "ndim", kernel_ndim, MRB_ARGS_NONE());
  mrb_define_method(mrb, kernel, "ndim=", kernel_set_ndim, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, kernel, "outputs", kernel_outputs, MRB_ARGS_NONE());
  mrb_define_method(mrb, kernel, "out_dtypes", kernel_out_dtypes, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "compile_fused", kernel_s_compile_fused, MRB_ARGS_ARG(3, 1));
  mrb_define_class_method(mrb, kernel, "compile_fused_ex", kernel_s_compile_fused_ex, MRB_ARGS_REQ(4));
  mrb_define_class_method(mrb, kernel, "max_storage_buffers", kernel_s_max_storage_buffers, MRB_ARGS_NONE());
  mrb_define_method(mrb, kernel, "precompiled?", kernel_precompiled_p, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "precompiled", kernel_s_precompiled, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "precompiled?", kernel_s_precompiled_p, MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, kernel, "aot_hits", kernel_s_aot_hits, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_misses", kernel_s_aot_misses, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_only?", kernel_s_aot_only_p, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_mode", kernel_s_aot_mode, MRB_ARGS_NONE());
  mrb_define_class_method(mrb, kernel, "aot_mode=", kernel_s_set_aot_mode, MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, kernel, "float_literal", kernel_s_float_literal, MRB_ARGS_REQ(1));

  /* A setting that names no mode is not obeyed, and not passed over in
   * silence either: the program would run with the run-time compile where
   * its author asked for something else. */
  if (gpu_kn_aot_bad_setting()) {
    fprintf(stderr, "mruby-gpu-kernel: GPU_KERNEL_AOT=%s is not auto, warn, strict or off; "
                    "it is taken as auto\n", gpu_kn_aot_bad_setting());
  }

  /* The rest of GPU::Fused is in mrblib/gpu_kernel.rb. */
  struct RClass *fused = mrb_define_class_under(mrb, gpu, "Fused", mrb->object_class);
  mrb_define_method(mrb, fused, "call", fused_call, MRB_ARGS_ANY());
  mrb_define_method(mrb, fused, "signature", fused_signature, MRB_ARGS_ANY());
  mrb_define_method(mrb, fused, "signature_for", fused_signature_for, MRB_ARGS_ANY());

  /* Hand-written GLSL compute shaders (for trusted code only). Keyword
   * wrappers .new, #call and GPU.raw_kernel are in mrblib/gpu_kernel.rb. */
  struct RClass *raw = mrb_define_class_under(mrb, gpu, "RawKernel", mrb->object_class);
  MRB_SET_INSTANCE_TT(raw, MRB_TT_CDATA);
  mrb_define_class_method(mrb, raw, "compile", raw_kernel_s_compile, MRB_ARGS_ARG(2, 1));
  mrb_define_method(mrb, raw, "glsl", raw_kernel_glsl, MRB_ARGS_NONE());
  mrb_define_method(mrb, raw, "buffers", raw_kernel_buffers, MRB_ARGS_NONE());
  mrb_define_method(mrb, raw, "push_constants", raw_kernel_push_constants, MRB_ARGS_NONE());
  mrb_define_method(mrb, raw, "precompiled?", raw_kernel_precompiled_p, MRB_ARGS_NONE());
  mrb_define_private_method(mrb, raw, "_call", raw_kernel_call, MRB_ARGS_REQ(3));
}

void mrb_mruby_gpu_kernel_gem_final(mrb_state *mrb) {
  (void)mrb;
}
