/* plan_once.c -- checks of the core that need no device and no mruby. CI's
 * "Build the core alone" job links it with the core and the runtime's core,
 * and runs it: once with the core as it is, and once with
 * GPU_KERNEL_AOT_ONLY=1.
 *
 * A plan of GPU.fuse serves one call (gpu_kernel_core.h): gpu_kn_fuse_call()
 * takes the plan and empties the list before anything else, whether the call
 * then succeeds or not. So a binding that calls again without making the list
 * again gets "no plan", and not the arrays of an earlier call, which may be
 * gone. A call with no kernel fails before it reaches the device, which is
 * enough to see the rule.
 */
#include <stdio.h>
#include <string.h>
#include "gpu_kernel_core.h"

static int failures = 0;

static void check(const char *what, int ok) {
  printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) failures++;
}

/* The call returned NULL, and recorded `kind` with a message that has
 * `fragment` in it. */
static int failed_with(const gpu_core_buffer *result, long kind, const char *fragment) {
  return result == NULL && gpu_core_last_error_kind() == kind &&
         strstr(gpu_core_last_error_message(), fragment) != NULL;
}

int main(void) {
  check("a call before any plan fails with \"no plan\"",
        failed_with(gpu_kn_fuse_call(NULL), GPU_CORE_ARGUMENT, "no plan"));

  gpu_kn_args_reset();
  check("an array described by its shape goes into the list",
        gpu_kn_args_add_shape(GPU_CORE_DTYPE_FLOAT32, 1, 4, 0, 0, 0) == 0);
  check("a number goes into the list", gpu_kn_args_add_float(0.5) == 0);
  check("the list is planned", gpu_kn_fuse_plan(0) == 0);
  check("the plan's signature is 0:es", strcmp(gpu_kn_fuse_signature(), "0:es") == 0);
  check("a call with no kernel fails: the kernel does not fit the plan",
        failed_with(gpu_kn_fuse_call(NULL), GPU_CORE_RUNTIME, "does not fit"));
  check("the call took the plan: there is no signature",
        strcmp(gpu_kn_fuse_signature(), "") == 0);
  check("a second call, with no new list and plan, fails with \"no plan\"",
        failed_with(gpu_kn_fuse_call(NULL), GPU_CORE_ARGUMENT, "no plan"));

  gpu_kn_args_reset();
  check("a new list is planned", gpu_kn_args_add_shape(GPU_CORE_DTYPE_FLOAT32, 1, 4, 0, 0, 0) == 0 &&
                                 gpu_kn_fuse_plan(0) == 0 && strcmp(gpu_kn_fuse_signature(), "0:e") == 0);

  /* Raw GLSL kernel validation paths that need no device. */
  check("raw compile with NULL source fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_raw(NULL, 0, 1, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw compile with 0 buffers fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_raw("", 0, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw compile with negative push constants fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_raw("", 0, 1, -4) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw compile with unaligned push constants fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_raw("", 0, 1, 6) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw args rejects NULL buffer",
        gpu_kn_raw_args_add_buffer(NULL) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw check_call rejects NULL kernel",
        gpu_kn_raw_check_call(NULL, 1) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("raw call rejects NULL kernel",
        gpu_kn_raw_call(NULL, 1, 1, 1, NULL, 0) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("gpu_kn_raw(NULL) is 0 and push_constant_size(NULL) is 0",
        gpu_kn_raw(NULL) == 0 && gpu_kn_push_constant_size(NULL) == 0);
  gpu_kn_raw_args_reset();

  /* Multi-input / multi-output validation paths that need no device. */
  gpu_kn_dtypes_reset();
  check("dtypes_add_in rejects invalid dtype",
        gpu_kn_dtypes_add_in(99) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("dtypes_add_out rejects negative dtype",
        gpu_kn_dtypes_add_out(-1) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("compile_ex with no inputs fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_ex("", 0, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  check("compile_ex with no outputs fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_ex("", 0, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  check("compile_ex with reduce and multiple outputs fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_ex("", 0, GPU_KN_REDUCE_SUM, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("compile_ex clears staged dtypes even on failure",
        gpu_kn_compile_ex("", 0, 0, 0) == NULL &&
        strstr(gpu_core_last_error_message(), "at least 1 input") != NULL);
  check("compile_fused_ex with no outputs fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_fused_ex("", 0, 1, 1) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("compile_fused_ex with NULL source fails with GPU_CORE_ARGUMENT",
        (gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32),
         gpu_kn_compile_fused_ex(NULL, 0, 1, 1) == NULL &&
         gpu_core_last_error_kind() == GPU_CORE_ARGUMENT));
  check("gpu_kn_outputs(NULL) and gpu_kn_out_dtype_at(NULL, 0) are 0",
        gpu_kn_outputs(NULL) == 0 && gpu_kn_out_dtype_at(NULL, 0) == 0);
  check("call_args_add rejects NULL buffer",
        gpu_kn_call_args_add(NULL) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("call_check_arrays rejects NULL kernel",
        gpu_kn_call_check_arrays(NULL) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("call_check_variant rejects NULL kernel",
        gpu_kn_call_check_variant(NULL, 1, 1) == -1 && gpu_core_last_error_kind() == GPU_CORE_RUNTIME);
  check("call_ex rejects NULL kernel",
        gpu_kn_call_ex(NULL) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("call_reduce_ex rejects NULL kernel",
        gpu_kn_call_reduce_ex(NULL, NULL) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_args_reset();
  check("fuse_check_device_ex rejects no plan",
        gpu_kn_fuse_check_device_ex(2) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("fuse_call_ex rejects no plan",
        gpu_kn_fuse_call_ex(NULL) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT &&
        strstr(gpu_core_last_error_message(), "no plan") != NULL);
  gpu_kn_args_reset();
  check("fuse_check_device_ex rejects 0 outputs",
        gpu_kn_args_add_shape(GPU_CORE_DTYPE_FLOAT32, 1, 4, 0, 0, 0) == 0 &&
        gpu_kn_fuse_plan(0) == 0 &&
        gpu_kn_fuse_check_device_ex(0) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("fuse_call_ex takes the plan even when kernel is NULL",
        gpu_kn_fuse_call_ex(NULL) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_RUNTIME &&
        strcmp(gpu_kn_fuse_signature(), "") == 0);
  check("take_output on empty list returns NULL", gpu_kn_take_output(0) == NULL);

  /* Axis reduction validation paths that need no device. */
  gpu_kn_dtypes_reset();
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  check("compile_axis_ex with REDUCE_NONE fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_axis_ex("", 0, GPU_KN_REDUCE_NONE, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_INT32);
  check("compile_axis_ex with non-float32 output fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_axis_ex("", 0, GPU_KN_REDUCE_SUM, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  check("compile_axis_ex with multiple outputs fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_axis_ex("", 0, GPU_KN_REDUCE_SUM, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_add_in(GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_add_out(GPU_CORE_DTYPE_FLOAT32);
  check("compile_axis_ex with NULL source fails with GPU_CORE_ARGUMENT",
        gpu_kn_compile_axis_ex(NULL, 0, GPU_KN_REDUCE_SUM, 0, 0) == NULL &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  check("compile_axis_ex clears staged dtypes even on failure",
        gpu_kn_compile_axis_ex("", 0, GPU_KN_REDUCE_SUM, 0, 0) == NULL &&
        strstr(gpu_core_last_error_message(), "at least 1 input") != NULL);
  check("gpu_kn_has_axis(NULL) and gpu_kn_axis(NULL) are 0",
        gpu_kn_has_axis(NULL) == 0 && gpu_kn_axis(NULL) == 0);
  check("call_check_axis rejects NULL kernel",
        gpu_kn_call_check_axis(NULL) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);

  /* The dimensions of a block that reads neighbours, without a device. */
  check("gpu_kn_ndim(NULL) is 0", gpu_kn_ndim(NULL) == 0);
  check("set_ndim rejects NULL kernel",
        gpu_kn_set_ndim(NULL, 2) == -1 && gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);

  /* Complex dtype validation paths that need no device. */
  check("gpu_kn_buffer_dtype(NULL) is FLOAT32",
        gpu_kn_buffer_dtype(NULL) == GPU_CORE_DTYPE_FLOAT32);
  gpu_kn_dtypes_reset();
  check("dtypes_add_in accepts COMPLEX64",
        gpu_kn_dtypes_add_in(GPU_KN_DTYPE_COMPLEX64) == 0);
  check("dtypes_add_out accepts COMPLEX64",
        gpu_kn_dtypes_add_out(GPU_KN_DTYPE_COMPLEX64) == 0);
  check("dtypes_add_in rejects out-of-range dtype 5",
        gpu_kn_dtypes_add_in(GPU_KN_DTYPE_COUNT) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_dtypes_reset();
  gpu_kn_args_reset();
  check("args_add_shape accepts 3-D complex",
        gpu_kn_args_add_shape(GPU_KN_DTYPE_COMPLEX64, 3, 2, 3, 4, 0) == 0 &&
        gpu_kn_fuse_plan(0) == 0 && strcmp(gpu_kn_fuse_signature(), "0:e:c") == 0);
  gpu_kn_args_reset();
  check("args_add_shape rejects 4-D complex",
        gpu_kn_args_add_shape(GPU_KN_DTYPE_COMPLEX64, 4, 2, 2, 2, 2) == -1 &&
        gpu_core_last_error_kind() == GPU_CORE_ARGUMENT);
  gpu_kn_args_reset();
  check("fuse plan mixes complex and real broadcast into 2:eb:cf",
        gpu_kn_args_add_shape(GPU_KN_DTYPE_COMPLEX64, 2, 4, 8, 0, 0) == 0 &&
        gpu_kn_args_add_shape(GPU_CORE_DTYPE_FLOAT32, 1, 8, 0, 0, 0) == 0 &&
        gpu_kn_fuse_plan(0) == 0 && strcmp(gpu_kn_fuse_signature(), "2:eb:cf") == 0);

  gpu_kn_outputs_reset();
  gpu_kn_call_args_reset();
  gpu_kn_args_reset();

  /* What the core was compiled as. CI also links and runs this program with
   * both compiled with GPU_KERNEL_AOT_ONLY=1. */
#if !defined(GPU_KERNEL_AOT_ONLY) || !GPU_KERNEL_AOT_ONLY
  check("gpu_kn_aot_only() is 0", gpu_kn_aot_only() == 0);
#else
  check("gpu_kn_aot_only() is 1", gpu_kn_aot_only() == 1);
#endif

  printf("%s\n", failures ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
  return failures ? 1 : 0;
}
