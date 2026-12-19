/* plan_once.c -- checks of the core that need no device and no mruby. CI's
 * "Build the core alone" job links it with the core and the runtime's core,
 * and runs it.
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

  printf("%s\n", failures ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
  return failures ? 1 : 0;
}
