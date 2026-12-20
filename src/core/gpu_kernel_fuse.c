/* gpu_kernel_fuse.c -- the signature of a GPU.fuse call. See
 * gpu_kernel_fuse.h for the rule.
 *
 * Part of the core: plain C, no mruby header.
 */
#include "gpu_kernel_fuse.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

/* Append to a message that is always a C string. */
static void cat(char *message, size_t size, const char *text) {
  size_t used = strlen(message);
  if (used + 1 < size) snprintf(message + used, size - used, "%s", text);
}

/* Append a shape, as "[2, 3]". */
static void cat_shape(char *message, size_t size, const uint32_t *shape, uint32_t ndim) {
  char num[16];
  cat(message, size, "[");
  for (uint32_t d = 0; d < ndim; d++) {
    snprintf(num, sizeof(num), d ? ", %u" : "%u", (unsigned)shape[d]);
    cat(message, size, num);
  }
  cat(message, size, "]");
}

gpu_kernel_fuse_status gpu_kernel_fuse_plan_make(const gpu_kernel_fuse_arg *args, int argc,
                                                 int coords, gpu_kernel_fuse_plan *plan,
                                                 char *message, size_t message_size) {
  static const char dtype_letters[5] = "fbwic";
  char kind[GPU_KERNEL_FUSE_MAX_ARGS];
  char letter[GPU_KERNEL_FUSE_MAX_ARGS];   /* the dtype: f, b, w, i or c */
  int non_f32_arrays = 0;

  if (message_size > 0) message[0] = '\0';

  /* The arguments, and the rank of the result. */
  plan->arrays = 0;
  plan->ndim = 0;
  for (int i = 0; i < argc; i++) {
    letter[i] = 'f';
    if (args[i].kind != GPU_KERNEL_FUSE_ARRAY) {
      kind[i] = 's';
      continue;
    }
    kind[i] = 'e';
    int dt = args[i].dtype;
    if (dt < 0 || dt > 4) dt = 0;
    letter[i] = dtype_letters[dt];
    if (dt != 0) non_f32_arrays = 1;
    if (args[i].ndim > plan->ndim) plan->ndim = args[i].ndim;
    plan->arrays++;
  }
  if (plan->arrays == 0) {
    snprintf(message, message_size,
      "GPU.fuse needs at least one array among its arguments: "
      "the result has the arrays' shape, and numbers alone have none");
    return GPU_KERNEL_FUSE_NO_ARRAY;
  }

  /* NumPy's rule: line the shapes up at the innermost dimension. In each
   * dimension the extents must be equal, or 1, which stretches. */
  uint32_t rank = plan->ndim;
  int fits = 1;
  for (uint32_t d = 0; d < rank; d++) plan->shape[d] = 1;
  for (uint32_t d = rank; d < GPU_KERNEL_FUSE_MAX_DIMS; d++) plan->shape[d] = 0;
  for (int i = 0; i < argc && fits; i++) {
    if (kind[i] == 's') continue;
    for (uint32_t j = 0; j < args[i].ndim; j++) {
      uint32_t d = rank - args[i].ndim + j;
      uint32_t have = plan->shape[d], want = args[i].shape[j];
      if (want == have || want == 1) continue;
      if (have != 1) { fits = 0; break; }
      plan->shape[d] = want;
    }
  }
  if (!fits) {
    int listed = 0;
    if (message_size > 0) snprintf(message, message_size, "GPU.fuse: shapes ");
    for (int i = 0; i < argc; i++) {
      if (kind[i] == 's') continue;
      if (listed++) cat(message, message_size, listed == plan->arrays ? " and " : ", ");
      cat_shape(message, message_size, args[i].shape, args[i].ndim);
    }
    cat(message, message_size, " do not broadcast: in each dimension, counted from the "
                               "innermost, the extents must be equal or 1");
    return GPU_KERNEL_FUSE_SHAPE;
  }

  /* Checked at each step: two inputs that fit in memory can broadcast to a
   * result that does not fit in a size_t. */
  plan->count = 1;
  for (uint32_t d = 0; d < rank; d++) {
    plan->count *= plan->shape[d];
    if (plan->count > UINT32_MAX) {
      snprintf(message, message_size, "GPU.fuse: the result has more than 2**32 - 1 elements");
      return GPU_KERNEL_FUSE_TOO_LARGE;
    }
  }

  /* An array with as many elements as the result is not stretched anywhere,
   * so its elements are in the result's order. */
  for (int i = 0; i < argc; i++) {
    if (kind[i] == 's') continue;
    if (args[i].count != plan->count) { kind[i] = 'b'; coords = 1; }
  }

  /* An Integer is an int in the shader, whatever the arrays are: there it is
   * a number without a dtype, like an Integer written in the block. */
  int typed = non_f32_arrays;
  for (int i = 0; i < argc; i++) {
    if (args[i].kind != GPU_KERNEL_FUSE_INTEGER) continue;
    if (args[i].integer < INT32_MIN || args[i].integer > INT32_MAX) {
      snprintf(message, message_size,
        "GPU.fuse: argument %d, %lld, does not fit in the 32 bits a kernel computes integers in; "
        "pass it as a Float",
        i + 1, args[i].integer);
      return GPU_KERNEL_FUSE_RANGE;
    }
    letter[i] = 'i';
    typed = 1;
  }

  int len = snprintf(plan->sig, sizeof(plan->sig), "%u:", coords ? (unsigned)rank : 0u);
  memcpy(plan->sig + len, kind, (size_t)argc);
  len += argc;
  if (typed) {
    plan->sig[len++] = ':';
    memcpy(plan->sig + len, letter, (size_t)argc);
    len += argc;
  }
  plan->sig[len] = '\0';

  int w = 0;
  plan->words[w++] = (uint32_t)plan->count;
  if (coords) {
    for (uint32_t d = 1; d < rank; d++) plan->words[w++] = plan->shape[d];
    for (int i = 0; i < argc; i++) {
      if (kind[i] != 'b') continue;
      uint32_t lead = rank - args[i].ndim;
      for (uint32_t d = 0; d < rank; d++) {
        uint32_t stride = 0;
        if (d >= lead && args[i].shape[d - lead] != 1) {
          stride = 1;
          for (uint32_t j = d - lead + 1; j < args[i].ndim; j++) stride *= args[i].shape[j];
        }
        plan->words[w++] = stride;
      }
    }
  }
  for (int i = 0; i < argc; i++) {
    if (kind[i] != 's') continue;
    if (letter[i] == 'i') {
      int32_t bits = (int32_t)args[i].integer;
      memcpy(&plan->words[w++], &bits, sizeof(bits));
    } else {
      /* A Float as it is; an Integer among floats cannot be here: it is `i`. */
      memcpy(&plan->words[w++], &args[i].number, sizeof(float));
    }
  }
  plan->nwords = w;
  return GPU_KERNEL_FUSE_OK;
}
