/* gpu_kernel_fuse.h -- the signature of a GPU.fuse call, and its push
 * constants.
 *
 * Part of the core: plain C, no mruby header. The core's list of arguments
 * (gpu_kn_args_add_array() ... in gpu_kernel_core.h) describes them, and
 * gpu_kn_fuse_plan() calls this, for GPU::Fused#call and #signature in both
 * forms, and for GPU::Fused#signature_for, for the build step, which knows
 * shapes and has no arrays. There is no second copy of the rule.
 *
 * ---- The rule ----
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
 * dtype: f, b, w, i or c for float32, uint8, uint16, int32 and complex64
 * ("0:es:bi", "0:e:c", "2:eb:cf"). A number is `i`, an int in the shader,
 * when it is an Integer, and `f`, a float, when it is a Float.
 *
 * <rank> is the result's number of dimensions when some argument is `b` or
 * the block reads index(d), and 0 otherwise, because only they need the
 * coordinates. So "0:ee" serves any two arrays of one shape, and "2:bb"
 * serves [N, 1] with [1, M] for every N and M. Push constants, in this
 * order, one 32-bit word each:
 *
 *     n                      elements of the result
 *     d1 .. d(rank-1)        the result's extents, without the outermost
 *     st<i>_0 .. _(rank-1)   for each `b` argument i, its stride in each
 *                            dimension of the result
 *     s<i>                   for each `s` argument i, the float
 *
 * GPU::Fused.source_for (mrblib/gpu_kernel.rb) declares the same block.
 */
#ifndef GPU_KERNEL_FUSE_H
#define GPU_KERNEL_FUSE_H

#include <stddef.h>
#include <stdint.h>

#define GPU_KERNEL_FUSE_MAX_ARGS 16
#define GPU_KERNEL_FUSE_MAX_DIMS 4   /* GPU_RT_MAX_DIMS of mruby-gpu-runtime */
#define GPU_KERNEL_FUSE_MAX_WORDS \
  (GPU_KERNEL_FUSE_MAX_DIMS + GPU_KERNEL_FUSE_MAX_ARGS * GPU_KERNEL_FUSE_MAX_DIMS)

typedef enum gpu_kernel_fuse_kind {
  GPU_KERNEL_FUSE_FLOAT = 0,   /* a number that is a Float */
  GPU_KERNEL_FUSE_INTEGER,     /* a number that is an Integer */
  GPU_KERNEL_FUSE_ARRAY
} gpu_kernel_fuse_kind;

/* One argument of a call. */
typedef struct gpu_kernel_fuse_arg {
  gpu_kernel_fuse_kind kind;
  float number;       /* a Float's value */
  long long integer;  /* an Integer's value */
  int dtype;          /* an array's: 0 .. 4 for float32, uint8, uint16, int32, complex64 */
  uint32_t ndim;      /* an array's dimensions, 1 .. GPU_KERNEL_FUSE_MAX_DIMS */
  uint32_t shape[GPU_KERNEL_FUSE_MAX_DIMS];
  size_t count;       /* an array's elements */
} gpu_kernel_fuse_arg;

typedef struct gpu_kernel_fuse_plan {
  int arrays;                                  /* arguments that are arrays */
  uint32_t ndim;                               /* of the result */
  uint32_t shape[GPU_KERNEL_FUSE_MAX_DIMS];    /* 0 past the last dimension */
  size_t count;                                /* elements of the result */
  char sig[2 * GPU_KERNEL_FUSE_MAX_ARGS + 8];  /* "2:bb", "0:es:bi" */
  uint32_t words[GPU_KERNEL_FUSE_MAX_WORDS];   /* the push constants */
  int nwords;
} gpu_kernel_fuse_plan;

typedef enum gpu_kernel_fuse_status {
  GPU_KERNEL_FUSE_OK = 0,
  GPU_KERNEL_FUSE_NO_ARRAY,    /* numbers alone */
  GPU_KERNEL_FUSE_SHAPE,       /* the shapes do not broadcast */
  GPU_KERNEL_FUSE_TOO_LARGE,   /* the result has more than 2**32 - 1 elements */
  GPU_KERNEL_FUSE_RANGE        /* an Integer does not fit in 32 bits */
} gpu_kernel_fuse_status;

/* Fill `plan` for a call with `argc` arguments (1 .. GPU_KERNEL_FUSE_MAX_ARGS).
 * `coords` is not 0 when the block reads index(d), and so needs the
 * coordinates whatever the arguments are.
 *
 * Returns GPU_KERNEL_FUSE_OK, or says what is wrong and writes a message of
 * at most `message_size` bytes, ending with a NUL, into `message`. */
gpu_kernel_fuse_status gpu_kernel_fuse_plan_make(const gpu_kernel_fuse_arg *args, int argc,
                                                 int coords, gpu_kernel_fuse_plan *plan,
                                                 char *message, size_t message_size);

#endif /* GPU_KERNEL_FUSE_H */
