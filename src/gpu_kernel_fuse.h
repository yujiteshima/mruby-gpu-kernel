/* gpu_kernel_fuse.h -- the signature of a GPU.fuse call, and its push
 * constants. The rule is described in src/gpu_kernel.c, at "GPU.fuse".
 *
 * Plain C: no mruby header. GPU::Fused#call and #signature (src/gpu_kernel.c)
 * describe their arguments and call this; so does GPU::Fused#signature_for,
 * for the build step, which knows shapes and has no arrays. There is no
 * second copy of the rule.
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
  int dtype;          /* an array's: 0 .. 3 for float32, uint8, uint16, int32 */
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
