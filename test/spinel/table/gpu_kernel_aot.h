/* gpu_kernel_aot.h -- the table of kernels compiled when the program was built.
 *
 * A kernel is a GLSL source that mruby-gpu-kernel prints from a Ruby block. At
 * run time the source is compiled to SPIR-V by glslangValidator. The build
 * step (tools/aot, run by mrbgem.rake) does that when the program is built
 * instead, and writes the result as a table in C. A program that is linked
 * with the table needs no glslang on the device, and with
 * GPU_KERNEL_AOT_ONLY=1 the core is compiled without the code that runs it.
 *
 * This header and gpu_kernel_aot.c are part of the core (gpu_kernel_core.h):
 * plain C, no mruby header, no Vulkan header. They are the same for the
 * mruby gem and for a program that links the table by other means (a Spinel
 * application, a program in plain C).
 *
 * ---- The table ----
 *
 * The table is one C array of records and its length:
 *
 *     const gpu_kernel_aot_entry gpu_kernel_aot_table[];
 *     const size_t gpu_kernel_aot_table_size;
 *
 * A program has one definition of the two that wins. It is one of
 *   - gpu_kernel_aot_default.c, the table with no kernel in it, whose
 *     definitions are weak: any other table wins over it
 *   - a file written by tools/aot/gpu-kernel-aot
 *
 * The key of a record is the GLSL source, whole and byte for byte. So SPIR-V
 * is only ever used for the exact shader it was compiled from, and a table
 * that does not fit the program (an older version of the gem, another
 * program) finds nothing instead of running something wrong. The key is text
 * that contains the block's numbers: an Integer as its digits, and a Float
 * as the core prints it (gpu_kn_float_literal), alike in every form of the
 * gem and every version of mruby. What a number is still depends on how
 * mruby holds it (MRB_USE_FLOAT32, MRB_INT32), so the build step traces the
 * blocks with an mruby that is configured as the device's is.
 *
 * The records are in no particular order, and no GLSL appears twice.
 */
#ifndef GPU_KERNEL_AOT_H
#define GPU_KERNEL_AOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The version of the table's layout. A generated table states the version it
 * was written for, and does not compile against another. */
#define GPU_KERNEL_AOT_TABLE_VERSION 1

typedef struct gpu_kernel_aot_entry {
  const char *glsl;       /* the key: the GLSL source, ending with a NUL */
  size_t glsl_size;       /* its size in bytes, without the NUL */
  const uint32_t *spirv;  /* the SPIR-V of that source, as 32-bit words in the
                           * byte order of the machine the program runs on */
  size_t spirv_size;      /* its size in bytes: 4 for each word */
} gpu_kernel_aot_entry;

extern const gpu_kernel_aot_entry gpu_kernel_aot_table[];
extern const size_t gpu_kernel_aot_table_size;   /* the number of records */

/* ---- What happens when a kernel is not in the table ----
 *
 * A core compiled with GPU_KERNEL_AOT_ONLY=1 (gpu_kn_aot_only() in
 * gpu_kernel_core.h) cannot compile a kernel now. The modes are the same
 * there, but where one says "compile", the caller reports an error: so a
 * kernel that is not in the table is an error in every mode, WARN also says
 * so on stderr, and OFF, which does not use the table, refuses every kernel. */

typedef enum gpu_kernel_aot_mode {
  GPU_KERNEL_AOT_AUTO = 0,   /* compile it now, by glslangValidator; say nothing */
  GPU_KERNEL_AOT_WARN,       /* compile it now, and say so on stderr */
  GPU_KERNEL_AOT_STRICT,     /* do not compile it: the caller reports an error */
  GPU_KERNEL_AOT_OFF         /* do not use the table at all: compile every kernel now */
} gpu_kernel_aot_mode;

/* "auto", "warn", "strict" or "off" -> the mode. Returns 0, or -1 for any
 * other text, and then leaves *mode alone. */
int gpu_kernel_aot_mode_parse(const char *text, gpu_kernel_aot_mode *mode);

/* The name of a mode, as gpu_kernel_aot_mode_parse takes it. */
const char *gpu_kernel_aot_mode_name(gpu_kernel_aot_mode mode);

/* The mode in force. Until gpu_kernel_aot_set_mode is called it is what the
 * environment variable GPU_KERNEL_AOT names, and GPU_KERNEL_AOT_AUTO when the
 * variable is not set, is empty, or names no mode. */
gpu_kernel_aot_mode gpu_kernel_aot_get_mode(void);
void gpu_kernel_aot_set_mode(gpu_kernel_aot_mode mode);

/* The value of GPU_KERNEL_AOT when it is set and names no mode, for a
 * warning; NULL otherwise. */
const char *gpu_kernel_aot_bad_setting(void);

/* ---- Looking a kernel up ---- */

/* The SPIR-V of a GLSL source of `glsl_size` bytes, and its size in bytes in
 * *spirv_size; or NULL when the source is not in the table, or the mode is
 * GPU_KERNEL_AOT_OFF. The result points into the table and is never freed.
 *
 * A record whose SPIR-V is damaged (gpu_kernel_aot_spirv_valid) is not
 * returned: a driver may crash on it. *damaged, when it is not NULL, is then
 * set to 1, and to 0 otherwise, so that the caller can say so.
 *
 * Each call is counted as a hit or as a miss: call it once for each kernel
 * that is about to be made. */
const uint32_t *gpu_kernel_aot_find(const char *glsl, size_t glsl_size, size_t *spirv_size,
                                    int *damaged);

/* The same, without counting, and whatever the mode is. */
const uint32_t *gpu_kernel_aot_peek(const char *glsl, size_t glsl_size, size_t *spirv_size,
                                    int *damaged);

/* Whether `size` bytes at `spirv` have the form of a SPIR-V module: the
 * magic number in this machine's byte order, a whole header, and
 * instructions whose lengths add up to the size exactly. Returns 1 or 0.
 * It does not check what the instructions mean; the device does that. */
int gpu_kernel_aot_spirv_valid(const uint32_t *spirv, size_t size);

/* Kernels that gpu_kernel_aot_find found in the table, and kernels it did
 * not, since the program started. */
size_t gpu_kernel_aot_hits(void);
size_t gpu_kernel_aot_misses(void);

/* What a kernel is, for a message about it: "GPU.fuse (2:bb), 735 bytes of
 * GLSL". Taken from the comment the code generator puts in the source.
 * Writes at most `size` bytes into `out`, ending with a NUL, and returns
 * `out`. */
char *gpu_kernel_aot_describe(const char *glsl, size_t glsl_size, char *out, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* GPU_KERNEL_AOT_H */
