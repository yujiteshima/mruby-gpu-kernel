/* gpu_kernel_aot_default.c -- the table with no kernel in it, as the core's
 * weak default (gpu_kernel_aot.h): every kernel is compiled when the
 * program runs.
 *
 * A program that links a table the build step wrote gets that table, whose
 * definitions are strong, and one without a table still links. That is how
 * a Spinel application and a program in plain C link the core. The mruby
 * build (tools/aot/mrbgem.rb) compiles this file as the gem's one table
 * object when no other table is asked for, and leaves it out otherwise: a
 * linker takes a member of a static library such as libmruby.a only for a
 * symbol that is still undefined, so with both in the library the weak
 * default could be the one it takes.
 */
#include "gpu_kernel_aot.h"

#if defined(__GNUC__) || defined(__clang__)
#define GPU_KERNEL_AOT_WEAK __attribute__((weak))
#else
#define GPU_KERNEL_AOT_WEAK
#endif

GPU_KERNEL_AOT_WEAK const gpu_kernel_aot_entry gpu_kernel_aot_table[1] = { { NULL, 0, NULL, 0 } };
GPU_KERNEL_AOT_WEAK const size_t gpu_kernel_aot_table_size = 0;
