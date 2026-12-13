/* The table with no kernel in it: every kernel is compiled when the program
 * runs. mrbgem.rake compiles this file unless a table is asked for; see
 * include/gpu_kernel_aot.h. */
#include <gpu_kernel_aot.h>

const gpu_kernel_aot_entry gpu_kernel_aot_table[1] = { { NULL, 0, NULL, 0 } };
const size_t gpu_kernel_aot_table_size = 0;
